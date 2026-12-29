//! Scans of a parameter along the envelope of all combinations, and the inference on it.

use std::collections::HashMap;

use rayon::prelude::*;
use serde_json::{json, Value};

use super::fit::{best_of, ComboFit, DiscreteFitResult, EnvelopeStrategy, Fitter, Starts};
use super::DiscreteModel;
use crate::likelihood::{asymptotic_limits_generic, significance_generic};
use crate::multidim::{DELTA_NLL_1SIGMA, DELTA_NLL_95_1D};
use crate::parametric::ParametricFitOptions;
use crate::roots::brentq;
use crate::stats::{Limits, LimitsOptions, Significance, SignificanceOptions};

/// A combination whose NLL is above that of the best by more than this at both ends of a bracket is not fitted within
/// it (`PAR-09`) ...
const FAR_ABOVE: f64 = 25.0;
/// ... unless the best NLL there comes as close as this to the lowest one of such a combination.
const NOT_FAR_ENOUGH: f64 = 5.0;
/// Doublings of the step in a search beyond the points of a scan.
const MAX_STEPS: usize = 24;

/// One evaluated POI coordinate along a 1D discrete-profiled likelihood envelope scan.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvelopePoint {
    /// Scanned POI coordinate value.
    pub poi_val: f64,
    /// Exact lower-envelope $2\Delta\mathrm{NLL}_{\text{env}}(\mu) \ge 0$.
    pub delta_2nll: f64,
    /// Smooth AIC / penalized profile-NLL model-averaged $2\Delta\mathrm{NLL}(\mu) \ge 0$
    /// (`REV-STAT-13`, `PAR-07`/`PAR-08`), anchored to `0` at $\min_\mu \mathrm{FE}(\mu)$ across
    /// the scan (note: pure Akaike weighting without a Laplace Hessian-determinant factor).
    pub bma_delta_2nll: f64,
    /// Winning discrete combination at this POI value.
    pub winning_combo: Vec<usize>,
    /// Human-readable label of the winning discrete combination.
    pub winning_label: String,
    /// Individual penalized $2\Delta\mathrm{NLL}(\mu; \vec k)$ for each combination in
    /// [`EnvelopeScanResult::combo_labels`] (`NaN` if a combination was pruned / not evaluated).
    pub per_combo_delta_2nll: Vec<f64>,
}

/// Complete output of [`profile_envelope_1d`].
#[derive(Debug, Clone)]
pub struct EnvelopeScanResult {
    /// Scanned POI parameter name.
    pub poi: String,
    /// Global unconstrained discrete best fit (re-zeroed if any scan point found a deeper minimum).
    pub best_fit: DiscreteFitResult,
    /// Evaluated scan points in the order requested.
    pub points: Vec<EnvelopePoint>,
    /// Exact POI values where the winning PDF combination switches: `(poi_switch, left_combo, right_combo)`.
    pub switching_points: Vec<(f64, Vec<usize>, Vec<usize>)>,
    /// Exact 68% CL ($2\Delta\mathrm{NLL}_{\text{env}} = 1.0$) envelope interval `(lo, hi)`.
    pub interval_68: Option<(f64, f64)>,
    /// Exact 95% CL ($2\Delta\mathrm{NLL}_{\text{env}} = 3.8415$) envelope interval `(lo, hi)`.
    pub interval_95: Option<(f64, f64)>,
    /// Labels of every active combination, aligned with [`EnvelopePoint::per_combo_delta_2nll`].
    pub combo_labels: Vec<String>,
    /// Concrete [`EnvelopeStrategy`] resolved for the scan's global best fit.
    pub resolved_strategy: EnvelopeStrategy,
    /// `true` iff every evaluated point (including the global fit) used an exact full-space
    /// strategy (`Exhaustive`), so `bma_delta_2nll` and `best_fit.bma_weights` are exact (`EXT-10`).
    pub bma_is_exact: bool,
    /// Diagnostic warnings collected from the global fit and scan points.
    pub warnings: Vec<String>,
}

impl EnvelopeScanResult {
    /// Serialize the full envelope scan (best fit, per-point envelope & BMA curves, per-candidate
    /// curves, switching points, and 68%/95% intervals) as RFC 8259 JSON; numbers that are not finite are null.
    pub fn to_json(&self) -> String {
        let best = &self.best_fit;
        let mut free = best.best_fit.names.iter().zip(&best.best_fit.values);
        let best_poi = free.find(|(name, _)| **name == self.poi);
        let point = |p: &EnvelopePoint| {
            json!({
                "poi_val": p.poi_val,
                "delta_2nll": p.delta_2nll,
                "bma_delta_2nll": p.bma_delta_2nll,
                "winning_combo": p.winning_combo,
                "winning_label": p.winning_label,
                "per_combo_delta_2nll": p.per_combo_delta_2nll,
            })
        };
        let switch = |(at, left, right): &(f64, Vec<usize>, Vec<usize>)| json!({"poi_val": at, "left_combo": left, "right_combo": right});
        let weight = |(combo, w): &(Vec<usize>, f64)| json!({"combo": combo, "weight": w});
        let weights: Vec<Value> = best.bma_weights.iter().map(weight).collect();
        let switches: Vec<Value> = self.switching_points.iter().map(switch).collect();
        let points: Vec<Value> = self.points.iter().map(point).collect();
        let scan = json!({
            "poi": self.poi,
            "best_poi": best_poi.map(|(_, value)| value),
            "best_combo": best.best_combo,
            "best_labels": best.best_labels,
            "penalized_nll": best.penalized_nll,
            "raw_nll": best.raw_nll,
            "penalty": best.penalty,
            "resolved_strategy": format!("{:?}", self.resolved_strategy),
            "is_heuristic": best.is_heuristic,
            "bma_is_exact": self.bma_is_exact,
            "warnings": self.warnings,
            "interval_68": self.interval_68,
            "interval_95": self.interval_95,
            "combo_labels": self.combo_labels,
            "bma_weights": weights,
            "switching_points": switches,
            "points": points,
        });
        format!("{scan:#}")
    }
}

/// Twice the difference of a NLL from the lowest; NaN without one of them.
pub(super) fn twice_above(nll: f64, lowest: f64) -> f64 {
    let twice = 2.0 * (nll - lowest);
    if twice.is_finite() {
        twice.max(0.0)
    } else {
        f64::NAN
    }
}

/// What later fits need of the fit of a combination.
#[derive(Clone)]
struct Fitted {
    penalized_nll: f64,
    is_usable: bool,
    point: Vec<f64>,
}

/// The fits at one value of the scanned parameter.
#[derive(Clone)]
struct Slice {
    at: f64,
    best: Vec<usize>,
    fits: HashMap<Vec<usize>, Fitted>,
}

impl Slice {
    fn new(at: f64, fits: Vec<ComboFit>) -> Self {
        let best = best_of(&fits).map(|best| fits[best].combo.clone());
        let fitted = |fit: ComboFit| {
            let summary = Fitted {
                penalized_nll: fit.penalized_nll,
                is_usable: fit.is_usable(),
                point: fit.fit.point,
            };
            (fit.combo, summary)
        };
        Self {
            at,
            best: best.unwrap_or_default(),
            fits: fits.into_iter().map(fitted).collect(),
        }
    }

    fn best(&self) -> &Fitted {
        &self.fits[&self.best]
    }

    /// Where the fits of the same combinations at another value can start.
    fn starts(&self) -> Starts {
        let usable = self.fits.iter().filter(|(_, fit)| fit.is_usable);
        let start = |(combo, fit): (&Vec<usize>, &Fitted)| (combo.clone(), fit.point.clone());
        usable.map(start).collect()
    }

    /// The difference between the NLLs of two combinations, if it has both.
    fn difference(&self, [a, b]: &[Vec<usize>; 2]) -> Option<f64> {
        let difference = self.fits.get(a)?.penalized_nll - self.fits.get(b)?.penalized_nll;
        difference.is_finite().then_some(difference)
    }
}

/// The nearest to `at`; of two at the same distance the first.
fn nearest<T>(at: f64, slices: impl Iterator<Item = (f64, T)>) -> Option<T> {
    let nearest = slices.min_by(|a, b| (a.0 - at).abs().total_cmp(&(b.0 - at).abs()));
    nearest.map(|(_, found)| found)
}

/// A scan of the parameter `poi`, with the parameters `fixed` at their values.
struct Scan<'a> {
    model: &'a DiscreteModel,
    poi: &'a str,
    fixed: &'a [(String, f64)],
    strategy: EnvelopeStrategy,
    combos: Vec<Vec<usize>>,
}

impl Scan<'_> {
    fn fixed_at(&self, at: f64) -> Vec<(String, f64)> {
        let here = [(self.poi.to_string(), at)];
        [self.fixed, &here].concat()
    }

    fn fitter<'b>(&'b self, fixed: &'b [(String, f64)], start: &'b [f64]) -> Fitter<'b> {
        Fitter {
            model: self.model,
            fixed,
            start: Some(start),
            options: ParametricFitOptions {
                compute_covariance: false,
                ..ParametricFitOptions::default()
            },
        }
    }

    /// Find the best combination at a value of the parameter.
    fn fit_at(
        &self,
        at: f64,
        start: &[f64],
        starts: &Starts,
    ) -> Result<(DiscreteFitResult, Slice), String> {
        let fixed = self.fixed_at(at);
        let fitter = self.fitter(&fixed, start);
        let (result, fits) = fitter.run(self.strategy, starts, false, &crate::quiet)?;
        Ok((result, Slice::new(at, fits)))
    }

    /// Fit some combinations at a value of the parameter, each from its nearest fit in `visited`, or from `start`.
    fn fit_near(
        &self,
        at: f64,
        combos: &[Vec<usize>],
        visited: &[Slice],
        start: &[f64],
    ) -> Result<Vec<ComboFit>, String> {
        let start_of = |combo: &Vec<usize>| {
            let fits = visited
                .iter()
                .map(|slice| (slice.at, slice.fits.get(combo)));
            let usable = fits.filter_map(|(at, fit)| Some((at, fit.filter(|fit| fit.is_usable)?)));
            Some((combo.clone(), nearest(at, usable)?.point.clone()))
        };
        let starts: Starts = combos.iter().filter_map(start_of).collect();
        let fixed = self.fixed_at(at);
        self.fitter(&fixed, start).fit_all(combos, &starts)
    }

    /// Where the best combinations of two points of the scan are equally good; the middle if they never are.
    fn switching_point(&self, lo: &Slice, hi: &Slice, start: &[f64]) -> f64 {
        let combos = [lo.best.clone(), hi.best.clone()];
        let (a, b) = (lo.at, hi.at);
        let mut visited = vec![lo.clone(), hi.clone()];
        let mut difference = |at: f64| {
            let mut here = visited.iter().filter(|slice| slice.at == at);
            if let Some(known) = here.find_map(|slice| slice.difference(&combos)) {
                return known;
            }
            let Ok(fits) = self.fit_near(at, &combos, &visited, start) else {
                return f64::NAN;
            };
            visited.push(Slice::new(at, fits));
            visited[visited.len() - 1]
                .difference(&combos)
                .unwrap_or(f64::NAN)
        };
        let (at_a, at_b) = (difference(a), difference(b));
        if at_a * at_b <= 0.0 {
            if let Ok(root) = brentq(&mut difference, a, b, 1e-6, 1e-5, 40) {
                return root;
            }
            if (at_b - at_a).abs() > 1e-15 {
                return (a + (b - a) * (-at_a / (at_b - at_a))).clamp(a, b);
            }
        }
        0.5 * (a + b)
    }

    /// The value below the best fit (`direction` = -1) or above it (1) where the envelope is `level` above `lowest`.
    ///
    /// Between two points of the scan around it, only the combinations that can be the best there are fitted, each
    /// from its nearest fit (`PAR-09`).
    fn crossing(
        &self,
        best: &Slice,
        slices: &[Slice],
        lowest: f64,
        level: f64,
        direction: f64,
    ) -> Option<f64> {
        let above = |slice: &Slice| twice_above(slice.best().penalized_nll, lowest) - level;
        let is_on_side = |slice: &&Slice| (slice.at - best.at) * direction > 0.0;
        let mut outwards: Vec<&Slice> = slices.iter().filter(is_on_side).collect();
        if direction < 0.0 {
            outwards.reverse();
        }
        outwards.insert(0, best);
        let (inner, outer) = match outwards
            .iter()
            .skip(1)
            .position(|slice| above(slice) >= 0.0)
        {
            Some(i) => (outwards[i].clone(), outwards[i + 1].clone()),
            None => {
                let span = match slices {
                    [first, .., last] => (last.at - first.at).abs().max(0.5),
                    _ => best.at.abs().max(1.0),
                };
                let step = direction * (0.25 * span).max(1e-3);
                self.bracket(outwards[outwards.len() - 1].clone(), step, &above)?
            }
        };
        let (lo, hi) = if direction < 0.0 {
            (outer, inner)
        } else {
            (inner, outer)
        };

        let is_far_above = |slice: &Slice, combo: &Vec<usize>| {
            let fit = slice.fits.get(combo).filter(|fit| fit.is_usable);
            fit.is_some_and(|fit| fit.penalized_nll > slice.best().penalized_nll + FAR_ABOVE)
        };
        let is_far = |combo: &Vec<usize>| is_far_above(&lo, combo) && is_far_above(&hi, combo);
        let (far, near): (Vec<_>, Vec<_>) = self.combos.iter().cloned().partition(is_far);
        let nll_at_ends = |combo| {
            lo.fits[combo]
                .penalized_nll
                .min(hi.fits[combo].penalized_nll)
        };
        let lowest_far = far.iter().map(nll_at_ends).fold(f64::INFINITY, f64::min);
        let is_exhaustive =
            self.strategy.resolve(self.combos.len()) == EnvelopeStrategy::Exhaustive;
        let fit_at = |at: f64, visited: &[Slice]| -> Result<Slice, String> {
            let points = visited.iter().map(|slice| (slice.at, &slice.best().point));
            let start = nearest(at, points).unwrap_or(&best.best().point);
            if !is_exhaustive {
                return Ok(self.fit_at(at, start, &Starts::new())?.1);
            }
            let mut fits = self.fit_near(at, &near, visited, start)?;
            let is_far_below = |i: usize| {
                fits[i].is_usable() && fits[i].penalized_nll <= lowest_far - NOT_FAR_ENOUGH
            };
            if !best_of(&fits).is_some_and(is_far_below) {
                fits.extend(self.fit_near(at, &far, visited, start)?);
            }
            Ok(Slice::new(at, fits))
        };

        let (a, b) = (lo.at, hi.at);
        let mut visited = vec![lo, hi];
        let mut above_level = |at: f64| {
            if let Some(known) = visited.iter().find(|slice| slice.at == at) {
                return above(known);
            }
            let Ok(slice) = fit_at(at, &visited) else {
                return f64::NAN;
            };
            let value = above(&slice);
            if value.is_finite() {
                visited.push(slice);
            }
            value
        };
        brentq(&mut above_level, a, b, 1e-7, 1e-6, 60).ok()
    }

    /// Go on from the last point of the scan in steps that double, up to the bound of the parameter: the last value
    /// where the envelope is below the level, and the first where it is not.
    fn bracket(
        &self,
        mut inner: Slice,
        mut step: f64,
        above: &impl Fn(&Slice) -> f64,
    ) -> Option<(Slice, Slice)> {
        let (lo, hi) = self.model.base.bounds[self.model.base.index(self.poi)?];
        let bound = if step < 0.0 { lo } else { hi };
        for _ in 0..MAX_STEPS {
            let mut at = inner.at + step;
            if (at - bound) * step >= 0.0 {
                at = bound;
            }
            if (at - inner.at).abs() <= 1e-14 {
                break;
            }
            if let Ok((_, slice)) = self.fit_at(at, &inner.best().point, &inner.starts()) {
                let value = above(&slice);
                if value >= 0.0 {
                    return Some((inner, slice));
                }
                if value.is_finite() {
                    inner = slice;
                }
            }
            if at == bound {
                break;
            }
            step *= 2.0;
        }
        None
    }
}

/// Evaluate a 1D discrete-profiled likelihood envelope scan across `points` in parallel (`rayon`),
/// returning individual candidate curves, exact lower envelope, smooth AIC / profile-NLL model-averaged
/// curve (anchored to `0` at its scan minimum), exact
/// PDF switching points, and exact 68% / 95% envelope intervals.
pub fn profile_envelope_1d(
    model: &DiscreteModel,
    poi: &str,
    points: &[f64],
    fixed: &[(String, f64)],
    strategy: EnvelopeStrategy,
    log: &dyn Fn(&str),
) -> Result<EnvelopeScanResult, String> {
    model.validate()?;
    let Some(poi_index) = model.base.index(poi) else {
        return Err(format!("profile_envelope_1d: unknown POI '{poi}'"));
    };
    if points.iter().any(|p| !p.is_finite()) {
        return Err("profile_envelope_1d: all scan points must be finite".into());
    }
    let scan = Scan {
        model,
        poi,
        fixed,
        strategy,
        combos: model.enumerate_combinations(),
    };
    let free_fit = |start: Option<&[f64]>, starts: &Starts| {
        let fitter = Fitter {
            model,
            fixed,
            start,
            options: ParametricFitOptions::default(),
        };
        let (result, fits) = fitter.run(strategy, starts, false, log)?;
        let slice = Slice::new(result.best_fit.point[poi_index], fits);
        Ok::<_, String>((result, slice))
    };

    let (mut best_fit, mut best) = free_fit(None, &Starts::new())?;
    if !best_fit.penalized_nll.is_finite() {
        return Err(format!(
            "profile_envelope_1d: global discrete fit failed ({})",
            best_fit.best_fit.message
        ));
    }
    let (start, starts) = (&best_fit.best_fit.point, best.starts());
    let fits = points.par_iter().map(|&at| scan.fit_at(at, start, &starts));
    let fits: Vec<(DiscreteFitResult, Slice)> = fits.collect::<Result<_, String>>()?;

    // a point of the scan below the best fit: fit again from there
    let with_nll = fits.iter().filter(|(fit, _)| fit.penalized_nll.is_finite());
    let deepest = with_nll.min_by(|(a, _), (b, _)| a.penalized_nll.total_cmp(&b.penalized_nll));
    if let Some((deeper, slice)) =
        deepest.filter(|(fit, _)| fit.penalized_nll + 1e-6 < best_fit.penalized_nll)
    {
        let (again, again_slice) = free_fit(Some(&deeper.best_fit.point), &slice.starts())?;
        if again.penalized_nll < best_fit.penalized_nll {
            (best_fit, best) = (again, again_slice);
        }
        if deeper.penalized_nll < best_fit.penalized_nll {
            (best_fit, best) = (deeper.clone(), slice.clone());
        }
    }

    // The average is relative to its own lowest value in the scan, not to that of the free fits, each of which has
    // its minimum elsewhere: then it would be above zero everywhere (PAR-07).
    let nlls = fits.iter().map(|(fit, _)| fit.penalized_nll);
    let lowest = nlls.fold(best_fit.penalized_nll, f64::min);
    let averages: Vec<f64> = fits.iter().map(|(fit, _)| fit.bma_free_energy()).collect();
    let lowest_average = averages.iter().copied().fold(f64::INFINITY, f64::min);
    let point = |(i, (fit, slice)): (usize, &(DiscreteFitResult, Slice))| {
        let above_lowest = |combo| {
            let fit = slice.fits.get(combo);
            fit.map_or(f64::NAN, |fit| twice_above(fit.penalized_nll, lowest))
        };
        EnvelopePoint {
            poi_val: slice.at,
            delta_2nll: twice_above(fit.penalized_nll, lowest),
            bma_delta_2nll: twice_above(averages[i], lowest_average),
            winning_combo: fit.best_combo.clone(),
            winning_label: model.combo_label(&fit.best_combo),
            per_combo_delta_2nll: scan.combos.iter().map(above_lowest).collect(),
        }
    };
    let points: Vec<EnvelopePoint> = fits.iter().enumerate().map(point).collect();
    let bma_is_exact = best_fit.bma_is_exact && fits.iter().all(|(fit, _)| fit.bma_is_exact);
    let mut warnings = best_fit.warnings.clone();
    for warning in fits.iter().flat_map(|(fit, _)| &fit.warnings) {
        if !warnings.contains(warning) {
            warnings.push(warning.clone());
        }
    }
    if !bma_is_exact {
        warnings.push(format!(
            "bma_delta_2nll curve was computed over strategy-dependent evaluated subsets ({:?}) rather than all {} combinations; use EnvelopeStrategy::Exhaustive for exact BMA",
            best_fit.resolved_strategy,
            scan.combos.len()
        ));
    }

    let mut slices: Vec<Slice> = fits.into_iter().map(|(_, slice)| slice).collect();
    slices.sort_by(|a, b| a.at.total_cmp(&b.at));
    let neighbours: Vec<&[Slice]> = slices.windows(2).collect();
    let switches = neighbours.par_iter().filter_map(|pair| {
        let (lo, hi) = (&pair[0], &pair[1]);
        let is_switch = lo.best != hi.best && lo.at < hi.at;
        is_switch.then(|| {
            let at = scan.switching_point(lo, hi, &best_fit.best_fit.point);
            (at, lo.best.clone(), hi.best.clone())
        })
    });
    let switching_points = switches.collect();

    slices.retain(|slice| slice.best().penalized_nll.is_finite());
    let ends = [DELTA_NLL_1SIGMA, DELTA_NLL_95_1D].map(|dnll| [(dnll, -1.0), (dnll, 1.0)]);
    let ends = ends.as_flattened().par_iter();
    let ends = ends.map(|&(dnll, side)| scan.crossing(&best, &slices, lowest, 2.0 * dnll, side));
    let ends: Vec<Option<f64>> = ends.collect();
    Ok(EnvelopeScanResult {
        poi: poi.to_string(),
        interval_68: ends[0].zip(ends[1]),
        interval_95: ends[2].zip(ends[3]),
        points,
        switching_points,
        combo_labels: scan.combos.iter().map(|c| model.combo_label(c)).collect(),
        resolved_strategy: best_fit.resolved_strategy,
        best_fit,
        bma_is_exact,
        warnings,
    })
}

/// Exact discrete-profiled discovery significance (`Combine -M Significance` with `RooMultiPdf`),
/// computing $q_0 = 2(\mathrm{NLL}_{\text{env}}(\mu_0) - \mathrm{NLL}_{\text{env}}(\hat\mu))$
/// with support for capped (`Z >= 0`), uncapped signed (`--uncapped 1`), expected (`-t -1`), and
/// arbitrary null signal (`--signalForSignificance`).
///
/// Delegates to the unified [`crate::likelihood::significance_generic`] engine via
/// [`DiscreteLikelihood`](crate::likelihood::DiscreteLikelihood).
pub fn envelope_significance(
    model: &DiscreteModel,
    opts: &SignificanceOptions,
    strategy: EnvelopeStrategy,
    log: &dyn Fn(&str),
) -> Result<Significance, String> {
    significance_generic(&model.with_strategy(strategy), opts, log)
}

/// Exact discrete-profiled asymptotic upper limits (`Combine -M AsymptoticLimits` with `RooMultiPdf`),
/// supporting `qtilde=1/0`, `CLs`/`Pmu`, `blind`, `expected_only`, `observed_only`, and
/// `signal_for_expected`.
///
/// Matches CMS Combine's exact procedure: builds the B-only Asimov from the best-fit B-only
/// discrete candidate (or default candidate when `blind`), then profiles all discrete slots on both
/// the Asimov and observed datasets. Delegates to the unified
/// [`crate::likelihood::asymptotic_limits_generic`] engine via
/// [`DiscreteLikelihood`](crate::likelihood::DiscreteLikelihood).
pub fn envelope_limits(
    model: &DiscreteModel,
    opts: &LimitsOptions,
    strategy: EnvelopeStrategy,
    log: &dyn Fn(&str),
) -> Result<Limits, String> {
    asymptotic_limits_generic(&model.with_strategy(strategy), opts, log)
}
