//! Profile likelihoods of a parametric model: scans, intervals, significance and limits.

use rayon::prelude::*;

use super::{fit_parametric, fit_parametric_with, ParametricFitOptions, ParametricModel};
use crate::fit::FitResult;
use crate::likelihood::{asymptotic_limits_generic, significance_generic};
use crate::multidim::{chi2_pvalue, Lattice, DELTA_NLL_1SIGMA, DELTA_NLL_95_1D};
use crate::roots::brentq;
use crate::stats::{Limits, LimitsOptions, Significance, SignificanceOptions};

/// What a scan keeps of a fit.
struct Conditional {
    nll: f64,
    point: Vec<f64>,
    converged: bool,
}

/// The fits of a scan, which start from the best fit and have no covariance.
struct Profile<'a> {
    model: &'a ParametricModel,
    fixed: &'a [(String, f64)],
    best: FitResult,
}

impl<'a> Profile<'a> {
    fn new(
        model: &'a ParametricModel,
        fixed: &'a [(String, f64)],
        caller: &str,
        log: &dyn Fn(&str),
    ) -> Result<Self, String> {
        let best = fit_parametric(model, fixed, None, log)?;
        if !best.nll.is_finite() {
            return Err(format!("{caller}: global fit failed ({})", best.message));
        }
        Ok(Self { model, fixed, best })
    }

    /// The fit with the parameters `names` at `values`.
    fn fit_at(&self, names: &[String], values: &[f64]) -> Result<Conditional, String> {
        let mut fixed = self.fixed.to_vec();
        fixed.extend(names.iter().cloned().zip(values.iter().copied()));
        let options = ParametricFitOptions {
            compute_covariance: false,
            ..ParametricFitOptions::default()
        };
        let start = Some(&self.best.point[..]);
        let fit = fit_parametric_with(self.model, &fixed, start, &options, &crate::quiet)?;
        Ok(Conditional {
            nll: fit.nll,
            point: fit.point,
            converged: fit.converged,
        })
    }

    /// The lowest NLL of the best fit and of the points of a scan.
    fn lowest_nll(&self, fits: &[Conditional]) -> f64 {
        let finite = fits.iter().map(|fit| fit.nll).filter(|nll| nll.is_finite());
        finite.fold(self.best.nll, f64::min)
    }

    /// Where the profiled NLL of a parameter is `level` above the best fit, below (`direction` -1) or above (1) its
    /// best value, searching from a distance `step` on; or the parameter's bound and `true` if that comes first.
    fn crossing(&self, k: usize, direction: f64, level: f64, step: f64) -> (f64, bool) {
        let name = [self.model.names[k].clone()];
        let mut above_level = |value: f64| match self.fit_at(&name, &[value]) {
            Ok(fit) if fit.nll.is_finite() => (fit.nll - self.best.nll).max(0.0) - level,
            _ => f64::INFINITY,
        };
        let best = self.best.point[k];
        let (lo, hi) = self.model.bounds[k];
        let bound = if direction < 0.0 { lo } else { hi };
        let mut step = step.max(1e-3);
        let mut previous = best;
        for _ in 0..32 {
            let probe = (best + direction * step).clamp(lo, hi);
            let value = above_level(probe);
            if value >= 0.0 && value.is_finite() {
                let (a, b) = (previous.min(probe), previous.max(probe));
                let root = brentq(&mut above_level, a, b, 1e-8, 1e-6, 80);
                return (root.unwrap_or(probe), false);
            }
            if probe == bound {
                return (bound, true);
            }
            previous = probe;
            step *= 2.0;
        }
        (previous, true)
    }

    /// The 68% and 95% intervals of a parameter.
    fn interval(&self, name: &str) -> Result<ParametricSinglesInterval, String> {
        let k = self.model.index(name);
        let k = k.ok_or_else(|| format!("singles_parametric: unknown parameter '{name}'"))?;
        let best = self.best.point[k];
        let place = self.best.names.iter().position(|n| n == name);
        let hesse_err = place.map_or(f64::NAN, |i| self.best.errors[i]);
        let step = if hesse_err.is_finite() && hesse_err > 0.0 {
            hesse_err
        } else {
            best.abs().max(1.0) * 0.2
        };
        let side = |direction: f64| {
            let (at_95, _) = self.crossing(k, direction, DELTA_NLL_95_1D, 2.0 * step);
            (self.crossing(k, direction, DELTA_NLL_1SIGMA, step), at_95)
        };
        let (below, above) = rayon::join(|| side(-1.0), || side(1.0));
        let ((lo_68, hit_lo_bound), lo_95) = below;
        let ((hi_68, hit_hi_bound), hi_95) = above;
        Ok(ParametricSinglesInterval {
            name: name.to_string(),
            best,
            lo_68,
            hi_68,
            err_lo_68: (best - lo_68).max(0.0),
            err_hi_68: (hi_68 - best).max(0.0),
            lo_95,
            hi_95,
            hesse_err,
            hit_lo_bound,
            hit_hi_bound,
        })
    }

    fn intervals(&self, names: &[String]) -> Result<Vec<ParametricSinglesInterval>, String> {
        names.iter().map(|name| self.interval(name)).collect()
    }
}

/// Evaluate a 1D profiled likelihood scan $2\Delta\mathrm{NLL}(x)$ over `points` for parameter `poi`.
///
/// Returns `(poi_value, two_delta_nll, converged)` for each requested coordinate in `points`.
/// Automatically runs across points in parallel with `rayon` and re-references to the deepest
/// minimum if any scanned point improves on the initial global fit.
pub fn profile_nll_1d_parametric(
    model: &ParametricModel,
    poi: &str,
    points: &[f64],
    fixed: &[(String, f64)],
    log: &dyn Fn(&str),
) -> Result<Vec<(f64, f64, bool)>, String> {
    if model.index(poi).is_none() {
        return Err(format!("profile_nll_1d_parametric: unknown POI '{poi}'"));
    }
    let profile = Profile::new(model, fixed, "profile_nll_1d_parametric", log)?;
    let poi = [poi.to_string()];
    let fits = points
        .par_iter()
        .map(|&x| profile.fit_at(&poi, &[x]))
        .collect::<Result<Vec<_>, _>>()?;
    let lowest = profile.lowest_nll(&fits);
    let relative = |(&x, fit): (&f64, &Conditional)| {
        let two_delta_nll = if fit.nll.is_finite() {
            (2.0 * (fit.nll - lowest)).max(0.0)
        } else {
            f64::NAN
        };
        (x, two_delta_nll, fit.converged)
    };
    Ok(points.iter().zip(&fits).map(relative).collect())
}

/// Profile-likelihood discovery significance for a [`ParametricModel`] (`Combine -M Significance`),
/// supporting capped (`Z >= 0`), uncapped signed (`--uncapped 1`), expected (`-t -1 --expectSignal`),
/// and non-zero null hypotheses (`--signalForSignificance`).
///
/// Delegates to the unified [`crate::likelihood::significance_generic`] engine.
pub fn significance_parametric(
    model: &ParametricModel,
    opts: &SignificanceOptions,
    log: &dyn Fn(&str),
) -> Result<Significance, String> {
    significance_generic(model, opts, log)
}

/// Observed and 5-quantile expected asymptotic upper limits on the primary POI of a [`ParametricModel`]
/// (`Combine -M AsymptoticLimits`), supporting `qtilde=1/0`, `CLs`/`Pmu`, `blind`, `expected_only`,
/// `observed_only`, and `signal_for_expected`.
///
/// Delegates to the unified [`crate::likelihood::asymptotic_limits_generic`] engine.
pub fn asymptotic_limits_parametric(
    model: &ParametricModel,
    opts: &LimitsOptions,
    log: &dyn Fn(&str),
) -> Result<Limits, String> {
    asymptotic_limits_generic(model, opts, log)
}

/// Axis specification for one scanned POI in [`multidim_grid_parametric`].
#[derive(Debug, Clone, PartialEq)]
pub struct ParametricPoiSpec {
    pub name: String,
    pub min: f64,
    pub max: f64,
    pub n_points: usize,
}

impl ParametricPoiSpec {
    /// The values from `min` to `max`, or the middle if there is only one.
    fn values(&self) -> Result<Vec<f64>, String> {
        let Self {
            ref name,
            min,
            max,
            n_points,
        } = *self;
        if !min.is_finite() || !max.is_finite() || max < min {
            return Err(format!(
                "multidim_grid_parametric: invalid range [{min}, {max}] for '{name}'"
            ));
        }
        match n_points {
            0 => Err(format!(
                "multidim_grid_parametric: n_points must be >= 1 for '{name}'"
            )),
            1 => Ok(vec![0.5 * (min + max)]),
            _ => {
                let value = |i: usize| min + (max - min) * (i as f64 / (n_points - 1) as f64);
                Ok((0..n_points).map(value).collect())
            }
        }
    }
}

/// One evaluated point in a 1D/2D/N-D parametric profile-likelihood grid scan.
#[derive(Debug, Clone, PartialEq)]
pub struct ParametricGridPoint {
    pub poi_values: Vec<f64>,
    pub nll: f64,
    pub delta_nll: f64,
    pub two_delta_nll: f64,
    pub quantile_expected: f64,
    pub converged: bool,
}

/// Exact 68% and 95% 1D profile-likelihood intervals for one POI.
#[derive(Debug, Clone, PartialEq)]
pub struct ParametricSinglesInterval {
    pub name: String,
    pub best: f64,
    pub lo_68: f64,
    pub hi_68: f64,
    pub err_lo_68: f64,
    pub err_hi_68: f64,
    pub lo_95: f64,
    pub hi_95: f64,
    pub hesse_err: f64,
    pub hit_lo_bound: bool,
    pub hit_hi_bound: bool,
}

/// Combined output of [`multidim_grid_parametric`]: global best fit, Cartesian profiled grid,
/// and per-POI 68%/95% singles intervals.
#[derive(Debug, Clone)]
pub struct ParametricMultiDimResult {
    pub best_fit: FitResult,
    pub poi_names: Vec<String>,
    pub best_poi_values: Vec<f64>,
    pub axes: Vec<Vec<f64>>,
    pub points: Vec<ParametricGridPoint>,
    pub singles: Vec<ParametricSinglesInterval>,
}

/// Compute 1D 68% ($\Delta\mathrm{NLL} = 0.5$) and 95% ($\Delta\mathrm{NLL} = 1.92073$) profile-likelihood
/// `singles` intervals for each requested parameter in `pois`.
pub fn singles_parametric(
    model: &ParametricModel,
    pois: &[String],
    fixed: &[(String, f64)],
    log: &dyn Fn(&str),
) -> Result<Vec<ParametricSinglesInterval>, String> {
    Profile::new(model, fixed, "singles_parametric", log)?.intervals(pois)
}

/// Evaluate a 1D, 2D, or N-D Cartesian profile-likelihood grid (`--algo grid`) AND 68%/95% per-POI
/// profile-likelihood `singles` intervals for a [`ParametricModel`].
pub fn multidim_grid_parametric(
    model: &ParametricModel,
    poi_specs: &[ParametricPoiSpec],
    fixed: &[(String, f64)],
    log: &dyn Fn(&str),
) -> Result<ParametricMultiDimResult, String> {
    if poi_specs.is_empty() {
        return Err("multidim_grid_parametric requires at least one ParametricPoiSpec".into());
    }
    let mut poi_names = Vec::with_capacity(poi_specs.len());
    let mut poi_indices = Vec::with_capacity(poi_specs.len());
    let mut axes = Vec::with_capacity(poi_specs.len());
    for spec in poi_specs {
        let Some(k) = model.index(&spec.name) else {
            return Err(format!(
                "multidim_grid_parametric: unknown POI '{}'",
                spec.name
            ));
        };
        poi_names.push(spec.name.clone());
        poi_indices.push(k);
        axes.push(spec.values()?);
    }

    let mut profile = Profile::new(model, fixed, "multidim_grid_parametric", log)?;
    let lattice = Lattice::new(axes);
    let fits = (0..lattice.len())
        .into_par_iter()
        .map(|point| profile.fit_at(&poi_names, &lattice.coordinates(point)))
        .collect::<Result<Vec<_>, _>>()?;

    // a point of the grid below the best fit leads to a better one
    let finite = fits.iter().filter(|fit| fit.nll.is_finite());
    if let Some(deepest) = finite.min_by(|a, b| a.nll.total_cmp(&b.nll)) {
        if deepest.nll + 1e-5 < profile.best.nll {
            let polished = fit_parametric(model, fixed, Some(&deepest.point), &crate::quiet)?;
            if polished.nll.is_finite() && polished.nll < profile.best.nll {
                profile.best = polished;
            }
        }
    }

    let lowest = profile.lowest_nll(&fits);
    let as_point = |(i, fit): (usize, &Conditional)| {
        let delta_nll = if fit.nll.is_finite() {
            (fit.nll - lowest).max(0.0)
        } else {
            f64::NAN
        };
        let two_delta_nll = 2.0 * delta_nll;
        ParametricGridPoint {
            poi_values: lattice.coordinates(i),
            nll: fit.nll,
            delta_nll,
            two_delta_nll,
            quantile_expected: chi2_pvalue(two_delta_nll, poi_names.len()),
            converged: fit.converged,
        }
    };
    let points = fits.iter().enumerate().map(as_point).collect();
    let singles = profile.intervals(&poi_names)?;
    let best_poi_values = poi_indices.iter().map(|&k| profile.best.point[k]).collect();
    Ok(ParametricMultiDimResult {
        best_fit: profile.best,
        poi_names,
        best_poi_values,
        axes: lattice.into_axes(),
        points,
        singles,
    })
}
