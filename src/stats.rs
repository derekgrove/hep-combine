//! Upper limits and significances, as Combine's `AsymptoticLimits` and `Significance` compute them.
//!
//! Asymptotic limits (`AsymptoticLimits.cc`; Cowan, Cranmer, Gross, Vitells, arXiv:1007.1727):
//! - `--qtilde 1` (default, LHC `q_tilde_mu`): the signal strength `r` is kept >= 0 in the global fit,
//!   with the piecewise boundary branch when `q_mu > q_A`;
//! - `--qtilde 0` (ATLAS `q_mu`): `r` floats freely below 0 (`q_mu = 2 (NLL(r) - NLL(best))` for
//!   `best_r <= r`, `0` for `best_r > r`), using `p_mu = 1 - Phi(sqrt q_mu)` and
//!   `1 - p_b = Phi(sqrt q_A - sqrt q_mu)` everywhere;
//! - `--rule CLs` (default): `CLs = p_mu / (1 - p_b) <= 1 - CL`, with expected crossings at
//!   `Delta NLL_A = 0.5 * [Phi^-1(1 - (1 - CL) * p_b_exp) + Phi^-1(Q)]^2`;
//! - `--rule Pmu`: pure `p_mu <= 1 - CL`, with expected crossings at
//!   `Delta NLL_A = 0.5 * [Phi^-1(1 - (1 - CL)) + Phi^-1(Q)]^2`;
//! - `--signalStrengthForExpected mu0` (`v10.5.1+`): generates the expected-limit Asimov dataset at
//!   `r = mu0` while keeping the CLs denominator anchored at `r = 0`;
//! - `--singlePoint` / `--getLimitFromGrid`: evaluates CLs/CLs+b/CLb and expected quantiles at a single
//!   `r`, and log-linearly interpolates limit crossings across a grid of evaluated points.
//!
//! Combine stops each search at 0.5 % relative accuracy on `r`; here every crossing is solved to `1e-7`.
//!
//! Significance (`Significance.cc`):
//! - Standard capped (`uncapped = false`): `q_{mu0} = 2 (NLL(mu0) - NLL(best))` for `best_r >= mu0` else `0`,
//!   `Z = sqrt(q_{mu0})`, `p = Phi(-Z)`.
//! - Uncapped signed (`uncapped = true`): lifts the lower bound below `mu0`, allowing `best_r < mu0`, and
//!   computes `q_{mu0}^signed = sign(best_r - mu0) * 2 (NLL(mu0) - NLL(best))`,
//!   `Z = sign(best_r - mu0) * sqrt(|q_{mu0}^signed|)`, `p = Phi(-Z)` (so deficits yield `Z < 0` and `p > 0.5`).

use serde_json::{json, Map, Value};
use statrs::distribution::{ContinuousCDF, Normal};

use crate::fit::{fit, FitResult};
use crate::model::Model;
use crate::pyfmt::g;
use crate::roots::brentq;

/// The expected-limit quantiles, in the order Combine (and the JSON) lists them.
pub const QUANTILES: [(&str, f64); 5] = [
    ("exp-2", 0.025),
    ("exp-1", 0.16),
    ("exp0", 0.5),
    ("exp+1", 0.84),
    ("exp+2", 0.975),
];

fn standard_normal() -> Normal {
    Normal::new(0.0, 1.0).expect("a valid normal distribution")
}

/// Phi(x), the standard normal CDF.
pub fn norm_cdf(x: f64) -> f64 {
    standard_normal().cdf(x)
}

/// 1 - Phi(x), accurate in the upper tail.
pub fn norm_sf(x: f64) -> f64 {
    standard_normal().sf(x)
}

/// Phi^-1(p).
pub fn norm_ppf(p: f64) -> f64 {
    standard_normal().inverse_cdf(p)
}

/// Phi^-1(1 - p), accurate for small p.
pub fn norm_isf(p: f64) -> f64 {
    -norm_ppf(p)
}

/// The profile NLL of one dataset as a function of r. Each point is fitted twice, from the nearest earlier solution
/// and from the global best fit, and the lower NLL is kept: the profile is the deepest minimum at that r, whatever
/// the order in which points were visited.
#[derive(Debug, Clone)]
pub struct Profile<'a> {
    /// The model holding the dataset.
    pub model: &'a Model,
    /// The best fit, r free within its model bounds, the better of two starts.
    pub best: FitResult,
    /// Its r.
    pub best_r: f64,
    /// Its NLL.
    pub min_nll: f64,
    /// Every solution so far: r, and the full parameter vector there (in the order they were found).
    solutions: Vec<(f64, Vec<f64>)>,
}

impl<'a> Profile<'a> {
    /// The best fit of `model`, from the initial point and from r = 0 (the likelihood can have several minima).
    pub fn new(model: &'a Model) -> Self {
        Self::new_with_hint(model, None)
    }

    /// Like [`Profile::new`], also trying a starting point with the primary POI at `hint_r`.
    fn new_with_hint(model: &'a Model, hint_r: Option<f64>) -> Self {
        let poi_idx = model.primary_poi();
        let (lo, hi) = model.bounds[poi_idx];
        let mut best =
            fit(model, &[], None, &crate::quiet).expect("a fit without fixed parameters");
        let start0 = model.with_value(&model.initial, &model.poi, 0.0_f64.clamp(lo, hi));
        let alt0 =
            fit(model, &[], Some(&start0), &crate::quiet).expect("a fit without fixed parameters");
        if alt0.nll.is_finite() && (!best.nll.is_finite() || alt0.nll < best.nll) {
            best = alt0;
        }
        if let Some(hr) = hint_r {
            let hr_clamped = hr.clamp(lo, hi);
            let start_h = model.with_value(&model.initial, &model.poi, hr_clamped);
            let alt_h = fit(model, &[], Some(&start_h), &crate::quiet)
                .expect("a fit without fixed parameters");
            if alt_h.nll.is_finite() && (!best.nll.is_finite() || alt_h.nll < best.nll) {
                best = alt_h;
            }
        }
        let best_r = best.point[poi_idx];
        Profile {
            model,
            best_r,
            min_nll: best.nll,
            solutions: vec![(best_r, best.point.clone())],
            best,
        }
    }

    /// The NLL with r fixed at `r` and everything else profiled.
    pub fn nll(&mut self, r: f64) -> f64 {
        // the nearest solution so far (the first one found, on a tie)
        let mut near = 0;
        for (i, (x, _)) in self.solutions.iter().enumerate() {
            if (x - r).abs() < (self.solutions[near].0 - r).abs() {
                near = i;
            }
        }
        let fixed = [(self.model.poi.clone(), r)];
        let mut res = fit(
            self.model,
            &fixed,
            Some(&self.solutions[near].1),
            &crate::quiet,
        )
        .expect("the POI is a parameter");
        if self.solutions[near].0 != self.best_r {
            // also from the global best fit: the profile is the deepest minimum at r, whatever the visiting order
            let alt = fit(self.model, &fixed, Some(&self.best.point), &crate::quiet)
                .expect("the POI is a parameter");
            if alt.nll.is_finite() && (!res.nll.is_finite() || alt.nll < res.nll) {
                res = alt;
            }
        }
        if res.nll.is_finite() {
            match self.solutions.iter_mut().find(|(x, _)| *x == r) {
                Some(entry) => entry.1 = res.point,
                None => self.solutions.push((r, res.point)),
            }
        }
        res.nll
    }

    /// q(r) = 2 (NLL(r) - NLL(best)), at least 0 (NaN if the fit failed, as Python's `max` keeps it).
    pub fn q(&mut self, r: f64) -> f64 {
        let q = 2.0 * (self.nll(r) - self.min_nll);
        if q.is_nan() {
            q
        } else {
            q.max(0.0)
        }
    }
}

/// Combine's Asimov dataset for limits: r = 0, the nuisances at a background-only fit to the data (or at their
/// nominal values with `prefit`), global observables moved to match. Returns a model holding that dataset.
pub fn asimov_background(model: &Model, prefit: bool, log: &dyn Fn(&str)) -> Model {
    if prefit {
        return model.with_data(
            Some(model.bin_yields(&model.nominal(0.0), true)),
            None,
            None,
        );
    }
    let (asimov, b) = asimov_fitted(model, 0.0).expect("the POI is a parameter");
    log(&format!(
        "  Asimov dataset: background-only fit to the data (NLL {:.4}, {})",
        b.nll, b.message
    ));
    asimov
}

/// The Asimov dataset of a fit to the data with r held at `r` (Combine's `asimovDatasetWithFit`, which makes the
/// dataset of `-t -1 --toysFrequentist --expectSignal r` and the one the expected limits are computed on): the
/// counts expected at the fitted nuisances, with the global observables moved to them. Returns the model holding
/// it, and the fit.
pub fn asimov_fitted(model: &Model, r: f64) -> Result<(Model, FitResult), String> {
    let fixed = [(model.poi.clone(), r)];
    let b = fit(model, &fixed, None, &crate::quiet)?;
    if !b.nll.is_finite() {
        return Err(format!(
            "cannot construct Asimov dataset at {} = {}: non-finite NLL",
            model.poi,
            g(r, 6)
        ));
    }
    let (counts, x) = model.expected(&b.point);
    let mut gobs = model.gobs.clone();
    // In = theta-hat, as asimovDatasetWithFit, within the observable's range where it has one
    for k in model
        .constraints
        .iter()
        .map(|c| c.index)
        .chain(model.poisson.iter().copied())
    {
        if !model.is_constraint_ignored(k) {
            gobs[k] = b.point[k].clamp(model.gobs_bounds[k].0, model.gobs_bounds[k].1);
        }
    }
    Ok((model.with_data(Some(counts), Some(gobs), Some(x)), b))
}

/// CLs, CLs+b (`p_mu`), and CLb (`1 - p_b`) at `r` using either the bounded LHC test statistic
/// `q_tilde_mu` (`qtilde = true`) or the unbounded ATLAS `q_mu` (`qtilde = false`, Combine `--qtilde 0`).
///
/// One-sided upper-limit convention: `q_mu = 0` whenever `r < data.best_r` (`AsymptoticLimits.cc:300`).
pub fn cls_with(data: &mut Profile, asimov: &mut Profile, r: f64, qtilde: bool) -> (f64, f64, f64) {
    let qmu = if r < data.best_r { 0.0 } else { data.q(r) };
    let qa = asimov.q(r);
    let mut pmu = norm_sf(qmu.sqrt());
    let mut one_minus_pb = norm_cdf(qa.sqrt() - qmu.sqrt());
    if qtilde && qmu > qa && qa > 0.0 {
        let mos = qa.sqrt();
        pmu = norm_sf((qmu + qa) / (2.0 * mos));
        one_minus_pb = norm_sf((qmu - qa) / (2.0 * mos));
    }
    let cls = if one_minus_pb > 0.0 {
        pmu / one_minus_pb
    } else {
        0.0
    };
    (cls, pmu, one_minus_pb)
}

/// CLs, CLs+b and CLb at r (Combine's getCLs with q-tilde), from the data's and the Asimov dataset's profiles.
pub fn cls(data: &mut Profile, asimov: &mut Profile, r: f64) -> (f64, f64, f64) {
    cls_with(data, asimov, r, true)
}

/// An r above `origin` where `f(r) < 0` (f > 0 below the crossing, < 0 above), doubling the offset from `step`.
fn bracket_above(
    f: &mut dyn FnMut(f64) -> f64,
    origin: f64,
    step: f64,
) -> Result<f64, String> {
    let mut offset = step.max(1e-6);
    for _ in 0..60 {
        let hi = origin + offset;
        if f(hi) < 0.0 {
            return Ok(hi);
        }
        offset *= 2.0;
    }
    Err(format!("no upper limit below r = {}", g(origin + offset, 6)))
}

/// An r below `origin` where `f(r) < 0`, doubling the downward offset from `step`, shrinking back inside the
/// finite domain if a negative-yield wall (`f = -inf` / `NaN`) is crossed.
fn bracket_below(
    f: &mut dyn FnMut(f64) -> f64,
    origin: f64,
    step: f64,
    lo_limit: f64,
) -> Result<f64, String> {
    let mut prev = origin;
    let mut offset = step.max(1e-6);
    for _ in 0..60 {
        let probe = (origin - offset).max(lo_limit);
        let val = f(probe);
        if val < 0.0 || !val.is_finite() {
            if val.is_finite() {
                return Ok(probe);
            }
            // Shrink from `probe` toward finite `prev` until finite and < 0.
            let (mut finite_end, mut bad_end) = (prev, probe);
            for _ in 0..50 {
                let mid = 0.5 * (finite_end + bad_end);
                let vm = f(mid);
                if vm.is_finite() {
                    if vm < 0.0 {
                        return Ok(mid);
                    }
                    finite_end = mid;
                } else {
                    bad_end = mid;
                }
            }
            return Ok(finite_end);
        }
        if probe <= lo_limit {
            return Err(format!("no limit crossing above r = {}", g(lo_limit, 6)));
        }
        prev = probe;
        offset *= 2.0;
    }
    Err(format!("no limit crossing above r = {}", g(origin - offset, 6)))
}

/// Exclusion rule for asymptotic limits (`AsymptoticLimits --rule`).
///
/// Matches Combine's valid `--rule` values: `CLs` and `Pmu` (`CLsplusb` is not valid in Combine).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LimitRule {
    /// Modified frequentist criterion: `CLs = p_mu / (1 - p_b) <= 1 - CL` (default).
    #[default]
    Cls,
    /// Pure frequentist signal-plus-background p-value: `p_mu <= 1 - CL`.
    Pmu,
}

/// Options for [`limits_with`] and [`single_point`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LimitsOptions {
    /// Confidence level in `(0, 1)` (default `0.95`).
    pub cl: f64,
    /// Use the pre-fit Asimov dataset (`--run blind` / `--noFitAsimov`) and omit the observed limit (default `false`).
    pub blind: bool,
    /// Use the bounded LHC test statistic `q_tilde_mu` (`true`, default) or the unbounded ATLAS `q_mu` (`false`, `--qtilde 0`).
    pub qtilde: bool,
    /// Exclusion criterion (`LimitRule::Cls` default, or `LimitRule::Pmu`).
    pub rule: LimitRule,
    /// Signal strength at which to generate the expected-limit Asimov dataset (`--signalStrengthForExpected`, default `0.0`).
    pub signal_for_expected: f64,
    /// Compute only expected limits (`--run expected`; `observed` is `None`, default `false`).
    pub expected_only: bool,
    /// Compute only the observed limit (`--run observed`; `expected` is `[NaN; 5]`, default `false`).
    pub observed_only: bool,
    /// When `true`, reproduce Combine's legacy `--rule Pmu` branch that squares negative `s_q`
    /// (`AsymptoticLimits.cc:467`); native commands default to `false` (strictly correct `0.0`).
    pub legacy_pmu_compat: bool,
}

impl Default for LimitsOptions {
    fn default() -> Self {
        Self {
            cl: 0.95,
            blind: false,
            qtilde: true,
            rule: LimitRule::Cls,
            signal_for_expected: 0.0,
            expected_only: false,
            observed_only: false,
            legacy_pmu_compat: false,
        }
    }
}

/// Observed and expected upper limits on r.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    /// The expected limits, in the order of [`QUANTILES`] (exp-2, exp-1, exp0, exp+1, exp+2).
    pub expected: [f64; 5],
    /// The observed limit (`None` when blind or `expected_only`).
    pub observed: Option<f64>,
}

impl Limits {
    /// The limit called `key` ("exp-2" .. "exp+2", "obs"), as in the JSON.
    pub fn get(&self, key: &str) -> Option<f64> {
        if key == "obs" {
            return self.observed;
        }
        QUANTILES
            .iter()
            .position(|(k, _)| *k == key)
            .map(|i| self.expected[i])
    }

    /// `{"exp-2": .., "exp-1": .., "exp0": .., "exp+1": .., "exp+2": .., "obs": ..}` (omits missing entries).
    pub fn to_json(&self) -> Value {
        let mut out = Map::new();
        for (i, (key, _)) in QUANTILES.iter().enumerate() {
            if self.expected[i].is_finite() {
                out.insert(key.to_string(), json!(self.expected[i]));
            }
        }
        if let Some(obs) = self.observed {
            out.insert("obs".into(), json!(obs));
        }
        Value::Object(out)
    }
}

fn validate_cl(cl: f64) -> Result<f64, String> {
    if !(cl > 0.0 && cl < 1.0) {
        return Err(format!(
            "a confidence level of {}: a limit has one above 0 and below 1",
            g(cl, 6)
        ));
    }
    let alpha = 1.0 - cl;
    if alpha >= 1.0 {
        return Err(format!(
            "a confidence level of {}: too near 0 for a limit (one minus the level is 1)",
            g(cl, 6)
        ));
    }
    Ok(alpha)
}

/// Build the Asimov dataset at signal strength `mu0` (pre-fit if `prefit`, post-fit to data otherwise).
fn build_asimov_at(
    model: &Model,
    mu0: f64,
    prefit: bool,
    log: &dyn Fn(&str),
) -> Result<Model, String> {
    if mu0 == 0.0 {
        return Ok(asimov_background(model, prefit, log));
    }
    if prefit {
        return Ok(asimov_signal(model, mu0));
    }
    let (asimov, b) = asimov_fitted(model, mu0)?;
    log(&format!(
        "  Asimov dataset (r = {}): conditional fit to the data (NLL {:.4}, {})",
        g(mu0, 4),
        b.nll,
        b.message
    ));
    Ok(asimov)
}

/// Prepare a copy of `model` with the primary POI lower bound appropriate for `qtilde`.
fn model_for_data_fit(model: &Model, qtilde: bool) -> Model {
    let mut m = model.clone();
    let poi_idx = m.primary_poi();
    if qtilde {
        m.bounds[poi_idx].0 = 0.0;
    } else if m.bounds[poi_idx].0 >= 0.0 {
        m.bounds[poi_idx].0 = f64::NEG_INFINITY;
    }
    m
}

/// Prepare an Asimov model for profiling expected limits at `mu0`.
fn prepare_asimov_bounds(asimov: &mut Model, mu0: f64, qtilde: bool) {
    let poi_idx = asimov.primary_poi();
    if mu0 == 0.0 {
        // Keep the background-only Asimov lower bound at 0 so expected crossings search r >= 0
        // cleanly (avoiding Combine's --qtilde 0 `-19.9997` negative-branch bisection bug).
        asimov.bounds[poi_idx].0 = 0.0;
    } else if qtilde {
        asimov.bounds[poi_idx].0 = 0.0_f64.min(mu0);
    } else if asimov.bounds[poi_idx].0 > 0.0_f64.min(mu0) {
        asimov.bounds[poi_idx].0 = f64::NEG_INFINITY;
    }
    if asimov.bounds[poi_idx].1 < mu0 {
        asimov.bounds[poi_idx].1 = f64::INFINITY;
    }
}

/// Compute `z_shift = sign(mu0) * sqrt(q_0_A)` on the `mu0`-Asimov profile (0 when `mu0 == 0`).
fn signal_expectation_shift(pa: &mut Profile, mu0: f64) -> Result<f64, String> {
    if mu0 == 0.0 {
        return Ok(0.0);
    }
    let nll_zero = pa.nll(0.0);
    if !nll_zero.is_finite() || !pa.min_nll.is_finite() {
        return Err(format!(
            "cannot evaluate background-only NLL on Asimov dataset generated at r = {}",
            g(mu0, 6)
        ));
    }
    let q0_a = (2.0 * (nll_zero - pa.min_nll)).max(0.0);
    Ok(if mu0 >= 0.0 {
        q0_a.sqrt()
    } else {
        -q0_a.sqrt()
    })
}

/// Compute the 5 expected-limit quantile crossings on `pa_exp` (which holds the Asimov dataset at `opts.signal_for_expected`).
fn compute_expected_limits(
    pa_exp: &mut Profile,
    opts: &LimitsOptions,
    alpha: f64,
    log: &dyn Fn(&str),
) -> Result<[f64; 5], String> {
    let mu0 = opts.signal_for_expected;
    let z_shift = signal_expectation_shift(pa_exp, mu0)?;
    let best_r = pa_exp.best_r;
    let poi_lo = pa_exp.model.bounds[pa_exp.model.primary_poi()].0;
    let mut expected = [f64::NAN; 5];

    for (i, &(_, p)) in QUANTILES.iter().enumerate() {
        let n_q = norm_ppf(p);
        let pb_exp = if mu0 == 0.0 {
            p
        } else {
            norm_cdf(n_q + z_shift)
        };
        let w_q = match opts.rule {
            LimitRule::Cls => pb_exp,
            LimitRule::Pmu => 1.0,
        };
        let s_q = n_q + norm_isf(alpha * w_q);
        let target = s_q * s_q;

        if !opts.legacy_pmu_compat && s_q <= 0.0 {
            let left_anchor = if opts.qtilde {
                0.0_f64.min(best_r)
            } else {
                poi_lo
            };
            if s_q == 0.0 || best_r <= left_anchor {
                expected[i] = best_r.max(left_anchor);
                continue;
            }
            // Downward fluctuation below best_r: search strictly left down to left_anchor
            // and clamp at left_anchor if no crossing exists (never fall through to the right side).
            let mut f = |r: f64| target - pa_exp.q(r);
            if left_anchor.is_finite() {
                let fl = f(left_anchor);
                if fl.is_finite() {
                    if fl <= 0.0 {
                        expected[i] = brentq(&mut f, left_anchor, best_r, 1e-9, 1e-7, 100)?;
                    } else {
                        expected[i] = left_anchor;
                    }
                } else {
                    let step = (best_r - left_anchor).abs().max(1e-6) * 0.5;
                    match bracket_below(&mut f, best_r, step, left_anchor) {
                        Ok(lo_cross) => {
                            expected[i] = brentq(&mut f, lo_cross, best_r, 1e-9, 1e-7, 100)?;
                        }
                        Err(_) => {
                            expected[i] = left_anchor;
                        }
                    }
                }
            } else {
                let step = best_r.abs().max(1.0) * 0.5;
                match bracket_below(&mut f, best_r, step, poi_lo) {
                    Ok(lo_cross) => {
                        expected[i] = brentq(&mut f, lo_cross, best_r, 1e-9, 1e-7, 100)?;
                    }
                    Err(_) => {
                        expected[i] = 0.0_f64.min(best_r);
                    }
                }
            }
            continue;
        }

        if mu0 != 0.0 && s_q < 0.0 {
            // Legacy Combine parity path when legacy_pmu_compat == true.
            let mut f = |r: f64| target - pa_exp.q(r);
            let left_anchor = if opts.qtilde { 0.0_f64.min(best_r) } else { poi_lo };
            if best_r > left_anchor && left_anchor.is_finite() && f(left_anchor) < 0.0 {
                expected[i] = brentq(&mut f, left_anchor, best_r, 1e-9, 1e-7, 100)?;
                continue;
            }
            if !opts.qtilde {
                let step = best_r.abs().max(1.0) * 0.5;
                if let Ok(lo_cross) = bracket_below(&mut f, best_r, step, poi_lo) {
                    expected[i] = brentq(&mut f, lo_cross, best_r, 1e-9, 1e-7, 100)?;
                    continue;
                }
            }
        }

        let mut f = |r: f64| target - pa_exp.q(r);
        if mu0 == 0.0 {
            let start = if i > 2 && expected[2].is_finite() {
                expected[2]
            } else {
                1.0
            };
            let hi = bracket_above(&mut f, 0.0, start.max(1e-3))?;
            expected[i] = match brentq(&mut f, 0.0, hi, 1e-9, 1e-7, 100) {
                Ok(limit) => limit,
                // The Asimov dataset's own best fit is above 0 and q at 0 is already past the target:
                // its observables could not follow the nuisances (Combine keeps them in a range).
                // q falls from 0 to the best fit and rises after it, and the limit is the crossing above.
                Err(_) if best_r > 0.0 => {
                    let hi = if hi > best_r {
                        hi
                    } else {
                        bracket_above(&mut f, best_r, best_r.max(1e-3))?
                    };
                    brentq(&mut f, best_r, hi, 1e-9, 1e-7, 100)?
                }
                Err(e) => return Err(e),
            };
        } else {
            let start_step = if i > 2 && expected[2].is_finite() && expected[2] > best_r {
                expected[2] - best_r
            } else {
                best_r.abs().max(1.0)
            };
            let hi = bracket_above(&mut f, best_r, start_step.max(1e-3))?;
            expected[i] = brentq(&mut f, best_r, hi, 1e-9, 1e-7, 100)?;
        }
    }
    let text: Vec<String> = QUANTILES
        .iter()
        .zip(&expected)
        .map(|((k, _), v)| format!("{k} {}", g(*v, 5)))
        .collect();
    log(&format!("  expected: {}", text.join(", ")));
    Ok(expected)
}

/// Compute the 5 expected quantile metrics at a fixed `r` on `pa_exp`.
fn compute_single_point_expected(
    pa_exp: &mut Profile,
    r: f64,
    opts: &LimitsOptions,
) -> Result<[f64; 5], String> {
    let mu0 = opts.signal_for_expected;
    let z_shift = signal_expectation_shift(pa_exp, mu0)?;
    let qa_raw = pa_exp.q(r);
    if !qa_raw.is_finite() {
        return Err(format!(
            "single_point: non-finite Asimov profile at r = {}",
            g(r, 6)
        ));
    }
    let sqrt_qa = if r < pa_exp.best_r && mu0 != 0.0 {
        -qa_raw.sqrt()
    } else {
        qa_raw.sqrt()
    };
    let mut expected = [f64::NAN; 5];
    for (i, &(_, q)) in QUANTILES.iter().enumerate() {
        let n_q = norm_ppf(q);
        let pb = if mu0 == 0.0 {
            q
        } else {
            norm_cdf(n_q + z_shift)
        };
        let pmu_exp = norm_sf(sqrt_qa - n_q);
        expected[i] = match opts.rule {
            LimitRule::Cls => {
                if pb > 0.0 {
                    pmu_exp / pb
                } else {
                    0.0
                }
            }
            LimitRule::Pmu => pmu_exp,
        };
    }
    Ok(expected)
}

/// Core asymptotic limits implementation shared by [`limits`] and [`limits_with`].
fn limits_impl(
    model: &Model,
    opts: &LimitsOptions,
    prefit_asimov: bool,
    compute_expected: bool,
    compute_observed: bool,
    log: &dyn Fn(&str),
) -> Result<Limits, String> {
    let alpha = validate_cl(opts.cl)?;
    if !opts.signal_for_expected.is_finite() {
        return Err(format!(
            "signal_for_expected must be finite, got {}",
            opts.signal_for_expected
        ));
    }

    let mu0 = opts.signal_for_expected;
    let mut asimov_bkg = asimov_background(model, prefit_asimov, log);
    prepare_asimov_bounds(&mut asimov_bkg, 0.0, opts.qtilde);
    let mut pa_bkg = Profile::new(&asimov_bkg);
    log(&format!(
        "  Asimov best fit r = {} (should be ~0)",
        g(pa_bkg.best_r, 4)
    ));

    let expected = if compute_expected {
        if mu0 == 0.0 {
            compute_expected_limits(&mut pa_bkg, opts, alpha, log)?
        } else {
            let mut asimov_exp = build_asimov_at(model, mu0, prefit_asimov, log)?;
            prepare_asimov_bounds(&mut asimov_exp, mu0, opts.qtilde);
            let mut pa_exp = Profile::new_with_hint(&asimov_exp, Some(mu0));
            compute_expected_limits(&mut pa_exp, opts, alpha, log)?
        }
    } else {
        [f64::NAN; 5]
    };

    let mut out = Limits {
        expected,
        observed: None,
    };

    if compute_observed {
        let data_model = model_for_data_fit(model, opts.qtilde);
        let mut pd = Profile::new(&data_model);
        log(&format!("  data best fit r = {}", g(pd.best_r, 4)));
        let best = pd.best_r;
        let poi_name = &data_model.poi;
        let scale = if expected[2].is_finite() && expected[2] > 0.0 {
            expected[2]
        } else {
            pd.best
                .names
                .iter()
                .position(|n| n == poi_name)
                .map(|i| pd.best.errors[i])
                .filter(|e| e.is_finite() && *e > 0.0)
                .unwrap_or(1.0)
        };

        let metric_name = match opts.rule {
            LimitRule::Cls => "CLs",
            LimitRule::Pmu => "Pmu",
        };
        let rule = opts.rule;
        let qtilde = opts.qtilde;
        let mut eval_tails = |r: f64| -> (f64, f64, f64) {
            if !qtilde && rule == LimitRule::Pmu {
                // Unbounded q_mu with Pmu depends solely on data's q_mu (no Asimov fit needed,
                // safe even if r < 0 where background-only Asimov might hit a negative-yield wall).
                let qmu = if r < pd.best_r { 0.0 } else { pd.q(r) };
                let pmu = norm_sf(qmu.sqrt());
                (pmu, pmu, 1.0)
            } else {
                cls_with(&mut pd, &mut pa_bkg, r, qtilde)
            }
        };
        let pick = |(cls_v, pmu_v, _): (f64, f64, f64)| -> f64 {
            match rule {
                LimitRule::Cls => cls_v,
                LimitRule::Pmu => pmu_v,
            }
        };

        let mut lo = best.max(0.0) + 1e-4 * scale;
        // Under unbounded ATLAS q_mu with rule Pmu and a strong downward fluctuation (best < 0),
        // p_mu(0) may already be <= alpha, in which case the exact p_mu(r) = alpha crossing lies in (best, 0).
        if !qtilde && rule == LimitRule::Pmu && best < 0.0 && pick(eval_tails(lo)) <= alpha {
            let lo_neg = best + 1e-4 * scale.min((0.0 - best).abs().max(1e-6));
            let mut f_neg = |r: f64| pick(eval_tails(r)) - alpha;
            if f_neg(lo_neg) > 0.0 && f_neg(lo) <= 0.0 {
                let obs = brentq(&mut f_neg, lo_neg, lo, 1e-9, 1e-7, 100)?;
                log(&format!("  observed: {}", g(obs, 5)));
                out.observed = Some(obs);
                return Ok(out);
            }
            lo = lo_neg;
        }

        let mut f = |r: f64| pick(eval_tails(r)) - alpha;
        let start_offset = scale.max(lo.abs()).max(1e-3);
        let hi = bracket_above(&mut f, lo, start_offset)?;
        let obs = match brentq(&mut f, lo, hi, 1e-9, 1e-7, 100) {
            Ok(obs) => obs,
            Err(e) => {
                let tails_lo = eval_tails(lo);
                let just_above = pick(tails_lo);
                let one_minus_pb = tails_lo.2;
                // Data some 38 standard deviations or more below the expectation at r = 0: both of the tail
                // probabilities that CLs is the ratio of are 0 in a double just above the best fit.
                if rule == LimitRule::Cls && one_minus_pb == 0.0 {
                    return Err(format!(
                        "no observed limit: the data are so far below the expectation that the tail probabilities CLs is the ratio of are both 0 to machine precision just above the best fit, {}",
                        g(best, 6)
                    ));
                }
                // Metric is below alpha already just above the best fit: every r above it is excluded.
                if just_above <= alpha {
                    let below = if g(alpha, 6) == "1" {
                        format!("1 - {}", g(opts.cl, 6))
                    } else {
                        g(alpha, 6)
                    };
                    return Err(format!(
                        "no observed limit at a confidence level of {}: every r above the best fit, {}, has a {metric_name} below {below}",
                        g(opts.cl, 6),
                        g(best, 6)
                    ));
                }
                return Err(e);
            }
        };
        log(&format!("  observed: {}", g(obs, 5)));
        out.observed = Some(obs);
    }
    Ok(out)
}

/// Observed and expected CLs upper limits on r at confidence level `cl`. `prefit_asimov`: the expected limits from
/// the pre-fit Asimov dataset (Combine's `--run blind`); `observed`: also the observed limit.
pub fn limits(
    model: &Model,
    cl: f64,
    prefit_asimov: bool,
    observed: bool,
    log: &dyn Fn(&str),
) -> Result<Limits, String> {
    let opts = LimitsOptions {
        cl,
        blind: prefit_asimov && !observed,
        ..LimitsOptions::default()
    };
    limits_impl(model, &opts, prefit_asimov, true, observed, log)
}

/// Observed and expected asymptotic upper limits on the primary POI with full `AsymptoticLimits` options
/// (`--qtilde 0|1`, `--rule CLs|Pmu`, `--signalStrengthForExpected`, `--run blind|expected|observed|both`).
pub fn limits_with(
    model: &Model,
    opts: &LimitsOptions,
    log: &dyn Fn(&str),
) -> Result<Limits, String> {
    if opts.expected_only && opts.observed_only {
        return Err("limits_with: expected_only and observed_only cannot both be true".into());
    }
    if opts.blind && opts.observed_only {
        return Err("limits_with: blind and observed_only cannot both be true".into());
    }
    let compute_expected = !opts.observed_only;
    let compute_observed = !opts.blind && !opts.expected_only;
    limits_impl(
        model,
        opts,
        opts.blind,
        compute_expected,
        compute_observed,
        log,
    )
}

/// Asymptotic CLs / Pmu evaluation at a single fixed POI value `r` (`AsymptoticLimits --singlePoint`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SinglePointResult {
    /// Tested signal strength `r`.
    pub r: f64,
    /// Observed `CLs = clsb / clb` (or `0.0` if `clb == 0.0`; `NaN` when blind or `expected_only`).
    pub cls: f64,
    /// Observed exclusion metric for the active [`LimitRule`] (`cls` for `Cls`, `clsb` for `Pmu`;
    /// `NaN` when blind or `expected_only`).
    pub cls_obs: f64,
    /// Observed signal-plus-background p-value `p_mu = CLs+b` (`NaN` when blind or `expected_only`).
    pub clsb: f64,
    /// Observed background-only tail `1 - p_b = CLb` (`NaN` when blind or `expected_only`).
    pub clb: f64,
    /// Expected metric (`CLs` for `LimitRule::Cls`, `p_mu` for `LimitRule::Pmu`) at the 5 [`QUANTILES`]
    /// (`[exp-2, exp-1, exp0, exp+1, exp+2]`; `[NaN; 5]` when `observed_only`).
    pub expected: [f64; 5],
}

impl SinglePointResult {
    /// JSON summary matching the fields of `SinglePointResult`.
    pub fn to_json(&self) -> Value {
        let mut exp_map = Map::new();
        for (i, (key, _)) in QUANTILES.iter().enumerate() {
            if self.expected[i].is_finite() {
                exp_map.insert(key.to_string(), json!(self.expected[i]));
            }
        }
        let mut out = Map::new();
        out.insert("r".into(), json!(self.r));
        if self.cls.is_finite() {
            out.insert("cls".into(), json!(self.cls));
        }
        if self.cls_obs.is_finite() {
            out.insert("cls_obs".into(), json!(self.cls_obs));
        }
        if self.clsb.is_finite() {
            out.insert("clsb".into(), json!(self.clsb));
        }
        if self.clb.is_finite() {
            out.insert("clb".into(), json!(self.clb));
        }
        out.insert("expected".into(), Value::Object(exp_map));
        Value::Object(out)
    }
}

/// Evaluate asymptotic CLs, CLs+b (`p_mu`), CLb (`1 - p_b`), and the 5 expected quantile metrics at a single
/// signal strength `r` (`AsymptoticLimits --singlePoint`).
pub fn single_point(
    model: &Model,
    r: f64,
    opts: &LimitsOptions,
    log: &dyn Fn(&str),
) -> Result<SinglePointResult, String> {
    if !r.is_finite() {
        return Err(format!("single_point: r must be finite, got {r}"));
    }
    if opts.expected_only && opts.observed_only {
        return Err("single_point: expected_only and observed_only cannot both be true".into());
    }
    if opts.blind && opts.observed_only {
        return Err("single_point: blind and observed_only cannot both be true".into());
    }
    if !opts.signal_for_expected.is_finite() {
        return Err(format!(
            "single_point: signal_for_expected must be finite, got {}",
            opts.signal_for_expected
        ));
    }

    let mu0 = opts.signal_for_expected;
    let mut asimov_bkg = asimov_background(model, opts.blind, log);
    prepare_asimov_bounds(&mut asimov_bkg, 0.0, opts.qtilde);
    let mut pa_bkg = Profile::new(&asimov_bkg);

    let expected = if !opts.observed_only {
        if mu0 == 0.0 {
            compute_single_point_expected(&mut pa_bkg, r, opts)?
        } else {
            let mut asimov_exp = build_asimov_at(model, mu0, opts.blind, log)?;
            prepare_asimov_bounds(&mut asimov_exp, mu0, opts.qtilde);
            let mut pa_exp = Profile::new_with_hint(&asimov_exp, Some(mu0));
            compute_single_point_expected(&mut pa_exp, r, opts)?
        }
    } else {
        [f64::NAN; 5]
    };

    let (cls_val, cls_obs, clsb, clb) = if !opts.blind && !opts.expected_only {
        let data_model = model_for_data_fit(model, opts.qtilde);
        let mut pd = Profile::new(&data_model);
        let (c, pmu, onempb) = cls_with(&mut pd, &mut pa_bkg, r, opts.qtilde);
        if !c.is_finite() || !pmu.is_finite() || !onempb.is_finite() {
            return Err(format!(
                "single_point: non-finite data profile at r = {}",
                g(r, 6)
            ));
        }
        let obs_metric = match opts.rule {
            LimitRule::Cls => c,
            LimitRule::Pmu => pmu,
        };
        log(&format!(
            "  singlePoint r = {}: CLs = {}, CLs+b = {}, CLb = {}",
            g(r, 5),
            g(c, 5),
            g(pmu, 5),
            g(onempb, 5)
        ));
        (c, obs_metric, pmu, onempb)
    } else {
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    };

    Ok(SinglePointResult {
        r,
        cls: cls_val,
        cls_obs,
        clsb,
        clb,
        expected,
    })
}

/// Interpolate a single crossing `val(r) = alpha` across sorted `(r, val)` grid points using Combine's
/// log-linear rule (`AsymptoticLimits.cc:729`), falling back to linear interpolation if `cl_lo <= 0`.
fn interpolate_grid_crossing(
    mut pairs: Vec<(f64, f64)>,
    alpha: f64,
    label: &str,
) -> Result<f64, String> {
    pairs.retain(|(r, v)| r.is_finite() && v.is_finite());
    if pairs.is_empty() {
        return Err(format!("limit_from_grid: no finite grid points for {label}"));
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut r_lo = f64::NAN;
    let mut cl_hi = f64::NAN;
    let mut found_lo = false;
    let mut r_hi = f64::NAN;
    let mut cl_lo = f64::NAN;
    let mut found_hi = false;

    for &(r, v) in &pairs {
        if v > alpha {
            r_lo = r;
            cl_hi = v;
            found_lo = true;
        } else if found_lo {
            r_hi = r;
            cl_lo = v;
            found_hi = true;
            break;
        }
    }

    if !found_lo {
        return Err(format!(
            "limit_from_grid: cannot find grid point above alpha = {} for {label} (lowest r = {})",
            g(alpha, 6),
            g(pairs[0].0, 6)
        ));
    }
    if !found_hi {
        return Err(format!(
            "limit_from_grid: cannot find grid point at or below alpha = {} for {label} (highest r = {})",
            g(alpha, 6),
            g(pairs.last().unwrap().0, 6)
        ));
    }
    if (cl_lo - alpha).abs() == 0.0 {
        return Ok(r_hi);
    }
    if cl_lo > 0.0 && cl_hi > cl_lo {
        Ok(r_hi + (r_lo - r_hi) * (alpha / cl_lo).ln() / (cl_hi / cl_lo).ln())
    } else {
        Ok(r_lo + (r_hi - r_lo) * (cl_hi - alpha) / (cl_hi - cl_lo))
    }
}

/// Interpolate observed and expected upper limits at confidence level `cl` from a grid of
/// [`SinglePointResult`] points (`AsymptoticLimits --getLimitFromGrid`).
pub fn limit_from_grid(
    points: &[SinglePointResult],
    cl: f64,
    rule: LimitRule,
) -> Result<Limits, String> {
    let alpha = validate_cl(cl)?;
    if points.is_empty() {
        return Err("limit_from_grid: empty point grid".into());
    }

    let mut expected = [f64::NAN; 5];
    let has_any_expected = points
        .iter()
        .any(|p| p.expected.iter().any(|v| v.is_finite()));
    if has_any_expected {
        for (i, &(label, _)) in QUANTILES.iter().enumerate() {
            let pairs: Vec<(f64, f64)> = points.iter().map(|p| (p.r, p.expected[i])).collect();
            expected[i] = interpolate_grid_crossing(pairs, alpha, label)?;
        }
    }

    let obs_pairs: Vec<(f64, f64)> = points
        .iter()
        .filter_map(|p| {
            let v = match rule {
                LimitRule::Cls => {
                    if p.cls.is_finite() {
                        p.cls
                    } else {
                        p.cls_obs
                    }
                }
                LimitRule::Pmu => {
                    if p.clsb.is_finite() {
                        p.clsb
                    } else {
                        p.cls_obs
                    }
                }
            };
            (p.r.is_finite() && v.is_finite()).then_some((p.r, v))
        })
        .collect();
    let observed = if obs_pairs.is_empty() {
        None
    } else {
        Some(interpolate_grid_crossing(obs_pairs, alpha, "observed")?)
    };

    if !has_any_expected && observed.is_none() {
        return Err("limit_from_grid: grid contains neither finite expected nor observed values".into());
    }

    Ok(Limits { expected, observed })
}

/// Options for [`significance_with`] (`Significance` method).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignificanceOptions {
    /// Evaluate expected significance on a pre-fit Asimov dataset generated at `expect_signal` (`-t -1`).
    pub expected: bool,
    /// Signal strength for the expected Asimov dataset (`--expectSignal`, default `1.0`).
    pub expect_signal: f64,
    /// Allow signed negative significance for deficits below `signal_for_significance` (`--uncapped 1`, default `false`).
    pub uncapped: bool,
    /// Null-hypothesis signal strength `mu_0` (`--signalForSignificance`, default `0.0`).
    pub signal_for_significance: f64,
    /// Mirrors Combine's `--useMinos` flag (default `true`, `IR-08`; `combine-fit` always computes the
    /// exact profiled likelihood ratio without Combine's `ProfiledLikelihoodTestStatOpt` sign/zeroing bugs).
    pub use_minos: bool,
}

impl Default for SignificanceOptions {
    fn default() -> Self {
        Self {
            expected: false,
            expect_signal: 1.0,
            uncapped: false,
            signal_for_significance: 0.0,
            use_minos: true,
        }
    }
}

/// A significance: Z, q0, best-fit r, one-sided p-value, uncapped mode, and null signal strength.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Significance {
    /// `Z = sqrt(q0)` when capped (`>= 0`), or `sign(best_r - null_signal) * sqrt(|q0|)` when uncapped.
    pub significance: f64,
    /// `q0 = 2 (NLL(r = null_signal) - NLL(best))` when capped (`>= 0`), or signed when uncapped.
    pub q0: f64,
    /// The best-fit POI value (`>= null_signal` when capped; allowed `< null_signal` when uncapped).
    pub best_r: f64,
    /// One-sided p-value `p0 = Phi(-Z) = norm_sf(Z)` (`0.5` at `Z = 0`; `> 0.5` for deficits when uncapped).
    pub pvalue: f64,
    /// Whether uncapped signed significance was computed (`--uncapped 1`).
    pub uncapped: bool,
    /// Null hypothesis signal strength `mu_0` (`--signalForSignificance`, default `0.0`).
    pub null_signal: f64,
}

impl Significance {
    /// `{"significance": .., "q0": .., "best_r": .., "pvalue": .., "uncapped": .., "null_signal": ..}`.
    pub fn to_json(&self) -> Value {
        json!({
            "significance": self.significance,
            "q0": self.q0,
            "best_r": self.best_r,
            "pvalue": self.pvalue,
            "uncapped": self.uncapped,
            "null_signal": self.null_signal,
        })
    }
}

/// The pre-fit Asimov dataset with r = `r` and nominal nuisances (Combine's `-t -1 --expectSignal r`), as a model.
pub fn asimov_signal(model: &Model, r: f64) -> Model {
    model.with_data(Some(model.bin_yields(&model.nominal(r), true)), None, None)
}

/// Profile-likelihood significance with full `Significance` options (`--uncapped`, `--pvalue`,
/// `--signalForSignificance`, `--expectSignal`, `--useMinos`).
pub fn significance_with(
    model: &Model,
    opts: &SignificanceOptions,
    log: &dyn Fn(&str),
) -> Result<Significance, String> {
    let mu0 = opts.signal_for_significance;
    if !mu0.is_finite() {
        return Err(format!(
            "significance_with: signal_for_significance must be finite, got {mu0}"
        ));
    }
    if opts.expected && !opts.expect_signal.is_finite() {
        return Err(format!(
            "significance_with: expect_signal must be finite, got {}",
            opts.expect_signal
        ));
    }
    let mut m = if opts.expected {
        asimov_signal(model, opts.expect_signal)
    } else {
        model.clone()
    };
    let poi_idx = m.primary_poi();
    if m.bounds[poi_idx].1 < mu0 {
        return Err(format!(
            "significance_with: null signal {} exceeds upper bound {} of {}",
            g(mu0, 6),
            g(m.bounds[poi_idx].1, 6),
            m.poi
        ));
    }
    if opts.uncapped {
        // Lift the default non-negative floor (or any floor >= mu0) so deficits can float freely below mu0,
        // while preserving an explicit negative lower bound (e.g. `--rMin -5`) below mu0.
        if m.bounds[poi_idx].0 >= mu0 || m.bounds[poi_idx].0 == 0.0 {
            m.bounds[poi_idx].0 = f64::NEG_INFINITY;
        }
    } else {
        m.bounds[poi_idx].0 = mu0;
    }

    let hint = if opts.expected {
        Some(opts.expect_signal)
    } else if mu0 != 0.0 {
        Some(mu0)
    } else {
        None
    };
    let mut prof = Profile::new_with_hint(&m, hint);
    let null = prof.nll(mu0);
    if !null.is_finite() || !prof.min_nll.is_finite() {
        return Err(format!(
            "significance_with: non-finite NLL (min = {}, null at {} = {})",
            prof.min_nll,
            g(mu0, 6),
            null
        ));
    }
    let nll_tol = 8.0 * f64::EPSILON * null.abs().max(prof.min_nll.abs()).max(1.0);
    let diff = null - prof.min_nll;
    let raw_q = if diff > nll_tol { 2.0 * diff } else { 0.0 };
    let (q0, z) = if opts.uncapped {
        if raw_q > 0.0 {
            let sign = if prof.best_r < mu0 { -1.0 } else { 1.0 };
            (sign * raw_q, sign * raw_q.sqrt())
        } else {
            (0.0, 0.0)
        }
    } else if raw_q > 0.0 && prof.best_r > mu0 {
        (raw_q, raw_q.sqrt())
    } else {
        (0.0, 0.0)
    };
    let pvalue = norm_sf(z);
    log(&format!(
        "  significance: best fit {} = {}, q0 = {}, Z = {}, p = {}",
        m.poi,
        g(prof.best_r, 4),
        g(q0, 5),
        g(z, 5),
        g(pvalue, 5)
    ));
    Ok(Significance {
        significance: z,
        q0,
        best_r: prof.best_r,
        pvalue,
        uncapped: opts.uncapped,
        null_signal: mu0,
    })
}

/// Fallible profile-likelihood significance of r > 0 (Z >= 0), returning `Err` on failure
/// instead of silently falling back to `Z = 0, p = 0.5` (`EXT-20`).
pub fn try_significance(
    model: &Model,
    expected: bool,
    expect_signal: f64,
    log: &dyn Fn(&str),
) -> Result<Significance, String> {
    let opts = SignificanceOptions {
        expected,
        expect_signal,
        ..SignificanceOptions::default()
    };
    significance_with(model, &opts, log)
}

/// Profile-likelihood significance of r > 0 (Z >= 0). `expected`: on the Asimov dataset with r = `expect_signal`
/// and nominal nuisances (Combine's `-t -1 --expectSignal`).
///
/// Backward-compatible wrapper around [`try_significance`] that returns a zero-significance
/// fallback on error; prefer [`try_significance`] or [`significance_with`] when error propagation is desired.
pub fn significance(
    model: &Model,
    expected: bool,
    expect_signal: f64,
    log: &dyn Fn(&str),
) -> Significance {
    try_significance(model, expected, expect_signal, log).unwrap_or(Significance {
        significance: 0.0,
        q0: 0.0,
        best_r: 0.0,
        pvalue: 0.5,
        uncapped: false,
        null_signal: 0.0,
    })
}
