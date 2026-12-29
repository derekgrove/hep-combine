//! Profile-likelihood intervals of the POI and of the nuisance parameters around the fits of the diagnostics.

use rayon::prelude::*;
use serde_json::{json, Value};
use statrs::distribution::{ChiSquared, ContinuousCDF};

use crate::fit::{FitResult, Metric};
use crate::model::Model;
use crate::profile_scan::ProfileScan;

/// Profile NLL rise corresponding to a 1D 68.27% CL interval (`0.5 * chi2_1^{-1}(0.6827) = 0.5`).
pub const DELTA_NLL_68: f64 = 0.5;

/// Profile NLL rise corresponding to a 1D 95% CL interval (`0.5 * chi2_1^{-1}(0.95) ≈ 1.92072941`).
pub fn delta_nll_95() -> f64 {
    ChiSquared::new(1.0).map_or(1.9207294103470626, |c| 0.5 * c.inverse_cdf(0.95))
}

/// Post-fit summary for one constrained nuisance parameter carrying its exact asymmetric 68% CL
/// profile-likelihood interval (`[lo, hi]`, `profile_err_lo = value - lo`,
/// `profile_err_hi = hi - value`) alongside its Hesse standard error (`INF-12`).
#[derive(Debug, Clone, PartialEq)]
pub struct NuisanceSummary {
    /// Parameter name.
    pub name: String,
    /// Best-fit value $\hat\theta$.
    pub value: f64,
    /// Symmetric Hesse standard error.
    pub hesse_err: f64,
    /// Lower profile-likelihood crossing $\theta_{\mathrm{lo}}$ ($\Delta\mathrm{NLL} = \text{rise}$).
    pub lo: f64,
    /// Upper profile-likelihood crossing $\theta_{\mathrm{hi}}$ ($\Delta\mathrm{NLL} = \text{rise}$).
    pub hi: f64,
    /// Non-negative lower profile error $\hat\theta - \theta_{\mathrm{lo}}$.
    pub profile_err_lo: f64,
    /// Non-negative upper profile error $\theta_{\mathrm{hi}} - \hat\theta$.
    pub profile_err_hi: f64,
}

impl NuisanceSummary {
    /// Serialize as JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "name": self.name,
            "value": self.value,
            "hesse_err": self.hesse_err,
            "lo": self.lo,
            "hi": self.hi,
            "profile_err_lo": self.profile_err_lo,
            "profile_err_hi": self.profile_err_hi,
        })
    }
}

fn check_rise(what: &str, rise: f64) -> Result<(), String> {
    if rise.is_finite() && rise > 0.0 {
        Ok(())
    } else {
        Err(format!("{what} must be finite and > 0, got {rise}"))
    }
}

/// The error of `name` in a fit, if it is large enough to start a scan with.
fn usable_error(best: &FitResult, name: &str) -> Option<f64> {
    let i = best.names.iter().position(|n| n == name)?;
    Some(best.errors[i]).filter(|e| e.is_finite() && *e > 1e-6)
}

/// The first step of a scan for a rise of the NLL by `rise`, for a parameter with error `sigma`.
fn first_step(sigma: f64, rise: f64) -> f64 {
    sigma * (2.0 * rise).sqrt().max(0.25)
}

/// Profile-likelihood crossing search in the POI (`Model::poi`) at a given `rise` in NLL
/// (`DELTA_NLL_68 = 0.5` for 68% CL, `delta_nll_95() ≈ 1.92072941` for 95% CL).
///
/// Returns `(err_lo, err_hi)` — both non-negative magnitudes (`r_hat - r_lo`, `r_hi - r_hat`) —
/// clamped to `model.bounds[poi]` if a bound is reached before the profile NLL rises by `rise`.
pub fn profile_poi_interval(
    model: &Model,
    best: &FitResult,
    rise: f64,
) -> Result<(f64, f64), String> {
    let metric = Metric::from_model(model, &best.point, &[]);
    poi_interval(model, best, rise, metric.as_ref())
}

/// [`profile_poi_interval`] with the curvature at the best fit already known.
pub(super) fn poi_interval(
    model: &Model,
    best: &FitResult,
    rise: f64,
    metric: Option<&Metric>,
) -> Result<(f64, f64), String> {
    check_rise("profile_poi_interval: rise", rise)?;
    let poi = &model.poi;
    if !best.names.contains(poi) {
        return Ok((0.0, 0.0));
    }
    let k = model
        .index(poi)
        .ok_or_else(|| format!("profile_poi_interval: POI '{poi}' not found in model"))?;
    if best.point.len() != model.names.len() {
        return Err(format!(
            "profile_poi_interval: FitResult point length {} does not match model parameter count {}",
            best.point.len(),
            model.names.len()
        ));
    }
    let x0 = best.point[k];
    if !x0.is_finite() || !best.nll.is_finite() {
        return Err("profile_poi_interval: best-fit POI value or NLL is non-finite".into());
    }
    let step = first_step(usable_error(best, poi).unwrap_or(0.5), rise);
    let mut scan = ProfileScan::new(model, k, best, metric).with_refits();
    let (lo, hi) = model.bounds[k];
    let down = poi_crossing(&mut scan, x0, -step, (lo, hi), rise)?;
    let up = poi_crossing(&mut scan, x0, step, (lo, hi), rise)?;
    if !down.is_finite() || !up.is_finite() {
        return Err(format!(
            "profile_poi_interval: non-finite crossing bounds ({down}, {up})"
        ));
    }
    Ok(((x0 - down).max(0.0), (up - x0).max(0.0)))
}

/// Where the NLL has risen by `rise` on the side of `x0` that `step` points to, or the bound if that comes first:
/// steps that double in length, then Brent's method.
fn poi_crossing(
    scan: &mut ProfileScan,
    x0: f64,
    mut step: f64,
    (lo, hi): (f64, f64),
    rise: f64,
) -> Result<f64, String> {
    let bound = if step < 0.0 { lo } else { hi };
    if (step < 0.0 && x0 <= lo + 1e-12) || (step > 0.0 && x0 >= hi - 1e-12) {
        return Ok(bound);
    }
    let mut inner = x0;
    for _ in 0..50 {
        let outer = (x0 + step).clamp(lo, hi);
        let excess = scan.excess(outer, rise)?;
        if !excess.is_finite() {
            return scan.crossing_before_wall(inner, outer, rise);
        }
        if excess > 0.0 {
            return scan.crossing_between(inner, outer, rise);
        }
        if outer == bound {
            return Ok(outer);
        }
        inner = outer;
        step *= 2.0;
    }
    Ok(inner)
}

/// Compute the exact 1D profile-likelihood interval `[lo, best_val, hi]` for parameter `name`
/// at NLL rise `rise` (e.g. `DELTA_NLL_68 = 0.5`), holding any `fixed` parameters constant
/// (e.g. [`background_only_fixed`](super::background_only_fixed) when profiling nuisances in `fit_b`).
pub fn profile_parameter_interval(
    model: &Model,
    name: &str,
    best: &FitResult,
    fixed: &[(String, f64)],
    rise: f64,
) -> Result<[f64; 3], String> {
    let metric = Metric::from_model(model, &best.point, fixed);
    parameter_interval(model, name, best, fixed, metric.as_ref(), rise)
}

fn parameter_interval(
    model: &Model,
    name: &str,
    best: &FitResult,
    fixed: &[(String, f64)],
    metric: Option<&Metric>,
    rise: f64,
) -> Result<[f64; 3], String> {
    check_rise("profile_parameter_interval: rise", rise)?;
    if best.point.len() != model.names.len() {
        return Err(format!(
            "profile_parameter_interval: FitResult point length {} does not match model parameter count {}",
            best.point.len(),
            model.names.len()
        ));
    }
    let k = model
        .index(name)
        .ok_or_else(|| format!("profile_parameter_interval: unknown parameter '{name}'"))?;
    let x0 = best.point[k];
    if !x0.is_finite() || !best.nll.is_finite() {
        return Err(format!(
            "profile_parameter_interval: non-finite best fit for '{name}'"
        ));
    }
    let (lo, hi) = model.bounds[k];
    let sigma = usable_error(best, name).unwrap_or_else(|| {
        if lo.is_finite() && hi.is_finite() && hi > lo {
            0.1 * (hi - lo)
        } else {
            x0.abs().max(1.0) * 0.5
        }
    });
    let step = first_step(sigma, rise);
    let mut scan = ProfileScan::new(model, k, best, metric).holding(fixed);
    let down = scan.crossing(-1.0, step, rise)?;
    let up = scan.crossing(1.0, step, rise)?;
    Ok([down, x0, up])
}

/// Compute exact asymmetric profile-likelihood intervals (`[lo, hi]`, `profile_err_lo`,
/// `profile_err_hi`) in parallel for every floating constrained non-POI nuisance parameter in
/// `best`, holding `fixed` parameters constant (`INF-12`).
pub fn profile_constrained_nuisances(
    model: &Model,
    best: &FitResult,
    fixed: &[(String, f64)],
    delta_nll: f64,
) -> Result<Vec<NuisanceSummary>, String> {
    let metric = Metric::from_model(model, &best.point, fixed);
    nuisance_intervals(model, best, fixed, metric.as_ref(), delta_nll)
}

/// [`profile_constrained_nuisances`] with the curvature at the best fit already known.
pub(super) fn nuisance_intervals(
    model: &Model,
    best: &FitResult,
    fixed: &[(String, f64)],
    metric: Option<&Metric>,
    delta_nll: f64,
) -> Result<Vec<NuisanceSummary>, String> {
    check_rise("profile_constrained_nuisances: delta_nll", delta_nll)?;
    let is_poi = |k: &usize| model.pois.contains(k) || model.names[*k] == model.poi;
    let is_target = |name: &String| {
        let nuisance = model.index(name).filter(|k| !is_poi(k));
        nuisance.is_some_and(|k| model.is_constrained(k))
    };
    let fitted = best.names.par_iter().zip(&best.errors);
    fitted
        .filter(|(name, _)| is_target(name))
        .map(|(name, &hesse_err)| {
            let [lo, value, hi] = parameter_interval(model, name, best, fixed, metric, delta_nll)?;
            Ok(NuisanceSummary {
                name: name.clone(),
                value,
                hesse_err,
                lo,
                hi,
                profile_err_lo: (value - lo).max(0.0),
                profile_err_hi: (hi - value).max(0.0),
            })
        })
        .collect()
}
