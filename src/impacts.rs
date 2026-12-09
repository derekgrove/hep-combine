//! Nuisance impacts on the signal strength, as `combineTool.py -M Impacts` computes them, written in its
//! `impacts.json` format (so Combine's `plotImpacts.py` reads it too).
//!
//! 1. The signal-plus-background fit, r free (>= 0 unless `r_min` is given): r_hat and its 68% interval, where the
//!    profile likelihood rises by 0.5.
//! 2. For each other floating parameter theta: its 68% interval [theta_lo, theta_hi] from its own profile likelihood
//!    (MultiDimFit `--algo impact`), and r refitted with theta held at theta_lo and at theta_hi.
//!    impact_r = max(|r(theta_hi) - r_hat|, |r(theta_lo) - r_hat|).
//!
//! Every fit starts from the nearest solution already found and from the best fit; the lower is kept.

use rayon::prelude::*;
use serde_json::{json, Map, Value};

use crate::fit::{fit, minimize, FitResult, Metric, MinimizeResult};
use crate::likelihood::should_retry_from_best;
use crate::model::Model;
use crate::pulls::{prior_of, PriorKind};
use crate::pyfmt::g;
use crate::roots::brentq;
use crate::stats::asimov_signal;

/// The profile NLL in one parameter, remembering every solution and reusing the global curvature metric.
struct Scan<'a> {
    model: &'a Model,
    name: String,
    k: usize,
    best: &'a FitResult,
    metric: Option<&'a Metric>,
    /// Each value fitted so far, its NLL, and the full parameter vector there.
    solutions: Vec<(f64, f64, Vec<f64>)>,
}

impl<'a> Scan<'a> {
    fn new(
        model: &'a Model,
        name: &str,
        best: &'a FitResult,
        metric: Option<&'a Metric>,
    ) -> Result<Self, String> {
        let k = model
            .names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| format!("impacts: unknown parameter '{name}'"))?;
        Ok(Scan {
            model,
            name: name.to_string(),
            k,
            best,
            metric,
            solutions: vec![(best.point[k], best.nll, best.point.clone())],
        })
    }

    /// The conditional fit with the parameter held at `value`: warm-started from the nearest
    /// solution so far with cached Hessian preconditioning, and double-checked from the global
    /// best fit only when convergence/continuity heuristics indicate a possible anomaly (`PERF-03`).
    fn at(&mut self, value: f64) -> Result<MinimizeResult, String> {
        if let Some(&(_, nll, ref pt)) = self.solutions.iter().find(|(x, _, _)| *x == value) {
            return Ok(MinimizeResult {
                point: pt.clone(),
                nll,
                evaluations: 0,
                converged: true,
                at_bound: Vec::new(),
                warnings: Vec::new(),
            });
        }
        let mut near = 0;
        for (i, (x, _, _)) in self.solutions.iter().enumerate() {
            if (x - value).abs() < (self.solutions[near].0 - value).abs() {
                near = i;
            }
        }
        let fixed = [(self.name.clone(), value)];
        let mut res = minimize(self.model, &fixed, Some(&self.solutions[near].2), self.metric)?;
        if self.solutions[near].0 != self.best.point[self.k] {
            let cached: Vec<(f64, f64)> = self.solutions.iter().map(|&(x, f, _)| (x, f)).collect();
            if should_retry_from_best(
                value,
                Some(res.nll),
                res.converged,
                self.best.point[self.k],
                self.best.nll,
                &cached,
            ) {
                let alt = minimize(self.model, &fixed, Some(&self.best.point), self.metric)?;
                if alt.nll.is_finite() && (!res.nll.is_finite() || alt.nll < res.nll) {
                    res = alt;
                }
            }
        }
        if res.nll.is_finite() {
            match self.solutions.iter_mut().find(|(x, _, _)| *x == value) {
                Some(entry) => {
                    entry.1 = res.nll;
                    entry.2 = res.point.clone();
                }
                None => self.solutions.push((value, res.nll, res.point.clone())),
            }
        }
        Ok(res)
    }

    /// The value on one side (`direction` -1 or +1) where NLL - NLL_min = `level`, or the bound (`lo`, `hi`) if it is
    /// reached first: steps of `step`, quadratic-guided tight bracketing, then Brent's method inside the bracket.
    fn crossing(&mut self, direction: f64, step: f64, lo: f64, hi: f64, level: f64) -> Result<f64, String> {
        let x0 = self.best.point[self.k];
        let min_nll = self.best.nll;
        let (mut a, mut b) = (x0, x0 + direction * step);
        for _ in 0..40 {
            b = b.max(lo).min(hi);
            let nll_b = self.at(b)?.nll;
            let dnll_b = nll_b - min_nll;
            if dnll_b - level > 0.0 || !nll_b.is_finite() {
                // If stepping hit an infinite NLL domain boundary, shrink toward `a` until finite before Brent
                let mut f_b = b;
                if !nll_b.is_finite() {
                    let (mut finite_end, mut inf_end) = (a, b);
                    for _ in 0..40 {
                        let mid = 0.5 * (finite_end + inf_end);
                        let nm = self.at(mid)?.nll;
                        if nm.is_finite() {
                            if nm - min_nll - level > 0.0 {
                                f_b = mid;
                                break;
                            }
                            finite_end = mid;
                        } else {
                            inf_end = mid;
                        }
                        f_b = finite_end;
                    }
                    if self.at(f_b)?.nll - min_nll - level <= 0.0 {
                        return Ok(f_b);
                    }
                    a = finite_end;
                } else if a == x0 && dnll_b > level {
                    // One quadratic-predicted inner probe tightens a wide [x0, b] bracket before Brent.
                    let frac = ((level / dnll_b).sqrt() * 0.97).clamp(0.1, 0.99);
                    let inner = (x0 + (b - x0) * frac).clamp(lo, hi);
                    if (inner - a).abs() > 1e-9 && (b - inner).abs() > 1e-9 {
                        let nll_in = self.at(inner)?.nll;
                        if nll_in.is_finite() {
                            let f_in = nll_in - min_nll - level;
                            if f_in < 0.0 {
                                a = inner;
                            } else if f_in > 0.0 {
                                f_b = inner;
                            } else {
                                return Ok(inner);
                            }
                        }
                    }
                }
                let mut fit_err: Option<String> = None;
                let mut f = |v: f64| match self.at(v) {
                    Ok(res) => res.nll - min_nll - level,
                    Err(e) => {
                        if fit_err.is_none() {
                            fit_err = Some(e);
                        }
                        f64::NAN
                    }
                };
                let root = brentq(&mut f, a.min(f_b), a.max(f_b), 1e-6, 1e-6, 100);
                if let Some(e) = fit_err {
                    return Err(e);
                }
                return root;
            }
            if b == lo || b == hi {
                return Ok(b);
            }
            let factor = if dnll_b > 0.05 * level {
                ((level / dnll_b).sqrt() * 1.03).clamp(1.03, 2.0)
            } else {
                2.0
            };
            (a, b) = (b, x0 + factor * (b - x0));
        }
        Ok(b)
    }
}

/// Compute the 1D profile-likelihood interval `[lo, best, hi]` for parameter `name` at NLL rise `delta_nll`
/// (e.g., `0.5` for exact 1-sigma / 68.27% CL, `0.4944731145` for Combine's 68.00% CL, `1.92072941` for 95% CL).
pub fn profile_interval(
    model: &Model,
    name: &str,
    best: &FitResult,
    delta_nll: f64,
) -> Result<[f64; 3], String> {
    if !(delta_nll > 0.0 && delta_nll.is_finite()) {
        return Err(format!("profile_interval: delta_nll must be finite and > 0, got {delta_nll}"));
    }
    let k = model
        .names
        .iter()
        .position(|n| n == name)
        .ok_or_else(|| format!("profile_interval: unknown parameter '{name}'"))?;
    let x0 = best.point[k];
    let (lo_b, hi_b) = model.bounds[k];
    let step = best
        .names
        .iter()
        .position(|n| n == name)
        .map(|i| best.errors[i])
        .filter(|e| e.is_finite() && *e > 0.0)
        .unwrap_or_else(|| {
            if lo_b.is_finite() && hi_b.is_finite() && hi_b > lo_b {
                0.1 * (hi_b - lo_b)
            } else {
                x0.abs().max(1.0) * 0.5
            }
        });
    let metric = Metric::from_model(model, &best.point, &[]);
    let mut scan = Scan::new(model, name, best, metric.as_ref())?;
    let lo = scan.crossing(-1.0, step, lo_b, hi_b, delta_nll)?;
    let hi = scan.crossing(1.0, step, lo_b, hi_b, delta_nll)?;
    Ok([lo, x0, hi])
}

/// One parameter's entry in `impacts.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct Impact {
    /// The parameter.
    pub name: String,
    /// Its 68% interval and best fit: [lo, best, hi].
    pub fit: [f64; 3],
    /// Its pre-fit interval: [centre - sigma_down, centre, centre + sigma_up], or its initial value three times
    /// when unconstrained.
    pub prefit: [f64; 3],
    /// Whether it has a statistical constraint term (Gaussian, asymmetric Gaussian, or Poisson/gmN).
    pub constrained: bool,
    /// Constraint family (`Gaussian`, `AsymmetricGaussian`, `Poisson`, `Flat`, or `Unconstrained`).
    pub prior_kind: PriorKind,
    /// The groups it belongs to.
    pub groups: Vec<String>,
    /// r refitted with the parameter at lo, r_hat, r refitted with it at hi.
    pub r: [f64; 3],
    /// The larger shift of r: max(|r(hi) - r_hat|, |r(lo) - r_hat|).
    pub impact: f64,
}

/// The result of an impacts run.
#[derive(Debug, Clone, PartialEq)]
pub struct Impacts {
    /// The parameter of interest's name.
    pub poi: String,
    /// Its 68% interval and best fit: [lo, r_hat, hi].
    pub poi_fit: [f64; 3],
    /// Every parameter, largest impact first.
    pub params: Vec<Impact>,
}

/// Approximation mode for nuisance impact computation (`INF-17`, matching
/// `combineTool.py -M Impacts --approx hesse|robust`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImpactApprox {
    /// Exact 1D profile-likelihood 68% CL intervals and conditional refits (default).
    #[default]
    Profile,
    /// Fast linearized Gaussian impacts directly from the fitted Hesse covariance matrix:
    /// $\Delta r(\pm 1\sigma_k) = \pm \mathrm{Cov}(r, \theta_k) / \sqrt{\mathrm{Cov}(\theta_k, \theta_k)}$
    /// (with exact Schur clamping when a parameter bound is hit), requiring zero conditional refits.
    Hesse,
    /// Fast linearized impacts from Combine's `--robustHesse` regularized finite-difference
    /// covariance matrix, protecting all requested POIs from eigenvalue pruning.
    Robust,
}

impl ImpactApprox {
    /// Parse an approximation name (`"default"` / `"profile"`, `"hesse"`, `"robust"` / `"robustHesse"`).
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "default" | "profile" => Ok(ImpactApprox::Profile),
            "hesse" => Ok(ImpactApprox::Hesse),
            "robust" | "robust_hesse" | "robusthesse" => Ok(ImpactApprox::Robust),
            other => Err(format!(
                "impacts: unknown approximation '{other}' (expected profile/default, hesse, or robust)"
            )),
        }
    }

    /// Combine `impacts.json` `"method"` label (`"default"`, `"hesse"`, or `"robust"`).
    pub fn as_str(self) -> &'static str {
        match self {
            ImpactApprox::Profile => "default",
            ImpactApprox::Hesse => "hesse",
            ImpactApprox::Robust => "robust",
        }
    }
}

/// Multi-POI impacts result produced by [`impacts_multi_poi`] (`INF-17`).
#[derive(Debug, Clone, PartialEq)]
pub struct MultiPoiImpacts {
    /// Approximation method used (`Profile`, `Hesse`, or `Robust`).
    pub approx: ImpactApprox,
    /// Per-POI impacts in the requested POI order.
    pub pois: Vec<Impacts>,
}

impl MultiPoiImpacts {
    /// Look up the [`Impacts`] table for a specific POI by name.
    pub fn get(&self, poi: &str) -> Option<&Impacts> {
        self.pois.iter().find(|p| p.poi == poi)
    }

    /// Combine `combineTool.py` multi-POI `impacts.json`:
    /// `{"POIs": [{"name", "fit"}, ...], "params": [{"name", ..., "<poi>": [lo, hat, hi], "impact_<poi>": ...}], "method": ...}`.
    pub fn to_json(&self) -> Value {
        let pois_json: Vec<Value> = self
            .pois
            .iter()
            .map(|p| json!({"name": p.poi, "fit": p.poi_fit}))
            .collect();
        let mut params_json: Vec<Value> = Vec::new();
        if let Some(first) = self.pois.first() {
            for entry in &first.params {
                let mut e = Map::new();
                e.insert("name".into(), json!(entry.name));
                e.insert("fit".into(), json!(entry.fit));
                e.insert("prefit".into(), json!(entry.prefit));
                let kind = match entry.prior_kind {
                    PriorKind::Gaussian => "Gaussian",
                    PriorKind::AsymmetricGaussian => "AsymmetricGaussian",
                    PriorKind::Poisson => "Poisson",
                    PriorKind::Flat | PriorKind::Unconstrained => "Unconstrained",
                };
                e.insert("type".into(), json!(kind));
                e.insert("groups".into(), json!(entry.groups));
                for poi_imp in &self.pois {
                    if let Some(p_entry) = poi_imp.params.iter().find(|x| x.name == entry.name) {
                        e.insert(poi_imp.poi.clone(), json!(p_entry.r));
                        e.insert(format!("impact_{}", poi_imp.poi), json!(p_entry.impact));
                    }
                }
                params_json.push(Value::Object(e));
            }
        }
        json!({
            "POIs": pois_json,
            "params": params_json,
            "method": self.approx.as_str(),
        })
    }
}

impl Impacts {
    /// combineTool's `impacts.json`: `{"POIs": [{"name", "fit"}], "params": [{"name", "fit", "prefit", "type",
    /// "groups", "r", "impact_r"}], "method": "default"}`.
    pub fn to_json(&self) -> Value {
        self.to_json_with_method(ImpactApprox::Profile)
    }

    /// Like [`Self::to_json`], tagging the `"method"` field with `approx.as_str()`.
    pub fn to_json_with_method(&self, approx: ImpactApprox) -> Value {
        let params: Vec<Value> = self
            .params
            .iter()
            .map(|p| {
                let mut e = Map::new();
                e.insert("name".into(), json!(p.name));
                e.insert("fit".into(), json!(p.fit));
                e.insert("prefit".into(), json!(p.prefit));
                let kind = match p.prior_kind {
                    PriorKind::Gaussian => "Gaussian",
                    PriorKind::AsymmetricGaussian => "AsymmetricGaussian",
                    PriorKind::Poisson => "Poisson",
                    PriorKind::Flat | PriorKind::Unconstrained => "Unconstrained",
                };
                e.insert("type".into(), json!(kind));
                e.insert("groups".into(), json!(p.groups));
                e.insert(self.poi.clone(), json!(p.r));
                e.insert(format!("impact_{}", self.poi), json!(p.impact));
                Value::Object(e)
            })
            .collect();
        json!({
            "POIs": [{"name": self.poi, "fit": self.poi_fit}],
            "params": params,
            "method": approx.as_str(),
        })
    }
}

/// Checked square root of a covariance diagonal entry (rejects negative/non-finite variances
/// without silent `.max(0.0).sqrt()` clamping, `ARCH-05`).
fn checked_cov_sigma(var: f64, label: &str) -> Result<f64, String> {
    if !var.is_finite() {
        return Err(format!(
            "impacts: non-finite variance for '{label}' in covariance matrix"
        ));
    }
    if var < -1e-12 {
        return Err(format!(
            "impacts: negative variance {var:.3e} for '{label}' in covariance matrix"
        ));
    }
    if var <= 0.0 {
        Ok(0.0)
    } else {
        Ok(var.sqrt())
    }
}

/// Build an Asimov dataset with all POIs in `poi_indices` set to `r` and all other parameters
/// at their nominal/initial values (reduces identically to [`asimov_signal`] for a single primary POI).
fn asimov_for_pois(model: &Model, poi_indices: &[usize], r: f64) -> Model {
    if poi_indices.len() == 1 && poi_indices[0] == model.primary_poi() {
        return asimov_signal(model, r);
    }
    let mut pt = model.nominal(r);
    for &idx in poi_indices {
        pt[idx] = r;
    }
    model.with_data(Some(model.bin_yields(&pt, true)), None, None)
}

/// Fit `m` globally (checking the zero-POI alternative start) and optionally apply `RobustHesse`.
fn global_fit_for_impacts(
    m: &Model,
    poi_indices: &[usize],
    approx: ImpactApprox,
    log: &dyn Fn(&str),
) -> Result<(FitResult, Option<Metric>), String> {
    let mut best = fit(m, &[], None, &crate::quiet)?;
    let mut metric = Metric::from_model(m, &best.point, &[]);
    let mut start = m.initial.clone();
    for &k_p in poi_indices {
        let (lo_b, hi_b) = m.bounds[k_p];
        start[k_p] = 0.0_f64.clamp(lo_b, hi_b);
    }
    let alt_min = minimize(m, &[], Some(&start), metric.as_ref())?;
    if alt_min.nll.is_finite() && (!best.nll.is_finite() || alt_min.nll < best.nll - 1e-7) {
        let alt = fit(m, &[], Some(&alt_min.point), &crate::quiet)?;
        if alt.nll.is_finite() && (!best.nll.is_finite() || alt.nll < best.nll) {
            best = alt;
            metric = Metric::from_model(m, &best.point, &[]);
        }
    }
    if approx == ImpactApprox::Robust {
        // Ensure every requested POI is protected from RobustHesse eigenvalue pruning.
        let mut protected_model = m.clone();
        for &k_p in poi_indices {
            if !protected_model.pois.contains(&k_p) {
                protected_model.pois.push(k_p);
            }
        }
        crate::robust_hesse::apply(&protected_model, &mut best, log);
    }
    Ok((best, metric))
}

fn prefit_interval(model: &Model, k: usize) -> (crate::pulls::ParameterPrior, [f64; 3]) {
    let prior = prior_of(model, k);
    let prefit = if prior.constrained {
        [
            prior.value - prior.sigma_lo,
            prior.value,
            prior.value + prior.sigma_hi,
        ]
    } else {
        [prior.value; 3]
    };
    (prior, prefit)
}

fn groups_of(model: &Model, name: &str) -> Vec<String> {
    model
        .groups
        .iter()
        .filter(|(_, members)| members.iter().any(|m| m == name))
        .map(|(group, _)| group.clone())
        .collect()
}

/// Fast linearized impacts from `best.covariance` (used by both [`ImpactApprox::Hesse`] and
/// [`ImpactApprox::Robust`]) across all requested POIs simultaneously with zero conditional refits.
fn impacts_from_covariance(
    m: &Model,
    best: &FitResult,
    poi_names: &[String],
    poi_model_idx: &[usize],
    nuisance_names: &[String],
    log: &dyn Fn(&str),
) -> Result<Vec<Impacts>, String> {
    let mut poi_fit_idx = Vec::with_capacity(poi_names.len());
    for poi in poi_names {
        let idx = best
            .names
            .iter()
            .position(|n| n == poi)
            .ok_or_else(|| format!("impacts: POI '{poi}' is not a floating parameter of the fit"))?;
        poi_fit_idx.push(idx);
    }

    let mut nuis_info = Vec::with_capacity(nuisance_names.len());
    for name in nuisance_names {
        let model_k = m
            .names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| format!("impacts: unknown parameter '{name}'"))?;
        let fit_i = best
            .names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| format!("{name} is not a floating parameter of the fit"))?;
        let var_k = best.covariance[(fit_i, fit_i)];
        let sigma_k = checked_cov_sigma(var_k, name)?;
        let (lo_b, hi_b) = m.bounds[model_k];
        let theta_hat = best.point[model_k];
        let t_lo = (theta_hat - sigma_k).max(lo_b);
        let t_hi = (theta_hat + sigma_k).min(hi_b);
        let (prior, prefit) = prefit_interval(m, model_k);
        let groups = groups_of(m, name);
        nuis_info.push((name, model_k, fit_i, var_k, theta_hat, t_lo, t_hi, prior, prefit, groups));
    }

    let mut all_pois = Vec::with_capacity(poi_names.len());
    for ((poi, &k_p), &p_fit) in poi_names.iter().zip(poi_model_idx).zip(&poi_fit_idx) {
        let r_hat = best.point[k_p];
        let (r_lo_b, r_hi_b) = m.bounds[k_p];
        let var_r = best.covariance[(p_fit, p_fit)];
        let sigma_r = checked_cov_sigma(var_r, poi)?;
        let r_lo = (r_hat - sigma_r).max(r_lo_b);
        let r_hi = (r_hat + sigma_r).min(r_hi_b);
        log(&format!(
            "best fit {poi} = {}  -{} / +{}",
            g(r_hat, 4),
            g(r_hat - r_lo, 4),
            g(r_hi - r_hat, 4)
        ));

        let mut params = Vec::with_capacity(nuis_info.len());
        for &(name, _model_k, fit_i, var_k, theta_hat, t_lo, t_hi, prior, prefit, ref groups) in
            &nuis_info
        {
            let cov_rk = best.covariance[(p_fit, fit_i)];
            if !cov_rk.is_finite() {
                return Err(format!(
                    "impacts: non-finite covariance between POI '{poi}' and '{name}'"
                ));
            }
            // Exact Schur / Gaussian conditional shift:
            // r(theta) = r_hat + (Cov(r, theta) / Var(theta)) * (theta - theta_hat).
            // Away from bounds, theta - theta_hat = ±sqrt(Var(theta)) so
            // delta_r = ±Cov(r, theta) / sqrt(Var(theta)).
            let (r_at_lo, r_at_hi) = if var_k > 0.0 {
                let slope = cov_rk / var_k;
                let lo_val = (r_hat + slope * (t_lo - theta_hat)).clamp(r_lo_b, r_hi_b);
                let hi_val = (r_hat + slope * (t_hi - theta_hat)).clamp(r_lo_b, r_hi_b);
                (lo_val, hi_val)
            } else {
                (r_hat, r_hat)
            };
            let impact = (r_at_hi - r_hat).abs().max((r_at_lo - r_hat).abs());
            log(&format!(
                "  {name:36} theta {theta_hat:+.3} [{t_lo:+.3}, {t_hi:+.3}]   d{poi} {:+.4} / {:+.4}",
                r_at_lo - r_hat,
                r_at_hi - r_hat
            ));
            params.push(Impact {
                name: name.clone(),
                fit: [t_lo, theta_hat, t_hi],
                prefit,
                constrained: prior.constrained,
                prior_kind: prior.kind,
                groups: groups.clone(),
                r: [r_at_lo, r_hat, r_at_hi],
                impact,
            });
        }
        params.sort_by(|a, b| b.impact.total_cmp(&a.impact));
        all_pois.push(Impacts {
            poi: poi.clone(),
            poi_fit: [r_lo, r_hat, r_hi],
            params,
        });
    }
    Ok(all_pois)
}

/// Shared multi-POI profile-likelihood impacts driver: computes each nuisance's 68% profile
/// interval and `[at(t_lo), at(t_hi)]` conditional fits ONCE and extracts shifts for every POI.
fn impacts_profile_multi(
    m: &Model,
    best: &FitResult,
    metric: Option<&Metric>,
    poi_names: &[String],
    poi_model_idx: &[usize],
    nuisance_names: &[String],
    log: &dyn Fn(&str),
) -> Result<Vec<Impacts>, String> {
    let error_of = |name: &str| -> Result<f64, String> {
        let i = best
            .names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| format!("impacts: '{name}' is not a floating parameter of the fit"))?;
        let e = best.errors[i];
        Ok(if e.is_finite() && e > 0.0 { e } else { 1.0 })
    };

    let mut poi_fits: Vec<[f64; 3]> = Vec::with_capacity(poi_names.len());
    for (poi, &k_p) in poi_names.iter().zip(poi_model_idx) {
        let r_hat = best.point[k_p];
        let mut scan_r = Scan::new(m, poi, best, metric)?;
        let r_err = error_of(poi)?;
        let r_lo = scan_r.crossing(-1.0, r_err, m.bounds[k_p].0, m.bounds[k_p].1, 0.5)?;
        let r_hi = scan_r.crossing(1.0, r_err, m.bounds[k_p].0, m.bounds[k_p].1, 0.5)?;
        log(&format!(
            "best fit {poi} = {}  -{} / +{}",
            g(r_hat, 4),
            g(r_hat - r_lo, 4),
            g(r_hi - r_hat, 4)
        ));
        poi_fits.push([r_lo, r_hat, r_hi]);
    }

    if let Some(name) = nuisance_names.iter().find(|name| !best.names.contains(name)) {
        return Err(format!("{name} is not a floating parameter of the fit"));
    }

    // Parallel per-nuisance profile intervals & conditional refits sharing the immutable global
    // `Metric` (`PERF-04`), reading all requested POIs from each conditional refit simultaneously.
    struct NuisanceProfileData {
        name: String,
        fit: [f64; 3],
        prefit: [f64; 3],
        constrained: bool,
        prior_kind: PriorKind,
        groups: Vec<String>,
        poi_r: Vec<[f64; 3]>,
        log_lines: Vec<String>,
    }

    let raw_params: Result<Vec<NuisanceProfileData>, String> = nuisance_names
        .par_iter()
        .map(|name| {
            let k = m
                .names
                .iter()
                .position(|n| n == name)
                .ok_or_else(|| format!("impacts: unknown parameter '{name}'"))?;
            let mut scan = Scan::new(m, name, best, metric)?;
            let (lo_b, hi_b) = m.bounds[k];
            let err = error_of(name)?;
            let t_lo = scan.crossing(-1.0, err, lo_b, hi_b, 0.5)?;
            let t_hi = scan.crossing(1.0, err, lo_b, hi_b, 0.5)?;
            let pt_lo = scan.at(t_lo)?.point;
            let pt_hi = scan.at(t_hi)?.point;
            let (prior, prefit) = prefit_interval(m, k);
            let groups = groups_of(m, name);
            let mut poi_r = Vec::with_capacity(poi_model_idx.len());
            let mut log_lines = Vec::with_capacity(poi_model_idx.len());
            for (poi, &k_p) in poi_names.iter().zip(poi_model_idx) {
                let r_hat = best.point[k_p];
                let r_at_lo = pt_lo[k_p];
                let r_at_hi = pt_hi[k_p];
                poi_r.push([r_at_lo, r_hat, r_at_hi]);
                log_lines.push(format!(
                    "  {name:36} theta {:+.3} [{t_lo:+.3}, {t_hi:+.3}]   d{poi} {:+.4} / {:+.4}",
                    best.point[k],
                    r_at_lo - r_hat,
                    r_at_hi - r_hat
                ));
            }
            Ok(NuisanceProfileData {
                name: name.clone(),
                fit: [t_lo, best.point[k], t_hi],
                prefit,
                constrained: prior.constrained,
                prior_kind: prior.kind,
                groups,
                poi_r,
                log_lines,
            })
        })
        .collect();
    let raw_params = raw_params?;

    let mut all_pois = Vec::with_capacity(poi_names.len());
    for (p_pos, poi) in poi_names.iter().enumerate() {
        let mut params = Vec::with_capacity(raw_params.len());
        for item in &raw_params {
            log(&item.log_lines[p_pos]);
            let [r_at_lo, r_hat, r_at_hi] = item.poi_r[p_pos];
            params.push(Impact {
                name: item.name.clone(),
                fit: item.fit,
                prefit: item.prefit,
                constrained: item.constrained,
                prior_kind: item.prior_kind,
                groups: item.groups.clone(),
                r: item.poi_r[p_pos],
                impact: (r_at_hi - r_hat).abs().max((r_at_lo - r_hat).abs()),
            });
        }
        params.sort_by(|a, b| b.impact.total_cmp(&a.impact)); // stable
        all_pois.push(Impacts {
            poi: poi.clone(),
            poi_fit: poi_fits[p_pos],
            params,
        });
    }
    Ok(all_pois)
}

/// Compute nuisance impacts for ANY named POI (`poi_name`) using the selected [`ImpactApprox`]
/// (`Profile`, `Hesse`, or `Robust`) (`INF-17`).
///
/// - `r_min`: optional override for `poi_name`'s lower bound (`None` preserves the model's bound).
/// - `nuisances`: floating parameters to evaluate (every floating parameter except `poi_name` when empty).
/// - `expect_signal`: when `Some(r)`, evaluates expected impacts on the pre-fit Asimov dataset at `poi_name = r`.
#[allow(clippy::too_many_arguments)]
pub fn impacts_for_poi(
    model: &Model,
    poi_name: &str,
    r_min: Option<f64>,
    nuisances: &[String],
    expect_signal: Option<f64>,
    approx: ImpactApprox,
    log: &dyn Fn(&str),
) -> Result<Impacts, String> {
    let k_r = model
        .names
        .iter()
        .position(|n| n == poi_name)
        .ok_or_else(|| format!("impacts: unknown POI '{poi_name}'"))?;
    let mut m = match expect_signal {
        Some(r) => {
            if !r.is_finite() {
                return Err(format!("impacts: expect_signal must be finite, got {r}"));
            }
            asimov_for_pois(model, &[k_r], r)
        }
        None => model.clone(),
    };
    if let Some(min_val) = r_min {
        if min_val.is_nan() || min_val > m.bounds[k_r].1 {
            return Err(format!(
                "impacts: invalid r_min {min_val} for {poi_name} (upper bound {})",
                m.bounds[k_r].1
            ));
        }
        m.bounds[k_r] = (min_val, m.bounds[k_r].1);
    }
    let poi_vec = vec![poi_name.to_string()];
    let poi_idx = vec![k_r];
    let (best, metric) = global_fit_for_impacts(&m, &poi_idx, approx, log)?;
    let names: Vec<String> = if nuisances.is_empty() {
        best.names
            .iter()
            .filter(|n| n.as_str() != poi_name)
            .cloned()
            .collect()
    } else {
        nuisances.to_vec()
    };
    let mut results = match approx {
        ImpactApprox::Profile => {
            impacts_profile_multi(&m, &best, metric.as_ref(), &poi_vec, &poi_idx, &names, log)?
        }
        ImpactApprox::Hesse | ImpactApprox::Robust => {
            impacts_from_covariance(&m, &best, &poi_vec, &poi_idx, &names, log)?
        }
    };
    results
        .pop()
        .ok_or_else(|| format!("impacts: internal error missing result for POI '{poi_name}'"))
}

/// Compute nuisance impacts simultaneously for multiple named POIs (`INF-17`), sharing the global
/// fit, covariance matrix (for `Hesse` / `Robust`), and per-nuisance profile refits (for `Profile`).
///
/// - `poi_names`: POIs to evaluate (when empty, defaults to all POIs in `model.pois`, or `[model.poi]`).
/// - `nuisances`: floating parameters to evaluate (when empty, every floating parameter not in `poi_names`).
/// - `expect_signal`: when `Some(r)`, evaluates expected impacts on the pre-fit Asimov dataset with
///   all requested POIs set to `r`.
pub fn impacts_multi_poi(
    model: &Model,
    poi_names: &[String],
    nuisances: &[String],
    expect_signal: Option<f64>,
    approx: ImpactApprox,
    log: &dyn Fn(&str),
) -> Result<MultiPoiImpacts, String> {
    let resolved_pois: Vec<String> = if poi_names.is_empty() {
        if model.pois.is_empty() {
            vec![model.poi.clone()]
        } else {
            model
                .pois
                .iter()
                .map(|&idx| model.names[idx].clone())
                .collect()
        }
    } else {
        let mut dedup = Vec::with_capacity(poi_names.len());
        for p in poi_names {
            if !dedup.iter().any(|x| x == p) {
                dedup.push(p.clone());
            }
        }
        dedup
    };
    if resolved_pois.is_empty() {
        return Err("impacts_multi_poi: at least one POI is required".into());
    }
    let mut poi_idx = Vec::with_capacity(resolved_pois.len());
    for poi in &resolved_pois {
        let k = model
            .names
            .iter()
            .position(|n| n == poi)
            .ok_or_else(|| format!("impacts: unknown POI '{poi}'"))?;
        poi_idx.push(k);
    }

    let m = match expect_signal {
        Some(r) => {
            if !r.is_finite() {
                return Err(format!("impacts: expect_signal must be finite, got {r}"));
            }
            asimov_for_pois(model, &poi_idx, r)
        }
        None => model.clone(),
    };

    let (best, metric) = global_fit_for_impacts(&m, &poi_idx, approx, log)?;
    let names: Vec<String> = if nuisances.is_empty() {
        best.names
            .iter()
            .filter(|n| !resolved_pois.iter().any(|p| p == *n))
            .cloned()
            .collect()
    } else {
        nuisances.to_vec()
    };

    let pois = match approx {
        ImpactApprox::Profile => {
            impacts_profile_multi(&m, &best, metric.as_ref(), &resolved_pois, &poi_idx, &names, log)?
        }
        ImpactApprox::Hesse | ImpactApprox::Robust => {
            impacts_from_covariance(&m, &best, &resolved_pois, &poi_idx, &names, log)?
        }
    };

    Ok(MultiPoiImpacts { approx, pois })
}

/// The impacts of `nuisances` (every floating parameter but r when empty) on r. `r_min`: r's lower bound (0 as in
/// Combine). `expect_signal`: run on the Asimov dataset with r = that value and nominal nuisances (Combine's
/// `-t -1 --expectSignal`), the usual "expected impacts".
pub fn impacts(
    model: &Model,
    r_min: f64,
    nuisances: &[String],
    expect_signal: Option<f64>,
    log: &dyn Fn(&str),
) -> Result<Impacts, String> {
    let poi = model.poi.clone();
    let k_r = model
        .names
        .iter()
        .position(|n| n == &poi)
        .ok_or_else(|| format!("impacts: unknown POI '{poi}'"))?;
    if r_min.is_nan() || r_min > model.bounds[k_r].1 {
        return Err(format!(
            "impacts: invalid r_min {r_min} for {poi} (upper bound {})",
            model.bounds[k_r].1
        ));
    }
    let r_min_opt = (r_min != 0.0).then_some(r_min);
    impacts_for_poi(
        model,
        &poi,
        r_min_opt,
        nuisances,
        expect_signal,
        ImpactApprox::Profile,
        log,
    )
}
