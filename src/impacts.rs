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

use serde_json::{json, Map, Value};

use crate::fit::{fit, FitResult};
use crate::model::Model;
use crate::pulls::{prior_of, PriorKind};
use crate::pyfmt::g;
use crate::roots::brentq;
use crate::stats::asimov_signal;

/// The profile NLL in one parameter, remembering every solution.
struct Scan<'a> {
    model: &'a Model,
    name: String,
    k: usize,
    best: &'a FitResult,
    /// Each value fitted so far and the full parameter vector there, in the order found.
    solutions: Vec<(f64, Vec<f64>)>,
}

impl<'a> Scan<'a> {
    fn new(model: &'a Model, name: &str, best: &'a FitResult) -> Result<Self, String> {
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
            solutions: vec![(best.point[k], best.point.clone())],
        })
    }

    /// The fit with the parameter held at `value`: from the nearest solution so far and from the best fit, the
    /// lower kept.
    fn at(&mut self, value: f64) -> Result<FitResult, String> {
        let mut near = 0;
        for (i, (x, _)) in self.solutions.iter().enumerate() {
            if (x - value).abs() < (self.solutions[near].0 - value).abs() {
                near = i;
            }
        }
        let fixed = [(self.name.clone(), value)];
        let mut res = fit(
            self.model,
            &fixed,
            Some(&self.solutions[near].1),
            &crate::quiet,
        )?;
        if self.solutions[near].0 != self.best.point[self.k] {
            // also from the best fit; the lower is kept (as in stats::Profile)
            let alt = fit(self.model, &fixed, Some(&self.best.point), &crate::quiet)?;
            if alt.nll.is_finite() && (!res.nll.is_finite() || alt.nll < res.nll) {
                res = alt;
            }
        }
        match self.solutions.iter_mut().find(|(x, _)| *x == value) {
            Some(entry) => entry.1 = res.point.clone(),
            None => self.solutions.push((value, res.point.clone())),
        }
        Ok(res)
    }

    /// The value on one side (`direction` -1 or +1) where NLL - NLL_min = `level`, or the bound (`lo`, `hi`) if it is
    /// reached first: steps of `step`, doubling, then Brent's method inside the first bracket.
    fn crossing(&mut self, direction: f64, step: f64, lo: f64, hi: f64, level: f64) -> Result<f64, String> {
        let x0 = self.best.point[self.k];
        let min_nll = self.best.nll;
        let (mut a, mut b) = (x0, x0 + direction * step);
        for _ in 0..40 {
            b = b.max(lo).min(hi);
            let nll_b = self.at(b)?.nll;
            if nll_b - min_nll - level > 0.0 || !nll_b.is_finite() {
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
            (a, b) = (b, x0 + 2.0 * (b - x0));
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
    let mut scan = Scan::new(model, name, best)?;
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

impl Impacts {
    /// combineTool's `impacts.json`: `{"POIs": [{"name", "fit"}], "params": [{"name", "fit", "prefit", "type",
    /// "groups", "r", "impact_r"}], "method": "default"}`.
    pub fn to_json(&self) -> Value {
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
            "method": "default",
        })
    }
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
    let mut m = match expect_signal {
        Some(r) => asimov_signal(model, r),
        None => model.clone(),
    };
    let k_r = m
        .names
        .iter()
        .position(|n| n == &poi)
        .ok_or_else(|| format!("impacts: unknown POI '{poi}'"))?;
    if r_min.is_nan() || r_min > m.bounds[k_r].1 {
        return Err(format!(
            "impacts: invalid r_min {r_min} for {poi} (upper bound {})",
            m.bounds[k_r].1
        ));
    }
    if r_min != 0.0 {
        m.bounds[k_r] = (r_min, m.bounds[k_r].1);
    }
    let m = &m;
    let best = fit(m, &[], None, &crate::quiet)?;
    let (r_lo_bound, r_hi_bound) = m.bounds[k_r];
    let start = m.with_value(&m.initial, &poi, 0.0_f64.clamp(r_lo_bound, r_hi_bound));
    let alt = fit(m, &[], Some(&start), &crate::quiet)?;
    let best = if alt.nll.is_finite() && (!best.nll.is_finite() || alt.nll < best.nll) {
        alt
    } else {
        best
    };
    let r_hat = best.point[k_r];
    let error_of = |name: &str| -> Result<f64, String> {
        let i = best
            .names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| format!("impacts: '{name}' is not a floating parameter of the fit"))?;
        let e = best.errors[i];
        Ok(if e.is_finite() && e > 0.0 { e } else { 1.0 })
    };
    let mut scan_r = Scan::new(m, &poi, &best)?;
    let r_err = error_of(&poi)?;
    let r_lo = scan_r.crossing(-1.0, r_err, m.bounds[k_r].0, m.bounds[k_r].1, 0.5)?;
    let r_hi = scan_r.crossing(1.0, r_err, m.bounds[k_r].0, m.bounds[k_r].1, 0.5)?;
    log(&format!(
        "best fit {poi} = {}  -{} / +{}",
        g(r_hat, 4),
        g(r_hat - r_lo, 4),
        g(r_hi - r_hat, 4)
    ));
    let names: Vec<String> = if nuisances.is_empty() {
        best.names.iter().filter(|n| **n != poi).cloned().collect()
    } else {
        nuisances.to_vec()
    };
    if let Some(name) = names.iter().find(|name| !best.names.contains(name)) {
        return Err(format!("{name} is not a floating parameter of the fit"));
    }
    let mut params = Vec::new();
    for name in &names {
        let k = m
            .names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| format!("impacts: unknown parameter '{name}'"))?;
        let mut scan = Scan::new(m, name, &best)?;
        let (lo_b, hi_b) = m.bounds[k];
        let err = error_of(name)?;
        let t_lo = scan.crossing(-1.0, err, lo_b, hi_b, 0.5)?;
        let t_hi = scan.crossing(1.0, err, lo_b, hi_b, 0.5)?;
        let r_at_lo = scan.at(t_lo)?.point[k_r];
        let r_at_hi = scan.at(t_hi)?.point[k_r];
        let prior = prior_of(m, k);
        let prefit = if prior.constrained {
            [
                prior.value - prior.sigma_lo,
                prior.value,
                prior.value + prior.sigma_hi,
            ]
        } else {
            [prior.value; 3]
        };
        params.push(Impact {
            name: name.clone(),
            fit: [t_lo, best.point[k], t_hi],
            prefit,
            constrained: prior.constrained,
            prior_kind: prior.kind,
            groups: m
                .groups
                .iter()
                .filter(|(_, members)| members.contains(name))
                .map(|(group, _)| group.clone())
                .collect(),
            r: [r_at_lo, r_hat, r_at_hi],
            impact: (r_at_hi - r_hat).abs().max((r_at_lo - r_hat).abs()),
        });
        log(&format!(
            "  {name:36} theta {:+.3} [{t_lo:+.3}, {t_hi:+.3}]   d{poi} {:+.4} / {:+.4}",
            best.point[k],
            r_at_lo - r_hat,
            r_at_hi - r_hat
        ));
    }
    params.sort_by(|a, b| b.impact.total_cmp(&a.impact)); // stable
    Ok(Impacts {
        poi,
        poi_fit: [r_lo, r_hat, r_hi],
        params,
    })
}
