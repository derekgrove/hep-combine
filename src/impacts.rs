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

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
use serde_json::{json, Map, Value};

use crate::fit::{fit, minimize, FitResult, Metric, MinimizeResult};
use crate::krylov::exact_hessian;
use crate::likelihood::should_retry_from_best;
use crate::model::Model;
use crate::pulls::{prior_of, PriorKind};
use crate::pyfmt::g;
use crate::roots::brentq;

/// The profile NLL in one parameter, remembering every solution and reusing the global curvature metric.
struct Scan<'a> {
    model: &'a Model,
    k: usize,
    best: &'a FitResult,
    metric: Option<&'a Metric>,
    /// Each value fitted so far, its NLL, and the full parameter vector there.
    solutions: Vec<(f64, f64, Vec<f64>)>,
}

impl<'a> Scan<'a> {
    fn new(model: &'a Model, k: usize, best: &'a FitResult, metric: Option<&'a Metric>) -> Self {
        Scan {
            model,
            k,
            best,
            metric,
            solutions: vec![(best.point[k], best.nll, best.point.clone())],
        }
    }

    /// The conditional fit with the parameter held at `value`: warm-started from the nearest
    /// solution so far with cached Hessian preconditioning, and double-checked from the global
    /// best fit only when convergence/continuity heuristics indicate a possible anomaly (`PERF-03`).
    fn at(&mut self, value: f64) -> Result<MinimizeResult, String> {
        if let Some((_, nll, point)) = self.solutions.iter().find(|s| s.0 == value) {
            return Ok(MinimizeResult {
                point: point.clone(),
                nll: *nll,
                evaluations: 0,
                converged: true,
                at_bound: Vec::new(),
                warnings: Vec::new(),
            });
        }
        let mut near = &self.solutions[0];
        for solution in &self.solutions {
            if (solution.0 - value).abs() < (near.0 - value).abs() {
                near = solution;
            }
        }
        let best = self.best;
        let fixed = [(self.model.names[self.k].clone(), value)];
        let mut res = minimize(self.model, &fixed, Some(&near.2), self.metric)?;
        if near.0 != best.point[self.k] {
            let cached: Vec<(f64, f64)> = self.solutions.iter().map(|s| (s.0, s.1)).collect();
            if should_retry_from_best(
                value,
                Some(res.nll),
                res.converged,
                best.point[self.k],
                best.nll,
                &cached,
            ) {
                let retry = minimize(self.model, &fixed, Some(&best.point), self.metric)?;
                res = lower(res, retry);
            }
        }
        if res.nll.is_finite() {
            self.solutions.push((value, res.nll, res.point.clone()));
        }
        Ok(res)
    }

    /// The value on one side (`direction` -1 or +1) where NLL - NLL_min = `level`, or the parameter's bound if it is
    /// reached first: steps of `step`, quadratic-guided tight bracketing, then Brent's method inside the bracket.
    fn crossing(&mut self, direction: f64, step: f64, level: f64) -> Result<f64, String> {
        let (lo, hi) = self.model.bounds[self.k];
        let x0 = self.best.point[self.k];
        let min_nll = self.best.nll;
        if !min_nll.is_finite() {
            return Err(format!("impacts: the NLL of the best fit is {min_nll}"));
        }
        let (mut inner, mut outer) = (x0, x0 + direction * step);
        for _ in 0..40 {
            outer = outer.max(lo).min(hi);
            let nll = self.at(outer)?.nll;
            let rise = nll - min_nll;
            if !nll.is_finite() {
                (inner, outer) = self.bracket_before_wall(inner, outer, level)?;
                return self.crossing_between(inner, outer, level);
            }
            if rise - level > 0.0 {
                if inner == x0 {
                    (inner, outer) = self.tighten(inner, outer, rise, level)?;
                }
                return self.crossing_between(inner, outer, level);
            }
            if outer == lo || outer == hi {
                return Ok(outer);
            }
            let factor = if rise > 0.05 * level {
                ((level / rise).sqrt() * 1.03).clamp(1.03, 2.0)
            } else {
                2.0
            };
            (inner, outer) = (outer, x0 + factor * (outer - x0));
        }
        Ok(outer)
    }

    /// A bracket of the crossing when the NLL at `wall` is infinite: halves the way from `inside` until the NLL is
    /// finite and above the level. Both ends are the last finite value if the NLL stays below it up to the wall.
    fn bracket_before_wall(
        &mut self,
        mut inside: f64,
        mut wall: f64,
        level: f64,
    ) -> Result<(f64, f64), String> {
        for _ in 0..40 {
            let middle = 0.5 * (inside + wall);
            let nll = self.at(middle)?.nll;
            if !nll.is_finite() {
                wall = middle;
            } else if nll - self.best.nll - level > 0.0 {
                return Ok((inside, middle));
            } else {
                inside = middle;
            }
        }
        Ok((inside, inside))
    }

    /// The bracket from the best fit to `outer`, where the NLL has risen by `rise`, narrowed by one probe just inside
    /// the crossing of a parabola.
    fn tighten(
        &mut self,
        x0: f64,
        outer: f64,
        rise: f64,
        level: f64,
    ) -> Result<(f64, f64), String> {
        let (lo, hi) = self.model.bounds[self.k];
        let fraction = ((level / rise).sqrt() * 0.97).clamp(0.1, 0.99);
        let probe = (x0 + (outer - x0) * fraction).clamp(lo, hi);
        if (probe - x0).abs() <= 1e-9 || (outer - probe).abs() <= 1e-9 {
            return Ok((x0, outer));
        }
        let excess = self.at(probe)?.nll - self.best.nll - level;
        Ok(if !excess.is_finite() {
            (x0, outer)
        } else if excess < 0.0 {
            (probe, outer)
        } else if excess > 0.0 {
            (x0, probe)
        } else {
            (probe, probe)
        })
    }

    /// Brent's method between two values, one on each side of the level.
    fn crossing_between(&mut self, a: f64, b: f64, level: f64) -> Result<f64, String> {
        if a == b {
            return Ok(a);
        }
        let min_nll = self.best.nll;
        let mut failure: Option<String> = None;
        let mut excess = |value: f64| match self.at(value) {
            Ok(res) => res.nll - min_nll - level,
            Err(e) => {
                failure.get_or_insert(e);
                f64::NAN
            }
        };
        let root = brentq(&mut excess, a.min(b), a.max(b), 1e-6, 1e-6, 100);
        failure.map_or(root, Err)
    }
}

/// The result of two minimizations with the lower NLL, the first unless the second is better.
fn lower(first: MinimizeResult, second: MinimizeResult) -> MinimizeResult {
    if second.nll.is_finite() && (!first.nll.is_finite() || second.nll < first.nll) {
        second
    } else {
        first
    }
}

/// The error of `name` in a fit, if it has a usable one.
fn usable_error(fit: &FitResult, name: &str) -> Option<f64> {
    let i = fit.names.iter().position(|n| n == name)?;
    Some(fit.errors[i]).filter(|e| e.is_finite() && *e > 0.0)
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
        return Err(format!(
            "profile_interval: delta_nll must be finite and > 0, got {delta_nll}"
        ));
    }
    let k = model
        .index(name)
        .ok_or_else(|| format!("profile_interval: unknown parameter '{name}'"))?;
    let x0 = best.point[k];
    let (lo, hi) = model.bounds[k];
    let step = usable_error(best, name).unwrap_or_else(|| {
        if lo.is_finite() && hi.is_finite() && hi > lo {
            0.1 * (hi - lo)
        } else {
            x0.abs().max(1.0) * 0.5
        }
    });
    let metric = Metric::from_model(model, &best.point, &[]);
    let mut scan = Scan::new(model, k, best, metric.as_ref());
    let down = scan.crossing(-1.0, step, delta_nll)?;
    let up = scan.crossing(1.0, step, delta_nll)?;
    Ok([down, x0, up])
}

/// One parameter's entry in `impacts.json`.
#[non_exhaustive]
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
#[non_exhaustive]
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
#[non_exhaustive]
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
    /// One-solve exact linearized impacts computed directly from [`crate::krylov::exact_hessian`]
    /// and [`crate::krylov::FactoredHessian`] (zero finite-difference noise, zero conditional refits).
    LinearExact,
    /// One-solve exact linearized impacts refined by exact-Hessian Sherman–Morrison Newton steps
    /// and exact-gradient 1D profile-crossing Newton updates, with automatic L-BFGS-B fallback
    /// across kinks and active bounds (`Wave 5 §2`).
    LinearNewton,
}

impl ImpactApprox {
    /// Parse an approximation name (`"default"` / `"profile"`, `"hesse"`, `"robust"` / `"robustHesse"`,
    /// `"linear"` / `"linear_exact"`, or `"linear_newton"` / `"newton"`).
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "default" | "profile" => Ok(ImpactApprox::Profile),
            "hesse" => Ok(ImpactApprox::Hesse),
            "robust" | "robust_hesse" | "robusthesse" => Ok(ImpactApprox::Robust),
            "linear" | "linear_exact" | "linearexact" => Ok(ImpactApprox::LinearExact),
            "linear_newton" | "linearnewton" | "newton" => Ok(ImpactApprox::LinearNewton),
            other => Err(format!(
                "impacts: unknown approximation '{other}' (expected profile/default, hesse, robust, linear_exact, or linear_newton)"
            )),
        }
    }

    /// Combine `impacts.json` `"method"` label (`"default"`, `"hesse"`, `"robust"`,
    /// `"linear_exact"`, or `"linear_newton"`).
    pub fn as_str(self) -> &'static str {
        match self {
            ImpactApprox::Profile => "default",
            ImpactApprox::Hesse => "hesse",
            ImpactApprox::Robust => "robust",
            ImpactApprox::LinearExact => "linear_exact",
            ImpactApprox::LinearNewton => "linear_newton",
        }
    }
}

/// Evaluation diagnostics for [`impacts_linear_newton`] (`Wave 5 §2`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LinearImpactStats {
    /// Number of exact forward-over-reverse HVPs used to build the global exact Hessian.
    pub hessian_hvps: usize,
    /// Total `nll_and_grad` evaluations performed inside exact-Hessian Newton refinement steps.
    pub newton_evals: usize,
    /// Number of conditional fits or crossing searches that fell back to L-BFGS-B / Brent.
    pub fallback_fits: usize,
    /// Total `nll_and_grad` evaluations performed inside L-BFGS-B fallback fits.
    pub fallback_evals: usize,
    /// Total `nll_and_grad` evaluations (`newton_evals + fallback_evals`).
    pub total_evals: usize,
}

/// Impacts paired with evaluation diagnostics from [`impacts_linear_newton`].
#[derive(Debug, Clone, PartialEq)]
pub struct LinearImpactsResult {
    /// Computed nuisance impacts table.
    pub impacts: Impacts,
    /// Evaluation counts and fallback statistics.
    pub stats: LinearImpactStats,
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
        impacts_json(&self.pois, self.approx)
    }
}

impl Impact {
    /// Internal test helper constructing an `Impact` entry without struct-literal syntax.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        name: String,
        prefit: [f64; 3],
        fit: [f64; 3],
        r: [f64; 3],
        impact: f64,
        constrained: bool,
        prior_kind: PriorKind,
        groups: Vec<String>,
    ) -> Self {
        Self {
            name,
            prefit,
            fit,
            r,
            impact,
            constrained,
            prior_kind,
            groups,
        }
    }

    /// combineTool's name of the constraint.
    fn json_type(&self) -> &'static str {
        match self.prior_kind {
            PriorKind::Gaussian => "Gaussian",
            PriorKind::AsymmetricGaussian => "AsymmetricGaussian",
            PriorKind::Poisson => "Poisson",
            PriorKind::Flat | PriorKind::Unconstrained => "Unconstrained",
        }
    }
}

/// `impacts.json` of one or more POIs, the parameters in the order of the first.
fn impacts_json(pois: &[Impacts], approx: ImpactApprox) -> Value {
    let params = pois.first().map_or(&[][..], |first| &first.params);
    let entry = |p: &Impact| {
        let mut e = Map::new();
        e.insert("name".into(), json!(p.name));
        e.insert("fit".into(), json!(p.fit));
        e.insert("prefit".into(), json!(p.prefit));
        e.insert("type".into(), json!(p.json_type()));
        e.insert("groups".into(), json!(p.groups));
        for of_poi in pois {
            if let Some(p) = of_poi.params.iter().find(|q| q.name == p.name) {
                e.insert(of_poi.poi.clone(), json!(p.r));
                e.insert(format!("impact_{}", of_poi.poi), json!(p.impact));
            }
        }
        Value::Object(e)
    };
    let poi = |p: &Impacts| json!({"name": p.poi, "fit": p.poi_fit});
    json!({
        "POIs": pois.iter().map(poi).collect::<Vec<_>>(),
        "params": params.iter().map(entry).collect::<Vec<_>>(),
        "method": approx.as_str(),
    })
}

impl Impacts {
    /// Internal test helper constructing an `Impacts` summary without struct-literal syntax.
    #[doc(hidden)]
    pub fn from_parts(poi: String, poi_fit: [f64; 3], params: Vec<Impact>) -> Self {
        Self {
            poi,
            poi_fit,
            params,
        }
    }

    /// combineTool's `impacts.json`: `{"POIs": [{"name", "fit"}], "params": [{"name", "fit", "prefit", "type",
    /// "groups", "r", "impact_r"}], "method": "default"}`.
    pub fn to_json(&self) -> Value {
        self.to_json_with_method(ImpactApprox::Profile)
    }

    /// Like [`Self::to_json`], tagging the `"method"` field with `approx.as_str()`.
    pub fn to_json_with_method(&self, approx: ImpactApprox) -> Value {
        impacts_json(std::slice::from_ref(self), approx)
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

/// The Asimov dataset with every POI in `pois` at `r` and all other parameters at their nominal values.
fn asimov_for_pois(model: &Model, pois: &[usize], r: f64) -> Model {
    let mut point = model.nominal(r);
    for &k in pois {
        point[k] = r;
    }
    model.with_data(Some(model.bin_yields(&point, true)), None, None)
}

/// The global fit, from the usual start and from all POIs at zero. With [`ImpactApprox::Robust`] its covariance is
/// that of `--robustHesse`.
fn global_fit(
    model: &Model,
    pois: &[usize],
    approx: ImpactApprox,
    log: &dyn Fn(&str),
) -> Result<(FitResult, Option<Metric>), String> {
    let mut best = fit(model, &[], None, &crate::quiet)?;
    let mut metric = Metric::from_model(model, &best.point, &[]);
    let mut start = model.initial.clone();
    for &k in pois {
        let (lo, hi) = model.bounds[k];
        start[k] = 0.0_f64.clamp(lo, hi);
    }
    let from_zero = minimize(model, &[], Some(&start), metric.as_ref())?;
    let is_lower = |nll: f64, than: f64| nll.is_finite() && (!best.nll.is_finite() || nll < than);
    if is_lower(from_zero.nll, best.nll - 1e-7) {
        let refit = fit(model, &[], Some(&from_zero.point), &crate::quiet)?;
        if is_lower(refit.nll, best.nll) {
            best = refit;
            metric = Metric::from_model(model, &best.point, &[]);
        }
    }
    if approx == ImpactApprox::Robust {
        // RobustHesse prunes eigenvalues, but never those of a POI
        let mut protected = model.clone();
        for k in pois {
            if !protected.pois.contains(k) {
                protected.pois.push(*k);
            }
        }
        crate::robust_hesse::apply(&protected, &mut best, log);
    }
    Ok((best, metric))
}

/// What every kind of impacts starts from: the model with its data, the POIs and nuisances (as parameters of the
/// model), and the global fit.
struct Study {
    model: Model,
    pois: Vec<usize>,
    nuisances: Vec<usize>,
    best: FitResult,
    metric: Option<Metric>,
}

/// A nuisance at the ends of its 68% interval.
struct Shift {
    /// Its entry, without the POI.
    entry: Impact,
    /// Every POI with the nuisance at the lower and at the upper end.
    pois: Vec<[f64; 2]>,
}

/// The values of a parameter at the ends of its 68% interval, with the conditional fits there.
type Interval = [(f64, Vec<f64>); 2];

impl Study {
    /// `r_min` is the lower bound of the first POI. No `nuisances`: every floating parameter that is not a POI.
    fn new(
        model: &Model,
        pois: &[String],
        r_min: Option<f64>,
        nuisances: &[String],
        expect_signal: Option<f64>,
        approx: ImpactApprox,
        log: &dyn Fn(&str),
    ) -> Result<Self, String> {
        let poi_index = |poi: &String| {
            let unknown = || format!("impacts: unknown POI '{poi}'");
            model.index(poi).ok_or_else(unknown)
        };
        let pois: Vec<usize> = pois.iter().map(poi_index).collect::<Result<_, _>>()?;
        let mut model = match expect_signal {
            Some(r) if !r.is_finite() => {
                return Err(format!("impacts: expect_signal must be finite, got {r}"));
            }
            Some(r) => asimov_for_pois(model, &pois, r),
            None => model.clone(),
        };
        if let Some(r_min) = r_min {
            check_r_min(&model, pois[0], r_min)?;
            model.bounds[pois[0]].0 = r_min;
        }
        let (best, metric) = global_fit(&model, &pois, approx, log)?;
        let floating = |name: &String| -> Result<usize, String> {
            let k = model.index(name).filter(|_| best.names.contains(name));
            k.ok_or_else(|| format!("{name} is not a floating parameter of the fit"))
        };
        for &k in &pois {
            floating(&model.names[k]).map_err(|e| format!("impacts: POI {e}"))?;
        }
        let nuisances = if nuisances.is_empty() {
            let mut all: Vec<usize> = best.names.iter().map(floating).collect::<Result<_, _>>()?;
            all.retain(|k| !pois.contains(k));
            all
        } else {
            nuisances.iter().map(floating).collect::<Result<_, _>>()?
        };
        Ok(Study {
            model,
            pois,
            nuisances,
            best,
            metric,
        })
    }

    /// The impacts on every POI.
    fn run(&self, approx: ImpactApprox, log: &dyn Fn(&str)) -> Result<Vec<Impacts>, String> {
        match approx {
            ImpactApprox::Profile => self.profiled(log),
            ImpactApprox::Hesse | ImpactApprox::Robust => self.from_fit_covariance(log),
            ImpactApprox::LinearExact => self.linear_exact(log),
            ImpactApprox::LinearNewton => Ok(self.linear_newton(log)?.0),
        }
    }

    /// Every interval and conditional fit from profile likelihoods.
    fn profiled(&self, log: &dyn Fn(&str)) -> Result<Vec<Impacts>, String> {
        let interval = |k: usize, _: &mut LinearImpactStats| -> Result<Interval, String> {
            let step = usable_error(&self.best, &self.model.names[k]).unwrap_or(1.0);
            let mut scan = Scan::new(&self.model, k, &self.best, self.metric.as_ref());
            let lo = scan.crossing(-1.0, step, 0.5)?;
            let hi = scan.crossing(1.0, step, 0.5)?;
            Ok([(lo, scan.at(lo)?.point), (hi, scan.at(hi)?.point)])
        };
        Ok(self.refitted(interval, "", log)?.0)
    }

    /// Fast linearized impacts from the covariance of the fit, without conditional refits.
    fn from_fit_covariance(&self, log: &dyn Fn(&str)) -> Result<Vec<Impacts>, String> {
        let mut row = vec![0; self.model.names.len()];
        for (i, name) in self.best.names.iter().enumerate() {
            if let Some(k) = self.model.index(name) {
                row[k] = i;
            }
        }
        let covariance = |a: usize, b: usize| self.best.covariance[(row[a], row[b])];
        self.linear(covariance, "", log)
    }

    /// Linearized impacts from the exact Hessian at the best fit.
    fn linear_exact(&self, log: &dyn Fn(&str)) -> Result<Vec<Impacts>, String> {
        let curvature = ExactBestCurvature::build(&self.model, &self.best)?;
        if !curvature.is_positive_definite {
            return Err(
                "impacts_linear_exact: exact Hessian is not positive definite at global best fit"
                    .into(),
            );
        }
        self.linear(|a, b| curvature.covariance(a, b), " (exact linear)", log)
    }

    /// Intervals and conditional fits by Newton steps with the exact Hessian (`Wave 5 §2`).
    fn linear_newton(
        &self,
        log: &dyn Fn(&str),
    ) -> Result<(Vec<Impacts>, LinearImpactStats), String> {
        let newton = NewtonProfile {
            model: &self.model,
            best: &self.best,
            metric: self.metric.as_ref(),
            curvature: ExactBestCurvature::build(&self.model, &self.best)?,
        };
        let interval = |k: usize, stats: &mut LinearImpactStats| -> Result<Interval, String> {
            Ok([
                newton.crossing(k, -1.0, stats)?,
                newton.crossing(k, 1.0, stats)?,
            ])
        };
        let (impacts, mut stats) = self.refitted(interval, " (linear-newton)", log)?;
        stats.hessian_hvps = newton.curvature.hessian_hvps;
        stats.total_evals = stats.newton_evals + stats.fallback_evals;
        Ok((impacts, stats))
    }

    /// Impacts from the refits at the ends of every parameter's interval, each done once for all POIs and the
    /// nuisances in parallel (`PERF-04`).
    fn refitted(
        &self,
        interval: impl Fn(usize, &mut LinearImpactStats) -> Result<Interval, String> + Sync,
        note: &str,
        log: &dyn Fn(&str),
    ) -> Result<(Vec<Impacts>, LinearImpactStats), String> {
        let mut stats = LinearImpactStats::default();
        let mut poi_fits = Vec::with_capacity(self.pois.len());
        for &k in &self.pois {
            let [(lo, _), (hi, _)] = interval(k, &mut stats)?;
            poi_fits.push([lo, self.best.point[k], hi]);
            self.log_poi(k, [lo, hi], note, log);
        }
        let shift = |&k: &usize| -> Result<(Shift, LinearImpactStats), String> {
            let mut stats = LinearImpactStats::default();
            let [(lo, at_lo), (hi, at_hi)] = interval(k, &mut stats)?;
            let shift = Shift {
                entry: self.entry(k, [lo, hi]),
                pois: self.pois.iter().map(|&p| [at_lo[p], at_hi[p]]).collect(),
            };
            Ok((shift, stats))
        };
        let shifts: Result<Vec<_>, String> = self.nuisances.par_iter().map(shift).collect();
        let (shifts, counts): (Vec<Shift>, Vec<LinearImpactStats>) = shifts?.into_iter().unzip();
        for count in &counts {
            stats.newton_evals += count.newton_evals;
            stats.fallback_fits += count.fallback_fits;
            stats.fallback_evals += count.fallback_evals;
        }
        let tables = (0..self.pois.len()).map(|p| self.table(p, poi_fits[p], &shifts, log));
        Ok((tables.collect(), stats))
    }

    /// Impacts from the covariance of two parameters: the exact Schur / Gaussian conditional shift
    /// r(theta) = r_hat + Cov(r, theta) / Var(theta) (theta - theta_hat).
    fn linear(
        &self,
        covariance: impl Fn(usize, usize) -> f64,
        note: &str,
        log: &dyn Fn(&str),
    ) -> Result<Vec<Impacts>, String> {
        let (names, bounds, best) = (&self.model.names, &self.model.bounds, &self.best.point);
        let interval = |k: usize| -> Result<[f64; 2], String> {
            let sigma = checked_cov_sigma(covariance(k, k), &names[k])?;
            let (lo, hi) = bounds[k];
            Ok([(best[k] - sigma).max(lo), (best[k] + sigma).min(hi)])
        };
        let shift = |&k: &usize| -> Result<Shift, String> {
            let ends = interval(k)?;
            let variance = covariance(k, k);
            let poi_at_ends = |&p: &usize| {
                let with_poi = covariance(p, k);
                if !with_poi.is_finite() {
                    return Err(format!(
                        "impacts: non-finite covariance between POI '{}' and '{}'",
                        names[p], names[k]
                    ));
                }
                if variance <= 0.0 {
                    return Ok([best[p]; 2]);
                }
                let slope = with_poi / variance;
                let (lo, hi) = bounds[p];
                Ok(ends.map(|end| (best[p] + slope * (end - best[k])).clamp(lo, hi)))
            };
            Ok(Shift {
                entry: self.entry(k, ends),
                pois: self
                    .pois
                    .iter()
                    .map(poi_at_ends)
                    .collect::<Result<_, _>>()?,
            })
        };
        let shifts: Vec<Shift> = self.nuisances.iter().map(shift).collect::<Result<_, _>>()?;
        let mut tables = Vec::with_capacity(self.pois.len());
        for (p, &k) in self.pois.iter().enumerate() {
            let [lo, hi] = interval(k)?;
            self.log_poi(k, [lo, hi], note, log);
            tables.push(self.table(p, [lo, best[k], hi], &shifts, log));
        }
        Ok(tables)
    }

    fn log_poi(&self, k: usize, [lo, hi]: [f64; 2], note: &str, log: &dyn Fn(&str)) {
        let best = self.best.point[k];
        log(&format!(
            "best fit {} = {}  -{} / +{}{note}",
            self.model.names[k],
            g(best, 4),
            g(best - lo, 4),
            g(hi - best, 4)
        ));
    }

    /// The entry of nuisance `k` with its interval, without the POI.
    fn entry(&self, k: usize, [lo, hi]: [f64; 2]) -> Impact {
        let prior = prior_of(&self.model, k);
        let centre = prior.value;
        let name = &self.model.names[k];
        let groups = self.model.groups.iter();
        Impact {
            name: name.clone(),
            fit: [lo, self.best.point[k], hi],
            prefit: if prior.constrained {
                [centre - prior.sigma_lo, centre, centre + prior.sigma_hi]
            } else {
                [centre; 3]
            },
            constrained: prior.constrained,
            prior_kind: prior.kind,
            groups: groups
                .filter(|(_, members)| members.contains(name))
                .map(|(group, _)| group.clone())
                .collect(),
            r: [f64::NAN; 3],
            impact: f64::NAN,
        }
    }

    /// The impacts on POI number `p`, the largest first.
    fn table(&self, p: usize, poi_fit: [f64; 3], shifts: &[Shift], log: &dyn Fn(&str)) -> Impacts {
        let poi = &self.model.names[self.pois[p]];
        let r_hat = poi_fit[1];
        let mut params: Vec<Impact> = shifts
            .iter()
            .map(|shift| {
                let [at_lo, at_hi] = shift.pois[p];
                let (down, up) = (at_lo - r_hat, at_hi - r_hat);
                let name = &shift.entry.name;
                let [lo, best, hi] = shift.entry.fit;
                log(&format!(
                    "  {name:36} theta {best:+.3} [{lo:+.3}, {hi:+.3}]   d{poi} {down:+.4} / {up:+.4}"
                ));
                Impact {
                    r: [at_lo, r_hat, at_hi],
                    impact: up.abs().max(down.abs()),
                    ..shift.entry.clone()
                }
            })
            .collect();
        params.sort_by(|a, b| b.impact.total_cmp(&a.impact)); // stable
        Impacts {
            poi: poi.clone(),
            poi_fit,
            params,
        }
    }
}

fn check_r_min(model: &Model, poi: usize, r_min: f64) -> Result<(), String> {
    let upper = model.bounds[poi].1;
    if r_min.is_nan() || r_min > upper {
        return Err(format!(
            "impacts: invalid r_min {r_min} for {} (upper bound {upper})",
            model.names[poi]
        ));
    }
    Ok(())
}

/// The covariance at the best fit from the exact Hessian ([`exact_hessian`]) of the parameters that are free there:
/// neither constant nor held at a bound by their gradient.
struct ExactBestCurvature {
    /// The free parameters.
    active: Vec<usize>,
    /// The row of every parameter of the model.
    row: Vec<Option<usize>>,
    cov: DMatrix<f64>,
    is_positive_definite: bool,
    hessian_hvps: usize,
}

impl ExactBestCurvature {
    fn build(model: &Model, best: &FitResult) -> Result<Self, String> {
        let (nll, grad) = model.nll_and_grad(&best.point);
        if !nll.is_finite() || grad.iter().any(|g| !g.is_finite()) {
            return Err("impacts: non-finite NLL or gradient at global best fit".into());
        }
        let mut fixed: Vec<usize> = model.constant.clone();
        for k in 0..grad.len() {
            if !fixed.contains(&k) && is_held_at_bound(model, &best.point, &grad, k) {
                fixed.push(k);
            }
        }
        let hessian = exact_hessian(model, &best.point, &fixed);
        if !hessian.is_finite() {
            return Err(
                "impacts: exact Hessian contains non-finite entries at global best fit".into(),
            );
        }
        let factored = hessian.factor()?;
        let mut row = vec![None; model.names.len()];
        for (i, &k) in hessian.free_indices.iter().enumerate() {
            row[k] = Some(i);
        }
        Ok(Self {
            active: hessian.free_indices,
            row,
            cov: factored.covariance(),
            is_positive_definite: factored.is_positive_definite,
            hessian_hvps: hessian.hvps,
        })
    }

    /// The covariance of two parameters of the model, 0 with one that is not free.
    fn covariance(&self, a: usize, b: usize) -> f64 {
        match (self.row[a], self.row[b]) {
            (Some(a), Some(b)) => self.cov[(a, b)],
            _ => 0.0,
        }
    }

    /// The variance of a parameter if Newton steps can use it.
    fn newton_variance(&self, k: usize) -> Option<f64> {
        let variance = self.covariance(k, k);
        let usable = self.is_positive_definite && variance.is_finite() && variance > 1e-30;
        usable.then_some(variance)
    }

    /// `base` with parameter `k` moved to `value` and the others following it linearly, inside their bounds:
    /// theta + Cov(., theta_k) / Var(theta_k) (value - theta_k).
    fn shifted(&self, model: &Model, base: &[f64], k: usize, value: f64) -> Vec<f64> {
        let mut point = base.to_vec();
        point[k] = value;
        let shift = value - base[k];
        let variance = self.covariance(k, k);
        if variance > 0.0 && variance.is_finite() && shift != 0.0 {
            let scale = shift / variance;
            for &j in self.active.iter().filter(|&&j| j != k) {
                let (lo, hi) = model.bounds[j];
                point[j] = (base[j] + scale * self.covariance(j, k)).clamp(lo, hi);
            }
        }
        point
    }
}

/// Whether parameter `k` sits on a bound with the gradient pointing out of it.
fn is_held_at_bound(model: &Model, point: &[f64], grad: &[f64], k: usize) -> bool {
    let (lo, hi) = model.bounds[k];
    (point[k] <= lo + 1e-12 && grad[k] > 0.0) || (point[k] >= hi - 1e-12 && grad[k] < 0.0)
}

/// A point with its NLL and gradient, all finite.
#[derive(Clone)]
struct Evaluated {
    point: Vec<f64>,
    nll: f64,
    grad: Vec<f64>,
}

/// Profile likelihoods by Newton steps with the exact Hessian at the best fit, handing over to L-BFGS-B and [`Scan`]
/// where these do not converge cleanly (bounds, kinks).
struct NewtonProfile<'a> {
    model: &'a Model,
    best: &'a FitResult,
    metric: Option<&'a Metric>,
    curvature: ExactBestCurvature,
}

impl NewtonProfile<'_> {
    fn evaluate(&self, point: Vec<f64>, stats: &mut LinearImpactStats) -> Evaluated {
        let (nll, grad) = self.model.nll_and_grad(&point);
        stats.newton_evals += 1;
        Evaluated { point, nll, grad }
    }

    /// The parameters that a fit with `k` held may move.
    fn free_but(&self, k: usize) -> impl Iterator<Item = usize> + '_ {
        let constant = &self.model.constant;
        (0..self.model.names.len()).filter(move |j| *j != k && !constant.contains(j))
    }

    /// The largest component of the gradient projected on the bounds, with `k` held.
    fn projected_gradient(&self, k: usize, at: &Evaluated) -> f64 {
        let component = |j: usize| {
            let (lo, hi) = self.model.bounds[j];
            ((at.point[j] - at.grad[j]).clamp(lo, hi) - at.point[j]).abs()
        };
        self.free_but(k).map(component).fold(0.0, f64::max)
    }

    /// Whether a parameter that was on its bound at the best fit wants to leave it.
    fn leaves_bound(&self, k: usize, at: &Evaluated, tolerance: f64) -> bool {
        self.free_but(k).any(|j| {
            self.curvature.row[j].is_none()
                && !is_held_at_bound(self.model, &at.point, &at.grad, j)
                && at.grad[j].abs() > tolerance
        })
    }

    /// The conditional fit with parameter `k` at `value`: Newton steps from `start`, or L-BFGS-B if they fail.
    fn conditional(
        &self,
        k: usize,
        value: f64,
        start: &[f64],
        stats: &mut LinearImpactStats,
    ) -> Result<Evaluated, String> {
        let mut start = start.to_vec();
        start[k] = value;
        for j in self.free_but(k) {
            let (lo, hi) = self.model.bounds[j];
            start[j] = start[j].clamp(lo, hi);
        }
        let mut lowest: Option<Evaluated> = None;
        if let Some(fit) = self.newton_steps(k, start, &mut lowest, stats) {
            return Ok(fit);
        }
        stats.fallback_fits += 1;
        let fixed = [(self.model.names[k].clone(), value)];
        let mut minimize_from = |start: &[f64]| -> Result<MinimizeResult, String> {
            let res = minimize(self.model, &fixed, Some(start), self.metric)?;
            stats.fallback_evals += res.evaluations;
            Ok(res)
        };
        let best = &self.best.point;
        let mut res = minimize_from(lowest.as_ref().map_or(best, |l| &l.point))?;
        if !res.converged || !res.nll.is_finite() {
            res = lower(res, minimize_from(best)?);
        }
        Ok(self.evaluate(res.point, stats))
    }

    /// Sherman-Morrison Newton steps with `k` held (H_-k^-1 = C_-k,-k - C_-k,k C_k,-k / C_kk). `None` if they do not
    /// contract cleanly; `lowest` is then the lowest point seen, if any was finite.
    fn newton_steps(
        &self,
        k: usize,
        start: Vec<f64>,
        lowest: &mut Option<Evaluated>,
        stats: &mut LinearImpactStats,
    ) -> Option<Evaluated> {
        self.curvature.newton_variance(k)?;
        let is_finite =
            |at: &Evaluated| at.nll.is_finite() && at.grad.iter().all(|v| v.is_finite());
        let mut now = Some(self.evaluate(start, stats)).filter(is_finite)?;
        let mut lowest_nll = now.nll;
        *lowest = Some(now.clone());
        if self.leaves_bound(k, &now, 1e-8) {
            return None;
        }
        let mut size = self.projected_gradient(k, &now);
        let mut iteration = 0;
        while size > 1e-9 {
            if iteration == 6 {
                return None;
            }
            let (step, slope) = self.newton_step(k, &now);
            if (0.0..=1e-10).contains(&(-0.5 * slope)) && size <= 1e-6 {
                break;
            }
            let bounds = &self.model.bounds;
            let leaves = |&(j, by): &(usize, f64)| {
                let moved = now.point[j] + by;
                moved < bounds[j].0 - 1e-15 || moved > bounds[j].1 + 1e-15
            };
            if !slope.is_finite() || slope >= 0.0 || step.iter().any(leaves) {
                return None;
            }
            // the full step, or half of it
            let trial = |scale: f64| {
                let mut point = now.point.clone();
                for &(j, by) in &step {
                    point[j] = (now.point[j] + scale * by).clamp(bounds[j].0, bounds[j].1);
                }
                let next = Some(self.evaluate(point, stats)).filter(is_finite)?;
                if next.nll > now.nll + 1e-12 * now.nll.abs().max(1.0) {
                    return None;
                }
                let next_size = self.projected_gradient(k, &next);
                let improves = next.nll < now.nll || next_size < size || next_size <= 1e-9;
                improves.then_some((next, next_size))
            };
            let (next, next_size) = [1.0, 0.5].into_iter().find_map(trial)?;
            if next.nll < lowest_nll {
                lowest_nll = next.nll;
                *lowest = Some(next.clone());
            }
            // the curvature has changed, for example across a kink of the morphing
            if next_size > 1e-9 && iteration >= 2 && next_size > 0.65 * size {
                return None;
            }
            (now, size) = (next, next_size);
            iteration += 1;
        }
        (!self.leaves_bound(k, &now, 1e-7)).then_some(now)
    }

    /// The Newton step with `k` held, as (parameter, change), and the slope of the NLL along it.
    fn newton_step(&self, k: usize, at: &Evaluated) -> (Vec<(usize, f64)>, f64) {
        let ExactBestCurvature { active, cov, .. } = &self.curvature;
        let held = |j: usize| if j == k { 0.0 } else { at.grad[j] };
        let grad = DVector::from_iterator(active.len(), active.iter().map(|&j| held(j)));
        let unconstrained = cov * grad;
        let mut step = Vec::with_capacity(active.len());
        let mut slope = 0.0;
        if let Some(row) = self.curvature.row[k] {
            let along_k = unconstrained[row] / cov[(row, row)];
            for (i, &j) in active.iter().enumerate().filter(|(i, _)| *i != row) {
                let by = -(unconstrained[i] - along_k * cov[(i, row)]);
                slope += at.grad[j] * by;
                step.push((j, by));
            }
        }
        (step, slope)
    }

    /// Where the profile NLL of parameter `k` has risen by 0.5 on one side (`direction` -1 or +1), or its bound if
    /// that is reached first, and the conditional fit there.
    fn crossing(
        &self,
        k: usize,
        direction: f64,
        stats: &mut LinearImpactStats,
    ) -> Result<(f64, Vec<f64>), String> {
        let side = Side::new(self.model.bounds[k], direction);
        if side.is_at_bound(self.best.point[k]) {
            return Ok((side.bound, self.best.point.clone()));
        }
        if let Some(crossing) = self.newton_crossing(k, &side, stats)? {
            return Ok(crossing);
        }
        stats.fallback_fits += 1;
        let variance = self.curvature.covariance(k, k);
        let step = if variance.is_finite() && variance > 0.0 {
            variance.sqrt()
        } else {
            usable_error(self.best, &self.model.names[k]).unwrap_or(1.0)
        };
        let mut scan = Scan::new(self.model, k, self.best, self.metric);
        let value = scan.crossing(direction, step, CROSSING_LEVEL)?;
        let res = scan.at(value)?;
        stats.fallback_evals += res.evaluations + scan.solutions.len();
        Ok((value, res.point))
    }

    /// The crossing by safeguarded Newton steps: the slope of the profile NLL is the gradient's component `k`
    /// (envelope theorem). `None` if they do not reach it.
    fn newton_crossing(
        &self,
        k: usize,
        side: &Side,
        stats: &mut LinearImpactStats,
    ) -> Result<Option<(f64, Vec<f64>)>, String> {
        let Some(variance) = self.curvature.newton_variance(k) else {
            return Ok(None);
        };
        let sigma = variance.sqrt();
        let (lo, hi) = self.model.bounds[k];
        let direction = side.direction;
        let x0 = self.best.point[k];
        let distance = |x: f64| (x - x0).abs();
        let mut x = (x0 + direction * sigma).clamp(lo, hi);
        let mut start = self.curvature.shifted(self.model, &self.best.point, k, x);
        // the closest values known below and above the level, with the NLL relative to it
        let mut below = (x0, -CROSSING_LEVEL);
        let mut above: Option<(f64, f64)> = None;
        for _ in 0..7 {
            let fit = self.conditional(k, x, &start, stats)?;
            let slope = fit.grad[k];
            if !fit.nll.is_finite() || !slope.is_finite() {
                break;
            }
            let excess = fit.nll - self.best.nll - CROSSING_LEVEL;
            let remaining = if slope.abs() > 1e-12 {
                (excess / slope).abs()
            } else {
                f64::INFINITY
            };
            if (side.is_at_bound(x) && excess <= 1e-7)
                || excess.abs() <= 1e-7
                || remaining <= 1e-7 * sigma.max(1e-6)
            {
                return Ok(Some((x, fit.point)));
            }
            if excess < 0.0 {
                if distance(x) >= distance(below.0) {
                    below = (x, excess);
                }
            } else if above.is_none_or(|(known, _)| distance(x) <= distance(known)) {
                above = Some((x, excess));
            }
            let newton = (direction * slope > 1e-12).then(|| x - excess / slope);
            let next = match (above, newton) {
                (Some(above), _) => next_in_bracket(below, above, newton),
                (None, Some(newton)) => {
                    let step = (newton - x).clamp(-3.0 * sigma, 3.0 * sigma);
                    let next = (x + step).clamp(lo, hi);
                    if direction * (next - x0) <= 0.0 {
                        (x + direction * sigma).clamp(lo, hi)
                    } else {
                        next
                    }
                }
                (None, None) => break,
            };
            if (next - x).abs() <= 1e-14 * x.abs().max(1.0) {
                return Ok((excess.abs() <= 1e-5).then_some((x, fit.point)));
            }
            start = self.curvature.shifted(self.model, &fit.point, k, next);
            x = next;
        }
        Ok(None)
    }
}

/// The rise of the NLL at the ends of a 68% interval.
const CROSSING_LEVEL: f64 = 0.5;

/// One side of a parameter's best fit.
struct Side {
    /// -1 or +1.
    direction: f64,
    /// The parameter's bound on this side.
    bound: f64,
}

impl Side {
    fn new((lo, hi): (f64, f64), direction: f64) -> Self {
        Side {
            direction,
            bound: if direction < 0.0 { lo } else { hi },
        }
    }

    fn is_at_bound(&self, x: f64) -> bool {
        let reached = if self.direction < 0.0 {
            x <= self.bound + 1e-12
        } else {
            x >= self.bound - 1e-12
        };
        self.bound.is_finite() && reached
    }
}

/// The next value to try between two (value, NLL - level) on either side of the level: Newton's if it is inside, else
/// the secant's, else the middle.
fn next_in_bracket(below: (f64, f64), above: (f64, f64), newton: Option<f64>) -> f64 {
    let (lo, hi) = (below.0.min(above.0), below.0.max(above.0));
    let margin = 1e-12 * (hi - lo);
    let is_inside = |x: &f64| *x > lo + margin && *x < hi - margin;
    let middle = 0.5 * (below.0 + above.0);
    let rise = above.1 - below.1;
    let secant = || {
        let secant = below.0 - below.1 * (above.0 - below.0) / rise;
        (rise.abs() > 1e-14).then_some(secant).filter(is_inside)
    };
    newton.filter(is_inside).or_else(secant).unwrap_or(middle)
}

/// Compute one-solve exact linearized nuisance impacts from a single exact analytic Hessian
/// factorization at the global best fit (zero finite-difference noise, zero conditional refits).
pub fn impacts_linear_exact(
    model: &Model,
    poi_name: &str,
    r_min: Option<f64>,
    nuisances: &[String],
    expect_signal: Option<f64>,
    log: &dyn Fn(&str),
) -> Result<Impacts, String> {
    impacts_for_poi(
        model,
        poi_name,
        r_min,
        nuisances,
        expect_signal,
        ImpactApprox::LinearExact,
        log,
    )
}

/// Compute nuisance impacts using ONE exact analytic Hessian factorization at the global best fit
/// plus exact-Hessian Sherman–Morrison Newton refinement and exact-gradient 1D profile-crossing
/// Newton updates (with automatic L-BFGS-B fallback on kinks/bounds), returning both the impacts
/// table and evaluation diagnostics (`Wave 5 §2`).
pub fn impacts_linear_newton(
    model: &Model,
    poi_name: &str,
    r_min: Option<f64>,
    nuisances: &[String],
    expect_signal: Option<f64>,
    log: &dyn Fn(&str),
) -> Result<LinearImpactsResult, String> {
    let poi = [poi_name.to_string()];
    let approx = ImpactApprox::LinearNewton;
    let study = Study::new(model, &poi, r_min, nuisances, expect_signal, approx, log)?;
    let (impacts, stats) = study.linear_newton(log)?;
    let impacts = only(impacts, poi_name)?;
    Ok(LinearImpactsResult { impacts, stats })
}

/// Compute nuisance impacts for ANY named POI (`poi_name`) using the selected [`ImpactApprox`]
/// (`Profile`, `Hesse`, `Robust`, `LinearExact`, or `LinearNewton`) (`INF-17`, `Wave 5 §2`).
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
    let poi = [poi_name.to_string()];
    let study = Study::new(model, &poi, r_min, nuisances, expect_signal, approx, log)?;
    only(study.run(approx, log)?, poi_name)
}

/// The table of a study with a single POI.
fn only(mut impacts: Vec<Impacts>, poi: &str) -> Result<Impacts, String> {
    impacts
        .pop()
        .ok_or_else(|| format!("impacts: internal error missing result for POI '{poi}'"))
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
    let mut pois: Vec<String> = Vec::with_capacity(poi_names.len());
    if poi_names.is_empty() {
        pois.extend(model.pois.iter().map(|&k| model.names[k].clone()));
        if pois.is_empty() {
            pois.push(model.poi.clone());
        }
    }
    for poi in poi_names {
        if !pois.contains(poi) {
            pois.push(poi.clone());
        }
    }
    let study = Study::new(model, &pois, None, nuisances, expect_signal, approx, log)?;
    let pois = study.run(approx, log)?;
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
    let k = model
        .index(&poi)
        .ok_or_else(|| format!("impacts: unknown POI '{poi}'"))?;
    check_r_min(model, k, r_min)?;
    impacts_for_poi(
        model,
        &poi,
        (r_min != 0.0).then_some(r_min),
        nuisances,
        expect_signal,
        ImpactApprox::Profile,
        log,
    )
}
