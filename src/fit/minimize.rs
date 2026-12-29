//! Minimization without errors, for the many conditional fits of scans and limits.

use nalgebra::DMatrix;

use super::descent::Descent;
use super::problem::{FreeNll, Held};
use super::stationary::held_at_bound;
use super::{fit, FitResult, Metric};
use crate::error::{EngineError, EngineResult};
use crate::lbfgs;
use crate::model::Model;

/// Outcome of a covariance-free NLL minimization ([`minimize`]).
#[derive(Debug, Clone)]
pub struct MinimizeResult {
    /// Every parameter of the model at the minimum, fixed ones included (`Model::names` order).
    pub point: Vec<f64>,
    /// The NLL at `point`.
    pub nll: f64,
    /// Number of objective/gradient evaluations performed by the minimizer.
    pub evaluations: usize,
    /// Whether the minimizer converged cleanly to a finite stationary or boundary-optimal point.
    pub converged: bool,
    /// Model parameter indices (`Model::names`) held at an active box bound by their gradient.
    pub at_bound: Vec<usize>,
    /// Conditions at the minimum that make Hessian-based errors unreliable (`Model::warnings`).
    pub warnings: Vec<String>,
}

impl MinimizeResult {
    /// Convert this covariance-free minimum into a lightweight [`FitResult`] without computing
    /// a finite-difference Hessian, eigendecomposition, or covariance matrix.
    pub fn to_fit_result(&self, model: &Model, fixed: &[(String, f64)]) -> FitResult {
        let free = Held::new(model, fixed).map_or_else(|_| Vec::new(), |held| held.free);
        let name = |&k: &usize| model.names.get(k).cloned();
        let at_bound: Vec<String> = self.at_bound.iter().filter_map(name).collect();
        let mut message = if self.converged {
            "converged".to_string()
        } else if !self.nll.is_finite() {
            "NLL is not finite".to_string()
        } else {
            "did not converge".to_string()
        };
        if !at_bound.is_empty() {
            message += &format!(" ({} at a bound)", at_bound.join(", "));
        }
        let value = |&k: &usize| self.point.get(k).copied().unwrap_or(f64::NAN);
        FitResult {
            names: free.iter().filter_map(name).collect(),
            values: free.iter().map(value).collect(),
            errors: vec![f64::NAN; free.len()],
            nll: self.nll,
            edm: if self.converged { 0.0 } else { f64::INFINITY },
            converged: self.converged,
            message,
            warnings: self.warnings.clone(),
            point: self.point.clone(),
            at_bound,
            ..FitResult::empty()
        }
    }

    /// Inspect finiteness and convergence of this minimization outcome, returning a typed
    /// [`EngineError`] (`NonFinite` or `NonConvergence`) directly (`ARCH-04`).
    pub fn check_status(&self) -> EngineResult<()> {
        if !self.nll.is_finite() || self.point.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::non_finite("minimize", "NLL is not finite"));
        }
        if !self.converged {
            return Err(EngineError::non_convergence("minimize", "did not converge"));
        }
        Ok(())
    }
}

/// Minimize the NLL of `model` over all non-fixed parameters without computing a final Hessian,
/// eigendecomposition, or covariance matrix (`PERF-01`, `PERF-02`).
///
/// When `metric` supplies a cached curvature Hessian covering the free parameters:
/// - If `start` differs from `fixed` on any fixed parameter, tries a first-order tangent warm start
///   (accepted only if its value-only NLL is finite and strictly lower than the raw start).
/// - Runs Hessian-preconditioned active-set L-BFGS-B (`lbfgs::minimize_preconditioned`) with
///   default tight tolerances (`ftol = 1e-15`, `gtol = 1e-9`).
/// - Refreshes the local Hessian via exact HVP and/or falls back to full [`fit`] if the
///   preconditioned attempt does not converge cleanly, guaranteeing `minimize` never returns a
///   worse solution than `fit`.
pub fn minimize(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    metric: Option<&Metric>,
) -> Result<MinimizeResult, String> {
    minimize_typed(model, fixed, start, metric).map_err(String::from)
}

/// Strict typed minimization returning [`EngineError::NonFinite`] or
/// [`EngineError::NonConvergence`] whenever [`minimize_typed`] does not converge to a finite point.
pub fn minimize_checked_typed(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    metric: Option<&Metric>,
) -> EngineResult<MinimizeResult> {
    let result = minimize_typed(model, fixed, start, metric)?;
    result.check_status()?;
    Ok(result)
}

/// Typed variant of [`minimize`] returning [`EngineError::InvalidArgument`] on bad inputs (`ARCH-04`).
pub fn minimize_typed(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    metric: Option<&Metric>,
) -> EngineResult<MinimizeResult> {
    let problem = Held::new(model, fixed)?;
    let active = problem.model.as_ref();
    let mut full = problem.start(start, "minimize")?;
    for &(k, value) in &problem.held {
        full[k] = value;
    }
    if problem.free.is_empty() {
        let nll = active.nll(&full);
        return Ok(MinimizeResult {
            warnings: active.warnings(&full),
            point: full,
            nll,
            evaluations: 1,
            converged: nll.is_finite(),
            at_bound: Vec::new(),
        });
    }

    let mut nll = FreeNll::new(active, &full, &problem.free);
    let mut x0 = nll.clamped(nll.free_part(&full));
    let predicted = start.zip(metric).and_then(|(start, metric)| {
        metric.predict_warm_start(start, &problem.held, &problem.free, &nll.bounds)
    });
    if let Some(predicted) = predicted {
        let predicted = nll.free_part(&predicted);
        let (at_start, at_predicted) = (nll.value(&x0), nll.value(&predicted));
        if at_predicted.is_finite() && (at_predicted < at_start || !at_start.is_finite()) {
            x0 = predicted;
        }
    }
    let (x0, _) = nll.finite_start(x0, &[1.0, 0.5, 2.0, 10.0, 0.1], FreeNll::value);

    let mut end = match metric.and_then(|metric| metric.sub_hessian(&problem.free)) {
        Some(hessian) => descend_with_metric(&mut nll, &x0, &hessian, fixed),
        None => nll.descend(&x0, &lbfgs::Options::default(), 0.0),
    };
    let mut point = nll.expand(&end.x).to_vec();
    if !end.is_stationary {
        // Newton steps from there, so that the result is never worse than that of `fit`
        if let Ok(fitted) = fit(model, fixed, Some(&point), &crate::quiet) {
            let is_better = !end.value.is_finite() || fitted.nll <= end.value + 1e-12;
            if fitted.nll.is_finite() && is_better {
                point = fitted.point;
                end.x = nll.free_part(&point);
                end.value = fitted.nll;
                end.gradient = nll.value_and_gradient(&end.x).1;
                end.is_stationary = fitted.converged;
            }
        }
    }
    let held = held_at_bound(&end.x, &end.gradient, &nll.bounds);
    let on_bound = problem.free.iter().zip(held).filter(|(_, held)| *held);
    Ok(MinimizeResult {
        warnings: active.warnings(&point),
        point,
        nll: end.value,
        evaluations: end.evaluations,
        converged: end.is_stationary,
        at_bound: on_bound.map(|(&k, _)| k).collect(),
    })
}

/// L-BFGS-B with a cached Hessian, and if that does not end on a minimum once more with the Hessian there.
fn descend_with_metric(
    nll: &mut FreeNll,
    x0: &[f64],
    hessian: &DMatrix<f64>,
    fixed: &[(String, f64)],
) -> Descent {
    let mut first = nll.descend_with_hessian(x0, hessian);
    if first.is_stationary || !first.value.is_finite() {
        return first;
    }
    let point = nll.expand(&first.x).to_vec();
    let Some(local) = Metric::from_model(nll.model, &point, fixed) else {
        return first;
    };
    if nll.is_stationary(local.hessian(), &first.x, &first.gradient, first.value) {
        first.is_stationary = true;
        return first;
    }
    let second = nll.descend_with_hessian(&first.x, local.hessian());
    Descent {
        evaluations: first.evaluations + second.evaluations,
        ..if second.value <= first.value {
            second
        } else {
            first
        }
    }
}
