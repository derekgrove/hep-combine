//! Maximum-likelihood fit of a `Model`: minimise the NLL over the free parameters, then the Hessian for errors.
//!
//! Steps, each reported:
//!   1. L-BFGS-B with the analytic gradient, from the initial values;
//!   2. Newton steps with the Hessian (finite differences of the analytic gradient) until the estimated distance
//!      to the minimum (EDM = g^T H^-1 g / 2) is below the tolerance;
//!   3. errors from the inverse Hessian; the Hessian's eigenvalues are kept, since a near-zero eigenvalue is a
//!      direction the data cannot constrain, and its eigenvector says which parameters make it up.
//!
//! Bounds: a parameter on its bound whose gradient points outwards is held there during the Newton steps (as in
//! L-BFGS-B's active set), and the Hessian is taken with one-sided differences next to a bound (the likelihood may
//! not exist beyond it, e.g. a negative signal strength). Such a parameter is named in the message and in
//! `at_bound`; its error is the Hessian's, as Hesse gives it. (Minuit, whose parameters with a range go through a
//! sine, gives a parameter at a limit no variance and no correlation: `diagnostics::full_covariance` is that
//! covariance, from which the yields' uncertainties are taken.)

use std::time::Instant;

use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::lbfgs;
use crate::model::{KinkKind, KinkSite, Model};
use crate::pyfmt::g;

mod covariance;
mod descent;
mod finite_difference;
mod metric;
mod minimize;
mod newton;
pub(crate) mod problem;
mod rng;
mod starts;
mod stationary;

pub use covariance::{hesse, hesse_typed, Covariance};
pub use finite_difference::{hessian, hessian_fg, ValueGradFn};
pub use metric::Metric;
pub use minimize::{minimize, minimize_checked_typed, minimize_typed, MinimizeResult};
pub use rng::Rng;
pub use starts::{find_minima, find_minima_from, random_starts};

use newton::{Goal, NewtonEnd};
use problem::{FreeNll, Held};

/// Method used to compute the reported Hessian and covariance matrix in [`FitResult`] (`PROP-03`).
///
/// Reported covariances always use straddling finite differences ([`HessianMethod::FdStraddle`])
/// so uncertainties stay well-behaved across non-smooth likelihood kinks (e.g. bifurcated Gaussian
/// `param` constraints); exact forward-over-reverse Hessians ([`HessianMethod::Exact`]) are
/// one-sided at kinks and are only used internally for Newton search directions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub enum HessianMethod {
    /// Straddling finite differences of the analytic gradient (`hessian_fg`).
    #[default]
    FdStraddle,
    /// Exact forward-over-reverse analytic Hessian (`krylov::exact_hessian`).
    Exact,
}

/// Where a fit ended.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct FitResult {
    /// The free parameters' names.
    pub names: Vec<String>,
    /// Best-fit value of each free parameter.
    pub values: Vec<f64>,
    /// Its error: the square root of the covariance's diagonal.
    pub errors: Vec<f64>,
    /// The inverse Hessian (NaN if the Hessian is singular).
    pub covariance: DMatrix<f64>,
    /// The NLL at the minimum (without the constant n log n terms).
    pub nll: f64,
    /// Estimated distance to the minimum, g^T H^-1 g / 2.
    pub edm: f64,
    /// EDM below the tolerance and a positive-definite Hessian.
    pub converged: bool,
    /// `converged`, or why not.
    pub message: String,
    /// Wall time of the fit.
    pub seconds: f64,
    /// The Hessian's eigenvalues, ascending.
    pub eigenvalues: Vec<f64>,
    /// Its eigenvectors, as columns, in the order of `eigenvalues`.
    pub eigenvectors: DMatrix<f64>,
    /// Conditions at the minimum that make the errors unreliable (`Model::warnings` + kink warnings).
    pub warnings: Vec<String>,
    /// Every parameter of the model at the result, fixed ones included (in the order of `Model::names`).
    pub point: Vec<f64>,
    /// The free parameters that ended on a bound, held there by their gradient.
    pub at_bound: Vec<String>,
    /// Method used to compute `covariance` and `errors` (always [`HessianMethod::FdStraddle`]
    /// for reported binned covariances).
    pub hessian_method: HessianMethod,
    /// Non-smooth likelihood kink sites detected within `1e-5` of `point` (`PROP-03`).
    pub kink_sites: Vec<KinkSite>,
}

/// A distinct minimum found by `find_minima`: the best fit that reached it, and how many starts did.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Minimum {
    /// The fit, among those that reached this minimum, that came first.
    pub result: FitResult,
    /// How many starting points reached it.
    pub starts: usize,
}

impl FitResult {
    /// Internal test helper constructing an empty `FitResult` placeholder without struct-literal
    /// syntax (since `FitResult` is `#[non_exhaustive]`).
    #[doc(hidden)]
    pub fn empty() -> Self {
        Self {
            names: Vec::new(),
            values: Vec::new(),
            errors: Vec::new(),
            covariance: DMatrix::zeros(0, 0),
            nll: 0.0,
            edm: 0.0,
            converged: false,
            message: String::new(),
            seconds: 0.0,
            eigenvalues: Vec::new(),
            eigenvectors: DMatrix::zeros(0, 0),
            warnings: Vec::new(),
            point: Vec::new(),
            at_bound: Vec::new(),
            hessian_method: HessianMethod::FdStraddle,
            kink_sites: Vec::new(),
        }
    }

    /// The error of a parameter, if it was free in the fit.
    pub(crate) fn error_of(&self, name: &str) -> Option<f64> {
        let k = self.names.iter().position(|n| n == name)?;
        self.errors.get(k).copied()
    }

    /// One line per parameter: name, value and error; with `top`, only the `top` largest values by size.
    pub fn table(&self, top: Option<usize>) -> String {
        let mut order: Vec<usize> = (0..self.names.len()).collect();
        if top.is_some() {
            order.sort_by(|&a, &b| self.values[b].abs().total_cmp(&self.values[a].abs()));
        }
        let rows: Vec<String> = order
            .iter()
            .map(|&i| {
                format!(
                    "{:40} {:+10.4} ± {:.4}",
                    self.names[i], self.values[i], self.errors[i]
                )
            })
            .collect();
        rows[..top.unwrap_or(rows.len()).min(rows.len())].join("\n")
    }

    /// The `n` least-constrained directions: eigenvalue, and the `show` parameters with the largest weights. Each
    /// eigenvector's sign is chosen so its largest weight is positive.
    pub fn weakest_directions(&self, n: usize, show: usize) -> String {
        let mut out = Vec::new();
        for j in 0..n.min(self.eigenvalues.len()) {
            let v: Vec<f64> = self.eigenvectors.column(j).iter().copied().collect();
            let mut order: Vec<usize> = (0..v.len()).collect();
            order.sort_by(|&a, &b| v[b].abs().total_cmp(&v[a].abs()));
            let sign = if v[order[0]] < 0.0 { -1.0 } else { 1.0 };
            let parts: Vec<String> = order
                .iter()
                .take(show)
                .map(|&i| format!("{:+.2} {}", sign * v[i], self.names[i]))
                .collect();
            out.push(format!(
                "eigenvalue {}: {}",
                g(self.eigenvalues[j], 3),
                parts.join(", ")
            ));
        }
        out.join("\n")
    }

    /// Inspect convergence, finiteness, and Hessian positive-definiteness of this fit outcome,
    /// returning a typed [`EngineError`] (`NonFinite`, `SingularHessian`, or `NonConvergence`)
    /// without matching error-message substrings (`ARCH-04`).
    pub fn check_status(&self) -> EngineResult<()> {
        if !self.nll.is_finite() || self.values.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::non_finite("fit", self.message.clone()));
        }
        if !self.converged {
            let hessian_bad = !self.names.is_empty()
                && (self.covariance.iter().any(|v| !v.is_finite())
                    || self.errors.iter().any(|e| !e.is_finite()));
            if hessian_bad {
                return Err(EngineError::singular_hessian("fit", self.message.clone()));
            }
            return Err(EngineError::non_convergence("fit", self.message.clone()));
        }
        Ok(())
    }
}

/// Fit `model` with the parameters in `fixed` held at their values, from `start` (a full parameter vector; the
/// model's initial values if `None`). Every step is reported through `log`.
pub fn fit(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    log: &dyn Fn(&str),
) -> EngineResult<FitResult> {
    fit_with(model, fixed, start, 1e-6, 50, log)
}

/// Strict typed variant of [`fit`] that also converts non-finite NLL, singular Hessian, or
/// non-convergence into [`EngineError::NonFinite`], [`EngineError::SingularHessian`], or
/// [`EngineError::NonConvergence`] (`ARCH-04`).
pub fn fit_checked_typed(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    log: &dyn Fn(&str),
) -> EngineResult<FitResult> {
    let result = fit(model, fixed, start, log)?;
    result.check_status()?;
    Ok(result)
}

/// `fit` with its EDM tolerance and the most Newton steps it takes.
pub fn fit_with(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    tolerance: f64,
    max_newton: usize,
    log: &dyn Fn(&str),
) -> EngineResult<FitResult> {
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(EngineError::invalid_argument(
            "fit",
            format!("EDM tolerance must be finite and > 0, got {tolerance}"),
        ));
    }
    let t0 = Instant::now();
    let problem = Held::new(model, fixed)?;
    let model = problem.model.as_ref();
    let mut full = problem.start(start, "fit")?;
    for &(k, value) in &problem.held {
        full[k] = value;
    }
    let held = problem.held.iter();
    let held: Vec<String> = held
        .map(|&(k, value)| format!("{}={}", model.names[k], g(value, 6)))
        .collect();
    log(&format!(
        "fit: {} free parameters, {} fixed ({})",
        problem.free.len(),
        held.len(),
        held.join(", ")
    ));
    let mut nll = FreeNll::new(model, &full, &problem.free);
    if problem.free.is_empty() {
        let nll = nll.value_and_gradient(&[]).0;
        let converged = nll.is_finite();
        let message = if converged {
            "converged (no free parameters)"
        } else {
            "NLL is not finite"
        };
        let (kink_sites, warnings) = kinks_and_warnings(model, &full, &[]);
        return Ok(FitResult {
            nll,
            converged,
            message: message.into(),
            seconds: t0.elapsed().as_secs_f64(),
            warnings,
            point: full,
            kink_sites,
            ..FitResult::empty()
        });
    }

    let x0 = nll.clamped(nll.free_part(&full));
    let start = nll.finite_start(x0, &[], |nll, x| nll.value_and_gradient(x).0);
    let mut end = find_minimum(&mut nll, start, tolerance, max_newton, log);
    nll.finish(&mut end);
    log(&format!(
        "  Newton: {} step(s), EDM {}",
        end.steps,
        g(end.edm, 3)
    ));

    let n = problem.free.len();
    let covariance = Covariance::at(
        &mut nll,
        problem.free_names(),
        &end.x,
        end.value,
        &end.gradient,
        end.hessian.take().unwrap_or_else(|| DMatrix::zeros(n, n)),
    );
    let smallest = covariance.eigenvalues[0];
    let converged = end.is_minimum(tolerance) && covariance.positive_definite;
    let mut message = if converged {
        "converged".to_string()
    } else if !end.value.is_finite() {
        "NLL is not finite".to_string()
    } else if !covariance.positive_definite {
        "Hessian not positive definite".to_string()
    } else {
        "EDM above tolerance".to_string()
    };
    if !covariance.at_bound.is_empty() {
        message += &format!(" ({} at a bound)", covariance.at_bound.join(", "));
    }
    let seconds = t0.elapsed().as_secs_f64();
    log(&format!(
        "  {message}; NLL {:.6}; smallest Hessian eigenvalue {}; {seconds:.1} s",
        end.value,
        g(smallest, 3)
    ));
    let point = nll.expand(&end.x).to_vec();
    let (kink_sites, warnings) = kinks_and_warnings(model, &point, &problem.free);
    for warning in &warnings {
        log(&format!("  WARNING: {warning}"));
    }
    if !warnings.is_empty() && !converged && smallest <= 0.0 {
        message += " (at a likelihood kink, see warnings)";
    }
    Ok(FitResult {
        names: covariance.names,
        values: end.x,
        errors: covariance.errors,
        covariance: covariance.covariance,
        nll: end.value,
        edm: end.edm,
        converged,
        message,
        seconds,
        eigenvalues: covariance.eigenvalues,
        eigenvectors: covariance.eigenvectors,
        warnings,
        point,
        at_bound: covariance.at_bound,
        hessian_method: HessianMethod::FdStraddle,
        kink_sites,
    })
}

/// Descend from `x0`, where the NLL is `at_start`, to a minimum: roughly by L-BFGS-B and then by Newton steps with exact Hessians, which is the
/// fastest way for some ten to some hundred parameters, or else (and if that fails) by L-BFGS-B as far as it gets and
/// Newton steps with finite differences (`PROP-01`). With fewer parameters L-BFGS-B alone is as good as Newton steps
/// and cheaper than a Hessian; with more a dense Hessian is expensive.
fn find_minimum(
    nll: &mut FreeNll,
    (x0, at_start): (Vec<f64>, f64),
    tolerance: f64,
    max_steps: usize,
    log: &dyn Fn(&str),
) -> NewtonEnd {
    let goal = Goal {
        tolerance,
        max_steps,
        polish: false,
    };
    let full_descent = lbfgs::Options::default();
    if max_steps < 5 || !(8..=400).contains(&x0.len()) {
        let end = nll.descend(&x0, &full_descent, 0.0);
        log(&format!(
            "  L-BFGS-B: {} iterations, NLL {:.6}, {}",
            end.iterations, end.value, end.message
        ));
        return nll.newton(end.x, goal, log);
    }

    let rough_descent = lbfgs::Options {
        ftol: 1e-7,
        max_iterations: 30,
        ..full_descent
    };
    let offsets = [nll.model.saturated_nll_offset(), at_start, 0.0];
    let offset = offsets.into_iter().find(|v| v.is_finite());
    let offset = offset.unwrap_or_default();
    let end = nll.descend(&x0, &rough_descent, offset);
    log(&format!(
        "  L-BFGS-B (phase 1): {} iterations, NLL {:.6}, {}",
        end.iterations,
        end.value + offset,
        end.message
    ));
    let polish = Goal {
        polish: true,
        ..goal
    };
    let mut first = nll.newton(end.x, polish, log);
    if first.is_minimum(tolerance) {
        nll.finish(&mut first);
        if first.is_minimum(tolerance) {
            return first;
        }
    }

    // from the best point so far
    let (start, at_start) = if first.value <= at_start {
        (first.x, first.value)
    } else {
        (x0, at_start)
    };
    let end = nll.descend(&start, &full_descent, 0.0);
    log(&format!(
        "  L-BFGS-B (fallback): {} iterations, NLL {:.6}, {}",
        end.iterations, end.value, end.message
    ));
    let start = if end.value <= at_start { end.x } else { start };
    let second = nll.newton(start, goal, log);
    NewtonEnd {
        steps: first.steps + second.steps,
        ..second
    }
}

/// The kinks of the likelihood near `point` that concern the parameters `free` or none (`PROP-03`), and everything
/// that makes the errors there unreliable. Bounds are among the kinks but not among the warnings: a fit reports them
/// in [`FitResult::at_bound`].
fn kinks_and_warnings(
    model: &Model,
    point: &[f64],
    free: &[usize],
) -> (Vec<KinkSite>, Vec<String>) {
    let mut kinks = model.kink_report(point, 1e-5);
    kinks.retain(|kink| kink.param_index.is_none_or(|k| free.contains(&k)));
    let mut warnings = model.warnings(point);
    let inside = kinks.iter().filter(|k| k.kind != KinkKind::ActiveBound);
    let mut inside: Vec<String> = inside
        .map(|kink| format!("{} ({:?})", kink.name, kink.kind))
        .collect();
    if !inside.is_empty() {
        let more = match inside.len() {
            0..=3 => String::new(),
            n => format!(" (+{} more)", n - 3),
        };
        inside.truncate(3);
        warnings.push(format!(
            "likelihood kink within FD step (1e-5) at {}{more}; reported covariance uses straddling FD Hessian",
            inside.join(", ")
        ));
    }
    (kinks, warnings)
}
