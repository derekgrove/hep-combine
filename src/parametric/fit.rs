//! Fits of a parametric model: L-BFGS-B, damped Newton steps, and the covariance at the minimum.

use std::time::Instant;

use nalgebra::{DMatrix, DVector};

use super::{ParametricChannel, ParametricModel};
use crate::equilibrated::selected;
use crate::fit::{hessian_fg, FitResult, HessianMethod};
use crate::lbfgs::{self, projected_gradient_norm};
use crate::pyfmt::g;

/// Configuration for [`fit_parametric_with`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParametricFitOptions {
    /// EDM convergence tolerance (`0.5 * g^T H^-1 g < tolerance`, default `1e-6`).
    pub tolerance: f64,
    /// Maximum damped Newton refinement iterations (default `50`).
    pub max_newton: usize,
    /// Compute RooFit-compatible `SumW2Error(true)` covariance $\Sigma = H_1^{-1} H_2 H_1^{-1}$
    /// for weighted datasets (default `false`).
    pub sumw2_error: bool,
    /// Compute asymptotically exact Huber–White / Langenbruch sandwich covariance
    /// $\Sigma = H^{-1} J H^{-1}$ via [`ParametricModel::sandwich_covariance`] for weighted
    /// datasets (matching RooFit `AsymptoticError(true)`, default `false`). Takes precedence over
    /// `sumw2_error` if both are enabled.
    pub asymptotic_error: bool,
    /// Invert the final Hessian and compute covariance / parameter errors / eigendecomposition (default `true`).
    pub compute_covariance: bool,
}

impl Default for ParametricFitOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-6,
            max_newton: 50,
            sumw2_error: false,
            asymptotic_error: false,
            compute_covariance: true,
        }
    }
}

fn products(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a * b).collect()
}

fn quotients(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a / b).collect()
}

fn scaled_bounds(bounds: &[(f64, f64)], scale: &[f64]) -> Vec<(f64, f64)> {
    let scaled = |(&(lo, hi), scale): (&(f64, f64), &f64)| (lo / scale, hi / scale);
    bounds.iter().zip(scale).map(scaled).collect()
}

fn symmetrised(matrix: &DMatrix<f64>) -> DMatrix<f64> {
    (matrix + matrix.transpose()) * 0.5
}

/// The rows and columns `at` of a matrix.
fn block(matrix: &DMatrix<f64>, at: &[usize]) -> DMatrix<f64> {
    matrix.select_rows(at).select_columns(at)
}

/// The value of a likelihood and its gradient over all parameters of the model.
type Likelihood = fn(&ParametricModel, &[f64]) -> (f64, Vec<f64>);

/// A likelihood as a function of the parameters `free`; the others stay at their value in `point`.
pub(crate) struct FreeNll<'a> {
    pub model: &'a ParametricModel,
    likelihood: Likelihood,
    point: Vec<f64>,
    pub free: Vec<usize>,
    pub bounds: Vec<(f64, f64)>,
}

impl<'a> FreeNll<'a> {
    pub fn new(
        model: &'a ParametricModel,
        likelihood: Likelihood,
        point: Vec<f64>,
        free: Vec<usize>,
    ) -> Self {
        Self {
            bounds: free.iter().map(|&k| model.bounds[k]).collect(),
            model,
            likelihood,
            point,
            free,
        }
    }

    /// All parameters of the model, with the free ones at `x`.
    pub fn expand(&self, x: &[f64]) -> Vec<f64> {
        let mut point = self.point.clone();
        for (&k, &value) in self.free.iter().zip(x) {
            point[k] = value;
        }
        point
    }

    pub fn value_and_gradient(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let (value, gradient) = (self.likelihood)(self.model, &self.expand(x));
        (value, self.free.iter().map(|&k| gradient[k]).collect())
    }

    /// Value and gradient as a function of `u` = x / `scale`.
    fn scaled(&self, u: &[f64], scale: &[f64]) -> (f64, Vec<f64>) {
        let (value, gradient) = self.value_and_gradient(&products(u, scale));
        (value, products(&gradient, scale))
    }

    fn clamped(&self, x: impl IntoIterator<Item = f64>) -> Vec<f64> {
        let within = |(x, &(lo, hi)): (f64, &(f64, f64))| x.clamp(lo, hi);
        x.into_iter().zip(&self.bounds).map(within).collect()
    }

    /// The Hessian by finite differences of the gradient, with a step of 1e-5 max(1, |x|) that fits into the bounds.
    fn hessian(&self, x: &[f64]) -> DMatrix<f64> {
        let step_scale = |(&x, &(lo, hi)): (&f64, &(f64, f64))| {
            let scale = x.abs().max(1.0);
            if lo.is_finite() && hi.is_finite() && hi > lo {
                // the step is at most a tenth of the range
                scale.min((hi - lo) * 1e4).max(1e-12)
            } else {
                scale
            }
        };
        let scale: Vec<f64> = x.iter().zip(&self.bounds).map(step_scale).collect();
        let mut hessian = hessian_fg(
            &|u| self.scaled(u, &scale),
            &quotients(x, &scale),
            1e-5,
            Some(&scaled_bounds(&self.bounds, &scale)),
        );
        for (c, mut column) in hessian.column_iter_mut().enumerate() {
            for (element, row_scale) in column.iter_mut().zip(&scale) {
                *element /= row_scale * scale[c];
            }
        }
        symmetrised(&hessian)
    }

    /// The parameters that their gradient does not hold on a bound.
    fn moving(&self, x: &[f64], gradient: &[f64]) -> Vec<usize> {
        let is_moving = |&i: &usize| {
            let (lo, hi) = self.bounds[i];
            let tolerance = 1e-12 * x[i].abs().max(1.0);
            let on_lower = lo.is_finite() && x[i] <= lo + tolerance && gradient[i] > 0.0;
            let on_upper = hi.is_finite() && x[i] >= hi - tolerance && gradient[i] < 0.0;
            !on_lower && !on_upper
        };
        (0..x.len()).filter(is_moving).collect()
    }

    /// The start within the bounds. If the likelihood is not finite there: with the parameters of interest at 0, or
    /// else the initial values of the model, if it is finite at one of these.
    fn finite_start(&self) -> Vec<f64> {
        let is_finite = |x: &Vec<f64>| self.value_and_gradient(x).0.is_finite();
        let start = self.clamped(self.free.iter().map(|&k| self.point[k]));
        if is_finite(&start) {
            return start;
        }
        let without_signal = self.free.iter().zip(&start).map(|(k, &x)| {
            let is_poi = self.model.pois.contains(k);
            if is_poi {
                0.0
            } else {
                x
            }
        });
        let initial = self.free.iter().map(|&k| self.model.initial[k]);
        [self.clamped(without_signal), self.clamped(initial)]
            .into_iter()
            .find(is_finite)
            .unwrap_or(start)
    }
}

/// The smallest eigenvalue of a symmetric matrix: 1 if it is empty, NaN if an element is not finite.
fn smallest_eigenvalue(matrix: &DMatrix<f64>) -> f64 {
    if matrix.is_empty() {
        return 1.0;
    }
    if matrix.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    let eigenvalues = matrix.clone().symmetric_eigen().eigenvalues;
    if eigenvalues.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    eigenvalues.iter().copied().fold(f64::INFINITY, f64::min)
}

/// Where a minimisation has got to.
struct Minimum {
    x: Vec<f64>,
    nll: f64,
    gradient: Vec<f64>,
    /// Infinite where the Hessian is not positive definite.
    edm: f64,
    /// At `x`, or before the last step.
    hessian: Option<DMatrix<f64>>,
    steps: usize,
    /// Whether the gradient alone showed the minimum, without a Hessian.
    is_clean: bool,
}

impl Minimum {
    /// L-BFGS-B from `x0`, then Newton steps. A saddle point is not a minimum, however small its EDM is: the last
    /// Hessian must be positive definite.
    fn find(nll: &FreeNll, x0: &[f64], opts: &ParametricFitOptions, log: &dyn Fn(&str)) -> Self {
        // Parameters of very different sizes (the slope of an exponential of -0.04 beside a yield of 5000) converge
        // together in units of their size.
        let size = |(&x, &(lo, hi)): (&f64, &(f64, f64))| {
            if x.abs() > 0.0 {
                x.abs().clamp(1e-2, 1e4)
            } else if lo.is_finite() && hi.is_finite() && hi > lo {
                (0.1 * (hi - lo)).clamp(1e-2, 1e4)
            } else {
                1.0
            }
        };
        let scale: Vec<f64> = x0.iter().zip(&nll.bounds).map(size).collect();
        let bounds = scaled_bounds(&nll.bounds, &scale);
        let end = lbfgs::minimize(
            &mut |u| nll.scaled(u, &scale),
            &quotients(x0, &scale),
            &bounds,
            &lbfgs::Options::default(),
        );
        log(&format!(
            "  L-BFGS-B: {} iterations, NLL {:.6}, {}",
            end.iterations, end.f, end.message
        ));
        let unclamped = products(&end.x, &scale);
        let x = nll.clamped(unclamped.iter().copied());
        let (value, gradient) = if x == unclamped && end.f.is_finite() {
            (end.f, quotients(&end.gradient, &scale))
        } else {
            nll.value_and_gradient(&x)
        };
        let mut at = Self {
            x,
            nll: value,
            gradient,
            edm: f64::INFINITY,
            hessian: None,
            steps: 0,
            is_clean: false,
        };

        // Scans, limits and toys need no covariance, and then a vanishing projected gradient is enough: it saves the
        // 2n gradients of a Hessian (`PAR-18`). Not at the start itself, which may be a saddle point.
        let tolerance = 1e-6_f64.min(opts.tolerance);
        let check_gradient = |at: &mut Self| {
            if opts.compute_covariance {
                return;
            }
            let u = quotients(&at.x, &scale);
            let scaled = projected_gradient_norm(&u, &products(&at.gradient, &scale), &bounds);
            let unscaled = projected_gradient_norm(&at.x, &at.gradient, &nll.bounds);
            let is_finite = at.gradient.iter().all(|slope| slope.is_finite());
            if is_finite && scaled.max(unscaled) <= tolerance {
                at.edm = 0.5 * scaled * scaled;
                at.is_clean = true;
            }
        };
        let has_ended =
            end.message.starts_with("CONVERGENCE") || end.message.contains("LINE SEARCH");
        if at.nll.is_finite() && end.iterations > 0 && has_ended {
            check_gradient(&mut at);
        }

        while !at.is_clean && at.nll.is_finite() && at.steps < opts.max_newton {
            at.steps += 1;
            if at.gradient.iter().any(|slope| !slope.is_finite()) {
                break;
            }
            let hessian = nll.hessian(&at.x);
            let newton = newton_step(nll, &hessian, &at.x, &at.gradient);
            at.hessian = Some(hessian);
            let Some((step, edm)) = newton else {
                log("  Newton: singular Hessian, stopping");
                break;
            };
            at.edm = edm;
            if edm < opts.tolerance {
                break;
            }
            let Some(has_changed) = at.advance(nll, &step) else {
                break;
            };
            check_gradient(&mut at);
            if !has_changed {
                break;
            }
        }
        if at.hessian.is_none() && at.nll.is_finite() && opts.compute_covariance {
            at.hessian = Some(nll.hessian(&at.x));
        }
        at
    }

    /// Go along -`step`, or a shorter part of it, to a point that is not higher, and return whether it is another one.
    /// `None` if there is no such point.
    fn advance(&mut self, nll: &FreeNll, step: &DVector<f64>) -> Option<bool> {
        let old = self.nll;
        let is_accepted = |value: f64| value.is_finite() && value <= old;
        let mut fraction = 1.0;
        loop {
            let along = self.x.iter().zip(step).map(|(x, d)| x - fraction * d);
            let x = nll.clamped(along);
            let (value, gradient) = nll.value_and_gradient(&x);
            if is_accepted(value) {
                let differs =
                    |(new, old): (&f64, &f64)| (new - old).abs() > 1e-15 * (1.0 + old.abs());
                let has_moved = x.iter().zip(&self.x).any(differs);
                (self.x, self.nll, self.gradient) = (x, value, gradient);
                return Some(has_moved || value != old);
            }
            if fraction <= 1e-6 {
                return None;
            }
            fraction *= 0.5;
        }
    }
}

/// The Newton step over the parameters that no bound holds, and the EDM. Where the Hessian is not positive definite
/// the EDM is infinite, and the step goes down with something added to the diagonal, away from a saddle point.
/// `None` if something is not finite or there is no way down.
fn newton_step(
    nll: &FreeNll,
    hessian: &DMatrix<f64>,
    x: &[f64],
    gradient: &[f64],
) -> Option<(DVector<f64>, f64)> {
    let moving = nll.moving(x, gradient);
    let over_all = |step: DVector<f64>| {
        let mut all = DVector::zeros(x.len());
        for (&i, &d) in moving.iter().zip(&step) {
            all[i] = d;
        }
        all
    };
    if moving.is_empty() {
        return Some((DVector::zeros(x.len()), 0.0));
    }
    let hessian = block(hessian, &moving);
    let gradient = selected(gradient, &moving);
    if hessian.iter().chain(&gradient).any(|v| !v.is_finite()) {
        return None;
    }
    let solve = |matrix: DMatrix<f64>| {
        let step = matrix.cholesky()?.solve(&gradient);
        step.iter().all(|d| d.is_finite()).then_some(step)
    };
    if let Some(step) = solve(hessian.clone()) {
        let edm = 0.5 * gradient.dot(&step);
        if edm.is_finite() && edm >= 0.0 {
            return Some((over_all(step), edm));
        }
    }

    let diagonal = hessian.diagonal();
    let largest = diagonal.iter().fold(1.0, |max: f64, h| max.max(h.abs()));
    let mut damping = 1e-6 * largest;
    let smallest = smallest_eigenvalue(&hessian);
    if smallest < 0.0 {
        damping += 1.5 * -smallest;
    }
    for _ in 0..20 {
        let mut damped = hessian.clone();
        damped.set_diagonal(&diagonal.add_scalar(damping));
        if let Some(step) = solve(damped).filter(|step| gradient.dot(step) > 0.0) {
            return Some((over_all(step), f64::INFINITY));
        }
        damping *= 4.0;
    }
    let norm = gradient.norm();
    (norm > 0.0 && norm.is_finite()).then(|| (over_all(gradient / norm), f64::INFINITY))
}

/// The covariance of the free parameters at `x`. Those that their gradient holds on a bound have no variance, and the
/// others have the inverse of the Hessian over themselves alone, as in Minuit (`PAR-11`, `EXT-26`), or what the
/// options ask for if the events have weights (`PAR-12`). NaN if there is none.
fn covariance(
    nll: &FreeNll,
    hessian: &DMatrix<f64>,
    x: &[f64],
    moving: &[usize],
    opts: &ParametricFitOptions,
    warnings: &mut Vec<String>,
) -> DMatrix<f64> {
    let n = x.len();
    let mut covariance = DMatrix::zeros(n, n);
    if moving.is_empty() {
        return covariance;
    }
    let Some(inverse) = block(hessian, moving).try_inverse() else {
        warnings.push(
            "active-free Hessian is singular; covariance and parameter errors set to NaN".into(),
        );
        return DMatrix::from_element(n, n, f64::NAN);
    };
    let inverse = symmetrised(&inverse);

    let model = nll.model;
    let is_weighted = model.has_weighted_channels();
    let free: Vec<usize> = moving.iter().map(|&i| nll.free[i]).collect();
    let of_moving = if is_weighted && opts.asymptotic_error {
        if opts.sumw2_error {
            warnings.push(
                "both asymptotic_error and sumw2_error were requested; using exact Huber-White sandwich covariance (asymptotic_error)"
                    .into(),
            );
        }
        model
            .sandwich_covariance(&nll.expand(x), &free, &inverse)
            .map_err(|e| format!("asymptotic_error sandwich covariance failed: {e}"))
    } else if is_weighted && opts.sumw2_error {
        let likelihood = ParametricModel::nll_and_grad_weight_squared;
        let weighted = FreeNll::new(model, likelihood, nll.expand(x), free);
        let x: Vec<f64> = moving.iter().map(|&i| x[i]).collect();
        let hessian = weighted.hessian(&x);
        if hessian.iter().all(|v| v.is_finite()) {
            Ok(symmetrised(&(&inverse * hessian * &inverse)))
        } else {
            Err("weight-squared Hessian H2 contains non-finite entries; SumW2 covariance unavailable".into())
        }
    } else {
        Ok(inverse)
    };
    let of_moving = of_moving.unwrap_or_else(|why| {
        warnings.push(why);
        DMatrix::from_element(moving.len(), moving.len(), f64::NAN)
    });
    for (r, &i) in moving.iter().enumerate() {
        for (c, &k) in moving.iter().enumerate() {
            covariance[(i, k)] = of_moving[(r, c)];
        }
    }
    covariance
}

/// The square roots of the variances, NaN with a warning where one is negative.
fn errors(covariance: &DMatrix<f64>, warnings: &mut Vec<String>) -> Vec<f64> {
    let variances = covariance.diagonal();
    if variances.iter().any(|v| v.is_finite() && *v < 0.0) {
        warnings.push(
            "covariance matrix has negative diagonal variance(s); corresponding parameter errors set to NaN (non-positive-definite Hessian)"
                .into(),
        );
    }
    let error = |&variance: &f64| {
        if variance.is_finite() {
            variance.sqrt()
        } else {
            f64::NAN
        }
    };
    variances.iter().map(error).collect()
}

/// The parameters that a fit holds, with their values: `fixed`, and the constant ones of the model.
fn held_values(
    model: &ParametricModel,
    fixed: &[(String, f64)],
) -> Result<Vec<(usize, f64)>, String> {
    let mut held: Vec<(usize, f64)> = Vec::with_capacity(fixed.len() + model.constant.len());
    for (name, value) in fixed {
        let Some(k) = model.index(name) else {
            return Err(format!("cannot fix '{name}': no such parameter"));
        };
        if !value.is_finite() {
            return Err(format!("cannot fix '{name}' to non-finite value {value}"));
        }
        match held.iter_mut().find(|(i, _)| *i == k) {
            Some(earlier) => earlier.1 = *value,
            None => held.push((k, *value)),
        }
    }
    for &k in &model.constant {
        if held.iter().all(|&(i, _)| i != k) {
            held.push((k, model.initial[k]));
        }
    }
    Ok(held)
}

/// The warnings of the model, about events that the fit ignores, and about errors that ignore the weights.
fn warnings_before(model: &ParametricModel, opts: &ParametricFitOptions) -> Vec<String> {
    let mut warnings = model.warnings.clone();
    for channel in &model.channels {
        if let ParametricChannel::Unbinned {
            name,
            domain,
            data,
            masked: false,
            ..
        } = channel
        {
            let n_out = data.num_events() - data.events_within(domain).len();
            if n_out > 0 {
                warnings.push(format!(
                    "channel '{name}': ignoring {n_out} unbinned event(s) strictly outside observable domain {domain:?} (RooFit CutRange semantics)"
                ));
            }
        }
    }
    let uses_weights = opts.sumw2_error || opts.asymptotic_error;
    if opts.compute_covariance && !uses_weights && model.has_weighted_channels() {
        warnings.push(
            "weighted dataset fitted without --sumw2 or --asymptotic-error: reported Hesse errors assume unweighted Poisson counts and may misestimate uncertainty"
                .into(),
        );
    }
    warnings
}

/// Fit a [`ParametricModel`] with default [`ParametricFitOptions`] (`tolerance = 1e-6`, `max_newton = 50`,
/// `sumw2_error = false`, `compute_covariance = true`).
pub fn fit_parametric(
    model: &ParametricModel,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    log: &dyn Fn(&str),
) -> Result<FitResult, String> {
    fit_parametric_with(model, fixed, start, &ParametricFitOptions::default(), log)
}

/// Fit a [`ParametricModel`] with explicit [`ParametricFitOptions`]:
/// 1. Preconditioned L-BFGS-B (`crate::lbfgs::minimize`) with exact analytic gradients;
/// 2. Damped Newton polish with adaptive-step Hessian (`h_i = 1e-5 * max(1, |x_i|)`) and a strict
///    saddle guard (`edm >= 0.0 && edm < tolerance` AND positive-definite active-free Hessian);
/// 3. Optional Hesse or RooFit-compatible `SumW2Error(true)` covariance matrix.
pub fn fit_parametric_with(
    model: &ParametricModel,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    opts: &ParametricFitOptions,
    log: &dyn Fn(&str),
) -> Result<FitResult, String> {
    let t0 = Instant::now();
    model.validate()?;
    let held = held_values(model, fixed)?;
    let mut point = start.unwrap_or(&model.initial).to_vec();
    if point.len() != model.names.len() {
        return Err(format!(
            "start vector length ({}) does not match model ({})",
            point.len(),
            model.names.len()
        ));
    }
    for &(k, value) in &held {
        point[k] = value;
    }
    let is_free = |k: &usize| held.iter().all(|(i, _)| i != k);
    let free: Vec<usize> = (0..point.len()).filter(is_free).collect();
    let names: Vec<String> = free.iter().map(|&k| model.names[k].clone()).collect();
    let n = free.len();
    let as_text = |&(k, value): &(usize, f64)| format!("{}={}", model.names[k], g(value, 6));
    let held_text: Vec<String> = held.iter().map(as_text).collect();
    log(&format!(
        "parametric fit: {n} free parameters, {} fixed ({})",
        held.len(),
        held_text.join(", ")
    ));
    let mut warnings = warnings_before(model, opts);

    if n == 0 {
        let nll = model.nll_and_grad(&point).0;
        let message = if nll.is_finite() {
            "converged (no free parameters)"
        } else {
            "NLL is not finite"
        };
        return Ok(FitResult {
            nll,
            converged: nll.is_finite(),
            message: message.into(),
            seconds: t0.elapsed().as_secs_f64(),
            warnings,
            point,
            ..FitResult::empty()
        });
    }

    let nll = FreeNll::new(model, ParametricModel::nll_and_grad, point, free);
    let mut minimum = Minimum::find(&nll, &nll.finite_start(), opts, log);
    let is_finite = |h: &DMatrix<f64>| minimum.nll.is_finite() && h.iter().all(|v| v.is_finite());
    let hessian = minimum.hessian.take().filter(is_finite);
    let Minimum { x, gradient, .. } = &minimum;
    let moving = nll.moving(x, gradient);
    let mut edm = minimum.edm;
    if let Some(hessian) = hessian.as_ref().filter(|_| !edm.is_finite()) {
        if let Some((_, final_edm)) = newton_step(&nll, hessian, x, gradient) {
            edm = final_edm;
        }
    }
    log(&format!(
        "  Newton: {} step(s), EDM {}",
        minimum.steps,
        g(edm, 3)
    ));

    let undefined = DMatrix::from_element(n, n, f64::NAN);
    let (eigenvalues, eigenvectors, smallest_of_moving) = match &hessian {
        Some(hessian) => {
            let eigen = hessian.clone().symmetric_eigen();
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
            (
                order.iter().map(|&i| eigen.eigenvalues[i]).collect(),
                eigen.eigenvectors.select_columns(&order),
                smallest_eigenvalue(&block(hessian, &moving)),
            )
        }
        None => (vec![f64::NAN; n], undefined.clone(), f64::NAN),
    };
    let covariance = match &hessian {
        Some(h) if opts.compute_covariance => covariance(&nll, h, x, &moving, opts, &mut warnings),
        _ => undefined,
    };

    let is_definite = minimum.is_clean || smallest_of_moving > 0.0;
    let is_small = (0.0..opts.tolerance).contains(&edm);
    let mut message = if !minimum.nll.is_finite() {
        "NLL is not finite"
    } else if !is_definite {
        "Hessian not positive definite"
    } else if !is_small {
        "EDM above tolerance"
    } else {
        "converged"
    }
    .to_string();
    let on_bound = (0..n).filter(|i| !moving.contains(i));
    let at_bound: Vec<String> = on_bound.map(|i| names[i].clone()).collect();
    if !at_bound.is_empty() {
        message += &format!(" ({} at a bound)", at_bound.join(", "));
    }
    let seconds = t0.elapsed().as_secs_f64();
    log(&format!(
        "  {message}; NLL {:.6}; smallest Hessian eigenvalue {}; {seconds:.2} s",
        minimum.nll,
        g(eigenvalues[0], 3)
    ));

    Ok(FitResult {
        names,
        errors: errors(&covariance, &mut warnings),
        covariance,
        nll: minimum.nll,
        edm,
        converged: minimum.nll.is_finite() && is_definite && is_small,
        message,
        seconds,
        eigenvalues,
        eigenvectors,
        warnings,
        point: nll.expand(x),
        at_bound,
        hessian_method: HessianMethod::FdStraddle,
        kink_sites: Vec::new(),
        values: minimum.x,
    })
}

impl ParametricModel {
    /// Compute the Huber–White / Langenbruch empirical score sandwich covariance
    /// $\Sigma_{\text{sandwich}} = H^{-1} J H^{-1}$ over the `free` parameter subset using
    /// [`ParametricChannel::per_event_gradients`].
    ///
    /// - Unmasked unbinned channels contribute exact empirical score outer products
    ///   $J_{\text{unb}} = \sum_e w_e^2 g_e g_e^\top$ (restricted to `free`).
    /// - Auxiliary constraints and any non-unbinned channels contribute their observed Hessian
    ///   blocks to $J$ via central finite differences of exact analytic gradients.
    pub fn sandwich_covariance(
        &self,
        params: &[f64],
        free: &[usize],
        h_inv: &DMatrix<f64>,
    ) -> Result<DMatrix<f64>, String> {
        let nf = free.len();
        if h_inv.shape() != (nf, nf) {
            return Err(format!(
                "sandwich_covariance: h_inv dimensions ({}x{}) do not match free.len() ({nf})",
                h_inv.nrows(),
                h_inv.ncols()
            ));
        }
        let mut scores = DMatrix::zeros(nf, nf);
        let mut others = self.clone();
        for (channel, other) in self.channels.iter().zip(&mut others.channels) {
            if channel.is_masked() || !matches!(channel, ParametricChannel::Unbinned { .. }) {
                continue;
            }
            other.set_masked(true);
            let ranges = self.fit_ranges_for(channel.name());
            for (weight, gradient) in channel.per_event_gradients_in_ranges(params, ranges)? {
                let squared = weight * weight;
                if squared == 0.0 {
                    continue;
                }
                for r in (0..nf).filter(|&r| gradient[free[r]] != 0.0) {
                    let factor = squared * gradient[free[r]];
                    for c in r..nf {
                        scores[(r, c)] += factor * gradient[free[c]];
                    }
                }
            }
        }
        scores.fill_lower_triangle_with_upper_triangle();

        let likelihood = ParametricModel::nll_and_grad_weight_squared;
        let others = FreeNll::new(&others, likelihood, params.to_vec(), free.to_vec());
        let x: Vec<f64> = free.iter().map(|&k| params[k]).collect();
        let curvature = others.hessian(&x);
        if curvature.iter().all(|v| v.is_finite()) {
            scores += curvature;
        }
        Ok(symmetrised(&(h_inv * scores * h_inv)))
    }
}
