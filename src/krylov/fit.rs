//! A minimizer for models with thousands of parameters: a projected Newton method in a trust region, whose steps come
//! from conjugate gradients and need no matrix.

use std::time::Instant;

use super::conjugate_gradient::{hinv_solve, max_iterations, metric};
use super::trust_region::{step_within, End, Step};
use super::{dot, squared_length, HessianProducts};
use crate::fit::problem::{FreeNll, Held};
use crate::lbfgs;
use crate::model::{DualScratch, Model};
use crate::pyfmt::g;

/// Options controlling [`fit_krylov`].
#[derive(Debug, Clone)]
pub struct KrylovOptions {
    /// Stopping EDM tolerance (`EDM = 0.5 * g^T H^-1 g < tolerance`). Default: `1e-6`.
    pub tolerance: f64,
    /// Maximum outer Trust-Region Newton-CG iterations. Default: `100`.
    pub max_outer_iter: usize,
    /// Maximum inner Steihaug–Toint CG iterations per outer trust-region step. Default: `200`.
    pub cg_max_iter: usize,
    /// Eisenstat–Walker inexact CG forcing cap (`eta = min(cg_tol_factor, sqrt(||g||))`). Default: `0.1`.
    pub cg_tol_factor: f64,
    /// Initial trust-region radius in the preconditioned $M$-norm `||p||_M <= Delta`. Default: `10.0`.
    pub initial_trust_radius: f64,
    /// Compute exact matrix-free POI errors at the minimum via [`super::poi_covariance_matrix_free`]. Default: `true`.
    pub compute_poi_errors: bool,
    /// Run a short L-BFGS-B warmup pass before Trust-Region Newton-CG polishing. Default: `true`.
    pub use_lbfgs_warmup: bool,
}

impl Default for KrylovOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-6,
            max_outer_iter: 100,
            cg_max_iter: 200,
            cg_tol_factor: 0.1,
            initial_trust_radius: 10.0,
            compute_poi_errors: true,
            use_lbfgs_warmup: true,
        }
    }
}

/// Result of a matrix-free [`fit_krylov`] optimization.
#[derive(Debug, Clone)]
pub struct KrylovFitResult {
    /// Names of the free parameters.
    pub names: Vec<String>,
    /// Best-fit values of the free parameters.
    pub values: Vec<f64>,
    /// Exact matrix-free 1-sigma errors for each model POI `(name, error)` (empty if `!compute_poi_errors`).
    pub poi_errors: Vec<(String, f64)>,
    /// Final NLL at the minimum.
    pub nll: f64,
    /// Projected infinity-norm of the gradient at the minimum.
    pub grad_norm: f64,
    /// Estimated distance to the minimum `0.5 * g^T H^-1 g` computed matrix-free.
    pub edm: f64,
    /// Whether the fit converged with `edm < tolerance`, positive curvature, and finite NLL.
    pub converged: bool,
    /// Outer Trust-Region Newton-CG iterations executed.
    pub outer_iters: usize,
    /// Total matrix-free HVP evaluations performed (optimization + POI error solves).
    pub total_hvps: usize,
    /// Wall-clock runtime in seconds.
    pub seconds: f64,
    /// Full parameter vector at the solution (in `Model::names` order, fixed ones included).
    pub point: Vec<f64>,
    /// Free parameter names held at a box bound by an outward-pointing gradient.
    pub at_bound: Vec<String>,
    /// Human-readable convergence status message.
    pub message: String,
}

impl KrylovFitResult {
    /// Look up the best-fit value of parameter `name` among the free parameters.
    pub fn value(&self, name: &str) -> Option<f64> {
        let position = self.names.iter().position(|n| n == name)?;
        self.values.get(position).copied()
    }

    /// Look up the matrix-free 1-sigma error of POI `name`.
    pub fn poi_error(&self, name: &str) -> Option<f64> {
        let error = self.poi_errors.iter().find(|(n, _)| n == name);
        error.map(|&(_, error)| error)
    }
}

/// Minimize the NLL of `model` matrix-free using optional short L-BFGS-B warm-start followed
/// by Preconditioned Projected Trust-Region Newton-CG (Steihaug–Toint), with automatic
/// negative-curvature saddle-point escape and matrix-free exact POI error evaluation.
pub fn fit_krylov(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    opts: &KrylovOptions,
    log: &dyn Fn(&str),
) -> Result<KrylovFitResult, String> {
    let begin = Instant::now();
    if !(opts.tolerance > 0.0 && opts.tolerance.is_finite()) {
        return Err(format!(
            "fit_krylov: tolerance must be finite and > 0, got {}",
            opts.tolerance
        ));
    }
    let in_fit = |error| format!("fit_krylov: {error}");
    let problem = Held::new(model, fixed).map_err(in_fit)?;
    let mut full = problem.start(start, "fit_krylov")?;
    for &(k, value) in &problem.held {
        full[k] = value;
    }
    let (model, free) = (&*problem.model, &problem.free[..]);
    let mut nll = FreeNll::new(model, &full, free);
    let inside = nll.clamped(nll.free_part(&full));
    let (mut x, at_start) = nll.finite_start(inside, &[], |nll, x| nll.value_and_gradient(x).0);

    log(&format!(
        "fit_krylov: {} free parameters, {} fixed",
        free.len(),
        problem.held.len()
    ));
    if opts.use_lbfgs_warmup && at_start.is_finite() && !free.is_empty() {
        let options = lbfgs::Options {
            memory: 15,
            max_iterations: 80,
            max_evaluations: 200,
            ftol: 1e-12,
            gtol: 1e-2,
        };
        let bounds = nll.bounds.clone();
        let near = lbfgs::minimize(&mut |x| nll.value_and_gradient(x), &x, &bounds, &options);
        if near.f.is_finite() {
            log(&format!(
                "  L-BFGS-B warmup: {} iters, NLL {:.6}",
                near.iterations, near.f
            ));
            x = near.x;
        }
    }

    let mut search = Search::new(nll, x, opts);
    search.minimize();
    let mut result = search.result(problem.free_names());
    if opts.compute_poi_errors && result.nll.is_finite() && !free.is_empty() {
        let held = problem.held.iter().map(|&(k, _)| k);
        // Minuit leaves the parameters on a bound out of the covariance too, but not a POI
        let on_bound = free
            .iter()
            .filter(|&&k| !model.pois.contains(&k) && result.at_bound.contains(&model.names[k]));
        let held: Vec<usize> = held.chain(on_bound.copied()).collect();
        add_poi_errors(&mut result, model, free, &held);
    }
    if !result.at_bound.is_empty() {
        result.message += &format!(" ({} at a bound)", result.at_bound.join(", "));
    }
    result.seconds = begin.elapsed().as_secs_f64();
    log(&format!(
        "  Krylov Trust-Region Newton-CG: {} outer iter(s), {} HVPs, EDM {}, NLL {:.6}, {:.3} s ({})",
        result.outer_iters,
        result.total_hvps,
        g(result.edm, 3),
        result.nll,
        result.seconds,
        result.message
    ));
    Ok(result)
}

/// Compute POI uncertainties from the inverse Hessian with `held` parameters fixed. Any solve
/// failure marks the fit as non-converged.
fn add_poi_errors(result: &mut KrylovFitResult, model: &Model, free: &[usize], held: &[usize]) {
    for &poi in &model.pois {
        let mut error = 0.0;
        if free.contains(&poi) {
            let mut unit = vec![0.0; model.names.len()];
            unit[poi] = 1.0;
            let most = max_iterations(free.len());
            let solved = hinv_solve(model, &result.point, held, &unit, 1e-8, most).ok();
            result.total_hvps += solved.as_ref().map_or(0, |solved| solved.iterations);
            error = match solved {
                Some(solved) if solved.converged => solved.solution[poi].sqrt(),
                failed => {
                    let hit_negative_curvature =
                        failed.is_some_and(|solved| solved.negative_curvature);
                    if hit_negative_curvature || result.message == NEGATIVE_CURVATURE {
                        result.message = NEGATIVE_CURVATURE.into();
                    } else {
                        result.message = "PCG covariance solve did not converge".into();
                    }
                    result.converged = false;
                    f64::NAN
                }
            };
        }
        result.poi_errors.push((model.names[poi].clone(), error));
    }
}

const NEGATIVE_CURVATURE: &str = "encountered negative curvature";

/// State at one trust-region iteration.
struct Iterate {
    /// Free parameters and full model parameter vector.
    x: Vec<f64>,
    full: Vec<f64>,
    nll: f64,
    gradient: Vec<f64>,
    metric: Vec<f64>,
}

impl Iterate {
    fn new(nll: &mut FreeNll<'_>, x: Vec<f64>, value: f64, gradient: Vec<f64>) -> Self {
        let full = nll.expand(&x).to_vec();
        Self {
            metric: metric(nll.model, &full, nll.free),
            x,
            full,
            nll: value,
            gradient,
        }
    }

    /// Projected gradient infinity norm, either Euclidean or scaled by the diagonal preconditioner.
    fn projected_gradient(&self, bounds: &[(f64, f64)], in_metric: bool) -> f64 {
        let step = |i: usize| {
            let (x, slope, (lo, hi)) = (self.x[i], self.gradient[i], bounds[i]);
            let metric = if in_metric { self.metric[i] } else { 1.0 };
            (((x - slope / metric).clamp(lo, hi) - x) * metric.sqrt()).abs()
        };
        (0..self.x.len()).map(step).fold(0.0, f64::max)
    }
}

struct Search<'a> {
    nll: FreeNll<'a>,
    opts: &'a KrylovOptions,
    at: Iterate,
    radius: f64,
    scratch: DualScratch,
    iterations: usize,
    products: usize,
    edm: f64,
    converged: bool,
    /// True if the last trust-region step encountered negative curvature.
    hit_negative_curvature: bool,
}

impl<'a> Search<'a> {
    fn new(mut nll: FreeNll<'a>, x: Vec<f64>, opts: &'a KrylovOptions) -> Self {
        let (value, gradient) = nll.value_and_gradient(&x);
        Self {
            at: Iterate::new(&mut nll, x, value, gradient),
            scratch: nll.model.new_dual_scratch(),
            nll,
            opts,
            radius: opts.initial_trust_radius.max(1e-2),
            iterations: 0,
            products: 0,
            edm: f64::INFINITY,
            converged: false,
            hit_negative_curvature: false,
        }
    }

    fn minimize(&mut self) {
        while self.at.nll.is_finite() && self.iterations < self.opts.max_outer_iter {
            self.iterations += 1;
            if !self.iterate() {
                break;
            }
        }
    }

    /// True when both the full-Newton EDM and the metric-scaled projected gradient meet tolerance.
    fn is_at_minimum(&self) -> bool {
        let largest = (2.0 * self.opts.tolerance).sqrt().max(1e-10);
        self.edm < self.opts.tolerance
            && self.at.projected_gradient(&self.nll.bounds, true) <= largest
    }

    /// Perform one trust-region step; returns `true` if optimization should continue.
    fn iterate(&mut self) -> bool {
        let moving = self.nll.moving(&self.at.x, &self.at.gradient);
        if moving.is_empty() || self.at.projected_gradient(&self.nll.bounds, false) <= 1e-13 {
            self.edm = 0.0;
            self.converged = true;
            self.hit_negative_curvature = false;
            return false;
        }

        let (step, trial, is_newton) = self.step(&moving);
        self.hit_negative_curvature = step.end == End::NegativeCurvature;
        // Record the EDM only from an interior full Newton step with finite predicted decrease (INF-11).
        if is_newton && step.decrease.is_finite() {
            self.edm = step.decrease.max(0.0);
        }
        if step.length == 0.0 {
            self.converged = is_newton && self.is_at_minimum();
            return false;
        }
        let (value, gradient) = self.nll.value_and_gradient(&trial);
        if !value.is_finite() {
            self.radius = 0.25 * step.length.min(self.radius);
            return self.radius > 1e-12;
        }

        let decrease = self.at.nll - value;
        if decrease == 0.0 && step.decrease <= 1e-30 {
            self.converged = is_newton && self.is_at_minimum();
            if self.converged || step.decrease <= 0.0 {
                return false;
            }
        }
        // Ratio of actual NLL reduction to quadratic-model predicted reduction.
        let fraction = if step.decrease > 1e-30 {
            decrease / step.decrease
        } else if decrease == 0.0 {
            0.0
        } else {
            1.0_f64.copysign(decrease)
        };
        if fraction > 1e-4 || (decrease > 0.0 && step.decrease <= 1e-12) {
            self.at = Iterate::new(&mut self.nll, trial, value, gradient);
        }
        if is_newton && self.is_at_minimum() {
            self.converged = true;
            return false;
        }

        let is_at_edge = matches!(step.end, End::Edge | End::NegativeCurvature);
        if fraction < 0.25 {
            self.radius = 0.25 * step.length.min(self.radius);
        } else if fraction > 0.75 && (is_at_edge || step.length >= 0.9 * self.radius) {
            self.radius = (2.0 * self.radius).min(1e6);
        }
        if self.radius < 1e-12 {
            self.converged = !self.hit_negative_curvature && self.is_at_minimum();
            return false;
        }
        true
    }

    /// Compute the next bounded trial step, the resulting parameter vector, and whether it is an
    /// unclamped full Newton step.
    fn step(&mut self, moving: &[usize]) -> (Step, Vec<f64>, bool) {
        let select_moving =
            |values: &[f64]| -> Vec<f64> { moving.iter().map(|&i| values[i]).collect() };
        let parameters: Vec<usize> = moving.iter().map(|&i| self.nll.free[i]).collect();
        let (gradient, metric) = (
            select_moving(&self.at.gradient),
            select_moving(&self.at.metric),
        );
        let model = self.nll.model;
        let mut hessian =
            HessianProducts::new(model, &self.at.full, &parameters, &mut self.scratch);
        let (accuracy, most) = (self.opts.cg_tol_factor, self.opts.cg_max_iter);
        let mut found = step_within(
            self.radius,
            &gradient,
            &metric,
            &mut hessian,
            accuracy,
            most,
        );
        self.products += hessian.count;

        let aim = moved(&self.at.x, moving, &found.step, 1.0);
        let mut trial = self.nll.clamped(aim.iter().copied());
        let mut differences = aim.iter().zip(&trial).map(|(aim, x)| (aim - x).abs());
        let is_inside = differences.all(|difference| difference <= 1e-15);
        if !is_inside {
            (found.decrease, found.length) = self.quadratic_model(&trial);
        }
        // If predicted decrease is NaN (non-finite second derivative), let the true NLL evaluation
        // decide whether to accept the step rather than discarding it upfront.
        let step_rejected = found.decrease <= 0.0 || found.length == 0.0;
        if !step_rejected {
            let is_newton = is_inside && found.end == End::Converged;
            return (found, trial, is_newton);
        }

        // Clamping spoiled the Newton step: fall back to a backtracking steepest-descent step.
        let downhill: Vec<f64> = gradient.iter().zip(&metric).map(|(g, m)| -g / m).collect();
        let length = squared_length(&downhill, &metric).sqrt();
        let mut factor = if length > 0.0 {
            (self.radius / length).min(1.0)
        } else {
            0.0
        };
        for _ in 0..16 {
            trial = self
                .nll
                .clamped(moved(&self.at.x, moving, &downhill, factor));
            (found.decrease, found.length) = self.quadratic_model(&trial);
            if found.decrease > 0.0 {
                break;
            }
            factor *= 0.25;
        }
        (found, trial, false)
    }

    /// Quadratic-model predicted NLL decrease from the current iterate to `x`, and step length in
    /// the diagonal metric.
    fn quadratic_model(&mut self, x: &[f64]) -> (f64, f64) {
        let step: Vec<f64> = x
            .iter()
            .zip(&self.at.x)
            .map(|(to, from)| to - from)
            .collect();
        let (model, free) = (self.nll.model, self.nll.free);
        let mut hessian = HessianProducts::new(model, &self.at.full, free, &mut self.scratch);
        let product = hessian.times(&step);
        self.products += 1;
        let change = dot(&self.at.gradient, &step) + 0.5 * dot(&step, &product);
        (-change, squared_length(&step, &self.at.metric).sqrt())
    }

    /// Assemble the fit result (before POI covariance solves) for free parameters `names`.
    fn result(self, names: Vec<String>) -> KrylovFitResult {
        let moving = self.nll.moving(&self.at.x, &self.at.gradient);
        let on_bound = (0..names.len()).filter(|i| !moving.contains(i));
        let message = if self.converged && names.is_empty() {
            "converged (no free parameters)"
        } else if self.converged {
            "converged"
        } else if !self.at.nll.is_finite() {
            "NLL is not finite"
        } else if self.hit_negative_curvature {
            NEGATIVE_CURVATURE
        } else {
            "EDM above tolerance"
        };
        KrylovFitResult {
            at_bound: on_bound.map(|i| names[i].clone()).collect(),
            names,
            poi_errors: Vec::new(),
            nll: self.at.nll,
            grad_norm: self.at.projected_gradient(&self.nll.bounds, false),
            edm: self.edm,
            converged: self.converged,
            outer_iters: self.iterations,
            total_hvps: self.products,
            seconds: 0.0,
            values: self.at.x,
            point: self.at.full,
            message: message.into(),
        }
    }
}

/// `x` with `factor` times `step` added to the elements `moving`.
fn moved(x: &[f64], moving: &[usize], step: &[f64], factor: f64) -> Vec<f64> {
    let mut x = x.to_vec();
    for (&i, step) in moving.iter().zip(step) {
        x[i] += factor * step;
    }
    x
}
