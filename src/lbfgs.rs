//! A bounded limited-memory quasi-Newton minimiser, in the manner of L-BFGS-B (Byrd, Lu, Nocedal, Zhu 1995).
//!
//! Each iteration:
//!   1. the variables at a bound whose gradient pushes them out are held there; the rest are free;
//!   2. the direction is -H g over the free variables, H the L-BFGS inverse-Hessian estimate from the last
//!      `memory` steps (two-loop recursion; steepest descent if that is not downhill);
//!   3. a line search along it, never past the first bound it meets, finds a step satisfying the strong Wolfe
//!      conditions (sufficient decrease 1e-3, curvature 0.9: those of L-BFGS-B's `dcsrch`); a variable whose bound
//!      the step reaches is put exactly on it.
//!
//! It stops as scipy's L-BFGS-B does, with the same messages: the largest component of the projected gradient
//! at most `gtol`, or a relative reduction of the function in one iteration at most `ftol`.
//! (L-BFGS-B's generalized Cauchy point and subspace minimisation are replaced by the simpler active-set rule of
//! step 1; without bounds the two are the same L-BFGS.)
//!
//! With a Hessian of a point nearby ([`minimize_preconditioned`]) the estimate starts from its inverse instead of a
//! multiple of the identity.

use std::collections::VecDeque;

use nalgebra::DMatrix;

use crate::equilibrated::{selected, Equilibrated, EquilibratedCholesky};

/// Settings of `minimize`, with scipy's names.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Steps kept for the inverse-Hessian estimate (scipy's `maxcor`).
    pub memory: usize,
    /// Iterations at most (scipy's `maxiter`).
    pub max_iterations: usize,
    /// Function and gradient evaluations at most (scipy's `maxfun`).
    pub max_evaluations: usize,
    /// Stop when (f_old - f) / max(|f_old|, |f|, 1) <= ftol.
    pub ftol: f64,
    /// Stop when the largest component of the projected gradient is at most gtol.
    pub gtol: f64,
}

impl Default for Options {
    /// The settings the fit uses: scipy's `maxcor` 10, and `maxiter` 20000, `maxfun` 50000, `ftol` 1e-15,
    /// `gtol` 1e-9 as the Python reference passes them.
    fn default() -> Self {
        Options {
            memory: 10,
            max_iterations: 20000,
            max_evaluations: 50000,
            ftol: 1e-15,
            gtol: 1e-9,
        }
    }
}

/// Where `minimize` stopped.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    /// The last point.
    pub x: Vec<f64>,
    /// The function there.
    pub f: f64,
    /// Its gradient there.
    pub gradient: Vec<f64>,
    /// Iterations taken.
    pub iterations: usize,
    /// Function and gradient evaluations made.
    pub evaluations: usize,
    /// Why it stopped, in scipy's words (e.g. `CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH`).
    pub message: String,
}

/// The function being minimised: its value and gradient at a point.
pub type Objective<'a> = dyn FnMut(&[f64]) -> (f64, Vec<f64>) + 'a;

const SUFFICIENT_DECREASE: f64 = 1e-3;
const CURVATURE: f64 = 0.9;
const LINE_SEARCH_EVALUATIONS: usize = 20;

const SMALL_GRADIENT: &str = "CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL";
const SMALL_REDUCTION: &str = "CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH";

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn difference(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

/// Infinity norm of the projected gradient: the largest displacement from a unit steepest-descent
/// step projected onto `bounds`. Returns `NaN` if any gradient component is non-finite.
pub(crate) fn projected_gradient_norm(x: &[f64], g: &[f64], bounds: &[(f64, f64)]) -> f64 {
    if g.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    x.iter()
        .zip(g)
        .zip(bounds)
        .map(|((&x, &g), &(lo, hi))| ((x - g).clamp(lo, hi) - x).abs())
        .fold(0.0, f64::max)
}

/// Minimise `fg` (value and gradient) from `x0` within `bounds` (infinite where unbounded).
pub fn minimize(
    fg: &mut Objective,
    x0: &[f64],
    bounds: &[(f64, f64)],
    options: &Options,
) -> Outcome {
    descend(fg, x0, bounds, options, None)
}

/// Minimise `fg` (value and gradient) from `x0` within `bounds` using Hessian-preconditioned
/// active-set L-BFGS-B (`PERF-02`).
///
/// The supplied symmetric `hessian` (of dimension `x0.len() × x0.len()`) serves as the initial
/// inverse-Hessian metric $B_0^{-1} = H_{FF}^{-1}$ on the currently active free subspace $F$
/// inside the L-BFGS two-loop recursion:
/// - Handles box constraints natively in physical coordinates (never distorting bounds by whitening);
/// - Refactors $H_{FF}$ (with diagonal equilibration) and clears curvature history whenever the
///   active bound set changes;
/// - Adapts superlinearly via L-BFGS updates as local curvature drifts away from the cached
///   `hessian`;
/// - Falls back cleanly to standard L-BFGS scaling whenever $H_{FF}$ is not strictly positive
///   definite or its direction fails to decrease `fg`.
pub fn minimize_preconditioned(
    fg: &mut Objective,
    x0: &[f64],
    bounds: &[(f64, f64)],
    options: &Options,
    hessian: &DMatrix<f64>,
) -> Outcome {
    let n = x0.len();
    let metric = Metric {
        hessian: (hessian.shape() == (n, n)).then_some(hessian),
        factor: None,
        is_trusted: true,
    };
    descend(fg, x0, bounds, options, Some(metric))
}

/// The Hessian of a point nearby over the free variables.
struct Metric<'a> {
    hessian: Option<&'a DMatrix<f64>>,
    /// Its factorization over the free variables, if it is positive definite there.
    factor: Option<EquilibratedCholesky>,
    /// Whether its direction has not failed for these free variables.
    is_trusted: bool,
}

impl Metric<'_> {
    fn restrict_to(&mut self, free: &[usize]) {
        let block = self.hessian.and_then(|h| Equilibrated::new(h, free));
        self.factor = block.and_then(|block| block.cholesky(1e-8));
        self.is_trusted = true;
    }

    /// The estimated distance to the minimum, g^T H^-1 g / 2 over the free variables (`REV-19`).
    fn edm(&self, gradient: &[f64], free: &[usize]) -> Option<f64> {
        let slope = selected(gradient, free);
        let step = self.factor.as_ref()?.solve(&slope);
        let edm = 0.5 * dot(slope.as_slice(), step.as_slice());
        (edm.is_finite() && edm >= 0.0).then_some(edm)
    }
}

/// A step s, the change y of the gradient over it, and 1 / (s.y).
type Correction = (Vec<f64>, Vec<f64>, f64);

fn descend(
    fg: &mut Objective,
    x0: &[f64],
    bounds: &[(f64, f64)],
    options: &Options,
    mut metric: Option<Metric>,
) -> Outcome {
    let x: Vec<f64> = (x0.iter().zip(bounds))
        .map(|(x, &(lo, hi))| x.clamp(lo, hi))
        .collect();
    let (f, gradient) = fg(&x);
    let mut now = Outcome {
        x,
        f,
        gradient,
        iterations: 0,
        evaluations: 1,
        message: String::new(),
    };
    let stop = |now: Outcome, message: &str| Outcome {
        message: message.to_string(),
        ..now
    };
    if !now.f.is_finite() || now.gradient.iter().any(|g| !g.is_finite()) {
        return stop(now, "ABNORMAL: THE FUNCTION IS NOT FINITE AT THE START");
    }
    let mut free = free_variables(&now, bounds);
    if let Some(metric) = &mut metric {
        metric.restrict_to(&free);
    }
    // With a metric, a small gradient is only the end if the EDM is small too.
    let edm = |now: &Outcome, metric: &Option<Metric>, free: &[usize]| {
        metric.as_ref().and_then(|m| m.edm(&now.gradient, free))
    };
    let edm_tolerance = |f: f64| 1e-12_f64.max(4.0 * f64::EPSILON * f.abs().max(1.0));
    let has_small_gradient = |now: &Outcome, edm: Option<f64>| {
        projected_gradient_norm(&now.x, &now.gradient, bounds) <= options.gtol
            && edm.is_none_or(|edm| edm <= edm_tolerance(now.f))
    };
    if has_small_gradient(&now, edm(&now, &metric, &free)) {
        return stop(now, SMALL_GRADIENT);
    }

    // newest last
    let mut history: VecDeque<Correction> = VecDeque::new();
    loop {
        if now.iterations >= options.max_iterations {
            return stop(now, "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT");
        }
        if now.evaluations >= options.max_evaluations {
            return stop(now, "STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT");
        }

        // the direction of the whole estimate, or if that is not downhill of the metric alone, or else of the gradient
        let trusted = metric.as_ref().filter(|metric| metric.is_trusted);
        let mut factor = trusted.and_then(|metric| metric.factor.as_ref());
        let mut d = direction(&now.gradient, &free, &history, factor);
        if !is_downhill(&now.gradient, &d) {
            history.clear();
            d = direction(&now.gradient, &free, &history, factor);
        }
        let has_factor = factor.is_some();
        if !is_downhill(&now.gradient, &d) {
            factor = None;
            d = direction(&now.gradient, &free, &history, factor);
        }
        let length = dot(&d, &d).sqrt();
        let is_scaled = factor.is_some() || !history.is_empty();
        let first = if is_scaled || length == 0.0 || !length.is_finite() {
            1.0
        } else {
            1.0 / length
        };
        let rounding = 4.0 * f64::EPSILON * now.f.abs().max(1.0);
        let rounding = metric.is_some().then_some(rounding);
        let Some((x, f, gradient)) = line_search(fg, &mut now, &d, first, bounds, rounding) else {
            // try again without the history, then without the metric
            if !history.is_empty() {
                history.clear();
            } else if let Some(metric) = metric.as_mut().filter(|_| has_factor) {
                metric.is_trusted = false;
            } else {
                return stop(now, "ABNORMAL: LINE SEARCH FAILED");
            }
            continue;
        };

        let step = difference(&x, &now.x);
        let mut change = difference(&gradient, &now.gradient);
        if metric.is_some() {
            // the metric and the history are those of the free variables alone
            let mut of_free = vec![0.0; change.len()];
            for &i in &free {
                of_free[i] = change[i];
            }
            change = of_free;
        }
        let along = dot(&step, &change);
        if along > f64::EPSILON * dot(&change, &change) {
            if history.len() == options.memory {
                history.pop_front();
            }
            history.push_back((step, change, 1.0 / along));
        }
        let had_history = !history.is_empty();
        let last_f = now.f;
        (now.x, now.f, now.gradient) = (x, f, gradient);
        now.iterations += 1;

        let now_free = free_variables(&now, bounds);
        if let Some(metric) = metric.as_mut().filter(|_| now_free != free) {
            history.clear();
            metric.restrict_to(&now_free);
        }
        free = now_free;
        let edm = edm(&now, &metric, &free);
        if has_small_gradient(&now, edm) {
            return stop(now, SMALL_GRADIENT);
        }
        if last_f - now.f <= options.ftol * last_f.abs().max(now.f.abs()).max(1.0) {
            // a stale history can stall on a weak direction: once more with the metric alone
            if had_history && edm.is_some_and(|edm| edm > 1e-6_f64.max(edm_tolerance(now.f))) {
                history.clear();
                continue;
            }
            return stop(now, SMALL_REDUCTION);
        }
    }
}

/// The variables that are not held at a bound by a gradient pushing outwards.
fn free_variables(now: &Outcome, bounds: &[(f64, f64)]) -> Vec<usize> {
    let is_free = |&i: &usize| {
        let (x, slope, (lo, hi)) = (now.x[i], now.gradient[i], bounds[i]);
        !((x <= lo && slope > 0.0) || (x >= hi && slope < 0.0))
    };
    (0..now.x.len()).filter(is_free).collect()
}

fn is_downhill(gradient: &[f64], d: &[f64]) -> bool {
    dot(gradient, d) < 0.0
}

/// -H g over the free variables, by the two-loop recursion. H starts from the inverse of the factorized Hessian, or
/// else from a multiple of the identity.
fn direction(
    gradient: &[f64],
    free: &[usize],
    history: &VecDeque<Correction>,
    factor: Option<&EquilibratedCholesky>,
) -> Vec<f64> {
    let mut q = vec![0.0; gradient.len()];
    for &i in free {
        q[i] = gradient[i];
    }
    let mut alphas = Vec::with_capacity(history.len());
    for (step, change, inverse) in history.iter().rev() {
        let alpha = inverse * dot(step, &q);
        for (q, y) in q.iter_mut().zip(change) {
            *q -= alpha * y;
        }
        alphas.push(alpha);
    }
    if let Some(factor) = factor {
        let solved = factor.solve(&selected(&q, free));
        for (&i, value) in free.iter().zip(&solved) {
            q[i] = *value;
        }
    } else if let Some((step, change, _)) = history.back() {
        let scale = dot(step, change) / dot(change, change);
        q.iter_mut().for_each(|q| *q *= scale);
    }
    for ((step, change, inverse), alpha) in history.iter().zip(alphas.iter().rev()) {
        let beta = inverse * dot(change, &q);
        for (q, s) in q.iter_mut().zip(step) {
            *q += s * (alpha - beta);
        }
    }
    let mut d = vec![0.0; gradient.len()];
    for &i in free {
        d[i] = -q[i];
    }
    d
}

/// The step at which variable x reaches a bound along d, if it moves towards one, and that bound.
fn reach(x: f64, d: f64, (lo, hi): (f64, f64)) -> Option<(f64, f64)> {
    let bound = if d < 0.0 { lo } else { hi };
    (d != 0.0).then(|| ((bound - x) / d, bound))
}

/// x + a d, with every variable whose bound the step reaches put exactly on it.
fn step_to(x: &[f64], d: &[f64], a: f64, bounds: &[(f64, f64)]) -> Vec<f64> {
    let moved = |((&x, &d), &bounds): ((&f64, &f64), &(f64, f64))| match reach(x, d, bounds) {
        Some((step, bound)) if step <= a => bound,
        _ => x + a * d,
    };
    x.iter().zip(d).zip(bounds).map(moved).collect()
}

/// The function along the direction of a line search.
#[derive(Clone, Copy)]
struct Trial {
    step: f64,
    value: f64,
    slope: f64,
}

/// The minimiser of the cubic through two trials, or the midpoint when that is not well defined or falls within a
/// tenth of the interval of either end.
fn interpolate(a: Trial, b: Trial) -> f64 {
    let middle = 0.5 * (a.step + b.step);
    if ![a.value, b.value, a.slope, b.slope]
        .iter()
        .all(|v| v.is_finite())
    {
        return middle;
    }
    let e1 = a.slope + b.slope - 3.0 * (a.value - b.value) / (a.step - b.step);
    let e2 = (e1 * e1 - a.slope * b.slope).sqrt() * (b.step - a.step).signum();
    let step = b.step - (b.step - a.step) * (b.slope + e2 - e1) / (b.slope - a.slope + 2.0 * e2);
    let (left, right) = (a.step.min(b.step), a.step.max(b.step));
    let margin = 0.1 * (right - left);
    if step.is_finite() && step > left + margin && step < right - margin {
        step
    } else {
        middle
    }
}

/// A step along `d` satisfying the strong Wolfe conditions (Nocedal and Wright, algorithms 3.5 and 3.6), at most to
/// the first bound. Returns the new point, its value and gradient; if no step satisfies them within the evaluation
/// budget, the lowest point found with sufficient decrease; `None` if there is none.
///
/// With `rounding`, the rounding error of the function, also a step that makes the slope much smaller while the
/// function stays the same within that error (Hager and Zhang's approximate Wolfe condition). Near the minimum of a
/// large function (an NLL of 1e5 has a rounding error of 3e-11) nothing else can be found.
fn line_search(
    fg: &mut Objective,
    now: &mut Outcome,
    d: &[f64],
    first: f64,
    bounds: &[(f64, f64)],
    rounding: Option<f64>,
) -> Option<(Vec<f64>, f64, Vec<f64>)> {
    let start = Trial {
        step: 0.0,
        value: now.f,
        slope: dot(&now.gradient, d),
    };
    let furthest = (0..d.len())
        .filter_map(|i| reach(now.x[i], d[i], bounds[i]))
        .fold(f64::INFINITY, |nearest, (step, _)| nearest.min(step));
    // the lowest trial with sufficient decrease so far, and the other end of the interval with a minimum
    let mut low = start;
    let mut low_point = None;
    let mut high: Option<Trial> = None;
    let mut step = first.min(furthest);
    for _ in 0..LINE_SEARCH_EVALUATIONS {
        let x = step_to(&now.x, d, step, bounds);
        let (value, gradient) = fg(&x);
        now.evaluations += 1;
        let trial = Trial {
            step,
            value,
            slope: dot(&gradient, d),
        };
        let grad_finite = gradient.iter().all(|g| g.is_finite());
        let is_flat = grad_finite && trial.slope.abs() <= -CURVATURE * start.slope;
        let is_same = |rounding: f64| {
            let is_flatter = trial.slope.abs() <= -0.1 * start.slope;
            trial.slope.is_finite()
                && trial.slope > start.slope
                && (value <= start.value && is_flat
                    || value <= start.value + rounding && is_flatter)
                && (low_point.is_none() || value <= low.value + rounding)
        };
        if value.is_finite()
            && grad_finite
            && value <= start.value + SUFFICIENT_DECREASE * step * start.slope
            && value < low.value
        {
            if is_flat {
                return Some((x, value, gradient));
            }
            if trial.slope * high.map_or(1.0, |high| high.step - low.step) >= 0.0 {
                high = Some(low);
            }
            low = trial;
            low_point = Some((x, value, gradient));
        } else if value.is_finite() && grad_finite && rounding.is_some_and(is_same) {
            return Some((x, value, gradient));
        } else {
            high = Some(trial);
        }
        step = match high {
            // not bracketed yet: still going down; stop at the bound, else go further
            None if low.step >= furthest => break,
            None => (4.0 * low.step).min(furthest),
            Some(high) if (high.step - low.step).abs() <= 1e-12 * low.step.abs().max(1e-12) => {
                break
            }
            Some(high) => interpolate(low, high),
        };
    }
    low_point
}

#[cfg(test)]
mod tests {
    use nalgebra::DVector;

    use super::*;

    #[test]
    fn rosenbrock_unbounded_and_bounded() {
        let mut rosen = |x: &[f64]| {
            let f = 100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2);
            let g = vec![
                -400.0 * x[0] * (x[1] - x[0] * x[0]) - 2.0 * (1.0 - x[0]),
                200.0 * (x[1] - x[0] * x[0]),
            ];
            (f, g)
        };
        let free = [(f64::NEG_INFINITY, f64::INFINITY); 2];
        let out = minimize(&mut rosen, &[-1.2, 1.0], &free, &Options::default());
        assert!(
            (out.x[0] - 1.0).abs() < 1e-6 && (out.x[1] - 1.0).abs() < 1e-6,
            "{out:?}"
        );
        assert!(out.message.starts_with("CONVERGENCE"));
        // x0 <= 0.5: the minimum is on the bound, at (0.5, 0.25)
        let out = minimize(
            &mut rosen,
            &[-1.2, 1.0],
            &[(f64::NEG_INFINITY, 0.5), (f64::NEG_INFINITY, f64::INFINITY)],
            &Options::default(),
        );
        assert_eq!(out.x[0], 0.5);
        assert!((out.x[1] - 0.25).abs() < 1e-6, "{out:?}");
    }

    #[test]
    fn a_quadratic_with_an_active_lower_bound() {
        // (x - 3)^2 + (y + 2)^2 with y >= 0: minimum at (3, 0)
        let mut f = |x: &[f64]| {
            (
                (x[0] - 3.0).powi(2) + (x[1] + 2.0).powi(2),
                vec![2.0 * (x[0] - 3.0), 2.0 * (x[1] + 2.0)],
            )
        };
        let out = minimize(
            &mut f,
            &[0.0, 5.0],
            &[(f64::NEG_INFINITY, f64::INFINITY), (0.0, 10.0)],
            &Options::default(),
        );
        assert!((out.x[0] - 3.0).abs() < 1e-8 && out.x[1] == 0.0, "{out:?}");
    }

    #[test]
    fn preconditioned_ill_conditioned_bounded_quadratic_converges_fast() {
        // Coupled ill-conditioned quadratic (cond ~ 1e5) with an active bound on x[2] >= 0.
        // Exact Hessian H; with preconditioning, active-set L-BFGS-B solves each face in ~1 step!
        let h = DMatrix::from_row_slice(
            3,
            3,
            &[
                10000.0, 9990.0, 50.0, 9990.0, 10000.0, 40.0, 50.0, 40.0, 10.0,
            ],
        );
        let x_star = DVector::from_vec(vec![1.5, -0.7, -2.0]);
        let mut fg = |x: &[f64]| {
            let xv = DVector::from_column_slice(x);
            let diff = &xv - &x_star;
            let hd = &h * &diff;
            let f = 0.5 * diff.dot(&hd);
            (f, hd.iter().copied().collect())
        };
        let bounds = [
            (f64::NEG_INFINITY, f64::INFINITY),
            (f64::NEG_INFINITY, f64::INFINITY),
            (0.0, 10.0),
        ];
        let x0 = [0.0, 0.0, 3.0];
        let out_plain = minimize(&mut fg, &x0, &bounds, &Options::default());
        let out_pre = minimize_preconditioned(&mut fg, &x0, &bounds, &Options::default(), &h);

        assert!(out_pre.message.starts_with("CONVERGENCE"), "{out_pre:?}");
        assert_eq!(out_pre.x[2], 0.0, "x[2] must sit on lower bound");
        assert!(
            (out_pre.f - out_plain.f).abs() < 1e-10,
            "f diff: {} vs {}",
            out_pre.f,
            out_plain.f
        );
        for i in 0..3 {
            assert!(
                (out_pre.x[i] - out_plain.x[i]).abs() < 1e-7,
                "x[{i}] mismatch"
            );
        }
        assert!(
            out_pre.evaluations < out_plain.evaluations,
            "preconditioned ({}) should beat plain ({})",
            out_pre.evaluations,
            out_plain.evaluations
        );
        assert!(
            out_pre.evaluations <= 12,
            "expected <= 12 evals, got {}",
            out_pre.evaluations
        );
    }

    #[test]
    fn preconditioned_indefinite_hessian_falls_back_cleanly() {
        let mut rosen = |x: &[f64]| {
            let f = 100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2);
            let g = vec![
                -400.0 * x[0] * (x[1] - x[0] * x[0]) - 2.0 * (1.0 - x[0]),
                200.0 * (x[1] - x[0] * x[0]),
            ];
            (f, g)
        };
        let bad_h = DMatrix::from_row_slice(2, 2, &[-1.0, 0.0, 0.0, -5.0]);
        let free = [(f64::NEG_INFINITY, f64::INFINITY); 2];
        let out =
            minimize_preconditioned(&mut rosen, &[-1.2, 1.0], &free, &Options::default(), &bad_h);
        assert!(out.message.starts_with("CONVERGENCE"), "{out:?}");
        assert!((out.x[0] - 1.0).abs() < 1e-6 && (out.x[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn non_finite_gradient_does_not_falsely_converge() {
        let bounds = [(f64::NEG_INFINITY, f64::INFINITY)];
        assert!(projected_gradient_norm(&[0.0], &[f64::NAN], &bounds).is_nan());
        assert!(projected_gradient_norm(&[0.0], &[f64::INFINITY], &bounds).is_nan());

        // Valid start at x = 0, but any non-zero step returns a finite lower value with NaN gradient.
        let mut fg = |x: &[f64]| {
            if x[0] == 0.0 {
                (10.0, vec![-2.0])
            } else {
                (9.0, vec![f64::NAN])
            }
        };
        let out = minimize(&mut fg, &[0.0], &bounds, &Options::default());
        assert!(
            !out.message.starts_with("CONVERGENCE"),
            "NaN gradient must not trigger convergence: {out:?}"
        );
    }
}
