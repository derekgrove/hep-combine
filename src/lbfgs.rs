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

use std::collections::VecDeque;

use nalgebra::{Cholesky, DMatrix, DVector, Dyn};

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

const C1: f64 = 1e-3;
const C2: f64 = 0.9;
const LINE_SEARCH_EVALUATIONS: usize = 20;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The largest component of the projected gradient: how far a unit steepest-descent step moves inside the bounds.
pub(crate) fn projected_gradient_norm(x: &[f64], g: &[f64], bounds: &[(f64, f64)]) -> f64 {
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
    let n = x0.len();
    let mut x: Vec<f64> = x0
        .iter()
        .zip(bounds)
        .map(|(&v, &(lo, hi))| v.clamp(lo, hi))
        .collect();
    let (mut f, mut g) = fg(&x);
    let mut evaluations = 1;
    let mut iterations = 0;
    // The last steps s = x_new - x and gradient changes y = g_new - g, newest last, with 1 / (s.y).
    let mut history: VecDeque<(Vec<f64>, Vec<f64>, f64)> = VecDeque::new();
    let done =
        |x: Vec<f64>, f: f64, gradient: Vec<f64>, iterations, evaluations, message: &str| Outcome {
            x,
            f,
            gradient,
            iterations,
            evaluations,
            message: message.to_string(),
        };

    if !f.is_finite() {
        return done(
            x,
            f,
            g,
            0,
            evaluations,
            "ABNORMAL: THE FUNCTION IS NOT FINITE AT THE START",
        );
    }
    if projected_gradient_norm(&x, &g, bounds) <= options.gtol {
        return done(
            x,
            f,
            g,
            0,
            evaluations,
            "CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL",
        );
    }
    loop {
        if iterations >= options.max_iterations {
            return done(
                x,
                f,
                g,
                iterations,
                evaluations,
                "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT",
            );
        }
        if evaluations >= options.max_evaluations {
            return done(
                x,
                f,
                g,
                iterations,
                evaluations,
                "STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT",
            );
        }

        // 1. free variables: not held at a bound by a gradient pushing outwards
        let free: Vec<bool> = (0..n)
            .map(|i| !((x[i] <= bounds[i].0 && g[i] > 0.0) || (x[i] >= bounds[i].1 && g[i] < 0.0)))
            .collect();

        // 2. direction: -H g over the free variables (two-loop recursion)
        let mut q: Vec<f64> = (0..n).map(|i| if free[i] { g[i] } else { 0.0 }).collect();
        let mut alphas = Vec::with_capacity(history.len());
        for (s, y, rho) in history.iter().rev() {
            let alpha = rho * dot(s, &q);
            for i in 0..n {
                q[i] -= alpha * y[i];
            }
            alphas.push(alpha);
        }
        if let Some((s, y, _)) = history.back() {
            let gamma = dot(s, y) / dot(y, y);
            q.iter_mut().for_each(|v| *v *= gamma);
        }
        for ((s, y, rho), alpha) in history.iter().zip(alphas.iter().rev()) {
            let beta = rho * dot(y, &q);
            for i in 0..n {
                q[i] += s[i] * (alpha - beta);
            }
        }
        let mut d: Vec<f64> = (0..n).map(|i| if free[i] { -q[i] } else { 0.0 }).collect();
        let slope = dot(&g, &d);
        // not downhill (or NaN): forget the history and go down the gradient
        if slope.is_nan() || slope >= 0.0 {
            history.clear();
            d = (0..n).map(|i| if free[i] { -g[i] } else { 0.0 }).collect();
        }

        // 3. line search, no further than the first bound along d
        let a_max = (0..n)
            .filter(|&i| d[i] != 0.0)
            .map(|i| {
                if d[i] < 0.0 {
                    (bounds[i].0 - x[i]) / d[i]
                } else {
                    (bounds[i].1 - x[i]) / d[i]
                }
            })
            .fold(f64::INFINITY, f64::min);
        let first = if history.is_empty() {
            1.0 / dot(&d, &d).sqrt()
        } else {
            1.0
        };
        let found = line_search(
            fg,
            &x,
            f,
            &g,
            &d,
            first.min(a_max),
            a_max,
            bounds,
            &mut evaluations,
        );
        let Some((x_new, f_new, g_new)) = found else {
            if !history.is_empty() {
                history.clear(); // try again from steepest descent
                continue;
            }
            return done(
                x,
                f,
                g,
                iterations,
                evaluations,
                "ABNORMAL: LINE SEARCH FAILED",
            );
        };

        let s: Vec<f64> = (0..n).map(|i| x_new[i] - x[i]).collect();
        let y: Vec<f64> = (0..n).map(|i| g_new[i] - g[i]).collect();
        let sy = dot(&s, &y);
        if sy > f64::EPSILON * dot(&y, &y) {
            if history.len() == options.memory {
                history.pop_front();
            }
            history.push_back((s, y, 1.0 / sy));
        }
        let f_old = f;
        (x, f, g) = (x_new, f_new, g_new);
        iterations += 1;

        if projected_gradient_norm(&x, &g, bounds) <= options.gtol {
            return done(
                x,
                f,
                g,
                iterations,
                evaluations,
                "CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL",
            );
        }
        if f_old - f <= options.ftol * f_old.abs().max(f.abs()).max(1.0) {
            return done(
                x,
                f,
                g,
                iterations,
                evaluations,
                "CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH",
            );
        }
    }
}

/// Diagonally equilibrated Cholesky factor of a symmetric free-variable Hessian sub-block $H_{FF}$:
/// factors $E = D H_{FF} D$ with $D_{ii} = 1/\sqrt{H_{ii}}$ so wide parameter-scale spreads remain
/// well-conditioned, and solves $H_{FF} z = q_F$ via $z = D E^{-1} (D q_F)$.
struct EquilibratedCholesky {
    d: Vec<f64>,
    chol: Cholesky<f64, Dyn>,
}

impl EquilibratedCholesky {
    fn from_submatrix(h: &DMatrix<f64>, free_idx: &[usize]) -> Option<Self> {
        let m = free_idx.len();
        if m == 0 || h.nrows() != h.ncols() {
            return None;
        }
        let dim = h.nrows();
        let mut d = Vec::with_capacity(m);
        for &idx in free_idx {
            if idx >= dim {
                return None;
            }
            let diag = h[(idx, idx)];
            if !diag.is_finite() || diag <= 0.0 {
                return None;
            }
            d.push(1.0 / diag.sqrt());
        }
        let mut eq = DMatrix::zeros(m, m);
        for r in 0..m {
            eq[(r, r)] = 1.0;
            for c in (r + 1)..m {
                let raw = 0.5 * (h[(free_idx[r], free_idx[c])] + h[(free_idx[c], free_idx[r])]);
                if !raw.is_finite() {
                    return None;
                }
                let v = raw * d[r] * d[c];
                eq[(r, c)] = v;
                eq[(c, r)] = v;
            }
        }
        let chol = eq.cholesky()?;
        let l = chol.l();
        for i in 0..m {
            let piv = l[(i, i)];
            if !piv.is_finite() || piv <= 1e-8 {
                return None;
            }
        }
        Some(Self { d, chol })
    }

    fn solve_free(&self, q_free: &[f64]) -> Vec<f64> {
        let m = self.d.len();
        let rhs = DVector::from_fn(m, |i, _| self.d[i] * q_free[i]);
        let sol = self.chol.solve(&rhs);
        (0..m).map(|i| self.d[i] * sol[i]).collect()
    }
}

/// Scale-invariant preconditioned EDM $\tfrac{1}{2} g_F^\top H_{FF}^{-1} g_F$ on the active
/// non-bound-held subspace using `hessian` (`REV-19`).
///
/// Returns `Some(0.0)` when every variable is held at a bound, `Some(edm)` when `H_{FF}` is
/// strictly positive definite, and `None` when `hessian` has mismatched shape or is not SPD.
fn precond_active_edm(
    x: &[f64],
    g: &[f64],
    bounds: &[(f64, f64)],
    hessian: &DMatrix<f64>,
) -> Option<f64> {
    let n = x.len();
    if hessian.nrows() != n || hessian.ncols() != n {
        return None;
    }
    let free_idx: Vec<usize> = (0..n)
        .filter(|&i| !((x[i] <= bounds[i].0 && g[i] > 0.0) || (x[i] >= bounds[i].1 && g[i] < 0.0)))
        .collect();
    if free_idx.is_empty() {
        return Some(0.0);
    }
    let chol = EquilibratedCholesky::from_submatrix(hessian, &free_idx)?;
    let g_f: Vec<f64> = free_idx.iter().map(|&i| g[i]).collect();
    let z_f = chol.solve_free(&g_f);
    let edm = 0.5 * dot(&g_f, &z_f);
    (edm.is_finite() && edm >= 0.0).then_some(edm)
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
    let mut x: Vec<f64> = x0
        .iter()
        .zip(bounds)
        .map(|(&v, &(lo, hi))| v.clamp(lo, hi))
        .collect();
    let (mut f, mut g) = fg(&x);
    let mut evaluations = 1;
    let mut iterations = 0;
    let mut history: VecDeque<(Vec<f64>, Vec<f64>, f64)> = VecDeque::new();
    let done =
        |x: Vec<f64>, f: f64, gradient: Vec<f64>, iterations, evaluations, message: &str| Outcome {
            x,
            f,
            gradient,
            iterations,
            evaluations,
            message: message.to_string(),
        };

    if !f.is_finite() || g.iter().any(|c| !c.is_finite()) {
        return done(
            x,
            f,
            g,
            0,
            evaluations,
            "ABNORMAL: THE FUNCTION IS NOT FINITE AT THE START",
        );
    }
    let valid_h = hessian.nrows() == n && hessian.ncols() == n;
    let edm_tol0 = 1e-12_f64.max(4.0 * f64::EPSILON * f.abs().max(1.0));
    let pg0_edm_ok = if valid_h {
        precond_active_edm(&x, &g, bounds, hessian).is_none_or(|e| e <= edm_tol0)
    } else {
        true
    };
    if projected_gradient_norm(&x, &g, bounds) <= options.gtol && pg0_edm_ok {
        return done(
            x,
            f,
            g,
            0,
            evaluations,
            "CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL",
        );
    }

    let mut cached_free_mask: Vec<bool> = Vec::new();
    let mut cached_free_idx: Vec<usize> = Vec::new();
    let mut cached_chol: Option<EquilibratedCholesky> = None;

    loop {
        if iterations >= options.max_iterations {
            return done(
                x,
                f,
                g,
                iterations,
                evaluations,
                "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT",
            );
        }
        if evaluations >= options.max_evaluations {
            return done(
                x,
                f,
                g,
                iterations,
                evaluations,
                "STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT",
            );
        }

        // 1. Active-set free mask: variables not held at a bound by an outward-pushing gradient
        let free: Vec<bool> = (0..n)
            .map(|i| !((x[i] <= bounds[i].0 && g[i] > 0.0) || (x[i] >= bounds[i].1 && g[i] < 0.0)))
            .collect();

        if free != cached_free_mask {
            history.clear();
            cached_free_idx = (0..n).filter(|&i| free[i]).collect();
            cached_chol = if valid_h {
                EquilibratedCholesky::from_submatrix(hessian, &cached_free_idx)
            } else {
                None
            };
            cached_free_mask = free;
        }

        if cached_free_idx.is_empty() {
            return done(
                x,
                f,
                g,
                iterations,
                evaluations,
                "CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL",
            );
        }

        // 2. Two-loop recursion on the active free subspace with initial metric H_{FF}^{-1}
        let mut q = vec![0.0; n];
        for &i in &cached_free_idx {
            q[i] = g[i];
        }
        let mut alphas = Vec::with_capacity(history.len());
        for (s, y, rho) in history.iter().rev() {
            let alpha = rho * dot(s, &q);
            for &i in &cached_free_idx {
                q[i] -= alpha * y[i];
            }
            alphas.push(alpha);
        }

        if let Some(ref chol) = cached_chol {
            let q_f: Vec<f64> = cached_free_idx.iter().map(|&i| q[i]).collect();
            let z_f = chol.solve_free(&q_f);
            for (&i, &z) in cached_free_idx.iter().zip(&z_f) {
                q[i] = z;
            }
        } else if let Some((s, y, _)) = history.back() {
            let yy = dot(y, y);
            if yy > 0.0 {
                let gamma = dot(s, y) / yy;
                for &i in &cached_free_idx {
                    q[i] *= gamma;
                }
            }
        }

        for ((s, y, rho), alpha) in history.iter().zip(alphas.iter().rev()) {
            let beta = rho * dot(y, &q);
            for &i in &cached_free_idx {
                q[i] += s[i] * (alpha - beta);
            }
        }

        let mut d = vec![0.0; n];
        for &i in &cached_free_idx {
            d[i] = -q[i];
        }
        let mut used_precond_step = cached_chol.is_some();
        let mut slope = dot(&g, &d);

        // Downhill safety guard: clear history -> try pure -H_{FF}^{-1} g_F -> steepest descent -g_F
        if slope.is_nan() || slope >= 0.0 {
            history.clear();
            if let Some(ref chol) = cached_chol {
                let g_f: Vec<f64> = cached_free_idx.iter().map(|&i| g[i]).collect();
                let z_f = chol.solve_free(&g_f);
                d.fill(0.0);
                for (&i, &z) in cached_free_idx.iter().zip(&z_f) {
                    d[i] = -z;
                }
                slope = dot(&g, &d);
            }
            if slope.is_nan() || slope >= 0.0 {
                used_precond_step = false;
                d.fill(0.0);
                for &i in &cached_free_idx {
                    d[i] = -g[i];
                }
            }
        }

        // 3. Strong-Wolfe line search, never past the first bound along d
        let a_max = cached_free_idx
            .iter()
            .copied()
            .filter(|&i| d[i] != 0.0)
            .map(|i| {
                if d[i] < 0.0 {
                    (bounds[i].0 - x[i]) / d[i]
                } else {
                    (bounds[i].1 - x[i]) / d[i]
                }
            })
            .fold(f64::INFINITY, f64::min);

        let first = if history.is_empty() && !used_precond_step {
            let dn = dot(&d, &d).sqrt();
            if dn > 0.0 && dn.is_finite() {
                1.0 / dn
            } else {
                1.0
            }
        } else {
            // Newton scale when preconditioned (or whenever L-BFGS history is populated)
            1.0
        };

        let found = line_search_preconditioned(
            fg,
            &x,
            f,
            &g,
            &d,
            first.min(a_max),
            a_max,
            bounds,
            &mut evaluations,
        );
        let Some((x_new, f_new, g_new)) = found else {
            if !history.is_empty() {
                history.clear();
                continue;
            }
            if cached_chol.is_some() {
                // Drop stale preconditioner on this active set and retry with steepest descent.
                cached_chol = None;
                continue;
            }
            return done(
                x,
                f,
                g,
                iterations,
                evaluations,
                "ABNORMAL: LINE SEARCH FAILED",
            );
        };

        let mut s = vec![0.0; n];
        let mut y = vec![0.0; n];
        for &i in &cached_free_idx {
            s[i] = x_new[i] - x[i];
            y[i] = g_new[i] - g[i];
        }
        let sy = dot(&s, &y);
        if sy > f64::EPSILON * dot(&y, &y) {
            if history.len() == options.memory {
                history.pop_front();
            }
            history.push_back((s, y, 1.0 / sy));
        }

        let f_old = f;
        (x, f, g) = (x_new, f_new, g_new);
        iterations += 1;

        let edm_tol = 1e-12_f64.max(4.0 * f64::EPSILON * f.abs().max(1.0));
        let precond_edm = if valid_h {
            precond_active_edm(&x, &g, bounds, hessian)
        } else {
            None
        };
        if projected_gradient_norm(&x, &g, bounds) <= options.gtol
            && precond_edm.is_none_or(|e| e <= edm_tol)
        {
            return done(
                x,
                f,
                g,
                iterations,
                evaluations,
                "CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL",
            );
        }
        if f_old - f <= options.ftol * f_old.abs().max(f.abs()).max(1.0) {
            // If stale L-BFGS history stalled on a weak direction while preconditioned EDM is
            // still high, reset history once so the next step applies pure -H_{FF}^{-1} g_F.
            if !history.is_empty() && precond_edm.is_some_and(|e| e > 1e-6_f64.max(edm_tol)) {
                history.clear();
                continue;
            }
            return done(
                x,
                f,
                g,
                iterations,
                evaluations,
                "CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH",
            );
        }
    }
}

/// x + a d, with every variable whose bound the step reaches put exactly on it.
fn step_to(x: &[f64], d: &[f64], a: f64, bounds: &[(f64, f64)]) -> Vec<f64> {
    (0..x.len())
        .map(|i| {
            let (lo, hi) = bounds[i];
            if d[i] < 0.0 && (lo - x[i]) / d[i] <= a {
                lo
            } else if d[i] > 0.0 && (hi - x[i]) / d[i] <= a {
                hi
            } else {
                x[i] + a * d[i]
            }
        })
        .collect()
}

/// The minimiser of the cubic through (a, f, f') at two points, or the midpoint when that is not well defined or
/// falls within a tenth of the interval of either end.
fn interpolate(lo: (f64, f64, f64), hi: (f64, f64, f64)) -> f64 {
    let ((a1, f1, d1), (a2, f2, d2)) = (lo, hi);
    let mid = 0.5 * (a1 + a2);
    if !(f1.is_finite() && f2.is_finite() && d1.is_finite() && d2.is_finite()) {
        return mid;
    }
    let e1 = d1 + d2 - 3.0 * (f1 - f2) / (a1 - a2);
    let e2 = (e1 * e1 - d1 * d2).sqrt() * (a2 - a1).signum();
    let a = a2 - (a2 - a1) * (d2 + e2 - e1) / (d2 - d1 + 2.0 * e2);
    let (left, right) = (a1.min(a2), a1.max(a2));
    let margin = 0.1 * (right - left);
    if a.is_finite() && a > left + margin && a < right - margin {
        a
    } else {
        mid
    }
}

/// A step along `d` from `x` satisfying the strong Wolfe conditions (Nocedal and Wright, algorithms 3.5 and 3.6),
/// at most `a_max`. Returns the new point, its value and gradient; if no step satisfies them within the
/// evaluation budget, the lowest point found with sufficient decrease; `None` if there is none.
#[allow(clippy::too_many_arguments)]
fn line_search(
    fg: &mut Objective,
    x: &[f64],
    f0: f64,
    g0: &[f64],
    d: &[f64],
    first: f64,
    a_max: f64,
    bounds: &[(f64, f64)],
    evaluations: &mut usize,
) -> Option<(Vec<f64>, f64, Vec<f64>)> {
    let slope0 = dot(g0, d);
    // (step, value, slope) at the low end (lowest value with sufficient decrease so far) and the high end.
    let mut lo = (0.0, f0, slope0);
    let mut lo_point: Option<(Vec<f64>, f64, Vec<f64>)> = None;
    let mut hi: Option<(f64, f64, f64)> = None;
    let mut a = first;
    for _ in 0..LINE_SEARCH_EVALUATIONS {
        let point = step_to(x, d, a, bounds);
        let (f, g) = fg(&point);
        *evaluations += 1;
        let slope = dot(&g, d);
        if !f.is_finite() || f > f0 + C1 * a * slope0 || f >= lo.1 {
            hi = Some((a, f, slope));
        } else {
            if slope.abs() <= -C2 * slope0 {
                return Some((point, f, g));
            }
            let toward_hi = match hi {
                Some(h) => h.0 - lo.0,
                None => 1.0,
            };
            if slope * toward_hi >= 0.0 {
                hi = Some(lo);
            }
            lo = (a, f, slope);
            lo_point = Some((point, f, g));
        }
        a = match hi {
            // not bracketed yet: still going down; stop at the bound, else go further
            None if lo.0 >= a_max => return lo_point,
            None => (4.0 * lo.0).min(a_max),
            Some(h) if (h.0 - lo.0).abs() <= 1e-12 * lo.0.abs().max(1e-12) => break,
            Some(h) => interpolate(lo, h),
        };
    }
    lo_point
}

/// Strong-Wolfe line search for [`minimize_preconditioned`] with an IEEE-754 roundoff guard
/// (Hager–Zhang approximate Wolfe condition): when `x` is already near the minimum of a large-|f|
/// objective (e.g. `|NLL| ~ 1e5`, 1 ULP ~ `3e-11`), a unit Newton step `a = 1` can slash the
/// directional derivative by orders of magnitude while `f` ties `f0` to within a few ULPs.
/// Accepting such a step prevents burning 20 line-search bisections inside floating-point noise.
#[allow(clippy::too_many_arguments)]
fn line_search_preconditioned(
    fg: &mut Objective,
    x: &[f64],
    f0: f64,
    g0: &[f64],
    d: &[f64],
    first: f64,
    a_max: f64,
    bounds: &[(f64, f64)],
    evaluations: &mut usize,
) -> Option<(Vec<f64>, f64, Vec<f64>)> {
    let slope0 = dot(g0, d);
    let f_eps = 4.0 * f64::EPSILON * f0.abs().max(1.0);
    let mut lo = (0.0, f0, slope0);
    let mut lo_point: Option<(Vec<f64>, f64, Vec<f64>)> = None;
    let mut hi: Option<(f64, f64, f64)> = None;
    let mut a = first;
    for _ in 0..LINE_SEARCH_EVALUATIONS {
        let point = step_to(x, d, a, bounds);
        let (f, g) = fg(&point);
        *evaluations += 1;
        let slope = dot(&g, d);
        let exact_decrease = f.is_finite() && f <= f0 + C1 * a * slope0 && f < lo.1;
        if exact_decrease {
            if slope.abs() <= -C2 * slope0 {
                return Some((point, f, g));
            }
            let toward_hi = match hi {
                Some(h) => h.0 - lo.0,
                None => 1.0,
            };
            if slope * toward_hi >= 0.0 {
                hi = Some(lo);
            }
            lo = (a, f, slope);
            lo_point = Some((point, f, g));
        } else if f.is_finite()
            && slope.is_finite()
            && slope > slope0
            && (f <= f0 && slope.abs() <= -C2 * slope0
                || f <= f0 + f_eps && slope.abs() <= 0.1 * (-slope0))
            && (lo_point.is_none() || f <= lo.1 + f_eps)
        {
            // Hager–Zhang approximate Wolfe acceptance within IEEE-754 roundoff of `f0`.
            return Some((point, f, g));
        } else {
            hi = Some((a, f, slope));
        }
        a = match hi {
            None if lo.0 >= a_max => return lo_point,
            None => (4.0 * lo.0).min(a_max),
            Some(h) if (h.0 - lo.0).abs() <= 1e-12 * lo.0.abs().max(1e-12) => break,
            Some(h) => interpolate(lo, h),
        };
    }
    lo_point
}

#[cfg(test)]
mod tests {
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
}
