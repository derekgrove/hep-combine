//! Whether a point is a minimum within the bounds, judged without units (`REV-19` / Q7).

use nalgebra::DMatrix;

use crate::equilibrated::{selected, Equilibrated};
use crate::model::Model;

/// How much lower the NLL could get along a direction without curvature, within the box of the parameters, for a
/// point that still counts as a minimum.
const FLAT_TOLERANCE: f64 = 5e-4;

/// Which variables are held at a bound: on their lower bound with a positive gradient, or on their upper bound with
/// a negative one (the minimiser would push them out). Uses scale-aware bound tolerances.
pub(super) fn held_at_bound(x: &[f64], gradient: &[f64], bounds: &[(f64, f64)]) -> Vec<bool> {
    let is_held = |((&x, &slope), &(lo, hi)): ((&f64, &f64), &(f64, f64))| {
        let span = hi - lo;
        let tolerance = |bound: f64| {
            let relative = 1e-12 * bound.abs().max(1.0);
            if span.is_finite() && span > 0.0 {
                relative.min(1e-9 * span).max(1e-15 * span)
            } else {
                relative
            }
        };
        (lo.is_finite() && x <= lo + tolerance(lo) && slope > 0.0)
            || (hi.is_finite() && x >= hi - tolerance(hi) && slope < 0.0)
    };
    x.iter().zip(gradient).zip(bounds).map(is_held).collect()
}

/// The largest EDM of a minimum: 1e-6, or the rounding error of the NLL.
fn edm_tolerance(nll: f64) -> f64 {
    1e-6_f64.max(4.0 * f64::EPSILON * nll.abs().max(1.0))
}

/// The bounds of a parameter, or where it has none 5 widths of its constraint from `x` (for a parameter without
/// one, ten times its size).
fn effective_box(model: &Model, k: usize, x: f64, (lo, hi): (f64, f64)) -> (f64, f64) {
    let or_one = |width: f64, is_valid: bool| if is_valid { width } else { 1.0 };
    let constraint = model.constraints.iter().find(|c| c.index == k);
    let reach = if model.is_constraint_ignored(k) {
        10.0 * x.abs().max(1.0)
    } else if let Some(c) = constraint {
        let sigma = 0.5 * (c.sigma_up + c.sigma_down);
        5.0 * or_one(sigma, sigma.is_finite() && sigma > 0.0)
    } else if model.poisson.contains(&k) {
        let events = model.gobs[k];
        5.0 * or_one(events.sqrt(), events.is_finite() && events > 1.0)
    } else if k < model.n_lnn {
        5.0
    } else {
        10.0 * x.abs().max(1.0)
    };
    let lo = if lo.is_finite() { lo } else { x - reach };
    let hi = if hi.is_finite() { hi } else { x + reach };
    if hi >= lo {
        (lo, hi)
    } else {
        (x, x)
    }
}

/// The length in t of the part of the line x + t w inside `boxes`, 0 if it has no end. Because `|g . w|` times this
/// does not change when `w` is multiplied by a number, it does not depend on the parameters' scales.
fn length_in_box(x: &[f64], boxes: &[(f64, f64)], w: &[f64]) -> f64 {
    let (mut first, mut last) = (f64::NEG_INFINITY, f64::INFINITY);
    for ((x, (lo, hi)), w) in x.iter().zip(boxes).zip(w) {
        if w.is_finite() && w.abs() > 1e-30 {
            let (a, b) = ((lo - x) / w, (hi - x) / w);
            first = first.max(a.min(b));
            last = last.min(a.max(b));
        }
    }
    if first.is_finite() && last.is_finite() && last >= first {
        last - first
    } else {
        0.0
    }
}

/// Scale-invariant stationarity predicate using a Hessian matrix `h` on `free`:
/// - Free set `F` excludes bound-held variables.
/// - Stiff subspace (`lambda_j > 1e-8 * lambda_max` of the diagonally equilibrated Hessian):
///   `EDM_F <= max(1e-6, 4 * EPS * max(|nll|, 1.0))`.
/// - Flat subspace (`|lambda_j| <= 1e-8 * lambda_max` or zero diagonal):
///   `|g . v| * L_v <= 5e-4` (unit-free achievable NLL decrease inside the effective parameter box).
/// - Any significant negative eigenvalue (`lambda_j < -1e-8 * lambda_max`) is rejected.
pub(crate) fn is_stationary_with_hessian(
    model: &Model,
    free: &[usize],
    h: &DMatrix<f64>,
    x: &[f64],
    grad: &[f64],
    bounds: &[(f64, f64)],
    nll: f64,
) -> bool {
    let n = x.len();
    if !nll.is_finite()
        || h.shape() != (n, n)
        || grad.len() != n
        || bounds.len() != n
        || free.len() != n
        || grad.iter().any(|g| !g.is_finite())
    {
        return false;
    }
    let held = held_at_bound(x, grad, bounds);
    let moving: Vec<usize> = (0..n).filter(|&i| !held[i]).collect();
    if moving.is_empty() {
        return true;
    }
    let tolerance = edm_tolerance(nll);
    if let Some(factor) = Equilibrated::new(h, &moving).and_then(|e| e.cholesky(1e-8)) {
        let edm = 0.5 * factor.quadratic_form(&selected(grad, &moving));
        if edm.is_finite() {
            return (0.0..=tolerance).contains(&edm);
        }
    }

    // flat or semi-definite: the stiff and the flat directions of the equilibrated Hessian
    let effective = |&i: &usize| effective_box(model, free[i], x[i], bounds[i]);
    let mut curved = Vec::with_capacity(moving.len());
    for &i in &moving {
        let curvature = h[(i, i)];
        if !curvature.is_finite() || curvature < -1e-12 {
            return false;
        }
        if curvature > 0.0 {
            curved.push(i);
        } else {
            let (lo, hi) = effective(&i);
            if grad[i].abs() * (hi - lo) > FLAT_TOLERANCE {
                return false;
            }
        }
    }
    if curved.is_empty() {
        return true;
    }
    let Some(Equilibrated { scale, matrix }) = Equilibrated::new(h, &curved) else {
        return false;
    };
    let eigen = matrix.symmetric_eigen();
    let largest = eigen
        .eigenvalues
        .iter()
        .fold(0.0, |max: f64, v| max.max(v.abs()));
    if largest <= 0.0 || eigen.eigenvalues.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let boxes: Vec<(f64, f64)> = curved.iter().map(effective).collect();
    let x_curved: Vec<f64> = curved.iter().map(|&i| x[i]).collect();
    let slope = scale.component_mul(&selected(grad, &curved));
    let mut edm = 0.0;
    for (direction, &curvature) in eigen.eigenvectors.column_iter().zip(&eigen.eigenvalues) {
        let along = slope.dot(&direction);
        if curvature < -1e-8 * largest {
            return false;
        } else if curvature > 1e-8 * largest {
            edm += 0.5 * along * along / curvature;
        } else {
            let w: Vec<f64> = scale.iter().zip(&direction).map(|(d, v)| d * v).collect();
            if along.abs() * length_in_box(&x_curved, &boxes, &w) > FLAT_TOLERANCE {
                return false;
            }
        }
    }
    edm.is_finite() && edm <= tolerance
}

/// Scale-invariant diagonal-EDM stationarity check used when no full Hessian is known: requires
/// `0.5 * sum_F g_k^2 / H_kk <= max(1e-6, 4 * EPS * max(|nll|, 1.0))` and `|g_k| * L_k <= 5e-4` on any exactly flat
/// (`H_kk == 0`) coordinate. `curvature` has H_kk for every parameter of the model.
pub(super) fn is_stationary_with_diagonal(
    model: &Model,
    free: &[usize],
    curvature: &[f64],
    x: &[f64],
    grad: &[f64],
    bounds: &[(f64, f64)],
    nll: f64,
) -> bool {
    if !nll.is_finite() || grad.iter().any(|g| !g.is_finite()) {
        return false;
    }
    let held = held_at_bound(x, grad, bounds);
    let mut edm = 0.0;
    for i in (0..x.len()).filter(|&i| !held[i]) {
        let k = free[i];
        if curvature[k] > 0.0 && curvature[k].is_finite() {
            edm += 0.5 * grad[i] * grad[i] / curvature[k];
        } else if curvature[k] == 0.0 && model.exotic_constraints.is_empty() {
            let (lo, hi) = effective_box(model, k, x[i], bounds[i]);
            if grad[i].abs() * (hi - lo) > FLAT_TOLERANCE {
                return false;
            }
        } else {
            // the diagonal leaves out the curvature of exotic constraints: let the Newton steps of `fit` decide
            return false;
        }
    }
    edm.is_finite() && edm <= edm_tolerance(nll)
}
