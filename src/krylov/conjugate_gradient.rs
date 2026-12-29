//! Linear systems with the Hessian by preconditioned conjugate gradients.

use nalgebra::DMatrix;
use rayon::prelude::*;

use super::{
    add_scaled, dot, fixed_mask, free_parameters, hessian_diag, squared_length, HessianProducts,
};
use crate::model::Model;

/// Outcome of a matrix-free Jacobi-preconditioned Conjugate Gradient solve $H_{\text{free}} u = \text{rhs}$.
#[derive(Debug, Clone)]
pub struct PcgResult {
    /// Solution vector `u` in full `Model::names` coordinates (fixed/constant entries are `0.0`).
    pub solution: Vec<f64>,
    /// True Euclidean residual norm `||H_free * u - rhs_free||_2`.
    pub residual_norm: f64,
    /// Scale-invariant preconditioned relative residual norm
    /// `||r||_{M^-1} / ||rhs_free||_{M^-1} = sqrt(r^T M^-1 r) / sqrt(b^T M^-1 b)`.
    pub relative_residual: f64,
    /// Number of PCG iterations (HVP evaluations during iteration).
    pub iterations: usize,
    /// Whether `relative_residual <= tol` without encountering non-positive curvature.
    pub converged: bool,
    /// Whether PCG detected a non-positive curvature direction (`p^T H p <= 0`).
    pub negative_curvature: bool,
}

/// The metric of the conjugate gradients: [`hessian_diag`] of the parameters `free`, 1 where that is 0.
pub(super) fn metric(model: &Model, params: &[f64], free: &[usize]) -> Vec<f64> {
    let diagonal = hessian_diag(model, params);
    let or_one = |d: f64| if d.is_finite() && d > 1e-30 { d } else { 1.0 };
    free.iter().map(|&k| or_one(diagonal[k])).collect()
}

/// Solve $H_{\text{free}}(\theta) \mathbf{u} = \mathbf{rhs}_{\text{free}}$ matrix-free using
/// Jacobi-preconditioned Conjugate Gradient with [`hessian_diag`] preconditioning.
///
/// `params` and `rhs` have length `model.names.len()`. Indices in `fixed` and `model.constant`
/// are held out of the linear system (`solution[k] == 0.0`).
pub fn hinv_solve(
    model: &Model,
    params: &[f64],
    fixed: &[usize],
    rhs: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<PcgResult, String> {
    let n = model.names.len();
    for (what, length) in [("params", params.len()), ("rhs", rhs.len())] {
        if length != n {
            return Err(format!(
                "hinv_solve: {what} length {length} does not match model parameter count {n}"
            ));
        }
    }
    if !(tol > 0.0 && tol.is_finite()) {
        return Err(format!("hinv_solve: tol must be finite and > 0, got {tol}"));
    }

    let free = free_parameters(model, fixed);
    let rhs: Vec<f64> = free.iter().map(|&k| rhs[k]).collect();
    let metric = metric(model, params, &free);
    let inverse: Vec<f64> = metric.iter().map(|m| 1.0 / m).collect();
    let mut result = PcgResult {
        solution: vec![0.0; n],
        residual_norm: 0.0,
        relative_residual: 0.0,
        iterations: 0,
        converged: true,
        negative_curvature: false,
    };
    let mut size2 = squared_length(&rhs, &inverse);
    let rhs_size = size2.sqrt();
    if !rhs_size.is_finite() || rhs_size == 0.0 {
        return Ok(result);
    }

    // EXT-27: convergence is judged in the metric, not by the length of the residual, so that parameters whose units
    // differ by a factor of 1e9 do not stop the iteration early.
    let target = tol * rhs_size;
    let mut scratch = model.new_dual_scratch();
    let mut hessian = HessianProducts::new(model, params, &free, &mut scratch);
    let true_residual = |hessian: &mut HessianProducts<'_>, solution: &[f64]| -> Vec<f64> {
        let product = hessian.times(solution);
        rhs.iter().zip(&product).map(|(b, h)| b - h).collect()
    };
    let mut solution = vec![0.0; free.len()];
    let mut residual = rhs.clone();
    let mut direction = vec![0.0; free.len()];
    let mut beta = 0.0;
    result.converged = false;
    while result.iterations < max_iter {
        for ((d, r), weight) in direction.iter_mut().zip(&residual).zip(&inverse) {
            *d = r * weight + beta * *d;
        }
        let product = hessian.times(&direction);
        result.iterations += 1;
        let curvature = dot(&direction, &product);
        let length2 = squared_length(&direction, &metric);
        if !curvature.is_finite() || curvature <= 1e-14 * length2.max(f64::MIN_POSITIVE) {
            result.negative_curvature = true;
            break;
        }
        let step = size2 / curvature;
        add_scaled(&mut solution, step, &direction);
        add_scaled(&mut residual, -step, &product);
        let mut next = squared_length(&residual, &inverse);
        let looks_converged = next.sqrt() <= target;
        if looks_converged {
            // The recurrence drifts on badly conditioned systems: look at the true residual, and start again from it
            // if it is not small.
            residual = true_residual(&mut hessian, &solution);
            next = squared_length(&residual, &inverse);
            if next.sqrt() <= 2.0 * target {
                result.converged = true;
                break;
            }
        }
        if !next.is_finite() {
            break;
        }
        beta = if looks_converged { 0.0 } else { next / size2 };
        size2 = next;
    }

    if !result.converged {
        residual = true_residual(&mut hessian, &solution);
    }
    result.residual_norm = dot(&residual, &residual).sqrt();
    result.relative_residual = squared_length(&residual, &inverse).sqrt() / rhs_size;
    result.converged |= !result.negative_curvature && result.relative_residual <= 2.0 * tol;
    for (&k, value) in free.iter().zip(solution) {
        result.solution[k] = value;
    }
    Ok(result)
}

/// The most iterations for a system of `n` parameters.
pub(super) fn max_iterations(n: usize) -> usize {
    (2 * n).clamp(100, 4000)
}

/// Compute the exact $K \times K$ POI covariance submatrix $(H_{\text{free}}^{-1})_{\text{POI},\text{POI}}$
/// via **only $K$ matrix-free PCG solves** (e.g. $K = 1$ solve even for $N = 2{,}000$ nuisances).
pub fn poi_covariance_matrix_free(
    model: &Model,
    params: &[f64],
    fixed: &[usize],
    poi_indices: &[usize],
    tol: f64,
) -> Result<DMatrix<f64>, String> {
    let failed = |what: String| format!("poi_covariance_matrix_free: {what}");
    let n = model.names.len();
    if params.len() != n {
        return Err(failed(format!(
            "params length {} does not match model parameter count {n}",
            params.len()
        )));
    }
    if let Some(poi) = poi_indices.iter().find(|&&poi| poi >= n) {
        return Err(failed(format!(
            "POI index {poi} out of range (model has {n} parameters)"
        )));
    }
    let is_fixed = fixed_mask(model, fixed);
    let n_free = is_fixed.iter().filter(|&&is_fixed| !is_fixed).count();
    let column = |&poi: &usize| {
        if is_fixed[poi] {
            return Ok(vec![0.0; n]);
        }
        let mut unit = vec![0.0; n];
        unit[poi] = 1.0;
        let solved = hinv_solve(model, params, fixed, &unit, tol, max_iterations(n_free))?;
        let name = &model.names[poi];
        if solved.negative_curvature {
            return Err(failed(format!(
                "Hessian is not positive definite along POI '{name}'"
            )));
        }
        if !solved.converged {
            return Err(failed(format!(
                "PCG did not converge for POI '{name}' (iters={}, rel_res={:.3e})",
                solved.iterations, solved.relative_residual
            )));
        }
        Ok(solved.solution)
    };
    let columns: Vec<Result<Vec<f64>, String>> = poi_indices.par_iter().map(column).collect();
    let columns = columns.into_iter().collect::<Result<Vec<_>, _>>()?;
    let k = poi_indices.len();
    let covariance = DMatrix::from_fn(k, k, |a, b| columns[a][poi_indices[b]]);
    Ok((&covariance + covariance.transpose()) * 0.5)
}
