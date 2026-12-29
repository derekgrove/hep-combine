//! The covariance of the fitted parameters from the Hessian at the minimum.

use nalgebra::DMatrix;

use super::problem::{FreeNll, Held};
use crate::equilibrated::Equilibrated;
use crate::error::{EngineError, EngineResult};
use crate::krylov::{directional_decomposition, hvp, DirectionalDecomposition};
use crate::model::Model;

/// Second-order curvature and covariance diagnostics produced by [`hesse`].
#[derive(Debug, Clone)]
pub struct Covariance {
    /// Free parameter names (excluding fixed and constant parameters).
    pub names: Vec<String>,
    /// Symmetric Hessian matrix on the free parameters.
    pub hessian: DMatrix<f64>,
    /// Inverse Hessian on the non-bound-held free block (zeros on bound-held rows/cols; NaN if not SPD).
    pub covariance: DMatrix<f64>,
    /// Parameter uncertainties `sqrt(diag(covariance))` (`NaN` if not SPD).
    pub errors: Vec<f64>,
    /// Ascending eigenvalues of `hessian`.
    pub eigenvalues: Vec<f64>,
    /// Corresponding eigenvectors as columns.
    pub eigenvectors: DMatrix<f64>,
    /// Whether the non-bound-held free Hessian block is strictly positive definite (`EXT-16`/`EXT-26`).
    pub positive_definite: bool,
    /// Free parameters held at an active box bound by their gradient.
    pub at_bound: Vec<String>,
}

impl Covariance {
    /// Verify finiteness and strict positive-definiteness of the free-block Hessian, returning
    /// [`EngineError::NonFinite`] or [`EngineError::SingularHessian`] on failure (`ARCH-04`).
    pub fn check_spd(&self) -> EngineResult<()> {
        if !self.hessian.iter().all(|v| v.is_finite()) {
            return Err(EngineError::non_finite(
                "hesse",
                "Hessian contains non-finite entries",
            ));
        }
        if !self.positive_definite {
            return Err(EngineError::singular_hessian(
                "hesse",
                "Hessian not positive definite",
            ));
        }
        Ok(())
    }

    /// From the Hessian at the point `x` of the free parameters, where the NLL is `value`. Parameters that their
    /// gradient holds on a bound have no variance, and the others have the inverse of the Hessian over themselves
    /// alone, as Combine's Hesse has it (`EXT-26`).
    pub(super) fn at(
        nll: &mut FreeNll,
        names: Vec<String>,
        x: &[f64],
        value: f64,
        gradient: &[f64],
        hessian: DMatrix<f64>,
    ) -> Self {
        let n = x.len();
        let undefined = DMatrix::from_element(n, n, f64::NAN);
        if n == 0 || !value.is_finite() || hessian.iter().any(|v| !v.is_finite()) {
            return Covariance {
                names,
                hessian,
                covariance: undefined.clone(),
                errors: vec![f64::NAN; n],
                eigenvalues: vec![f64::NAN; n],
                eigenvectors: undefined,
                positive_definite: n == 0 && value.is_finite(),
                at_bound: Vec::new(),
            };
        }
        let eigen = hessian.clone().symmetric_eigen();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
        let moving = nll.moving(x, gradient);
        let on_bound = (0..n).filter(|i| !moving.contains(i));
        let at_bound = on_bound.map(|i| names[i].clone()).collect();
        let free: Vec<usize> = moving.iter().map(|&i| nll.free[i]).collect();
        let block = hessian.select_rows(&moving).select_columns(&moving);
        let inverse = definite_inverse(nll.model, nll.expand(x), &free, &block);
        let covariance = match &inverse {
            Some(inverse) => {
                let mut covariance = DMatrix::zeros(n, n);
                for (r, &i) in moving.iter().enumerate() {
                    for (c, &k) in moving.iter().enumerate() {
                        covariance[(i, k)] = inverse[(r, c)];
                    }
                }
                covariance
            }
            None => undefined,
        };
        Covariance {
            names,
            errors: covariance.diagonal().iter().map(|v| v.sqrt()).collect(),
            covariance,
            eigenvalues: order.iter().map(|&i| eigen.eigenvalues[i]).collect(),
            eigenvectors: eigen.eigenvectors.select_columns(&order),
            hessian,
            positive_definite: inverse.is_some(),
            at_bound,
        }
    }
}

/// The inverse of the Hessian over the parameters `free` of the model, if it is positive definite beyond the noise of
/// its finite differences: not with a direction in which the likelihood is flat (`EXT-16` / `EXT-26`).
fn definite_inverse(
    model: &Model,
    point: &[f64],
    free: &[usize],
    hessian: &DMatrix<f64>,
) -> Option<DMatrix<f64>> {
    let n = free.len();
    if n == 0 {
        return Some(DMatrix::zeros(0, 0));
    }
    let all: Vec<usize> = (0..n).collect();
    let equilibrated = Equilibrated::new(hessian, &all)?;

    // A parameter that nothing depends on has a diagonal element that is only roundoff. One of a very different scale
    // has a small one too, but its exact curvature is positive.
    let diagonal = hessian.diagonal();
    for (&k, &curvature) in free.iter().zip(&diagonal) {
        if curvature <= 1e-12 * diagonal.max() {
            let mut direction = vec![0.0; model.names.len()];
            direction[k] = 1.0;
            let exact = hvp(model, point, &direction)[k];
            let scale = point[k].abs().max(1.0);
            if !exact.is_finite() || exact <= 0.0 || exact * scale * scale <= 1e-14 {
                return None;
            }
        }
    }

    let eigen = equilibrated.matrix.clone().symmetric_eigen();
    if eigen.eigenvalues.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let (weakest, smallest) = eigen.eigenvalues.argmin();
    if smallest <= 1e-12 {
        return None;
    }
    if smallest < 1e-6 {
        let mut direction = vec![0.0; model.names.len()];
        for (r, &k) in free.iter().enumerate() {
            direction[k] = equilibrated.scale[r] * eigen.eigenvectors[(r, weakest)];
        }
        if is_flat_along(model, point, free, &direction) {
            return None;
        }
    }

    let is_valid = |inverse: &DMatrix<f64>| {
        inverse.iter().all(|v| v.is_finite()) && inverse.diagonal().iter().all(|v| *v >= 0.0)
    };
    let factor = equilibrated.cholesky(0.0);
    let inverse = factor.map(|factor| factor.inverse()).filter(is_valid);
    inverse.or_else(|| hessian.clone().try_inverse().filter(is_valid))
}

/// Whether the likelihood is flat along `direction`, from its exact curvature and the exact information the data and
/// the constraints have there. On a nonlinear flat manifold (such as `R1 * R2 = const` in `B4_flat`) the tiny
/// gradient that the Newton steps leave gives even the exact Hessian a curvature of about 1e-10, while the
/// information vanishes identically (`EXT-16`).
fn is_flat_along(model: &Model, point: &[f64], free: &[usize], direction: &[f64]) -> bool {
    let along = directional_decomposition(model, point, direction);
    let curvature: f64 = free.iter().map(|&k| direction[k] * along.hvp[k]).sum();
    if !curvature.is_finite() || curvature <= 1e-12 {
        return true;
    }
    let information = information_along(model, point, direction, &along);
    curvature <= 1e-8 && information.is_finite() && information <= 1e-12
}

/// The Fisher (Gauss-Newton) information along `direction`: of the data, and of every constraint.
fn information_along(
    model: &Model,
    point: &[f64],
    direction: &[f64],
    along: &DirectionalDecomposition,
) -> f64 {
    let mut information = along.data_fisher_var;
    let active = |k: usize| !model.is_constraint_ignored(k);
    for c in model.constraints.iter().filter(|c| active(c.index)) {
        let sigma = if point[c.index] >= model.gobs[c.index] {
            c.sigma_up
        } else {
            c.sigma_down
        };
        if sigma > 0.0 {
            information += (direction[c.index] / sigma).powi(2);
        }
    }
    for &k in model.poisson.iter().filter(|&&k| active(k)) {
        if point[k] > 0.0 && model.gobs[k] > 0.0 {
            information += model.gobs[k] * (direction[k] / point[k]).powi(2);
        }
    }
    for (b, slope) in along.bb_dx.iter().enumerate() {
        if along.bb_active[b] || along.bb_pinned_zero[b] {
            information += slope.powi(2);
        }
    }
    let derivatives = &along.fc_directional_derivs;
    for (constraint, slope) in model.formula_constraints.iter().zip(derivatives) {
        if constraint.sigma > 0.0 {
            information += (slope / constraint.sigma).powi(2);
        }
    }
    information
}

/// Evaluate the Hessian and inverse-Hessian covariance of `model` at `point` with `fixed` held
/// (using the same finite-difference Hessian, bound active-set masking, and `EXT-16`/`EXT-26`
/// SPD verification as [`fit`](super::fit)).
pub fn hesse(model: &Model, point: &[f64], fixed: &[(String, f64)]) -> Result<Covariance, String> {
    hesse_typed(model, point, fixed).map_err(String::from)
}

/// Typed variant of [`hesse`] returning [`EngineError`] directly (`ARCH-04`).
pub fn hesse_typed(
    model: &Model,
    point: &[f64],
    fixed: &[(String, f64)],
) -> EngineResult<Covariance> {
    if point.len() != model.names.len() {
        return Err(EngineError::invalid_argument(
            "hesse",
            format!(
                "point length ({}) does not match model ({})",
                point.len(),
                model.names.len()
            ),
        ));
    }
    let problem = Held::new(model, fixed)?;
    let mut full = point.to_vec();
    for &(k, value) in &problem.held {
        full[k] = value;
    }
    let names = problem.free_names();
    let mut nll = FreeNll::new(&problem.model, &full, &problem.free);
    let x = nll.free_part(&full);
    let (value, gradient) = nll.value_and_gradient(&x);
    let hessian = if value.is_finite() {
        nll.hessian(&x)
    } else {
        DMatrix::from_element(x.len(), x.len(), f64::NAN)
    };
    Ok(Covariance::at(
        &mut nll, names, &x, value, &gradient, hessian,
    ))
}
