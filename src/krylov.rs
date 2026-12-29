//! Second derivatives of the NLL without a matrix, and what they are good for: products of the exact Hessian with a
//! vector ([`hvp`], in the time of a few evaluations of the NLL, by forward-over-reverse differentiation), linear
//! systems by conjugate gradients ([`hinv_solve`], [`poi_covariance_matrix_free`]) and a trust-region Newton
//! minimizer ([`fit_krylov`]) for models with thousands of parameters (`G3.04`).
//!
//! The profiled MC statistics of the bins (`autoMCStats`) are part of the products, through the implicit derivatives
//! of the profiled values. Where the whole matrix is wanted there are [`exact_hessian`] and its factorization,
//! [`FactoredHessian`].

mod conjugate_gradient;
mod curvature;
mod decomposition;
mod factored;
mod fit;
mod hessian;
mod trust_region;

pub use conjugate_gradient::{hinv_solve, poi_covariance_matrix_free, PcgResult};
pub use curvature::hessian_diag;
pub use decomposition::{directional_decomposition, DirectionalDecomposition};
pub use factored::FactoredHessian;
pub use fit::{fit_krylov, KrylovFitResult, KrylovOptions};
pub use hessian::{exact_hessian, exact_hessian_full, exact_hessian_with_data, ExactHessian};

use nalgebra::DMatrix;

use crate::model::{DualScratch, Model};

/// Result of a Schur-complement block solve for a partitioned `(poi_pos, nuis_pos)` Hessian.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct SchurComplement {
    /// Schur-complement reduced Hessian on `poi_pos`:
    /// $S_{PP} = H_{PP} - H_{PN} H_{NN}^{-1} H_{NP}$.
    pub schur: DMatrix<f64>,
    /// Exact implicit profile tangent $d\theta_N / d\theta_P = -H_{NN}^{-1} H_{NP}$
    /// (shape `nuis_pos.len() x poi_pos.len()`).
    pub tangent: DMatrix<f64>,
    /// Block solve $H_{NN}^{-1} H_{NP} = -\text{tangent}$ (shape `nuis_pos.len() x poi_pos.len()`).
    pub h_nn_inv_h_np: DMatrix<f64>,
}

/// Compute `(nll, grad, H(params) * v)` in a single $O(\text{nnz})$ forward-over-reverse pass.
pub fn nll_grad_hvp(model: &Model, params: &[f64], v: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
    model.eval_dual(params, v)
}

/// Exact matrix-free Hessian-vector product $H(\theta)\mathbf{v}$ in $O(\text{nnz})$ time
/// with zero $N\times N$ matrix allocation.
///
/// Covers all [`Model`] physics: symmetric & asymmetric `lnN` (exact 2nd derivative of Combine's
/// quintic smoothstep), `rateParam`, formula `rateParam`, `YieldScale::Expr`, `Template` vertical
/// morphing (`Density`, `Events`, `Unnormalized`, `shapeN`), `autoMCStats` Barlow–Beeston-lite
/// with the exact Implicit-Function-Theorem Schur complement, `gmN` Poisson, `cell_stats`,
/// symmetric & bifurcated Gaussian `Constraint`, `FormulaConstraint`, and `channel_mask`.
pub fn hvp(model: &Model, params: &[f64], v: &[f64]) -> Vec<f64> {
    model.eval_dual(params, v).2
}

/// Restrict [`hvp`] cleanly to free parameters: indices in `fixed` and `model.constant`
/// are zeroed in both the input direction `v` and the output product.
pub fn hvp_free(model: &Model, params: &[f64], fixed: &[usize], v: &[f64]) -> Vec<f64> {
    let n = model.names.len();
    if params.len() != n || v.len() != n {
        return vec![f64::NAN; n];
    }
    let is_fixed = fixed_mask(model, fixed);
    let free_part = |mut values: Vec<f64>| {
        for (value, _) in values.iter_mut().zip(&is_fixed).filter(|(_, &fixed)| fixed) {
            *value = 0.0;
        }
        values
    };
    free_part(hvp(model, params, &free_part(v.to_vec())))
}

/// Which parameters are constant in `model` or in `fixed`.
fn fixed_mask(model: &Model, fixed: &[usize]) -> Vec<bool> {
    let mut mask = vec![false; model.names.len()];
    for &k in model.constant.iter().chain(fixed) {
        if let Some(is_fixed) = mask.get_mut(k) {
            *is_fixed = true;
        }
    }
    mask
}

/// The parameters that are neither constant in `model` nor in `fixed`, ascending.
fn free_parameters(model: &Model, fixed: &[usize]) -> Vec<usize> {
    let is_fixed = fixed_mask(model, fixed);
    (0..is_fixed.len()).filter(|&k| !is_fixed[k]).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The square of the length of `v` in the metric with the diagonal `weights`.
fn squared_length(v: &[f64], weights: &[f64]) -> f64 {
    v.iter()
        .zip(weights)
        .map(|(v, weight)| weight * v * v)
        .sum()
}

/// `y` + `factor` `x`, into `y`.
fn add_scaled(y: &mut [f64], factor: f64, x: &[f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += factor * x;
    }
}

/// Products of the Hessian at a point with vectors of some parameters.
struct HessianProducts<'a> {
    model: &'a Model,
    point: &'a [f64],
    parameters: &'a [usize],
    scratch: &'a mut DualScratch,
    /// How many there were.
    count: usize,
}

impl<'a> HessianProducts<'a> {
    fn new(
        model: &'a Model,
        point: &'a [f64],
        parameters: &'a [usize],
        scratch: &'a mut DualScratch,
    ) -> Self {
        Self {
            model,
            point,
            parameters,
            scratch,
            count: 0,
        }
    }

    fn times(&mut self, vector: &[f64]) -> Vec<f64> {
        self.count += 1;
        let mut direction = vec![0.0; self.point.len()];
        for (&k, &value) in self.parameters.iter().zip(vector) {
            direction[k] = value;
        }
        let evaluated = self
            .model
            .eval_dual_with_scratch(self.point, &direction, self.scratch);
        self.parameters.iter().map(|&k| evaluated.2[k]).collect()
    }
}
