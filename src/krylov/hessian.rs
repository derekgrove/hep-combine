//! The exact Hessian as a matrix, one product per column.

use nalgebra::DMatrix;
use rayon::prelude::*;

use super::{free_parameters, FactoredHessian};
use crate::model::Model;

/// From how many columns on they are computed in parallel.
const PARALLEL_COLUMNS: usize = 8;

/// Exact full analytic Hessian evaluated on the free parameters of a [`Model`] via
/// $N_{\text{free}}$ forward-over-reverse exact HVPs (`Model::eval_dual`), with zero
/// finite-difference step-size tuning or truncation error.
#[derive(Debug, Clone)]
pub struct ExactHessian {
    /// Model parameter indices (`Model::names`) included in `matrix`, excluding `fixed` and `model.constant`.
    pub free_indices: Vec<usize>,
    /// Names of the free parameters in `free_indices` order.
    pub names: Vec<String>,
    /// NLL evaluated at `params`.
    pub nll: f64,
    /// Analytic gradient at `params` restricted to `free_indices`.
    pub grad: Vec<f64>,
    /// Exact symmetrized $N_{\text{free}} \times N_{\text{free}}$ Hessian `(H + H^T) / 2`.
    pub matrix: DMatrix<f64>,
    /// Maximum pre-symmetrization asymmetry `max_{i < j} |H_raw[i, j] - H_raw[j, i]|`
    /// (typically `< 1e-12` times the Hessian scale on smooth regions).
    pub max_asymmetry: f64,
    /// Number of exact forward-over-reverse HVPs executed (`== free_indices.len()`).
    pub hvps: usize,
}

impl ExactHessian {
    /// Dimension $N_{\text{free}}$ of the Hessian matrix.
    #[inline]
    pub fn dim(&self) -> usize {
        self.free_indices.len()
    }

    /// Whether the NLL, gradient, asymmetry diagnostic, and all Hessian entries are finite.
    pub fn is_finite(&self) -> bool {
        self.nll.is_finite()
            && self.max_asymmetry.is_finite()
            && self.grad.iter().all(|v| v.is_finite())
            && self.matrix.iter().all(|v| v.is_finite())
    }

    /// Look up the local row/column position in `matrix` for full model parameter index `param_idx`.
    pub fn position(&self, param_idx: usize) -> Option<usize> {
        self.free_indices.iter().position(|&k| k == param_idx)
    }

    /// Factor this exact Hessian into a [`FactoredHessian`] (equilibrated Cholesky with automatic
    /// modified-Cholesky / eigendecomposition fallback when indefinite or near-singular).
    pub fn factor(&self) -> Result<FactoredHessian, String> {
        if !self.is_finite() {
            return Err("ExactHessian::factor: Hessian contains non-finite entries".into());
        }
        FactoredHessian::new(&self.matrix)
    }
}

/// The mean of `raw` and its transpose, and their largest difference (NaN if one is not finite).
pub(super) fn symmetrized(raw: &DMatrix<f64>) -> (DMatrix<f64>, f64) {
    let transposed = raw.transpose();
    let differences = raw - &transposed;
    let asymmetry = if differences.iter().all(|d| d.is_finite()) {
        differences.iter().fold(0.0, |max: f64, d| max.max(d.abs()))
    } else {
        f64::NAN
    };
    ((raw + transposed) * 0.5, asymmetry)
}

/// The observed counts, the global observables and those of the MC statistics.
type Data<'a> = (&'a [f64], &'a [f64], &'a [f64]);

/// The NLL and its gradient at `params`, and the products of the Hessian with the unit vectors of the parameters
/// `free` as the columns of a matrix, bit-reproducible across threads (`PROP-07`).
fn columns(
    model: &Model,
    params: &[f64],
    (n_obs, gobs, bb_gobs): Data<'_>,
    free: &[usize],
) -> (f64, Vec<f64>, DMatrix<f64>) {
    let n = free.len();
    let mut matrix = DMatrix::zeros(n, n);
    let Some(&first) = free.first() else {
        let direction = vec![0.0; params.len()];
        let (nll, ..) = model.eval_dual_with_data(params, &direction, n_obs, gobs, bb_gobs);
        return (nll, Vec::new(), matrix);
    };
    let buffers = || (model.new_dual_scratch(), vec![0.0; params.len()]);
    let fill = |(scratch, direction): &mut (_, Vec<f64>), (column, &k): (&mut [f64], &usize)| {
        direction[k] = 1.0;
        let (nll, gradient, product) =
            model.eval_dual_with_data_and_scratch(params, direction, n_obs, gobs, bb_gobs, scratch);
        direction[k] = 0.0;
        for (element, &row) in column.iter_mut().zip(free) {
            *element = product[row];
        }
        (k == first).then(|| (nll, free.iter().map(|&k| gradient[k]).collect()))
    };
    let elements = matrix.as_mut_slice();
    let value: Option<(f64, Vec<f64>)> = if n >= PARALLEL_COLUMNS {
        let columns = elements.par_chunks_mut(n).zip(free);
        columns.map_init(buffers, fill).reduce(|| None, Option::or)
    } else {
        let mut buffers = buffers();
        let columns = elements.chunks_mut(n).zip(free);
        columns.fold(None, |value, column| value.or(fill(&mut buffers, column)))
    };
    let (nll, gradient) = value.unwrap_or_default();
    (nll, gradient, matrix)
}

/// Compute the exact $N_{\text{free}} \times N_{\text{free}}$ analytic Hessian of `model` at
/// `params` over all parameters not in `fixed` or `model.constant`, using $N_{\text{free}}$
/// exact forward-over-reverse HVPs with zero finite-difference step noise.
///
/// Automatically parallelizes across columns with `rayon` when $N_{\text{free}} \ge 8$.
pub fn exact_hessian(model: &Model, params: &[f64], fixed: &[usize]) -> ExactHessian {
    let (n_obs, gobs, bb_gobs) = (&model.n_obs, &model.gobs, &model.bb_gobs);
    exact_hessian_with_data(model, params, fixed, n_obs, gobs, bb_gobs)
}

/// Compute the exact $N_{\text{free}} \times N_{\text{free}}$ analytic Hessian of `model` at
/// `params` against explicit `(n_obs, gobs, bb_gobs)` data slices (e.g. a [`crate::model::DataOverlay`]
/// or toy dataset), reusing per-thread buffers (`PROP-07`).
///
/// Automatically parallelizes across columns with `rayon` when $N_{\text{free}} \ge 8$ and is
/// bit-reproducible across arbitrary rayon thread counts.
pub fn exact_hessian_with_data(
    model: &Model,
    params: &[f64],
    fixed: &[usize],
    n_obs: &[f64],
    gobs: &[f64],
    bb_gobs: &[f64],
) -> ExactHessian {
    let free_indices = free_parameters(model, fixed);
    let n = free_indices.len();
    let (n_params, n_bins) = (model.names.len(), model.bins.len());
    let lengths = [params.len(), n_obs.len(), gobs.len(), bb_gobs.len()];
    let undefined = || DMatrix::from_element(n, n, f64::NAN);
    let (nll, grad, matrix, max_asymmetry, hvps) =
        if lengths != [n_params, n_bins, n_params, n_bins] {
            (f64::NAN, vec![f64::NAN; n], undefined(), f64::NAN, 0)
        } else {
            let data = (n_obs, gobs, bb_gobs);
            let (nll, grad, raw) = columns(model, params, data, &free_indices);
            if n == 0 || nll.is_finite() {
                let (matrix, max_asymmetry) = symmetrized(&raw);
                (nll, grad, matrix, max_asymmetry, n)
            } else {
                (nll, grad, undefined(), f64::NAN, n)
            }
        };
    ExactHessian {
        names: free_indices
            .iter()
            .map(|&k| model.names[k].clone())
            .collect(),
        free_indices,
        nll,
        grad,
        matrix,
        max_asymmetry,
        hvps,
    }
}

/// Compute the exact full $N \times N$ analytic Hessian of `model` at `params` across all
/// `model.names.len()` parameters (`PROP-07`); all NaN where the NLL is not finite.
pub fn exact_hessian_full(model: &Model, params: &[f64]) -> DMatrix<f64> {
    let n = model.names.len();
    if params.len() == n {
        let all: Vec<usize> = (0..n).collect();
        let data = (&model.n_obs[..], &model.gobs[..], &model.bb_gobs[..]);
        let (nll, _, raw) = columns(model, params, data, &all);
        if n == 0 || nll.is_finite() {
            return symmetrized(&raw).0;
        }
    }
    DMatrix::from_element(n, n, f64::NAN)
}
