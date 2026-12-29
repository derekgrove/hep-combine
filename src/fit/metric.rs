//! The curvature of the likelihood at one point, to speed up fits near it.

use nalgebra::{DMatrix, DVector};

use super::problem::{FreeNll, Held};
use crate::equilibrated::Equilibrated;
use crate::krylov::exact_hessian;
use crate::model::Model;

/// Cached second-order curvature metric (exact Hessian on the free parameters at a reference point,
/// usually the global ML best fit) for Hessian-preconditioned active-set L-BFGS-B and first-order
/// profile tangent warm-starting across conditional fits (`PERF-02`).
#[derive(Debug, Clone)]
pub struct Metric {
    point: Vec<f64>,
    free: Vec<usize>,
    /// For each parameter of the model, its row in `hessian`.
    row: Vec<Option<usize>>,
    hessian: DMatrix<f64>,
}

impl Metric {
    /// Build a curvature [`Metric`] for the free parameters of `model` (excluding `fixed` and
    /// `model.constant`) at `point`, from the exact Hessian ([`exact_hessian`]).
    ///
    /// Falls back gracefully to finite-difference [`hessian_fg`](super::hessian_fg) if any exact entry is
    /// non-finite, and returns `None` if there are no free parameters or the Hessian is non-finite.
    pub fn from_model(model: &Model, point: &[f64], fixed: &[(String, f64)]) -> Option<Self> {
        if point.len() != model.names.len() {
            return None;
        }
        let Held { model, held, free } = Held::new(model, fixed).ok()?;
        if free.is_empty() {
            return None;
        }
        let held: Vec<usize> = held.iter().map(|&(k, _)| k).collect();
        let exact = exact_hessian(&model, point, &held);
        let hessian = if exact.nll.is_finite() && exact.matrix.iter().all(|v| v.is_finite()) {
            exact.matrix
        } else {
            let nll = FreeNll::new(&model, point, &free);
            nll.hessian(&nll.free_part(point))
        };
        if hessian.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mut row = vec![None; point.len()];
        for (r, &k) in free.iter().enumerate() {
            row[k] = Some(r);
        }
        Some(Metric {
            point: point.to_vec(),
            free,
            row,
            hessian,
        })
    }

    /// Reference parameter vector (in `Model::names` order) where this metric was evaluated.
    pub fn point(&self) -> &[f64] {
        &self.point
    }

    /// Model parameter indices covered by this metric's Hessian.
    pub fn free(&self) -> &[usize] {
        &self.free
    }

    /// Symmetrized Hessian matrix on [`Self::free`].
    pub fn hessian(&self) -> &DMatrix<f64> {
        &self.hessian
    }

    /// This metric with one more parameter, `k`, whose row of the Hessian (over all parameters of the model) is `row`.
    pub(crate) fn with_parameter(&self, k: usize, row: &[f64]) -> Option<Self> {
        let size = self.free.len();
        let mut free = self.free.clone();
        free.push(k);
        let mut hessian = self.hessian.clone().resize(size + 1, size + 1, 0.0);
        for (r, &i) in free.iter().enumerate() {
            if !row[i].is_finite() {
                return None;
            }
            hessian[(r, size)] = row[i];
            hessian[(size, r)] = row[i];
        }
        let mut rows = self.row.clone();
        rows[k] = Some(size);
        Some(Self {
            point: self.point.clone(),
            free,
            row: rows,
            hessian,
        })
    }

    /// The rows of some parameters, if the metric has them all.
    fn rows(&self, parameters: &[usize]) -> Option<Vec<usize>> {
        let row = |&k: &usize| self.row.get(k).copied().flatten();
        parameters.iter().map(row).collect()
    }

    /// Extract the principal submatrix for `target_free` (model parameter indices), returning `None`
    /// if any requested parameter is absent from this metric.
    pub fn sub_hessian(&self, target_free: &[usize]) -> Option<DMatrix<f64>> {
        let rows = self.rows(target_free)?;
        Some(self.hessian.select_rows(&rows).select_columns(&rows))
    }

    /// First-order profile tangent warm-start predictor:
    /// $$\theta_F \approx \theta_{F,\mathrm{base}} - H_{FF}^{-1} \sum_{(k, v_k)} H_{Fk}\,(v_k - \theta_{k,\mathrm{base}}),$$
    /// clamped to `bounds`, returning the full predicted model parameter vector (length `base_point.len()`).
    ///
    /// Accepts `bounds` indexed either by `target_free` (`bounds.len() == target_free.len()`) or by
    /// full model index (`bounds.len() == base_point.len()`). Returns `None` if `H_{FF}` is not
    /// strictly positive definite or any index is absent from the metric.
    pub fn predict_warm_start(
        &self,
        base_point: &[f64],
        fixed_updates: &[(usize, f64)],
        target_free: &[usize],
        bounds: &[(f64, f64)],
    ) -> Option<Vec<f64>> {
        let by_target = bounds.len() == target_free.len();
        if base_point.len() != self.row.len() || !(by_target || bounds.len() == self.row.len()) {
            return None;
        }
        let rows = self.rows(target_free)?;
        let mut predicted = base_point.to_vec();
        let mut slope: DVector<f64> = DVector::zeros(rows.len());
        let mut moves = false;
        for &(k, value) in fixed_updates {
            let by = value - base_point.get(k)?;
            if !by.is_finite() {
                return None;
            }
            predicted[k] = value;
            if by != 0.0 {
                let column = self.row[k]?;
                moves = true;
                for (sum, &r) in slope.iter_mut().zip(&rows) {
                    *sum += self.hessian[(r, column)] * by;
                }
            }
        }
        if !moves || slope.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let step = Equilibrated::new(&self.hessian, &rows)?
            .cholesky(1e-8)?
            .solve(&slope);
        for (i, (&k, by)) in target_free.iter().zip(&step).enumerate() {
            let (lo, hi) = bounds[if by_target { i } else { k }];
            let value = (base_point[k] - by).clamp(lo, hi);
            if !by.is_finite() || !value.is_finite() {
                return None;
            }
            predicted[k] = value;
        }
        Some(predicted)
    }
}
