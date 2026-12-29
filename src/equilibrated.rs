//! A symmetric matrix M scaled to a unit diagonal, D M D with D = diag(M)^(-1/2), so that parameters of very
//! different scales do not spoil its factorization. It is positive definite if and only if M is.

use nalgebra::{Cholesky, DMatrix, DVector, Dyn};

/// Some elements of a vector.
pub(crate) fn selected(values: &[f64], at: &[usize]) -> DVector<f64> {
    DVector::from_iterator(at.len(), at.iter().map(|&i| values[i]))
}

pub(crate) struct Equilibrated {
    /// The diagonal of D.
    pub(crate) scale: DVector<f64>,
    /// D M D.
    pub(crate) matrix: DMatrix<f64>,
}

impl Equilibrated {
    /// The rows and columns `rows` of `matrix`, scaled. `None` if there are none, if a diagonal element is not
    /// positive, or if an element is not finite.
    pub(crate) fn new(matrix: &DMatrix<f64>, rows: &[usize]) -> Option<Self> {
        let n = rows.len();
        let diagonal = DVector::from_fn(n, |r, _| matrix[(rows[r], rows[r])]);
        if n == 0 || diagonal.iter().any(|d| !d.is_finite() || *d <= 0.0) {
            return None;
        }
        let scale = diagonal.map(|d| 1.0 / d.sqrt());
        let mut scaled = DMatrix::identity(n, n);
        for (r, &i) in rows.iter().enumerate() {
            for (c, &k) in rows.iter().enumerate().skip(r + 1) {
                let element = 0.5 * (matrix[(i, k)] + matrix[(k, i)]) * scale[r] * scale[c];
                if !element.is_finite() {
                    return None;
                }
                scaled[(r, c)] = element;
                scaled[(c, r)] = element;
            }
        }
        Some(Equilibrated {
            scale,
            matrix: scaled,
        })
    }

    /// The Cholesky factorization, if every pivot is above `min_pivot`.
    pub(crate) fn cholesky(self, min_pivot: f64) -> Option<EquilibratedCholesky> {
        let factor = self.matrix.cholesky()?;
        let pivots = factor.l_dirty().diagonal();
        let is_definite = pivots.iter().all(|p| p.is_finite() && *p > min_pivot);
        is_definite.then_some(EquilibratedCholesky {
            scale: self.scale,
            factor,
        })
    }
}

/// The Cholesky factorization of an [`Equilibrated`] matrix.
#[derive(Debug, Clone)]
pub(crate) struct EquilibratedCholesky {
    scale: DVector<f64>,
    factor: Cholesky<f64, Dyn>,
}

impl EquilibratedCholesky {
    /// M^-1 `rhs`.
    pub(crate) fn solve(&self, rhs: &DVector<f64>) -> DVector<f64> {
        let scaled = self.scale.component_mul(rhs);
        self.scale.component_mul(&self.factor.solve(&scaled))
    }

    /// `rhs`^T M^-1 `rhs`.
    pub(crate) fn quadratic_form(&self, rhs: &DVector<f64>) -> f64 {
        let scaled = self.scale.component_mul(rhs);
        scaled.dot(&self.factor.solve(&scaled))
    }

    /// M^-1.
    pub(crate) fn inverse(&self) -> DMatrix<f64> {
        let mut inverse = self.factor.inverse();
        for (c, mut column) in inverse.column_iter_mut().enumerate() {
            for (element, scale) in column.iter_mut().zip(&self.scale) {
                *element = scale * *element * self.scale[c];
            }
        }
        (&inverse + inverse.transpose()) * 0.5
    }
}
