//! Linear systems with a Hessian matrix, positive definite or not.

use nalgebra::{DMatrix, DVector};

use super::hessian::symmetrized;
use crate::equilibrated::{Equilibrated, EquilibratedCholesky};

/// The pivots of the equilibrated matrix that count as positive.
const MIN_PIVOT: f64 = 1e-11;
/// Up to this size the extreme eigenvalues of a positive definite matrix are computed, above it estimated; also
/// where its diagonal elements differ by more than `MAX_SPREAD`.
const MAX_EXACT_SIZE: usize = 128;
const MAX_SPREAD: f64 = 1e10;
/// Iterations of the estimates.
const POWER_ITERATIONS: usize = 24;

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

#[derive(Debug, Clone)]
enum Factor {
    Cholesky(EquilibratedCholesky),
    /// Eigenvectors, and the eigenvalues raised to the floor.
    Spectral(DMatrix<f64>, DVector<f64>),
}

/// Factored symmetric Hessian supporting fast $O(N^2)$ linear solves $H^{-1} b$, covariance
/// extraction $H^{-1}$, and exact Schur-complement block solves $H_{\theta\theta}^{-1} H_{\theta r}$.
///
/// Uses diagonally equilibrated Cholesky when strictly positive definite, automatically falling
/// back to a modified-Cholesky spectral factorization ($V \operatorname{diag}(\max(\lambda_i, \tau)) V^\top$)
/// whenever the Hessian is indefinite or near-singular.
#[derive(Debug, Clone)]
pub struct FactoredHessian {
    hessian: DMatrix<f64>,
    factor: Factor,
    /// Smallest eigenvalue of the input Hessian (may be `<= 0` when indefinite/singular).
    pub min_eigenvalue: f64,
    /// Largest eigenvalue of the input Hessian.
    pub max_eigenvalue: f64,
    /// Whether the input Hessian passed strict positive-definiteness checks without modification.
    pub is_positive_definite: bool,
    /// Estimated 2-norm condition number $\max|\lambda_i| / \min|\lambda_i|$ (`INFINITY` if singular).
    pub condition_estimate: f64,
    /// Spectral floor $\tau > 0$ applied in the modified-Cholesky fallback (`0.0` when exact Cholesky succeeded).
    pub regularization_floor: f64,
}

/// The smallest and the largest of `values`.
fn extremes<'a>(values: impl IntoIterator<Item = &'a f64>) -> (f64, f64) {
    let start = (f64::INFINITY, f64::NEG_INFINITY);
    let wider = |(min, max): (f64, f64), &value: &f64| (min.min(value), max.max(value));
    values.into_iter().fold(start, wider)
}

/// The last positive eigenvalue estimate of repeated applications of `step`, which gives the estimate and the next
/// direction for a direction of length 1; `fallback` if none is positive.
fn power_iteration(
    start: DVector<f64>,
    fallback: f64,
    step: impl Fn(&DVector<f64>) -> (f64, DVector<f64>),
) -> f64 {
    let (mut eigenvalue, mut direction) = (fallback, start);
    for _ in 0..POWER_ITERATIONS {
        let norm = direction.norm();
        if !norm.is_finite() || norm <= 1e-300 {
            break;
        }
        let (estimate, next) = step(&(direction / norm));
        if estimate.is_finite() && estimate > 0.0 {
            eigenvalue = estimate;
        }
        direction = next;
    }
    eigenvalue
}

/// The extreme eigenvalues of a positive definite matrix, estimated by power iterations with it and its inverse in
/// $O(N^2)$.
fn estimated_extremes(matrix: &DMatrix<f64>, factor: &EquilibratedCholesky) -> (f64, f64) {
    let sizes = matrix.diagonal().map(f64::sqrt);
    let inverse_sizes = sizes.map(f64::recip);
    let max = power_iteration(sizes, matrix[(0, 0)], |v| {
        let product = matrix * v;
        (v.dot(&product), product)
    });
    let min = power_iteration(inverse_sizes, max, |v| {
        // the Rayleigh quotient of the solution, of which the matrix makes v again
        let solution = factor.solve(v);
        (v.dot(&solution) / solution.norm_squared(), solution)
    });
    extremes(&[min, max])
}

/// The rows `rows` and columns `columns` of `matrix`.
fn block(matrix: &DMatrix<f64>, rows: &[usize], columns: &[usize]) -> DMatrix<f64> {
    DMatrix::from_fn(rows.len(), columns.len(), |r, c| {
        matrix[(rows[r], columns[c])]
    })
}

impl FactoredHessian {
    /// Factor a symmetric matrix `h` via equilibrated Cholesky, falling back automatically to
    /// modified-Cholesky spectral regularization when `h` is indefinite or near-singular.
    pub fn new(h: &DMatrix<f64>) -> Result<Self, String> {
        let (rows, columns) = h.shape();
        if rows != columns {
            return Err(format!(
                "FactoredHessian::new: matrix must be square, got {rows}x{columns}"
            ));
        }
        if !h.iter().all(|v| v.is_finite()) {
            return Err("FactoredHessian::new: matrix contains non-finite entries".into());
        }
        let hessian = symmetrized(h).0;
        if rows == 0 {
            return Ok(Self {
                factor: Factor::Spectral(hessian.clone(), DVector::zeros(0)),
                hessian,
                min_eigenvalue: f64::INFINITY,
                max_eigenvalue: 0.0,
                is_positive_definite: true,
                condition_estimate: 1.0,
                regularization_floor: 0.0,
            });
        }

        let all: Vec<usize> = (0..rows).collect();
        if let Some(factor) = Equilibrated::new(&hessian, &all).and_then(|e| e.cholesky(MIN_PIVOT))
        {
            let (smallest, largest) = extremes(&hessian.diagonal());
            let (min, max) = if rows <= MAX_EXACT_SIZE && largest / smallest < MAX_SPREAD {
                extremes(&hessian.symmetric_eigenvalues())
            } else {
                estimated_extremes(&hessian, &factor)
            };
            if min > 0.0 && max.is_finite() {
                return Ok(Self {
                    hessian,
                    factor: Factor::Cholesky(factor),
                    min_eigenvalue: min,
                    max_eigenvalue: max,
                    is_positive_definite: true,
                    condition_estimate: max / min,
                    regularization_floor: 0.0,
                });
            }
        }

        // indefinite or nearly singular: raise the eigenvalues to a floor
        let eigen = hessian.clone().symmetric_eigen();
        let (min_eigenvalue, max_eigenvalue) = extremes(&eigen.eigenvalues);
        let (min_size, max_size) = extremes(&eigen.eigenvalues.abs());
        let floor = (1e-8 * max_size).max(1e-12);
        Ok(Self {
            hessian,
            factor: Factor::Spectral(
                eigen.eigenvectors,
                eigen.eigenvalues.map(|value| value.max(floor)),
            ),
            min_eigenvalue,
            max_eigenvalue,
            is_positive_definite: false,
            condition_estimate: if min_size <= 1e-15 * max_size.max(1.0) {
                f64::INFINITY
            } else {
                max_size / min_size
            },
            regularization_floor: floor,
        })
    }

    /// Matrix dimension $N$.
    #[inline]
    pub fn dim(&self) -> usize {
        self.hessian.nrows()
    }

    /// Underlying symmetrized Hessian matrix.
    #[inline]
    pub fn hessian(&self) -> &DMatrix<f64> {
        &self.hessian
    }

    /// Fast $O(N^2)$ linear solve $H^{-1} b$ (or modified-Cholesky $H_{\text{mod}}^{-1} b$ when
    /// indefinite/near-singular) for a [`DVector`].
    pub fn solve_vec(&self, rhs: &DVector<f64>) -> Result<DVector<f64>, String> {
        let n = self.dim();
        if rhs.len() != n {
            return Err(format!(
                "FactoredHessian::solve_vec: rhs length {} does not match dimension {n}",
                rhs.len()
            ));
        }
        if !rhs.iter().all(|v| v.is_finite()) {
            return Err("FactoredHessian::solve_vec: rhs contains non-finite entries".into());
        }
        let (solution, kind) = match &self.factor {
            Factor::Cholesky(factor) => (factor.solve(rhs), "Cholesky"),
            Factor::Spectral(vectors, values) => {
                let along = vectors.tr_mul(rhs).component_div(values);
                (vectors * along, "spectral")
            }
        };
        if !solution.iter().all(|v| v.is_finite()) {
            return Err(format!(
                "FactoredHessian::solve_vec: non-finite {kind} solve"
            ));
        }
        Ok(solution)
    }

    /// Fast $O(N^2)$ linear solve $H^{-1} b$ (or $H_{\text{mod}}^{-1} b$) for a slice `rhs`.
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>, String> {
        let solution = self.solve_vec(&DVector::from_column_slice(rhs))?;
        Ok(solution.as_slice().to_vec())
    }

    /// Multi-RHS solve $H^{-1} B$ ($O(K N^2)$ for $K$ columns).
    pub fn solve_mat(&self, rhs: &DMatrix<f64>) -> Result<DMatrix<f64>, String> {
        let n = self.dim();
        if rhs.nrows() != n {
            return Err(format!(
                "FactoredHessian::solve_mat: rhs rows {} do not match dimension {n}",
                rhs.nrows()
            ));
        }
        let mut solutions = DMatrix::zeros(n, rhs.ncols());
        for (c, column) in rhs.column_iter().enumerate() {
            solutions.set_column(c, &self.solve_vec(&column.into_owned())?);
        }
        Ok(solutions)
    }

    /// Extract the full inverse Hessian $H^{-1}$ (exact when strictly positive definite, or
    /// regularized positive-definite $H_{\text{mod}}^{-1}$ when indefinite/near-singular).
    pub fn covariance(&self) -> DMatrix<f64> {
        match &self.factor {
            Factor::Cholesky(factor) => factor.inverse(),
            Factor::Spectral(vectors, values) => {
                let scaled = vectors * DMatrix::from_diagonal(&values.map(f64::recip));
                symmetrized(&(scaled * vectors.transpose())).0
            }
        }
    }

    /// Return `Some(H^{-1})` only when `self.is_positive_definite` is `true`, otherwise `None`.
    pub fn inverse_if_spd(&self) -> Option<DMatrix<f64>> {
        self.is_positive_definite.then(|| self.covariance())
    }

    /// Exact Schur-complement block solve for a partitioned `(poi_pos, nuis_pos)` block of this
    /// Hessian (indices into `0..self.dim()`):
    /// - `h_nn_inv_h_np` $= H_{NN}^{-1} H_{NP}$
    /// - `tangent` $= -H_{NN}^{-1} H_{NP} = d\theta_N / d\theta_P$
    /// - `schur` $= H_{PP} - H_{PN} H_{NN}^{-1} H_{NP}$
    ///
    /// When `poi_pos` and `nuis_pos` form a full disjoint partition of `0..dim()` and `self` is
    /// strictly positive definite, reuses the existing Cholesky factorization in $O(K N^2)$ via
    /// the exact block-inverse identity $-H_{NN}^{-1} H_{NP} = C_{NP} C_{PP}^{-1}$, $S_{PP} = C_{PP}^{-1}$.
    /// Otherwise extracts and factors the $H_{NN}$ sub-block directly.
    pub fn schur_complement(
        &self,
        poi_pos: &[usize],
        nuis_pos: &[usize],
    ) -> Result<SchurComplement, String> {
        let n = self.dim();
        let mut seen = vec![false; n];
        let pois = poi_pos.iter().map(|&p| ("poi", p));
        for (kind, position) in pois.chain(nuis_pos.iter().map(|&p| ("nuisance", p))) {
            let refuse = |what: String| Err(format!("FactoredHessian::schur_complement: {what}"));
            match seen.get_mut(position) {
                None => return refuse(format!("{kind} index {position} out of range {n}")),
                Some(true) => {
                    return refuse(format!("duplicate or overlapping index {position}"));
                }
                Some(seen) => *seen = true,
            }
        }
        if poi_pos.is_empty() || nuis_pos.is_empty() {
            let none = DMatrix::zeros(nuis_pos.len(), poi_pos.len());
            return Ok(SchurComplement {
                schur: block(&self.hessian, poi_pos, poi_pos),
                tangent: none.clone(),
                h_nn_inv_h_np: none,
            });
        }

        if poi_pos.len() + nuis_pos.len() == n && self.is_positive_definite {
            if let Some((schur, tangent)) = self.schur_from_inverse(poi_pos, nuis_pos) {
                return Ok(SchurComplement {
                    schur,
                    h_nn_inv_h_np: -&tangent,
                    tangent,
                });
            }
        }

        // some parameters are in neither part (held at a bound), or the matrix is indefinite
        let h_np = block(&self.hessian, nuis_pos, poi_pos);
        let h_nn = Self::new(&block(&self.hessian, nuis_pos, nuis_pos))?;
        let h_nn_inv_h_np = h_nn.solve_mat(&h_np)?;
        let schur = block(&self.hessian, poi_pos, poi_pos) - h_np.tr_mul(&h_nn_inv_h_np);
        Ok(SchurComplement {
            schur: symmetrized(&schur).0,
            tangent: -&h_nn_inv_h_np,
            h_nn_inv_h_np,
        })
    }

    /// The Schur complement and the tangent for a partition of all parameters, from the columns of the inverse for
    /// `poi_pos`.
    fn schur_from_inverse(
        &self,
        poi_pos: &[usize],
        nuis_pos: &[usize],
    ) -> Option<(DMatrix<f64>, DMatrix<f64>)> {
        let mut unit_vectors = DMatrix::zeros(self.dim(), poi_pos.len());
        for (c, &p) in poi_pos.iter().enumerate() {
            unit_vectors[(p, c)] = 1.0;
        }
        let columns = self.solve_mat(&unit_vectors).ok()?;
        let all: Vec<usize> = (0..poi_pos.len()).collect();
        let schur = Self::new(&block(&columns, poi_pos, &all))
            .ok()?
            .inverse_if_spd()?;
        let tangent = block(&columns, nuis_pos, &all) * &schur;
        let is_finite = |matrix: &DMatrix<f64>| matrix.iter().all(|v| v.is_finite());
        (is_finite(&schur) && is_finite(&tangent)).then_some((schur, tangent))
    }

    /// Convenience wrapper returning the exact implicit profile tangent
    /// $d\theta_N / d\theta_P = -H_{NN}^{-1} H_{NP}$ (shape `nuis_pos.len() x poi_pos.len()`).
    pub fn solve_schur_tangent(
        &self,
        poi_pos: &[usize],
        nuis_pos: &[usize],
    ) -> Result<DMatrix<f64>, String> {
        Ok(self.schur_complement(poi_pos, nuis_pos)?.tangent)
    }
}
