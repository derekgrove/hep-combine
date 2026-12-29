//! The saved result of RobustHesse (`--robustHesseSave` / `--robustHesseLoad`).

use std::path::Path;

use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

use super::errors_of;
use crate::fit::FitResult;

/// Complete serializable `--robustHesseSave` / `--robustHesseLoad` covariance snapshot (`INF-17`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RobustHesseResult {
    /// Floating parameter names in matrix row/column order.
    pub names: Vec<String>,
    /// Parameter values at which RobustHesse was evaluated (parallel to `names`).
    pub values: Vec<f64>,
    /// Standard errors `sqrt(diag(covariance))` (parallel to `names`).
    pub errors: Vec<f64>,
    /// Symmetric covariance matrix (`n x n`, row-major).
    pub covariance: Vec<Vec<f64>>,
    /// Correlation matrix (`n x n`, row-major).
    pub correlation: Vec<Vec<f64>>,
    /// Ascending eigenvalues of the saved symmetric covariance matrix (`n`).
    pub eigenvalues: Vec<f64>,
    /// Number of NLL evaluations performed by RobustHesse.
    pub evaluations: usize,
    /// Names of parameters removed during stencil search, active-bound exclusion, or eigenvalue pruning.
    pub removed: Vec<String>,
}

impl RobustHesseResult {
    /// Build a validated [`RobustHesseResult`] from parameter names, values, and covariance matrix.
    pub fn from_parts(
        names: Vec<String>,
        values: Vec<f64>,
        covariance: &DMatrix<f64>,
        evaluations: usize,
        removed: Vec<String>,
    ) -> Result<Self, String> {
        let n = names.len();
        if values.len() != n {
            return Err(format!(
                "robust_hesse: values length {} does not match names length {n}",
                values.len()
            ));
        }
        if covariance.shape() != (n, n) {
            return Err(format!(
                "robust_hesse: covariance shape {}x{} does not match {n} parameter(s)",
                covariance.nrows(),
                covariance.ncols()
            ));
        }
        if values.iter().chain(covariance).any(|v| !v.is_finite()) {
            return Err(
                "robust_hesse: cannot build RobustHesseResult from non-finite values or covariance"
                    .into(),
            );
        }
        let variances = covariance.diagonal();
        if let Some(i) = variances.iter().position(|v| *v < -1e-12) {
            return Err(format!(
                "robust_hesse: negative diagonal variance cov[({i},{i})] = {:.3e} for '{}'",
                variances[i], names[i]
            ));
        }
        let error = |v: &f64| if *v > 0.0 { v.sqrt() } else { 0.0 };
        let errors: Vec<f64> = variances.iter().map(error).collect();
        let correlation = |r: usize, c: usize| {
            if errors[r] <= 0.0 || errors[c] <= 0.0 {
                0.0
            } else if r == c {
                1.0
            } else {
                (covariance[(r, c)] / (errors[r] * errors[c])).clamp(-1.0, 1.0)
            }
        };
        let mut eigenvalues = Vec::new();
        if n > 0 {
            let symmetric = (covariance + covariance.transpose()) * 0.5;
            eigenvalues.extend(symmetric.symmetric_eigen().eigenvalues.iter());
            eigenvalues.sort_by(f64::total_cmp);
        }
        if eigenvalues.iter().any(|v| !v.is_finite()) {
            return Err("robust_hesse: non-finite covariance eigenvalues".into());
        }
        Ok(RobustHesseResult {
            covariance: rows_of(n, |r, c| covariance[(r, c)]),
            correlation: rows_of(n, correlation),
            names,
            values,
            errors,
            eigenvalues,
            evaluations,
            removed,
        })
    }

    /// Validate matrix shapes, parameter counts, and finiteness.
    pub fn validate(&self) -> Result<(), String> {
        let n = self.names.len();
        for (what, values) in [
            ("values", &self.values),
            ("errors", &self.errors),
            ("eigenvalues", &self.eigenvalues),
        ] {
            if values.len() != n {
                return Err(format!(
                    "robust_hesse: {what} length {} != names length {n}",
                    values.len()
                ));
            }
        }
        let matrices = [
            ("covariance", &self.covariance),
            ("correlation", &self.correlation),
        ];
        for (what, matrix) in matrices {
            if matrix.len() != n || matrix.iter().any(|row| row.len() != n) {
                return Err(format!(
                    "robust_hesse: {what} must be {n}x{n}, got {} rows",
                    matrix.len()
                ));
            }
        }
        let elements = matrices
            .into_iter()
            .flat_map(|(_, matrix)| matrix)
            .flatten();
        let mut all = elements
            .chain(&self.values)
            .chain(&self.eigenvalues)
            .chain(&self.errors);
        if all.any(|v| !v.is_finite()) || self.errors.iter().any(|v| *v < 0.0) {
            return Err(
                "robust_hesse: saved RobustHesseResult contains non-finite or invalid entries"
                    .into(),
            );
        }
        Ok(())
    }

    /// Convert `self.covariance` into a `DMatrix<f64>`.
    pub fn covariance_matrix(&self) -> Result<DMatrix<f64>, String> {
        self.validate()?;
        let n = self.names.len();
        Ok(DMatrix::from_fn(n, n, |r, c| self.covariance[r][c]))
    }

    /// Convert `self.correlation` into a `DMatrix<f64>`.
    pub fn correlation_matrix(&self) -> Result<DMatrix<f64>, String> {
        self.validate()?;
        let n = self.names.len();
        Ok(DMatrix::from_fn(n, n, |r, c| self.correlation[r][c]))
    }

    /// Apply a loaded [`RobustHesseResult`] (`--robustHesseLoad`) onto `result`, matching
    /// parameters by name and updating `result.covariance` and `result.errors`.
    pub fn apply_to_fit(&self, result: &mut FitResult) -> Result<(), String> {
        self.validate()?;
        let saved = |name: &String| {
            let position = self.names.iter().position(|n| n == name);
            position.ok_or_else(|| {
                format!("robust_hesse: loaded covariance is missing parameter '{name}'")
            })
        };
        let at: Vec<usize> = result.names.iter().map(saved).collect::<Result<_, _>>()?;
        result.covariance =
            DMatrix::from_fn(at.len(), at.len(), |r, c| self.covariance[at[r]][at[c]]);
        result.errors = errors_of(&result.covariance);
        Ok(())
    }
}

fn rows_of(n: usize, element: impl Fn(usize, usize) -> f64) -> Vec<Vec<f64>> {
    let row = |r: usize| (0..n).map(|c| element(r, c)).collect();
    (0..n).map(row).collect()
}

/// Save a [`RobustHesseResult`] to JSON (`--robustHesseSave`, `INF-17`).
pub fn save_robust_hesse_json(
    result: &RobustHesseResult,
    path: impl AsRef<Path>,
) -> Result<(), String> {
    result.validate()?;
    let path = path.as_ref();
    let payload = serde_json::to_string_pretty(result)
        .map_err(|e| format!("robust_hesse: failed to serialize JSON: {e}"))?;
    std::fs::write(path, payload)
        .map_err(|e| format!("robust_hesse: failed to write {}: {e}", path.display()))
}

/// Load and validate a [`RobustHesseResult`] from JSON (`--robustHesseLoad`, `INF-17`).
pub fn load_robust_hesse_json(path: impl AsRef<Path>) -> Result<RobustHesseResult, String> {
    let path = path.as_ref();
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("robust_hesse: failed to read {}: {e}", path.display()))?;
    let parsed: RobustHesseResult = serde_json::from_str(&raw)
        .map_err(|e| format!("robust_hesse: failed to parse {}: {e}", path.display()))?;
    parsed.validate()?;
    Ok(parsed)
}
