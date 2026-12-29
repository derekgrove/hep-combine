//! Auxiliary measurements of a parametric model that are not Gaussian in a single parameter.

use nalgebra::DMatrix;

use super::check_references;
use crate::pdfs::ParamRef;

/// Functional form of an auxiliary counting / Gamma constraint term owned by
/// [`ParametricModel::count_constraints`](super::ParametricModel::count_constraints) (`WS-18`).
#[derive(Debug, Clone, PartialEq)]
pub enum CountConstraintKind {
    /// Poisson auxiliary constraint (`RooPoisson`, datacard `gmN`, or constant-shape `RooGamma`
    /// rewritten as exact saturated Poisson half-deviance
    /// $\mu(\theta) - n_{\mathrm{obs}} - n_{\mathrm{obs}} \ln(\mu(\theta) / n_{\mathrm{obs}})$).
    Poisson {
        /// Expected count expression $\mu(\theta)$.
        mean: ParamRef,
        /// Observed auxiliary count $n_{\mathrm{obs}} \ge 0$ (global observable).
        obs: f64,
    },
    /// General shifted `RooGamma` auxiliary constraint
    /// $-\ln g(x_{\mathrm{obs}}; \gamma(\theta), \beta(\theta), \mu(\theta))$ on $x > \mu$.
    Gamma {
        /// Observed global observable value $x_{\mathrm{obs}}$.
        obs: f64,
        /// Shape parameter $\gamma(\theta) > 0$.
        gamma: ParamRef,
        /// Scale parameter $\beta(\theta) > 0$.
        beta: ParamRef,
        /// Shift / location parameter $\mu(\theta)$.
        mu: ParamRef,
    },
}

/// Dedicated auxiliary Poisson / Gamma / `gmN` constraint term owned by
/// [`ParametricModel::count_constraints`](super::ParametricModel::count_constraints) so auxiliary
/// constraints never masquerade as fake likelihood channels (`WS-18`).
#[derive(Debug, Clone, PartialEq)]
pub struct CountConstraint {
    /// Constraint identifier (e.g. RooFit PDF name or `gmN` nuisance name).
    pub name: String,
    /// Functional form and observed global observable.
    pub kind: CountConstraintKind,
    /// Multiplicative NLL weight (`1.0` in full models; `1 / k` in single-channel BnB relaxations).
    pub weight: f64,
}

impl CountConstraint {
    /// Construct a unit-weight Poisson auxiliary constraint with expected count `mean` and
    /// observed global observable `obs`.
    pub fn poisson(name: impl Into<String>, mean: ParamRef, obs: f64) -> Self {
        Self {
            name: name.into(),
            kind: CountConstraintKind::Poisson { mean, obs },
            weight: 1.0,
        }
    }

    /// Construct a unit-weight shifted `RooGamma` auxiliary constraint with observed global
    /// observable `obs` and `(gamma, beta, mu)` parameter expressions.
    pub fn gamma(
        name: impl Into<String>,
        obs: f64,
        gamma: ParamRef,
        beta: ParamRef,
        mu: ParamRef,
    ) -> Self {
        Self {
            name: name.into(),
            kind: CountConstraintKind::Gamma {
                obs,
                gamma,
                beta,
                mu,
            },
            weight: 1.0,
        }
    }

    /// Collect all model parameter indices referenced by this constraint's expressions.
    pub fn collect_params(&self, out: &mut Vec<usize>) {
        match &self.kind {
            CountConstraintKind::Poisson { mean, .. } => mean.collect_params(out),
            CountConstraintKind::Gamma {
                gamma, beta, mu, ..
            } => {
                for expression in [gamma, beta, mu] {
                    expression.collect_params(out);
                }
            }
        }
    }

    /// Checks the constraint in a model with `n_params` parameters.
    pub(super) fn validate(&self, n_params: usize) -> Result<(), String> {
        let Self { name, kind, weight } = self;
        if !weight.is_finite() || *weight < 0.0 {
            return Err(format!(
                "count constraint '{name}' has invalid weight {weight}"
            ));
        }
        let (form, obs, is_valid) = match kind {
            CountConstraintKind::Poisson { obs, .. } => {
                ("Poisson", obs, obs.is_finite() && *obs >= 0.0)
            }
            CountConstraintKind::Gamma { obs, .. } => ("Gamma", obs, obs.is_finite()),
        };
        if !is_valid {
            return Err(format!(
                "{form} count constraint '{name}' has invalid observed value {obs}"
            ));
        }
        let mut used = Vec::new();
        self.collect_params(&mut used);
        check_references("count constraint", name, &used, n_params)
    }
}

/// Correlated multivariate Gaussian auxiliary constraint (`RooMultiVarGaussian`):
/// $\mathrm{NLL}(\theta) = \frac{w}{2} (v(\theta) - \mu_{\mathrm{gobs}})^\top P (v(\theta) - \mu_{\mathrm{gobs}})$
/// where $P = \Sigma^{-1}$ is a symmetric positive-definite $d \times d$ precision matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiVarGaussianConstraint {
    /// Constraint identifier (e.g. RooFit `RooMultiVarGaussian` PDF name).
    pub name: String,
    /// Parameter expressions $v_i(\theta)$ ($i = 0 \dots d - 1$).
    pub vars: Vec<ParamRef>,
    /// Global observable / mean vector $\mu_{\mathrm{gobs}}$ ($i = 0 \dots d - 1$).
    pub gobs: Vec<f64>,
    /// Symmetric positive-definite $d \times d$ precision matrix $P = \Sigma^{-1}$ (row-major).
    pub precision: Vec<f64>,
    /// Dimension $d = \text{vars.len()}$.
    pub dim: usize,
    /// Multiplicative NLL weight (`1.0` in full models).
    pub weight: f64,
}

impl MultiVarGaussianConstraint {
    /// Construct from a $d \times d$ row-major symmetric positive-definite covariance matrix $\Sigma$.
    pub fn from_covariance(
        name: impl Into<String>,
        vars: Vec<ParamRef>,
        gobs: Vec<f64>,
        cov: &[f64],
    ) -> Result<Self, String> {
        let mut constraint = Self::from_matrix(name.into(), vars, gobs, "covariance", cov)?;
        let d = constraint.dim;
        let covariance = DMatrix::from_vec(d, d, constraint.precision);
        let inverse = covariance.cholesky().map(|factor| factor.inverse());
        let inverse = inverse.map(|inverse| (&inverse + inverse.transpose()) * 0.5);
        let is_finite = |inverse: &DMatrix<f64>| inverse.iter().all(|v| v.is_finite());
        let Some(inverse) = inverse.filter(is_finite) else {
            return Err(format!(
                "MultiVarGaussianConstraint '{}': non-finite precision entry",
                constraint.name
            ));
        };
        constraint.precision = inverse.as_slice().to_vec();
        Ok(constraint)
    }

    /// Construct directly from a $d \times d$ row-major symmetric positive-definite precision matrix $P = \Sigma^{-1}$.
    pub fn from_precision(
        name: impl Into<String>,
        vars: Vec<ParamRef>,
        gobs: Vec<f64>,
        precision: &[f64],
    ) -> Result<Self, String> {
        Self::from_matrix(name.into(), vars, gobs, "precision", precision)
    }

    /// The constraint with `matrix` as its precision, symmetrised if it is symmetric to 1e-6.
    fn from_matrix(
        name: String,
        vars: Vec<ParamRef>,
        gobs: Vec<f64>,
        what: &str,
        matrix: &[f64],
    ) -> Result<Self, String> {
        let error = |why: String| Err(format!("MultiVarGaussianConstraint '{name}': {why}"));
        let d = vars.len();
        if d == 0 {
            return error("empty vars".into());
        }
        if gobs.len() != d || gobs.iter().any(|v| !v.is_finite()) {
            return error(format!("gobs must have {d} finite entries"));
        }
        if matrix.len() != d * d || matrix.iter().any(|v| !v.is_finite()) {
            return error(format!(
                "{what} matrix must have {d}x{d}={} finite entries, got {}",
                d * d,
                matrix.len()
            ));
        }
        let matrix = DMatrix::from_row_slice(d, d, matrix);
        let transposed = matrix.transpose();
        let asymmetry = (&matrix - &transposed).amax();
        if asymmetry > 1e-6 * (1.0 + matrix.amax()) {
            return error(format!(
                "{what} matrix is not symmetric (differences up to {asymmetry})"
            ));
        }
        let symmetric = (matrix + transposed) * 0.5;
        let precision = symmetric.as_slice().to_vec();
        if symmetric.cholesky().is_none() {
            return error(format!("{what} matrix is not positive definite"));
        }
        Ok(Self {
            name,
            vars,
            gobs,
            precision,
            dim: d,
            weight: 1.0,
        })
    }

    /// Collect all global parameter indices referenced by this constraint.
    pub fn collect_params(&self, out: &mut Vec<usize>) {
        for v in &self.vars {
            v.collect_params(out);
        }
    }

    /// Checks the constraint in a model with `n_params` parameters.
    pub(super) fn validate(&self, n_params: usize) -> Result<(), String> {
        self.check_dimensions()?;
        let mut numbers = self.gobs.iter().chain(&self.precision);
        if numbers.any(|v| !v.is_finite()) {
            return Err(format!(
                "multivar Gaussian constraint '{}' has non-finite gobs or precision entry",
                self.name
            ));
        }
        let mut used = Vec::new();
        self.collect_params(&mut used);
        check_references("multivar Gaussian constraint", &self.name, &used, n_params)
    }

    fn check_dimensions(&self) -> Result<(), String> {
        let d = self.dim;
        let lengths = (self.vars.len(), self.gobs.len(), self.precision.len());
        if d > 0 && lengths == (d, d, d * d) && self.weight.is_finite() && self.weight >= 0.0 {
            return Ok(());
        }
        Err(format!(
            "multivar Gaussian constraint '{}' has invalid dimensions/weight (dim={d}, vars={}, gobs={}, prec={}, weight={})",
            self.name, lengths.0, lengths.1, lengths.2, self.weight
        ))
    }

    /// Evaluate $\frac{w}{2} r^\top P r$ and accumulate exact gradient $w \sum_i (P r)_i \nabla v_i$
    /// into `grad_out` (when `want_grad` is `true`).
    pub fn nll_and_grad(
        &self,
        params: &[f64],
        want_grad: bool,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        self.check_dimensions()?;
        if self.weight == 0.0 {
            return Ok(0.0);
        }
        let values = self.vars.iter().map(|v| v.eval(params));
        let residuals: Vec<f64> = values.zip(&self.gobs).map(|(v, gobs)| v - gobs).collect();
        let mut quadratic = 0.0;
        for ((var, row), residual) in self
            .vars
            .iter()
            .zip(self.precision.chunks_exact(self.dim))
            .zip(&residuals)
        {
            let products = row.iter().zip(&residuals).map(|(p, r)| p * r);
            let pull = products.fold(0.0, |sum, product| sum + product);
            quadratic += residual * pull;
            if want_grad {
                var.accum_grad_at(&[], params, self.weight * pull, grad_out);
            }
        }
        let nll = 0.5 * self.weight * quadratic;
        if !nll.is_finite() {
            return Err(format!(
                "MultiVarGaussianConstraint '{}': non-finite NLL {nll}",
                self.name
            ));
        }
        Ok(nll)
    }
}
