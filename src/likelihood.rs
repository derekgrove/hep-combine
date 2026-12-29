//! The likelihood interface that the binned ([`Model`](crate::model::Model)), parametric
//! ([`ParametricModel`](crate::parametric::ParametricModel)) and discrete-profiling
//! ([`DiscreteModel`](crate::discrete::DiscreteModel)) kernels share, and the inference written once on top of it
//! (`REV-ARCH-03`, `EXT-08`): profiles ([`ProfileCache`]), asymptotic limits, single points, limits from a grid,
//! discovery significances and the checks of the asymptotic formulas.
//!
//! The kernels keep their own fast evaluation and minimization; this module only says what inference needs of them.
//! Functions named `*_typed` return an [`EngineError`]; those without the suffix return its text.

use std::sync::Arc;

use serde::Serialize;

use crate::error::{EngineError, EngineResult};
use crate::fit::{FitResult, Metric, MinimizeResult};
use crate::model::Model;
use crate::pyfmt::g;
use crate::toys::{TestStatKind, ToyMode};

mod binned;
mod bracket;
mod discrete;
mod errors;
mod grid;
mod limits;
mod parametric;
mod profile;
mod score;
mod significance;
mod tails;
mod validity;

pub(crate) use binned::observables_moved_to;
pub use bracket::{bracket_above, bracket_above_typed, bracket_below_typed};
pub use discrete::DiscreteLikelihood;
pub use errors::{map_brentq_error, map_likelihood_error};
pub use grid::limit_from_grid;
pub(crate) use limits::{asimov_range, data_range, expected_limits, observed_limit};
pub use limits::{
    asymptotic_limits_generic, asymptotic_limits_generic_typed, asymptotic_limits_with_flags,
    single_point_generic, validate_cl_typed,
};
pub use profile::ProfileCache;
pub(crate) use profile::{improves, should_retry_from_best};
pub use score::{assess_asymptotic_validity, assess_asymptotic_validity_typed};
pub(crate) use significance::{excess, significance_range};
pub use significance::{
    expected_significance_postfit_asimov, expected_significance_postfit_asimov_with_mode,
    significance_generic, significance_generic_typed, significance_generic_with_asimov,
    significance_generic_with_asimov_typed, PostfitAsimovFit,
};
pub use tails::{cls_at_r, cls_from_q, norm_cdf, norm_isf, norm_ppf, norm_sf, pmu_at_r};
pub use validity::{check_asymptotic_validity, AsymptoticValidityReport};

pub use crate::stats::{
    LimitRule, Limits, LimitsOptions, Significance, SignificanceOptions, SinglePointResult,
    QUANTILES,
};

/// Qualitative validity classification of asymptotic (Wilks / Wald / CCGV) approximations for a
/// specific likelihood model.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum AsymptoticRegime {
    /// High-count, interior-point, near-quadratic regime (`score >= 0.75`): asymptotic limits and
    /// significances are trustworthy without toys.
    Reliable,
    /// Intermediate regime (`0.50 <= score < 0.75`): moderate non-quadraticity, sparse bins, or
    /// boundary-active nuisances; consider spot-checking with frequentist toys.
    Borderline,
    /// Asymptotic breakdown (`score < 0.50`): low Poisson counts, severe non-Gaussianity, active
    /// nuisance bounds, or confirmed toy-vs-asymptotic discrepancy; `HybridNew` toys recommended.
    Unreliable,
}

/// Configuration for [`assess_asymptotic_validity`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct AsymptoticValidityOptions {
    /// Confidence level at which asymptotic limits and optional toy calibration are probed
    /// (default `0.95`).
    pub cl: f64,
    /// Minimum fraction of total Fisher sensitivity $\sum_j S_j^2 / \max(B_j, 10^{-6})$ for a
    /// bin to be classified as signal-sensitive (default `0.05`, i.e. 5%).
    pub sensitivity_threshold: f64,
    /// Relative box-boundary tolerance used to detect boundary-active nuisances (default `1e-3`).
    pub bound_tol: f64,
    /// Optional adaptive toy calibration batch size (e.g., `Some(150)` or `Some(200)`). When set,
    /// runs a small B-only + S+B toy calibration batch whenever `regime != AsymptoticRegime::Reliable`
    /// (or always when `always_run_toy_check` is `true`).
    pub toy_check_count: Option<usize>,
    /// If `true` and `toy_check_count` is `Some(_)`, run the toy calibration check even when cheap
    /// deterministic indicators classify the model as [`AsymptoticRegime::Reliable`].
    pub always_run_toy_check: bool,
    /// Deterministic RNG seed for the optional adaptive toy calibration batch (default `123456`).
    pub toy_seed: u64,
    /// Toy generation prescription for the optional calibration check (default `Frequentist`).
    pub toy_mode: ToyMode,
    /// Test statistic for the optional calibration check (default `Lhc`).
    pub test_stat: TestStatKind,
}

/// Results of a small adaptive B-only / S+B toy calibration check comparing asymptotic `p_b` /
/// `CLs` against empirical frequentist toys at the asymptotic exclusion crossing `r_probe`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ToyCalibrationCheck {
    /// Signal strength at which asymptotic and empirical toy `CLs` / `p_b` were compared.
    pub r_probe: f64,
    /// Number of S+B toys evaluated.
    pub n_toys: usize,
    /// Number of B-only toys evaluated.
    pub n_b_toys: usize,
    /// Asymptotic background-only p-value $p_b = 1 - \mathrm{CL}_b^{\mathrm{asym}}$.
    pub asymptotic_pb: f64,
    /// Asymptotic $\mathrm{CL}_b^{\mathrm{asym}}$.
    pub asymptotic_clb: f64,
    /// Empirical toy background-only p-value $p_b = 1 - \mathrm{CL}_b^{\mathrm{toy}}$.
    pub toy_pb: f64,
    /// Empirical toy $\mathrm{CL}_b^{\mathrm{toy}}$.
    pub toy_clb: f64,
    /// Binomial/Clopper–Pearson 1σ uncertainty on `toy_clb`.
    pub toy_clb_err: f64,
    /// Asymptotic $\mathrm{CL}_s(r_{\mathrm{probe}})$.
    pub asymptotic_cls: f64,
    /// Empirical toy $\mathrm{CL}_s(r_{\mathrm{probe}})$.
    pub toy_cls: f64,
    /// Uncertainty on `toy_cls`.
    pub toy_cls_err: f64,
    /// Standardized discrepancy $|{\mathrm{CL}_s^{\mathrm{toy}}} - {\mathrm{CL}_s^{\mathrm{asym}}}| / \sigma({\mathrm{CL}_s^{\mathrm{toy}}})$.
    pub z_discrepancy: f64,
}

/// Comprehensive per-result asymptotic validity score combining cheap deterministic Poisson,
/// Asimov-quadraticity, and boundary-regularity indicators with an optional adaptive toy check.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AsymptoticValidityScore {
    /// Primary POI name inspected.
    pub poi_name: String,
    /// Confidence level at which the validity score was computed.
    pub cl: f64,
    /// Composite validity score in `[0.0, 1.0]` (`1.0` = textbook asymptotic regime, `< 0.5` =
    /// unreliable / toys recommended).
    pub score: f64,
    /// Qualitative asymptotic regime (`Reliable`, `Borderline`, or `Unreliable`).
    pub regime: AsymptoticRegime,
    /// `true` when frequentist toys (`HybridNew`) are recommended instead of relying solely on
    /// asymptotic formulas.
    pub recommend_toys: bool,
    /// Number of unmasked bins meeting the signal-sensitivity threshold.
    pub sensitive_bin_count: usize,
    /// Minimum B-only expected count across signal-sensitive bins.
    pub sensitive_bin_min_expected_b: f64,
    /// Minimum S+B expected count across signal-sensitive bins (evaluated at S+B best fit when
    /// $\hat{r} > 0$, otherwise at nominal $r = 1$).
    pub sensitive_bin_min_expected_sb: f64,
    /// Signal-weighted effective Poisson count
    /// $N_{\mathrm{eff}} = \bigl(\sum_j S_j^2 / \max(B_j, 10^{-6})\bigr)^3 / \bigl(\sum_j |S_j|^3 / \max(B_j, 10^{-6})^2\bigr)^2$
    /// (equals $B$ for a single bin, $K B$ for $K$ identical bins, and is invariant to zero-signal control regions).
    pub effective_count_n_eff: f64,
    /// Local B-only Asimov curvature uncertainty $\sigma_A$ on the primary POI.
    pub asimov_sigma: f64,
    /// Exact B-only Asimov test statistic $q_A(\hat{r}_A + \sigma_A)$ (`1.0` for exact Wald quadratic).
    pub asimov_q_1sigma: f64,
    /// Exact B-only Asimov test statistic $q_A(\hat{r}_A + 2\sigma_A)$ (`4.0` for exact Wald quadratic).
    pub asimov_q_2sigma: f64,
    /// Maximum relative deviation between exact Asimov $q_A(r)$ and the pure Wald quadratic
    /// $(r - \hat{r}_A)^2 / \sigma_A^2$ across $r = \hat{r}_A + 1\sigma_A, \hat{r}_A + 2\sigma_A$.
    pub asimov_quadratic_deviation: f64,
    /// Constrained or floating nuisance parameters (and active BB-lite parameters) sitting within
    /// `opts.bound_tol` of a finite lower or upper box bound at the B-only or S+B best fit.
    pub active_bound_nuisances: Vec<String>,
    /// Count of signal-sensitive bins with `n_obs == 0` or `expected_b < 5.0`.
    pub zero_count_sensitive_bins: usize,
    /// Human-readable actionable diagnostic warnings.
    pub warnings: Vec<String>,
    /// Optional small adaptive toy calibration check comparing asymptotic vs toy `CLs` / `p_b`.
    pub toy_calibration: Option<ToyCalibrationCheck>,
}

/// The parameters of a likelihood and its value at a point, whatever the kernel behind it.
pub trait Likelihood {
    /// Names of all model parameters in canonical index order.
    fn param_names(&self) -> &[String];

    /// Box bounds `(min, max)` for each parameter (`±inf` where unbounded).
    fn param_bounds(&self) -> &[(f64, f64)];

    /// Initial / default parameter values.
    fn param_initial(&self) -> &[f64];

    /// Index of the primary Parameter of Interest (POI) in [`Self::param_names`].
    fn primary_poi_index(&self) -> usize;

    /// Name of the primary POI.
    fn primary_poi_name(&self) -> &str;

    /// Indices of all declared POIs.
    fn poi_indices(&self) -> Vec<usize>;

    /// Evaluate the negative log-likelihood $\mathrm{NLL}(\theta)$ at `params`.
    fn nll(&self, params: &[f64]) -> f64;

    /// Evaluate $(\mathrm{NLL}(\theta), \nabla_\theta \mathrm{NLL}(\theta))$ at `params`.
    fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>);

    /// The exact Hessian-vector product $H(\theta)\,v$, from kernels that have one (such as [`Model`]).
    fn hvp(&self, _params: &[f64], _v: &[f64]) -> Option<Vec<f64>> {
        None
    }

    /// How few events the bins with signal expect at `params` (`REV-STAT-09`):
    /// `(min_expected, n_low_bins_under_5, total_expected, signal_weighted_expected)` over the unmasked bins with
    /// signal. Only the binned [`Model`] has an answer.
    fn low_count_regime_summary(&self, _params: &[f64]) -> Option<(f64, usize, f64, f64)> {
        None
    }

    /// Number of parameters in this likelihood.
    fn n_params(&self) -> usize {
        self.param_names().len()
    }

    /// Look up a parameter's index by name.
    fn param_index(&self, name: &str) -> Option<usize> {
        self.param_names().iter().position(|n| n == name)
    }

    /// Return a copy of `params` with parameter `name` set to `value`; a vector of the wrong length and an unknown
    /// name are [`EngineError::InvalidArgument`]s (`ARCH-04`).
    fn with_param_value_typed(
        &self,
        params: &[f64],
        name: &str,
        value: f64,
    ) -> EngineResult<Vec<f64>> {
        if params.len() != self.param_names().len() {
            return Err(EngineError::invalid_argument(
                "likelihood",
                format!(
                    "parameter vector length ({}) does not match model ({})",
                    params.len(),
                    self.param_names().len()
                ),
            ));
        }
        let idx = self.param_index(name).ok_or_else(|| {
            EngineError::invalid_argument("", format!("unknown parameter '{name}'"))
        })?;
        let mut out = params.to_vec();
        out[idx] = value;
        Ok(out)
    }

    /// [`Self::with_param_value_typed`] with the error as text.
    fn with_param_value(&self, params: &[f64], name: &str, value: f64) -> Result<Vec<f64>, String> {
        self.with_param_value_typed(params, name, value)
            .map_err(String::from)
    }

    /// Check what inference relies on: one bound and one initial value per parameter, a primary POI, and bounds in
    /// order. Anything else is an [`EngineError::InvalidArgument`] (`ARCH-04`).
    fn validate_likelihood_typed(&self) -> EngineResult<()> {
        let invalid = |message| Err(EngineError::invalid_argument("likelihood", message));
        let n = self.param_names().len();
        if self.param_bounds().len() != n || self.param_initial().len() != n {
            return invalid(format!(
                "likelihood metadata length mismatch: names={n}, bounds={}, initial={}",
                self.param_bounds().len(),
                self.param_initial().len()
            ));
        }
        let poi = self.primary_poi_index();
        if poi >= n {
            return invalid(format!("primary POI index {poi} out of bounds (n={n})"));
        }
        for (name, &(lo, hi)) in self.param_names().iter().zip(self.param_bounds()) {
            if lo.is_nan() || hi.is_nan() || lo > hi {
                return invalid(format!(
                    "parameter '{name}' has invalid/inverted bounds [{}, {}]",
                    g(lo, 6),
                    g(hi, 6)
                ));
            }
        }
        Ok(())
    }

    /// [`Self::validate_likelihood_typed`] with the error as text.
    fn validate_likelihood(&self) -> Result<(), String> {
        self.validate_likelihood_typed().map_err(String::from)
    }
}

/// Outcome of a free or fixed-POI profile fit returned by [`ProfileableLikelihood`].
#[derive(Debug, Clone)]
pub struct ProfileFit {
    /// Objective value minimized by the kernel (`nll` for binned/parametric models,
    /// `penalized_nll` for discrete-profiling envelopes).
    pub nll: f64,
    /// Best-fit parameter vector in the likelihood's canonical parameter order.
    pub point: Vec<f64>,
    /// Underlying [`FitResult`] carrying covariance/errors, convergence status, and diagnostics.
    pub result: FitResult,
    /// Optional human-readable label (e.g. winning discrete candidate combination for logging).
    pub label: Option<String>,
    /// How often the minimizer evaluated the likelihood, 0 where that was not counted.
    pub evaluations: usize,
}

impl ProfileFit {
    /// Wrap a standard [`FitResult`] (using `res.nll` as the profile objective).
    pub fn from_fit(result: FitResult) -> Self {
        Self {
            nll: result.nll,
            point: result.point.clone(),
            result,
            label: None,
            evaluations: 0,
        }
    }

    /// Wrap a [`MinimizeResult`], which has no covariance matrix.
    pub fn from_minimum(model: &Model, fixed: &[(String, f64)], min: MinimizeResult) -> Self {
        Self {
            evaluations: min.evaluations,
            ..Self::from_fit(min.to_fit_result(model, fixed))
        }
    }

    /// The fit's uncertainty of the parameter `name`, from the Hessian; `None` where the fit has none.
    fn hesse_error(&self, name: &str) -> Option<f64> {
        self.result.error_of(name)
    }
}

/// The fits and datasets inference needs of a [`Likelihood`].
///
/// A kernel has to provide [`Self::fit_free`], [`Self::fit_fixed_poi`], [`Self::with_poi_bounds`] and
/// [`Self::generate_asimov_at`]. The inference calls the `*_typed` methods, which by default classify the error text
/// of those four ([`map_likelihood_error`]); a kernel with typed errors of its own overrides them.
pub trait ProfileableLikelihood: Likelihood + Sized {
    /// Minimize the likelihood over all non-fixed parameters, optionally starting from `start`.
    fn fit_free(
        &self,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<ProfileFit, String>;

    /// Minimize the likelihood with parameter `poi_name` fixed at `r` (plus any `extra_fixed`),
    /// optionally starting from `start`.
    fn fit_fixed_poi(
        &self,
        poi_name: &str,
        r: f64,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<ProfileFit, String>;

    /// Return a copy of `self` with the primary POI's bounds set to `(lower, upper)`.
    fn with_poi_bounds(&self, lower: f64, upper: f64) -> Result<Self, String>;

    /// Generate an Asimov dataset copy of `self` at primary POI value `mu0` (pre-fit when
    /// `prefit = true`, or post-fit conditional on `POI = mu0` when `prefit = false`).
    fn generate_asimov_at(
        &self,
        mu0: f64,
        prefit: bool,
        log: &dyn Fn(&str),
    ) -> Result<Self, String>;

    /// Whether the search for a limit may go above a finite upper bound of the POI, which in a workspace is often
    /// only the range of a plot. `false` by default, so that a binned [`Model`] keeps an explicit `--rMax`.
    fn widen_upper_bound_for_limits(&self) -> bool {
        false
    }

    /// The curvature at the best fit, for kernels that can precondition the fits of a profile with it (`PERF-02`).
    fn build_metric(
        &self,
        _best: &ProfileFit,
        _extra_fixed: &[(String, f64)],
    ) -> Option<Arc<Metric>> {
        None
    }

    /// A starting point at `poi_name = r` other than the initial values, where the kernel knows a better one (the
    /// global observables of a post-fit Asimov dataset are at its minimum).
    fn nominal_start_at(&self, _poi_name: &str, _r: f64) -> Option<Vec<f64>> {
        None
    }

    /// [`Self::fit_free`] with a typed error (`ARCH-04`).
    fn fit_free_typed(
        &self,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> EngineResult<ProfileFit> {
        self.fit_free(extra_fixed, start)
            .map_err(|e| map_likelihood_error("profile", e))
    }

    /// The free fit without a covariance matrix, for the additional starts of a search for the global minimum.
    /// `metric` comes from [`Self::build_metric`]. Kernels without such a fit do the full one.
    fn fit_free_fast_typed(
        &self,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
        _metric: Option<&Metric>,
    ) -> EngineResult<ProfileFit> {
        self.fit_free_typed(extra_fixed, start)
    }

    /// [`Self::fit_fixed_poi`] with a typed error, preconditioned with the `metric` of [`Self::build_metric`] by the
    /// kernels that have one.
    fn fit_fixed_poi_with_metric_typed(
        &self,
        poi_name: &str,
        r: f64,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
        _metric: Option<&Metric>,
    ) -> EngineResult<ProfileFit> {
        self.fit_fixed_poi(poi_name, r, extra_fixed, start)
            .map_err(|e| map_likelihood_error("profile", e))
    }

    /// [`Self::with_poi_bounds`] with a typed error, also for bounds that are NaN or in the wrong order (`ARCH-04`).
    fn with_poi_bounds_typed(&self, lower: f64, upper: f64) -> EngineResult<Self> {
        if lower.is_nan() || upper.is_nan() || lower > upper {
            return Err(EngineError::invalid_argument(
                "likelihood",
                format!("invalid POI bounds [{}, {}]", g(lower, 6), g(upper, 6)),
            ));
        }
        self.with_poi_bounds(lower, upper)
            .map_err(|e| map_likelihood_error("likelihood", e))
    }

    /// [`Self::generate_asimov_at`] with a typed error (`ARCH-04`).
    fn generate_asimov_at_typed(
        &self,
        mu0: f64,
        prefit: bool,
        log: &dyn Fn(&str),
    ) -> EngineResult<Self> {
        self.generate_asimov_at(mu0, prefit, log)
            .map_err(|e| map_likelihood_error("asimov", e))
    }
}

/// `extra_fixed` with `poi_name` fixed at `r` as well.
fn append_fixed(extra_fixed: &[(String, f64)], poi_name: &str, r: f64) -> Vec<(String, f64)> {
    let mut fixed = Vec::with_capacity(extra_fixed.len() + 1);
    fixed.extend_from_slice(extra_fixed);
    fixed.push((poi_name.to_string(), r));
    fixed
}
