//! Unified [`Likelihood`] & [`ProfileableLikelihood`] traits and shared statistical inference
//! procedures (memoized [`ProfileCache`], normal/CLs/Pmu math, bracketing, expected & observed
//! asymptotic limits, single-point evaluation, grid interpolation, and discovery significance)
//! across the binned ([`Model`]), parametric ([`ParametricModel`]), and discrete-profiling
//! ([`DiscreteModel`]) kernels (`REV-ARCH-03`, `EXT-08`).
//!
//! The binned [`Model`] remains intact as the fast specialized kernel; this module defines a thin
//! model-independent interface above all three kernels so statistical inference procedures live
//! once.

use std::sync::Arc;

use serde::Serialize;
use serde_json::{json, Value};
use statrs::distribution::{ContinuousCDF, Normal};

use crate::discrete::{fit_discrete_with, DiscreteModel, EnvelopeStrategy};
use crate::error::{has_diagnostic_phrase, sanitize_diagnostic_text, EngineError, EngineResult};
use crate::fit::{fit, minimize, minimize_typed, FitResult, Metric, MinimizeResult};
use crate::model::{Model, YieldScale};
use crate::parametric::{
    fit_parametric_with, generate_asimov_parametric, generate_asimov_parametric_at,
    ParametricFitOptions, ParametricModel,
};
use crate::pyfmt::g;
use crate::roots::brentq;

pub use crate::stats::{
    LimitRule, Limits, LimitsOptions, Significance, SignificanceOptions, SinglePointResult,
    QUANTILES,
};

// ============================================================================
// 1. Core `Likelihood` and `ProfileableLikelihood` Traits
// ============================================================================

/// Thin model-independent likelihood interface shared across the binned ([`Model`]), parametric
/// ([`ParametricModel`]), and discrete-profiling ([`DiscreteModel`]) kernels.
///
/// Exposes parameter metadata and NLL/gradient evaluation without imposing any specific internal
/// representation on the underlying kernel.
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

    /// Optional exact Hessian-vector product $H(\theta)\,v$.
    ///
    /// Returns `None` by default; kernels with analytic/exact directional HVP (such as [`Model`])
    /// override it.
    fn hvp(&self, _params: &[f64], _v: &[f64]) -> Option<Vec<f64>> {
        None
    }

    /// Optional low-count regime summary for asymptotics-validity diagnostics (`REV-STAT-09`):
    /// `(min_expected, n_low_bins_under_5, total_expected, signal_weighted_expected)` across
    /// unmasked signal-sensitive bins.
    ///
    /// Binned [`Model`] overrides this; unbinned/other kernels default to `None`.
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

    /// Return a copy of `params` with parameter `name` set to `value`, returning a typed
    /// [`EngineError::InvalidArgument`] on length mismatch or unknown parameter name (`ARCH-04`).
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

    /// Return a copy of `params` with parameter `name` set to `value`.
    fn with_param_value(&self, params: &[f64], name: &str, value: f64) -> Result<Vec<f64>, String> {
        self.with_param_value_typed(params, name, value)
            .map_err(String::from)
    }

    /// Validate structural invariants (including existence of a valid primary POI) before inference,
    /// returning a typed [`EngineError::InvalidArgument`] on invalid metadata (`ARCH-04`).
    fn validate_likelihood_typed(&self) -> EngineResult<()> {
        let n = self.param_names().len();
        if self.param_bounds().len() != n || self.param_initial().len() != n {
            return Err(EngineError::invalid_argument(
                "likelihood",
                format!(
                    "likelihood metadata length mismatch: names={n}, bounds={}, initial={}",
                    self.param_bounds().len(),
                    self.param_initial().len()
                ),
            ));
        }
        let poi = self.primary_poi_index();
        if poi >= n {
            return Err(EngineError::invalid_argument(
                "likelihood",
                format!("primary POI index {poi} out of bounds (n={n})"),
            ));
        }
        for (idx, &(lo, hi)) in self.param_bounds().iter().enumerate() {
            if lo.is_nan() || hi.is_nan() || lo > hi {
                return Err(EngineError::invalid_argument(
                    "likelihood",
                    format!(
                        "parameter '{}' has invalid/inverted bounds [{}, {}]",
                        self.param_names()[idx],
                        g(lo, 6),
                        g(hi, 6)
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Validate structural invariants (including existence of a valid primary POI) before inference.
    fn validate_likelihood(&self) -> Result<(), String> {
        self.validate_likelihood_typed().map_err(String::from)
    }
}

/// Map a [`crate::roots::brentq`] failure string into a typed [`EngineError`] (`NonFinite`,
/// `OutOfDomain`, or `NonConvergence`) without matching user-supplied text (`ARCH-04`).
pub fn map_brentq_error(context: &str, err: String) -> EngineError {
    let lower = err.to_ascii_lowercase();
    if lower.contains("non-finite") || lower.contains("nan") {
        EngineError::non_finite(context, err)
    } else if lower.contains("different signs") {
        EngineError::out_of_domain(context, err)
    } else {
        EngineError::non_convergence(context, err)
    }
}

/// Adapt a legacy `String` error from an unmigrated [`ProfileableLikelihood`] implementation into
/// a typed [`EngineError`], sanitizing quoted user identifiers and path-like tokens first so
/// adversarial names/paths never misclassify (`ARCH-04`, `CLI-16`).
pub fn map_likelihood_error(context: &str, err: String) -> EngineError {
    let diag = sanitize_diagnostic_text(&err);
    if has_diagnostic_phrase(&diag, &["not supported", "unsupported"]) {
        EngineError::unsupported(context, err)
    } else if has_diagnostic_phrase(&diag, &["nan", "non-finite", "not finite"]) {
        EngineError::non_finite(context, err)
    } else if has_diagnostic_phrase(
        &diag,
        &[
            "singular hessian",
            "singular matrix",
            "singular covariance",
            "not positive definite",
            "non-positive-definite",
            "indefinite hessian",
        ],
    ) {
        EngineError::singular_hessian(context, err)
    } else if has_diagnostic_phrase(
        &diag,
        &[
            "did not converge",
            "not converged",
            "failed to bracket",
            "bracketing failed",
            "no upper limit",
        ],
    ) {
        EngineError::non_convergence(context, err)
    } else if has_diagnostic_phrase(
        &diag,
        &[
            "out of domain",
            "out of bounds",
            "exceeds upper bound",
            "no observed limit",
            "no limit crossing",
        ],
    ) {
        EngineError::out_of_domain(context, err)
    } else if has_diagnostic_phrase(
        &diag,
        &[
            "unknown parameter",
            "unknown poi",
            "no such parameter",
            "invalid",
            "must be finite",
            "must be >=",
            "must be > 0",
            "has no poi",
        ],
    ) {
        EngineError::invalid_argument(context, err)
    } else {
        EngineError::non_convergence(context, err)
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
}

impl ProfileFit {
    /// Wrap a standard [`FitResult`] (using `res.nll` as the profile objective).
    pub fn from_fit(result: FitResult) -> Self {
        Self {
            nll: result.nll,
            point: result.point.clone(),
            result,
            label: None,
        }
    }

    /// Wrap a covariance-free [`MinimizeResult`] without computing a Hessian or covariance matrix.
    pub fn from_minimum(model: &Model, fixed: &[(String, f64)], min: MinimizeResult) -> Self {
        let nll = min.nll;
        let point = min.point.clone();
        let result = min.to_fit_result(model, fixed);
        Self {
            nll,
            point,
            result,
            label: None,
        }
    }
}

fn append_fixed(extra_fixed: &[(String, f64)], poi_name: &str, r: f64) -> Vec<(String, f64)> {
    let mut fixed = Vec::with_capacity(extra_fixed.len() + 1);
    fixed.extend_from_slice(extra_fixed);
    fixed.push((poi_name.to_string(), r));
    fixed
}

/// Companion profiling & Asimov-generation interface extending [`Likelihood`] so the full
/// profile-likelihood statistical inference stack (limits, single-point, significance, and
/// memoized 1D profiling) works polymorphically over [`Model`], [`ParametricModel`],
/// [`DiscreteModel`], and [`DiscreteLikelihood`].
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

    /// Return a copy of `self` with the primary POI's lower bound set to `lower` (preserving its
    /// upper bound).
    fn with_poi_lower_bound(&self, lower: f64) -> Result<Self, String> {
        self.validate_likelihood()?;
        let upper = self.param_bounds()[self.primary_poi_index()].1;
        self.with_poi_bounds(lower, upper)
    }

    /// Generate an Asimov dataset copy of `self` at primary POI value `mu0` (pre-fit when
    /// `prefit = true`, or post-fit conditional on `POI = mu0` when `prefit = false`).
    fn generate_asimov_at(
        &self,
        mu0: f64,
        prefit: bool,
        log: &dyn Fn(&str),
    ) -> Result<Self, String>;

    /// Whether asymptotic limit searches should widen a finite POI upper bound to `+∞` so Brent
    /// bracketing is not blocked by a workspace's default plotting range.
    ///
    /// Defaults to `false` (preserving explicit `--rMax` / `with_combine_ranges` on binned
    /// [`Model`]s); [`ParametricModel`] and [`DiscreteModel`] override this to `true`.
    fn widen_upper_bound_for_limits(&self) -> bool {
        false
    }

    /// Build an optional curvature [`Metric`] cached once at the unconstrained best fit for
    /// Hessian-preconditioned conditional profiling (`PERF-02`). Defaults to `None`.
    fn build_metric(
        &self,
        _best: &ProfileFit,
        _extra_fixed: &[(String, f64)],
    ) -> Option<Arc<Metric>> {
        None
    }

    /// Covariance-free unconstrained minimization used for secondary multi-start global-minimum
    /// checks inside [`ProfileCache`], optionally preconditioned by `metric`. Defaults to
    /// [`Self::fit_free`].
    fn fit_free_fast(
        &self,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
        _metric: Option<&Metric>,
    ) -> Result<ProfileFit, String> {
        self.fit_free(extra_fixed, start)
    }

    /// Minimize the likelihood with parameter `poi_name` fixed at `r` (plus any `extra_fixed`),
    /// optionally using a cached curvature `metric` built by [`Self::build_metric`]. Defaults to
    /// [`Self::fit_fixed_poi`].
    fn fit_fixed_poi_with_metric(
        &self,
        poi_name: &str,
        r: f64,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
        _metric: Option<&Metric>,
    ) -> Result<ProfileFit, String> {
        self.fit_fixed_poi(poi_name, r, extra_fixed, start)
    }

    /// Optional nominal/post-fit starting point at `poi_name = r` (e.g. post-fit Asimov datasets
    /// whose global observables sit at the conditional minimum). Defaults to `None`.
    fn nominal_start_at(&self, _poi_name: &str, _r: f64) -> Option<Vec<f64>> {
        None
    }

    /// Typed variant of [`Self::fit_free`] returning [`EngineError`] directly (`ARCH-04`).
    fn fit_free_typed(
        &self,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> EngineResult<ProfileFit> {
        self.fit_free(extra_fixed, start)
            .map_err(|e| map_likelihood_error("profile", e))
    }

    /// Typed variant of [`Self::fit_free_fast`] returning [`EngineError`] directly (`ARCH-04`).
    fn fit_free_fast_typed(
        &self,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
        metric: Option<&Metric>,
    ) -> EngineResult<ProfileFit> {
        self.fit_free_fast(extra_fixed, start, metric)
            .map_err(|e| map_likelihood_error("profile", e))
    }

    /// Typed variant of [`Self::fit_fixed_poi`] returning [`EngineError`] directly (`ARCH-04`).
    fn fit_fixed_poi_typed(
        &self,
        poi_name: &str,
        r: f64,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> EngineResult<ProfileFit> {
        self.fit_fixed_poi(poi_name, r, extra_fixed, start)
            .map_err(|e| map_likelihood_error("profile", e))
    }

    /// Typed variant of [`Self::fit_fixed_poi_with_metric`] returning [`EngineError`] directly.
    fn fit_fixed_poi_with_metric_typed(
        &self,
        poi_name: &str,
        r: f64,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
        metric: Option<&Metric>,
    ) -> EngineResult<ProfileFit> {
        self.fit_fixed_poi_with_metric(poi_name, r, extra_fixed, start, metric)
            .map_err(|e| map_likelihood_error("profile", e))
    }

    /// Typed variant of [`Self::with_poi_bounds`] returning [`EngineError`] directly (`ARCH-04`).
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

    /// Typed variant of [`Self::with_poi_lower_bound`] returning [`EngineError`] directly.
    fn with_poi_lower_bound_typed(&self, lower: f64) -> EngineResult<Self> {
        self.validate_likelihood_typed()?;
        let upper = self.param_bounds()[self.primary_poi_index()].1;
        self.with_poi_bounds_typed(lower, upper)
    }

    /// Typed variant of [`Self::generate_asimov_at`] returning [`EngineError`] directly (`ARCH-04`).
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

// ============================================================================
// 2. Kernel Implementations (`Model`, `ParametricModel`, `DiscreteModel`)
// ============================================================================

impl Likelihood for Model {
    fn param_names(&self) -> &[String] {
        &self.names
    }

    fn param_bounds(&self) -> &[(f64, f64)] {
        &self.bounds
    }

    fn param_initial(&self) -> &[f64] {
        &self.initial
    }

    fn primary_poi_index(&self) -> usize {
        self.primary_poi()
    }

    fn primary_poi_name(&self) -> &str {
        &self.poi
    }

    fn poi_indices(&self) -> Vec<usize> {
        if self.pois.is_empty() {
            vec![self.primary_poi()]
        } else {
            self.pois.clone()
        }
    }

    fn nll(&self, params: &[f64]) -> f64 {
        Model::nll(self, params)
    }

    fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>) {
        Model::nll_and_grad(self, params)
    }

    fn hvp(&self, params: &[f64], v: &[f64]) -> Option<Vec<f64>> {
        if self.exotic_constraints.is_empty() {
            Some(crate::krylov::hvp(self, params, v))
        } else {
            Some(self.eval_dual(params, v).2)
        }
    }

    fn low_count_regime_summary(&self, params: &[f64]) -> Option<(f64, usize, f64, f64)> {
        if self.bins.is_empty() || params.len() != self.names.len() {
            return None;
        }
        let poi_idx = self.primary_poi();
        let mut sig_weight = vec![0.0_f64; self.bins.len()];
        for i in 0..self.cells.len() {
            let is_sig = self.is_signal[i]
                || matches!(self.cell_yield_scale[i], YieldScale::Param(k) if k == poi_idx)
                || matches!(self.cell_yield_scale[i], YieldScale::Expr(_));
            if is_sig && self.rate[i].abs() > 0.0 {
                sig_weight[self.cell_bin[i]] += self.rate[i].abs();
            }
        }
        let (expected_bins, _) = self.expected(params);
        let mut min_exp = f64::INFINITY;
        let mut total_exp = 0.0;
        let mut weighted_num = 0.0;
        let mut weighted_den = 0.0;
        let mut n_low = 0usize;
        for j in 0..self.bins.len() {
            if self.channel_mask[j] || sig_weight[j] <= 0.0 {
                continue;
            }
            let mu = expected_bins[j].max(0.0);
            if mu < min_exp {
                min_exp = mu;
            }
            total_exp += mu;
            weighted_num += sig_weight[j] * mu;
            weighted_den += sig_weight[j];
            if mu < 5.0 {
                n_low += 1;
            }
        }
        if weighted_den > 0.0 && min_exp.is_finite() {
            Some((min_exp, n_low, total_exp, weighted_num / weighted_den))
        } else {
            None
        }
    }
}

impl ProfileableLikelihood for Model {
    fn fit_free(
        &self,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<ProfileFit, String> {
        Ok(ProfileFit::from_fit(fit(
            self,
            extra_fixed,
            start,
            &crate::quiet,
        )?))
    }

    fn fit_free_fast(
        &self,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
        metric: Option<&Metric>,
    ) -> Result<ProfileFit, String> {
        let min = minimize(self, extra_fixed, start, metric)?;
        Ok(ProfileFit::from_minimum(self, extra_fixed, min))
    }

    fn fit_fixed_poi(
        &self,
        poi_name: &str,
        r: f64,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<ProfileFit, String> {
        let fixed = append_fixed(extra_fixed, poi_name, r);
        let min = minimize(self, &fixed, start, None)?;
        Ok(ProfileFit::from_minimum(self, &fixed, min))
    }

    fn fit_fixed_poi_with_metric(
        &self,
        poi_name: &str,
        r: f64,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
        metric: Option<&Metric>,
    ) -> Result<ProfileFit, String> {
        let fixed = append_fixed(extra_fixed, poi_name, r);
        let min = minimize(self, &fixed, start, metric)?;
        Ok(ProfileFit::from_minimum(self, &fixed, min))
    }

    fn build_metric(
        &self,
        best: &ProfileFit,
        extra_fixed: &[(String, f64)],
    ) -> Option<Arc<Metric>> {
        Metric::from_model(self, &best.point, extra_fixed).map(Arc::new)
    }

    fn nominal_start_at(&self, poi_name: &str, r: f64) -> Option<Vec<f64>> {
        let idx = self.param_index(poi_name)?;
        let mut p = self.nominal(r);
        if idx != self.primary_poi() {
            p[self.primary_poi()] = self.initial[self.primary_poi()];
            p[idx] = r;
        }
        // Only return when global observables actually differ from `initial` (e.g. post-fit Asimov).
        let differs = p
            .iter()
            .zip(&self.initial)
            .enumerate()
            .any(|(k, (&a, &b))| k != idx && (a - b).abs() > 1e-12);
        differs.then_some(p)
    }

    fn with_poi_bounds(&self, lower: f64, upper: f64) -> Result<Self, String> {
        let mut m = self.clone();
        let idx = m.primary_poi();
        m.bounds[idx] = (lower, upper);
        Ok(m)
    }

    fn generate_asimov_at(
        &self,
        mu0: f64,
        prefit: bool,
        log: &dyn Fn(&str),
    ) -> Result<Self, String> {
        self.generate_asimov_at_typed(mu0, prefit, log)
            .map_err(String::from)
    }

    fn fit_free_typed(
        &self,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> EngineResult<ProfileFit> {
        Ok(ProfileFit::from_fit(fit(
            self,
            extra_fixed,
            start,
            &crate::quiet,
        )?))
    }

    fn fit_free_fast_typed(
        &self,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
        metric: Option<&Metric>,
    ) -> EngineResult<ProfileFit> {
        let min = minimize_typed(self, extra_fixed, start, metric)?;
        Ok(ProfileFit::from_minimum(self, extra_fixed, min))
    }

    fn fit_fixed_poi_typed(
        &self,
        poi_name: &str,
        r: f64,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> EngineResult<ProfileFit> {
        let fixed = append_fixed(extra_fixed, poi_name, r);
        let min = minimize_typed(self, &fixed, start, None)?;
        Ok(ProfileFit::from_minimum(self, &fixed, min))
    }

    fn fit_fixed_poi_with_metric_typed(
        &self,
        poi_name: &str,
        r: f64,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
        metric: Option<&Metric>,
    ) -> EngineResult<ProfileFit> {
        let fixed = append_fixed(extra_fixed, poi_name, r);
        let min = minimize_typed(self, &fixed, start, metric)?;
        Ok(ProfileFit::from_minimum(self, &fixed, min))
    }

    fn with_poi_bounds_typed(&self, lower: f64, upper: f64) -> EngineResult<Self> {
        if lower.is_nan() || upper.is_nan() || lower > upper {
            return Err(EngineError::invalid_argument(
                "likelihood",
                format!("invalid POI bounds [{}, {}]", g(lower, 6), g(upper, 6)),
            ));
        }
        let mut m = self.clone();
        let idx = m.primary_poi();
        m.bounds[idx] = (lower, upper);
        Ok(m)
    }

    fn generate_asimov_at_typed(
        &self,
        mu0: f64,
        prefit: bool,
        log: &dyn Fn(&str),
    ) -> EngineResult<Self> {
        if !mu0.is_finite() {
            return Err(EngineError::invalid_argument(
                "asimov",
                format!("Asimov target signal strength must be finite, got {mu0}"),
            ));
        }
        if prefit {
            return Ok(crate::stats::asimov_signal(self, mu0));
        }
        let fixed = [(self.poi.clone(), mu0)];
        let (b_point, b_nll, b_converged) = if self.names.len() <= 400 {
            match crate::fit::fit(self, &fixed, None, &crate::quiet) {
                Ok(res) if res.nll.is_finite() => (res.point, res.nll, res.converged),
                _ => {
                    let fb = minimize_typed(self, &fixed, None, None)?;
                    (fb.point, fb.nll, fb.converged)
                }
            }
        } else {
            let fb = minimize_typed(self, &fixed, None, None)?;
            (fb.point, fb.nll, fb.converged)
        };
        if !b_nll.is_finite() {
            return Err(EngineError::non_finite(
                "",
                format!(
                    "cannot construct Asimov dataset at {} = {}: non-finite NLL",
                    self.poi,
                    g(mu0, 6)
                ),
            ));
        }
        let (counts, x) = self.expected(&b_point);
        let mut gobs = self.gobs.clone();
        for k in self
            .constraints
            .iter()
            .map(|c| c.index)
            .chain(self.poisson.iter().copied())
        {
            if !self.is_constraint_ignored(k) {
                gobs[k] = b_point[k].clamp(self.gobs_bounds[k].0, self.gobs_bounds[k].1);
            }
        }
        for ex in &self.exotic_constraints {
            let k = ex.param_idx();
            if !self.is_constraint_ignored(k) {
                if let Some(g_val) = ex.asimov_gobs_for_param(b_point[k], self.gobs_bounds[k]) {
                    gobs[k] = g_val;
                }
            }
        }
        let asimov = self.with_data(Some(counts), Some(gobs), Some(x));
        let status = if b_converged {
            "converged"
        } else {
            "did not converge"
        };
        if mu0 == 0.0 {
            log(&format!(
                "  Asimov dataset: background-only fit to the data (NLL {:.4}, {status})",
                b_nll
            ));
        } else {
            log(&format!(
                "  Asimov dataset (r = {}): conditional fit to the data (NLL {:.4}, {status})",
                g(mu0, 4),
                b_nll
            ));
        }
        Ok(asimov)
    }
}

impl Likelihood for ParametricModel {
    fn param_names(&self) -> &[String] {
        &self.names
    }

    fn param_bounds(&self) -> &[(f64, f64)] {
        &self.bounds
    }

    fn param_initial(&self) -> &[f64] {
        &self.initial
    }

    fn primary_poi_index(&self) -> usize {
        self.pois.first().copied().unwrap_or(0)
    }

    fn primary_poi_name(&self) -> &str {
        self.pois
            .first()
            .and_then(|&idx| self.names.get(idx))
            .map(String::as_str)
            .unwrap_or("")
    }

    fn poi_indices(&self) -> Vec<usize> {
        self.pois.clone()
    }

    fn nll(&self, params: &[f64]) -> f64 {
        ParametricModel::nll(self, params)
    }

    fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>) {
        ParametricModel::nll_and_grad(self, params)
    }

    fn validate_likelihood_typed(&self) -> EngineResult<()> {
        self.validate()
            .map_err(|e| EngineError::invalid_argument("parametric", e))?;
        self.primary_poi()
            .map_err(|e| EngineError::invalid_argument("parametric", e))?;
        self.primary_poi_name()
            .map_err(|e| EngineError::invalid_argument("parametric", e))?;
        Ok(())
    }

    fn validate_likelihood(&self) -> Result<(), String> {
        self.validate_likelihood_typed().map_err(String::from)
    }
}

impl ProfileableLikelihood for ParametricModel {
    fn fit_free(
        &self,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<ProfileFit, String> {
        let fit_opts = ParametricFitOptions {
            compute_covariance: true,
            ..ParametricFitOptions::default()
        };
        Ok(ProfileFit::from_fit(fit_parametric_with(
            self,
            extra_fixed,
            start,
            &fit_opts,
            &crate::quiet,
        )?))
    }

    fn fit_fixed_poi(
        &self,
        poi_name: &str,
        r: f64,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<ProfileFit, String> {
        let fit_opts = ParametricFitOptions {
            compute_covariance: false,
            ..ParametricFitOptions::default()
        };
        let fixed = append_fixed(extra_fixed, poi_name, r);
        Ok(ProfileFit::from_fit(fit_parametric_with(
            self,
            &fixed,
            start,
            &fit_opts,
            &crate::quiet,
        )?))
    }

    fn with_poi_bounds(&self, lower: f64, upper: f64) -> Result<Self, String> {
        let mut m = self.clone();
        let idx = m.primary_poi()?;
        m.bounds[idx] = (lower, upper);
        Ok(m)
    }

    fn generate_asimov_at(
        &self,
        mu0: f64,
        prefit: bool,
        log: &dyn Fn(&str),
    ) -> Result<Self, String> {
        if prefit {
            let nom = self.nominal(mu0);
            for w in self.asimov_binning_warnings(&nom) {
                log(&w);
            }
            return generate_asimov_parametric_at(self, &nom);
        }
        let poi_name = self.primary_poi_name()?.to_string();
        generate_asimov_parametric(self, &[(poi_name, mu0)], log)
    }

    fn widen_upper_bound_for_limits(&self) -> bool {
        true
    }
}

/// Evaluate the pointwise discrete-profiling envelope penalized NLL (and optional analytic
/// gradient of the winning combination) for a [`DiscreteModel`] at fixed continuous `params`.
///
/// Up to 2,048 active combinations, evaluates every combination exhaustively with deterministic
/// lowest-index tie-breaking. Above 2,048 combinations, runs multi-sweep coordinate descent over
/// discrete slots from [`DiscreteModel::default_combo`] (`O(sum_s K_s)` instead of silently
/// falling back to a single fixed combination, `INF-10`).
fn discrete_envelope_eval(
    model: &DiscreteModel,
    params: &[f64],
    want_grad: bool,
) -> (f64, Vec<f64>) {
    if model.slots.is_empty() {
        return if want_grad {
            model.base.nll_and_grad(params)
        } else {
            (model.base.nll(params), Vec::new())
        };
    }

    let eval_nll = |combo: &[usize]| -> Option<f64> {
        let (mat, _, penalty) = model.materialize(combo).ok()?;
        let raw = mat.nll(params);
        if raw.is_finite() && penalty.is_finite() {
            Some(raw + penalty)
        } else {
            None
        }
    };

    let mut best_pen = f64::INFINITY;
    let mut best_combo: Option<Vec<usize>> = None;

    if model.total_combinations() <= 2048 {
        for combo in model.enumerate_combinations() {
            let Some(pen) = eval_nll(&combo) else {
                continue;
            };
            // `enumerate_combinations` is lexicographic, so strict improvement (`< best_pen - 1e-12`)
            // preserves deterministic lowest-index tie-breaking matching `fit_discrete_with`.
            if !best_pen.is_finite() || pen < best_pen - 1e-12 {
                best_pen = pen;
                best_combo = Some(combo);
            }
        }
    } else {
        // Coordinate descent over discrete slots from `default_combo()` (exact for independent
        // channel slots; iterates up to 8 sweeps to converge across coupled multi-slot channels).
        let mut combo = model.default_combo();
        if let Some(pen) = eval_nll(&combo) {
            best_pen = pen;
            best_combo = Some(combo.clone());
        }
        const MAX_SWEEPS: usize = 8;
        for _ in 0..MAX_SWEEPS {
            let mut changed = false;
            for s in 0..model.slots.len() {
                let active = model.slots[s].active_indices();
                if active.len() <= 1 {
                    continue;
                }
                let cur_idx = combo[s];
                let mut best_slot_idx = cur_idx;
                for &cand_idx in &active {
                    if cand_idx == cur_idx && best_pen.is_finite() {
                        continue;
                    }
                    let mut trial = combo.clone();
                    trial[s] = cand_idx;
                    let Some(pen) = eval_nll(&trial) else {
                        continue;
                    };
                    let strictly_better = !best_pen.is_finite() || pen < best_pen - 1e-12;
                    let tie_lower = best_pen.is_finite()
                        && (pen - best_pen).abs() <= 1e-12
                        && cand_idx < best_slot_idx;
                    if strictly_better || tie_lower {
                        best_pen = pen;
                        best_slot_idx = cand_idx;
                        best_combo = Some(trial);
                    }
                }
                if best_slot_idx != cur_idx {
                    combo[s] = best_slot_idx;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    if !want_grad {
        return (best_pen, Vec::new());
    }
    if let Some(winner) = best_combo {
        if let Ok((mat, _, penalty)) = model.materialize(&winner) {
            let (raw, grad) = mat.nll_and_grad(params);
            if raw.is_finite() && penalty.is_finite() {
                return (raw + penalty, grad);
            }
        }
    }
    (best_pen, vec![f64::NAN; params.len()])
}

fn fit_discrete_profile(
    model: &DiscreteModel,
    strategy: EnvelopeStrategy,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
) -> Result<ProfileFit, String> {
    let fast_opts = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };
    let res = fit_discrete_with(model, fixed, start, &fast_opts, strategy, &crate::quiet)?;
    let label = if res.best_labels.is_empty() {
        None
    } else {
        Some(res.best_labels.join(" / "))
    };
    Ok(ProfileFit {
        nll: res.penalized_nll,
        point: res.best_fit.point.clone(),
        result: res.best_fit,
        label,
    })
}

fn generate_discrete_asimov(
    model: &DiscreteModel,
    strategy: EnvelopeStrategy,
    mu0: f64,
    prefit: bool,
    log: &dyn Fn(&str),
) -> Result<DiscreteModel, String> {
    if prefit {
        let def = model.default_combo();
        let nom = model.base.nominal(mu0);
        return model.with_asimov_from(&def, &nom);
    }
    let poi_name = model.base.primary_poi_name()?.to_string();
    let fast_opts = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };
    let cond = fit_discrete_with(model, &[(poi_name, mu0)], None, &fast_opts, strategy, log)?;
    if !cond.penalized_nll.is_finite() {
        return Err(format!(
            "discrete Asimov conditional fit at r = {} failed ({})",
            g(mu0, 6),
            cond.best_fit.message
        ));
    }
    if mu0 == 0.0 {
        log(&format!(
            "  Asimov B-only generator: winner [{}] pen_nll={:.6}",
            cond.best_labels.join(" / "),
            cond.penalized_nll
        ));
    }
    model.with_asimov_from(&cond.best_combo, &cond.best_fit.point)
}

impl Likelihood for DiscreteModel {
    fn param_names(&self) -> &[String] {
        self.base.param_names()
    }

    fn param_bounds(&self) -> &[(f64, f64)] {
        self.base.param_bounds()
    }

    fn param_initial(&self) -> &[f64] {
        self.base.param_initial()
    }

    fn primary_poi_index(&self) -> usize {
        self.base.primary_poi_index()
    }

    fn primary_poi_name(&self) -> &str {
        <ParametricModel as Likelihood>::primary_poi_name(&self.base)
    }

    fn poi_indices(&self) -> Vec<usize> {
        self.base.poi_indices()
    }

    fn nll(&self, params: &[f64]) -> f64 {
        discrete_envelope_eval(self, params, false).0
    }

    fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>) {
        discrete_envelope_eval(self, params, true)
    }

    fn validate_likelihood_typed(&self) -> EngineResult<()> {
        self.validate()
            .map_err(|e| EngineError::invalid_argument("discrete", e))?;
        self.base
            .primary_poi()
            .map_err(|e| EngineError::invalid_argument("discrete", e))?;
        self.base
            .primary_poi_name()
            .map_err(|e| EngineError::invalid_argument("discrete", e))?;
        Ok(())
    }

    fn validate_likelihood(&self) -> Result<(), String> {
        self.validate_likelihood_typed().map_err(String::from)
    }
}

impl ProfileableLikelihood for DiscreteModel {
    fn fit_free(
        &self,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<ProfileFit, String> {
        fit_discrete_profile(self, EnvelopeStrategy::Auto, extra_fixed, start)
    }

    fn fit_fixed_poi(
        &self,
        poi_name: &str,
        r: f64,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<ProfileFit, String> {
        let fixed = append_fixed(extra_fixed, poi_name, r);
        fit_discrete_profile(self, EnvelopeStrategy::Auto, &fixed, start)
    }

    fn with_poi_bounds(&self, lower: f64, upper: f64) -> Result<Self, String> {
        let mut m = self.clone();
        let idx = m.base.primary_poi()?;
        m.base.bounds[idx] = (lower, upper);
        Ok(m)
    }

    fn generate_asimov_at(
        &self,
        mu0: f64,
        prefit: bool,
        log: &dyn Fn(&str),
    ) -> Result<Self, String> {
        generate_discrete_asimov(self, EnvelopeStrategy::Auto, mu0, prefit, log)
    }

    fn widen_upper_bound_for_limits(&self) -> bool {
        true
    }
}

/// Wrapper pairing a [`DiscreteModel`] with an explicit [`EnvelopeStrategy`] (`Exhaustive`,
/// `BranchAndBound`, `CoordDescent`, or `Auto`) for polymorphic use through
/// [`ProfileableLikelihood`].
#[derive(Debug, Clone)]
pub struct DiscreteLikelihood {
    /// Underlying discrete-profiling model.
    pub model: DiscreteModel,
    /// Envelope optimization strategy used for every free and fixed-POI fit.
    pub strategy: EnvelopeStrategy,
}

impl DiscreteLikelihood {
    /// Construct a [`DiscreteLikelihood`] wrapping `model` with explicit `strategy`.
    pub fn new(model: DiscreteModel, strategy: EnvelopeStrategy) -> Self {
        Self { model, strategy }
    }
}

impl Likelihood for DiscreteLikelihood {
    fn param_names(&self) -> &[String] {
        self.model.param_names()
    }

    fn param_bounds(&self) -> &[(f64, f64)] {
        self.model.param_bounds()
    }

    fn param_initial(&self) -> &[f64] {
        self.model.param_initial()
    }

    fn primary_poi_index(&self) -> usize {
        self.model.primary_poi_index()
    }

    fn primary_poi_name(&self) -> &str {
        self.model.primary_poi_name()
    }

    fn poi_indices(&self) -> Vec<usize> {
        self.model.poi_indices()
    }

    fn nll(&self, params: &[f64]) -> f64 {
        self.model.nll(params)
    }

    fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>) {
        self.model.nll_and_grad(params)
    }

    fn validate_likelihood_typed(&self) -> EngineResult<()> {
        self.model.validate_likelihood_typed()
    }

    fn validate_likelihood(&self) -> Result<(), String> {
        self.model.validate_likelihood()
    }
}

impl ProfileableLikelihood for DiscreteLikelihood {
    fn fit_free(
        &self,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<ProfileFit, String> {
        fit_discrete_profile(&self.model, self.strategy, extra_fixed, start)
    }

    fn fit_fixed_poi(
        &self,
        poi_name: &str,
        r: f64,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<ProfileFit, String> {
        let fixed = append_fixed(extra_fixed, poi_name, r);
        fit_discrete_profile(&self.model, self.strategy, &fixed, start)
    }

    fn with_poi_bounds(&self, lower: f64, upper: f64) -> Result<Self, String> {
        Ok(Self {
            model: self.model.with_poi_bounds(lower, upper)?,
            strategy: self.strategy,
        })
    }

    fn generate_asimov_at(
        &self,
        mu0: f64,
        prefit: bool,
        log: &dyn Fn(&str),
    ) -> Result<Self, String> {
        Ok(Self {
            model: generate_discrete_asimov(&self.model, self.strategy, mu0, prefit, log)?,
            strategy: self.strategy,
        })
    }

    fn widen_upper_bound_for_limits(&self) -> bool {
        true
    }
}

// ============================================================================
// 3. Normal Distribution, CLs/Pmu, and Bracketing Primitives
// ============================================================================

fn standard_normal() -> Normal {
    Normal::standard()
}

/// $\Phi(x)$, the standard normal CDF.
pub fn norm_cdf(x: f64) -> f64 {
    standard_normal().cdf(x)
}

/// $1 - \Phi(x)$, accurate in the upper tail.
pub fn norm_sf(x: f64) -> f64 {
    standard_normal().sf(x)
}

/// $\Phi^{-1}(p)$, the standard normal quantile function.
pub fn norm_ppf(p: f64) -> f64 {
    standard_normal().inverse_cdf(p)
}

/// $\Phi^{-1}(1 - p)$, accurate for small $p$.
pub fn norm_isf(p: f64) -> f64 {
    -norm_ppf(p)
}

/// Pure asymptotic formula mapping `(q_mu, q_A, qtilde)` to `(CLs, p_mu, 1 - p_b)`.
///
/// Returns `(NaN, NaN, NaN)` whenever either `qmu` or `qa` is non-finite (including `+inf` from a
/// domain wall) or negative beyond floating-point roundoff (`-1e-12`), so a failed profile fit can
/// never masquerade as `CLs = 0.0` ("excluded") (`INF-07`, `ARCH-05`).
pub fn cls_from_q(qmu: f64, qa: f64, qtilde: bool) -> (f64, f64, f64) {
    const NEG_TOL: f64 = -1e-12;
    if !qmu.is_finite() || !qa.is_finite() || qmu < NEG_TOL || qa < NEG_TOL {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let qmu = qmu.max(0.0);
    let qa = qa.max(0.0);
    let mut pmu = norm_sf(qmu.sqrt());
    let mut one_minus_pb = norm_cdf(qa.sqrt() - qmu.sqrt());
    if qtilde && qmu > qa && qa > 0.0 {
        let mos = qa.sqrt();
        pmu = norm_sf((qmu + qa) / (2.0 * mos));
        one_minus_pb = norm_sf((qmu - qa) / (2.0 * mos));
    }
    if !pmu.is_finite() || !one_minus_pb.is_finite() {
        return (f64::NAN, pmu, one_minus_pb);
    }
    let cls = if one_minus_pb > 0.0 {
        pmu / one_minus_pb
    } else {
        0.0
    };
    (cls, pmu, one_minus_pb)
}

/// Evaluate `(CLs, p_mu, 1 - p_b)` at `r` from the data and background-only Asimov profiles
/// using either the bounded LHC test statistic $\tilde{q}_\mu$ (`qtilde = true`) or the unbounded
/// ATLAS $q_\mu$ (`qtilde = false`, Combine `--qtilde 0`).
///
/// One-sided upper-limit convention: $q_\mu = 0$ whenever $r < \hat{r}_{\text{data}}$
/// (`AsymptoticLimits.cc:300`).
pub fn cls_at_r<D: ProfileableLikelihood, A: ProfileableLikelihood>(
    data: &mut ProfileCache<'_, D>,
    asimov: &mut ProfileCache<'_, A>,
    r: f64,
    qtilde: bool,
) -> (f64, f64, f64) {
    let qmu = data.q_tilde(r);
    let qa = asimov.q(r);
    cls_from_q(qmu, qa, qtilde)
}

/// Evaluate the frequentist signal-plus-background p-value $p_\mu(r)$ at `r`.
///
/// - When `qtilde = false` (unbounded ATLAS $q_\mu$), $p_\mu = 1 - \Phi(\sqrt{q_\mu})$ depends
///   solely on `data` (no Asimov evaluation required; safe even for $r < 0$ where a B-only Asimov
///   might hit a negative-yield wall).
/// - When `qtilde = true` (bounded LHC $\tilde{q}_\mu$) and `asimov` is supplied, uses the
///   piecewise boundary branch $p_\mu = 1 - \Phi((\tilde{q}_\mu + q_A) / (2\sqrt{q_A}))$ when
///   $\tilde{q}_\mu > q_A > 0$.
pub fn pmu_at_r<D: ProfileableLikelihood, A: ProfileableLikelihood>(
    data: &mut ProfileCache<'_, D>,
    asimov: Option<&mut ProfileCache<'_, A>>,
    r: f64,
    qtilde: bool,
) -> f64 {
    if qtilde {
        if let Some(pa) = asimov {
            return cls_at_r(data, pa, r, true).1;
        }
    }
    let qmu = data.q_tilde(r);
    if !qmu.is_finite() || qmu < -1e-12 {
        return f64::NAN;
    }
    norm_sf(qmu.max(0.0).sqrt())
}

/// Find an `r > origin` where `f(r) < 0` (given `f > 0` below the crossing and `< 0` above),
/// doubling the upward offset from `step`.
///
/// If an upward probe hits a non-finite evaluation (`NaN` or `±inf`, e.g. a failed conditional fit
/// or negative-yield wall), bisects back toward the last finite point to check whether a genuine
/// finite crossing exists before the boundary; returns `Err` rather than ever treating a non-finite
/// value as `< 0` (`INF-07`).
pub fn bracket_above(f: &mut dyn FnMut(f64) -> f64, origin: f64, step: f64) -> Result<f64, String> {
    bracket_above_typed(f, origin, step).map_err(String::from)
}

/// Typed variant of [`bracket_above`] returning [`EngineError::NonFinite`] or
/// [`EngineError::NonConvergence`] directly (`ARCH-04`).
pub fn bracket_above_typed(
    f: &mut dyn FnMut(f64) -> f64,
    origin: f64,
    step: f64,
) -> EngineResult<f64> {
    if !origin.is_finite() || !step.is_finite() {
        return Err(EngineError::non_finite(
            "bracket_above",
            format!("non-finite start (origin = {origin}, step = {step})"),
        ));
    }
    let mut prev = origin;
    let mut offset = step.max(1e-6);
    for _ in 0..60 {
        let hi = origin + offset;
        let val = f(hi);
        if val.is_finite() {
            if val < 0.0 {
                return Ok(hi);
            }
            prev = hi;
            offset *= 2.0;
        } else {
            let (mut finite_end, mut bad_end) = (prev, hi);
            for _ in 0..50 {
                let mid = 0.5 * (finite_end + bad_end);
                if mid == finite_end || mid == bad_end {
                    break;
                }
                let vm = f(mid);
                if vm.is_finite() {
                    if vm < 0.0 {
                        return Ok(mid);
                    }
                    finite_end = mid;
                } else {
                    bad_end = mid;
                }
            }
            return Err(EngineError::non_finite(
                "",
                format!(
                    "profile fit failed / non-finite CLs or test statistic at r = {} (no finite crossing before boundary near r = {})",
                    g(bad_end, 6),
                    g(finite_end, 6)
                ),
            ));
        }
    }
    Err(EngineError::non_convergence(
        "",
        format!("no upper limit below r = {}", g(origin + offset, 6)),
    ))
}

/// Find an `r < origin` where `f(r) < 0`, doubling the downward offset from `step` and bisecting
/// back inside the finite domain if a negative-yield wall (`f = -inf` / `NaN`) is crossed.
pub fn bracket_below(
    f: &mut dyn FnMut(f64) -> f64,
    origin: f64,
    step: f64,
    lo_limit: f64,
) -> Result<f64, String> {
    bracket_below_typed(f, origin, step, lo_limit).map_err(String::from)
}

/// Typed variant of [`bracket_below`] returning [`EngineError::NonFinite`] or
/// [`EngineError::OutOfDomain`] directly (`ARCH-04`).
pub fn bracket_below_typed(
    f: &mut dyn FnMut(f64) -> f64,
    origin: f64,
    step: f64,
    lo_limit: f64,
) -> EngineResult<f64> {
    if !origin.is_finite() || !step.is_finite() {
        return Err(EngineError::non_finite(
            "bracket_below",
            format!("non-finite start (origin = {origin}, step = {step})"),
        ));
    }
    let mut prev = origin;
    let mut offset = step.max(1e-6);
    for _ in 0..60 {
        let probe = (origin - offset).max(lo_limit);
        let val = f(probe);
        if val < 0.0 || !val.is_finite() {
            if val.is_finite() {
                return Ok(probe);
            }
            let (mut finite_end, mut bad_end) = (prev, probe);
            for _ in 0..50 {
                let mid = 0.5 * (finite_end + bad_end);
                let vm = f(mid);
                if vm.is_finite() {
                    if vm < 0.0 {
                        return Ok(mid);
                    }
                    finite_end = mid;
                } else {
                    bad_end = mid;
                }
            }
            return Ok(finite_end);
        }
        if probe <= lo_limit {
            return Err(EngineError::out_of_domain(
                "",
                format!("no limit crossing above r = {}", g(lo_limit, 6)),
            ));
        }
        prev = probe;
        offset *= 2.0;
    }
    Err(EngineError::out_of_domain(
        "",
        format!("no limit crossing above r = {}", g(origin - offset, 6)),
    ))
}

// ============================================================================
// 4. Generic Single-POI Memoized Profile Cache (`ProfileCache<B>`)
// ============================================================================

/// Decide whether a warm-started conditional profile fit at `x` should be double-checked from
/// the global best fit (`PERF-03`).
///
/// Triggers a second start from `best` only when:
/// 1. the first start failed, returned a non-finite NLL, or did not converge cleanly;
/// 2. `res_nll < best_nll - 1e-6` (found a deeper minimum than the supposed global best fit);
/// 3. `res_nll` breaks monotonicity moving away from `best_x` compared to cached neighbors;
/// 4. when bracketed by cached neighbors on both sides, `res_nll` bulges above the linear secant
///    chord (non-convex bump indicative of a trapped local minimum); or
/// 5. when extrapolating beyond the farthest cached point on the same side of `best_x`, the NLL
///    rise jumps far above the local quadratic envelope.
pub(crate) fn should_retry_from_best(
    x: f64,
    res_nll: Option<f64>,
    converged: bool,
    best_x: f64,
    best_nll: f64,
    cached: &[(f64, f64)],
) -> bool {
    let Some(nll) = res_nll else {
        return true;
    };
    if !nll.is_finite() || !converged {
        return true;
    }
    if best_nll.is_finite() && nll < best_nll - 1e-6 {
        return true;
    }

    let mut left: Option<(f64, f64)> = None;
    let mut right: Option<(f64, f64)> = None;
    let mut consider = |px: f64, pf: f64| {
        if !px.is_finite() || !pf.is_finite() {
            return;
        }
        if px < x {
            if left.is_none_or(|(lx, _)| px > lx) {
                left = Some((px, pf));
            }
        } else if px > x && right.is_none_or(|(rx, _)| px < rx) {
            right = Some((px, pf));
        }
    };
    if best_x.is_finite() && best_nll.is_finite() {
        consider(best_x, best_nll);
    }
    for &(px, pf) in cached {
        consider(px, pf);
    }

    if best_x.is_finite() {
        if x > best_x {
            if let Some((lx, lf)) = left {
                if lx >= best_x && nll < lf - 1e-5 {
                    return true;
                }
            }
            if let Some((_, rf)) = right {
                if nll > rf + 1e-5 {
                    return true;
                }
            }
        } else if x < best_x {
            if let Some((rx, rf)) = right {
                if rx <= best_x && nll < rf - 1e-5 {
                    return true;
                }
            }
            if let Some((_, lf)) = left {
                if nll > lf + 1e-5 {
                    return true;
                }
            }
        }
    }

    if let (Some((lx, lf)), Some((rx, rf))) = (left, right) {
        let span = rx - lx;
        if span > 0.0 {
            let t = (x - lx) / span;
            let secant = lf + (rf - lf) * t;
            let tol = 1e-4 * (1.0 + (rf - lf).abs());
            if nll > secant + tol {
                return true;
            }
        }
    } else if best_x.is_finite() && best_nll.is_finite() {
        let dnll = nll - best_nll;
        if x > best_x {
            if let Some((lx, lf)) = left {
                if lx > best_x {
                    let d_prev = lf - best_nll;
                    let ratio = (x - best_x) / (lx - best_x);
                    if d_prev > 1e-6 && ratio > 1.0 && dnll > 4.0 * d_prev * ratio * ratio + 0.5 {
                        return true;
                    }
                }
            }
        } else if x < best_x {
            if let Some((rx, rf)) = right {
                if rx < best_x {
                    let d_prev = rf - best_nll;
                    let ratio = (best_x - x) / (best_x - rx);
                    if d_prev > 1e-6 && ratio > 1.0 && dnll > 4.0 * d_prev * ratio * ratio + 0.5 {
                        return true;
                    }
                }
            }
        }
    }

    false
}

/// Generic single-POI memoized profile-NLL cache with cached curvature preconditioning (`PERF-02`),
/// conditional multi-start safety (`PERF-03`), and monotonic `q(r)` / one-sided `q_tilde(r)`
/// evaluation across any [`ProfileableLikelihood`].
#[derive(Debug, Clone)]
pub struct ProfileCache<'a, B: ProfileableLikelihood> {
    backend: &'a B,
    poi_name: String,
    poi_idx: usize,
    extra_fixed: Vec<(String, f64)>,
    best: ProfileFit,
    best_r: f64,
    min_nll: f64,
    /// Optional cached global-fit curvature metric for Hessian-preconditioned conditional fits.
    metric: Option<Arc<Metric>>,
    /// Warm-start seed points `(r, full_parameter_vec)` including the global best fit and every
    /// finite fixed-POI evaluation.
    solutions: Vec<(f64, Vec<f64>)>,
    /// Memoized finite fixed-POI evaluations `(r, profiled_nll)`.
    memo: Vec<(f64, f64)>,
}

impl<'a, B: ProfileableLikelihood> ProfileCache<'a, B> {
    /// Construct a profile cache for `backend`'s primary POI using multi-start global optimization
    /// (from `param_initial` and from `POI = 0` clamped to bounds).
    pub fn new(backend: &'a B) -> EngineResult<Self> {
        let poi_name = backend.primary_poi_name().to_string();
        Self::new_with_hint(backend, &poi_name, Vec::new(), None)
    }

    /// Construct a profile cache for named `poi_name` with optional `extra_fixed` parameters and
    /// an optional starting-point `hint_r`.
    pub fn new_with_hint(
        backend: &'a B,
        poi_name: &str,
        extra_fixed: Vec<(String, f64)>,
        hint_r: Option<f64>,
    ) -> EngineResult<Self> {
        backend.validate_likelihood_typed()?;
        let poi_idx = backend.param_index(poi_name).ok_or_else(|| {
            EngineError::invalid_argument("ProfileCache", format!("unknown POI '{poi_name}'"))
        })?;
        let (lo, hi) = backend.param_bounds()[poi_idx];

        let zero_clamped = 0.0_f64.clamp(lo, hi);
        let start0 =
            backend.with_param_value_typed(backend.param_initial(), poi_name, zero_clamped)?;

        // When a post-fit Asimov nominal start exists and has lower value-only NLL than `initial`,
        // run the primary `fit_free` from it first so `fit_free` converges immediately at the
        // Asimov minimum; the remaining starts still execute via `fit_free_fast` to preserve
        // multi-start basin discovery.
        let mut nom_first = false;
        let mut best = if let Some(nom) = backend.nominal_start_at(poi_name, zero_clamped) {
            let nll_nom = backend.nll(&nom);
            let nll_init = backend.nll(backend.param_initial());
            if nll_nom.is_finite() && (!nll_init.is_finite() || nll_nom < nll_init) {
                nom_first = true;
                backend.fit_free_typed(&extra_fixed, Some(&nom))?
            } else {
                backend.fit_free_typed(&extra_fixed, None)?
            }
        } else {
            backend.fit_free_typed(&extra_fixed, None)?
        };

        let mut metric = backend.build_metric(&best, &extra_fixed);

        let check_alt_start = |start: Option<&[f64]>,
                               best: &mut ProfileFit,
                               metric: &mut Option<Arc<Metric>>|
         -> EngineResult<()> {
            let alt = backend.fit_free_fast_typed(&extra_fixed, start, metric.as_deref())?;
            if alt.nll.is_finite() && (!best.nll.is_finite() || alt.nll < best.nll - 1e-7) {
                // Promote deeper minimum with full `fit_free` so `best.result.errors` stays valid.
                let promoted = backend.fit_free_typed(&extra_fixed, Some(&alt.point))?;
                if promoted.nll.is_finite() && (!best.nll.is_finite() || promoted.nll < best.nll) {
                    *best = promoted;
                    *metric = backend.build_metric(best, &extra_fixed);
                }
            }
            Ok(())
        };

        if nom_first {
            check_alt_start(None, &mut best, &mut metric)?;
        }
        check_alt_start(Some(&start0), &mut best, &mut metric)?;

        if let Some(hr) = hint_r {
            let hr_clamped = hr.clamp(lo, hi);
            if hr_clamped != zero_clamped {
                let start_h = backend.with_param_value_typed(
                    backend.param_initial(),
                    poi_name,
                    hr_clamped,
                )?;
                check_alt_start(Some(&start_h), &mut best, &mut metric)?;
            }
        }

        let best_r = best.point[poi_idx];
        let min_nll = best.nll;
        let solutions = vec![(best_r, best.point.clone())];
        Ok(Self {
            backend,
            poi_name: poi_name.to_string(),
            poi_idx,
            extra_fixed,
            best,
            best_r,
            min_nll,
            metric,
            solutions,
            memo: Vec::new(),
        })
    }

    /// The underlying likelihood backend.
    pub fn backend(&self) -> &'a B {
        self.backend
    }

    /// Name of the profiled POI.
    pub fn poi_name(&self) -> &str {
        &self.poi_name
    }

    /// Parameter index of the profiled POI.
    pub fn poi_index(&self) -> usize {
        self.poi_idx
    }

    /// Unconstrained best-fit outcome.
    pub fn best_fit(&self) -> &ProfileFit {
        &self.best
    }

    /// Best-fit POI coordinate $\hat{r}$.
    pub fn best_r(&self) -> f64 {
        self.best_r
    }

    /// Global minimum objective value $\mathrm{NLL}(\hat{r}, \hat{\theta})$.
    pub fn min_nll(&self) -> f64 {
        self.min_nll
    }

    /// Number of memoized finite fixed-POI evaluations currently stored in the cache.
    pub fn cached_len(&self) -> usize {
        self.memo.len()
    }

    /// Profiled NLL with the POI fixed at `r` and all other non-fixed parameters profiled.
    ///
    /// Returns `NaN` if the fixed-POI optimization fails or yields a non-finite objective. Exact
    /// repeated queries at the same `r` are returned directly from the memoization cache.
    pub fn nll(&mut self, r: f64) -> f64 {
        if !r.is_finite() {
            return f64::NAN;
        }
        if let Some(&(_, cached)) = self.memo.iter().find(|&&(x, _)| x == r) {
            return cached;
        }

        // Nearest warm-start solution so far (first found on ties).
        let mut near = 0usize;
        for (i, &(x, _)) in self.solutions.iter().enumerate() {
            if (x - r).abs() < (self.solutions[near].0 - r).abs() {
                near = i;
            }
        }

        let mut best_res = self
            .backend
            .fit_fixed_poi_with_metric(
                &self.poi_name,
                r,
                &self.extra_fixed,
                Some(&self.solutions[near].1),
                self.metric.as_deref(),
            )
            .ok();

        if (self.solutions[near].0 - self.best_r).abs() > 0.0 {
            let (first_nll, first_conv) = match &best_res {
                Some(cur) => (Some(cur.nll), cur.result.converged),
                None => (None, false),
            };
            if should_retry_from_best(
                r,
                first_nll,
                first_conv,
                self.best_r,
                self.min_nll,
                &self.memo,
            ) {
                if let Ok(alt) = self.backend.fit_fixed_poi_with_metric(
                    &self.poi_name,
                    r,
                    &self.extra_fixed,
                    Some(&self.best.point),
                    self.metric.as_deref(),
                ) {
                    let take_alt = match &best_res {
                        None => alt.nll.is_finite(),
                        Some(cur) => {
                            alt.nll.is_finite() && (!cur.nll.is_finite() || alt.nll < cur.nll)
                        }
                    };
                    if take_alt {
                        best_res = Some(alt);
                    }
                }
            }
        }

        match best_res {
            Some(res) if res.nll.is_finite() => {
                match self.solutions.iter_mut().find(|(x, _)| *x == r) {
                    Some(entry) => entry.1 = res.point,
                    None => self.solutions.push((r, res.point)),
                }
                self.memo.push((r, res.nll));
                res.nll
            }
            _ => f64::NAN,
        }
    }

    /// Two-sided profile test statistic $q(r) = \max(0,\, 2(\mathrm{NLL}(r) - \mathrm{NLL}(\hat{r})))$,
    /// returning `NaN` whenever either profiled NLL is non-finite (`INF-07`, `ARCH-05`).
    pub fn q(&mut self, r: f64) -> f64 {
        let nll = self.nll(r);
        if !nll.is_finite() || !self.min_nll.is_finite() {
            return f64::NAN;
        }
        (2.0 * (nll - self.min_nll)).max(0.0)
    }

    /// One-sided upper-limit profile test statistic ($q_\mu(r)$ / $\tilde{q}_\mu(r)$): `0.0`
    /// whenever $r < \hat{r}$ (`AsymptoticLimits.cc:300`), and [`Self::q`] for $r \ge \hat{r}$.
    pub fn q_tilde(&mut self, r: f64) -> f64 {
        if !r.is_finite() || !self.best_r.is_finite() {
            return f64::NAN;
        }
        if r < self.best_r {
            0.0
        } else {
            self.q(r)
        }
    }
}

// ============================================================================
// 5. Shared Asymptotic Limits, Single-Point, Grid Interpolation & Significance
// ============================================================================

/// Validate confidence level `cl` in `(0, 1)` and return `alpha = 1 - cl`.
pub fn validate_cl(cl: f64) -> Result<f64, String> {
    validate_cl_typed(cl).map_err(String::from)
}

/// Typed variant of [`validate_cl`] returning [`EngineError::InvalidArgument`] (`ARCH-04`).
pub fn validate_cl_typed(cl: f64) -> EngineResult<f64> {
    if !(cl > 0.0 && cl < 1.0) {
        return Err(EngineError::invalid_argument(
            "",
            format!(
                "a confidence level of {}: a limit has one above 0 and below 1",
                g(cl, 6)
            ),
        ));
    }
    let alpha = 1.0 - cl;
    if alpha >= 1.0 {
        return Err(EngineError::invalid_argument(
            "",
            format!(
                "a confidence level of {}: too near 0 for a limit (one minus the level is 1)",
                g(cl, 6)
            ),
        ));
    }
    Ok(alpha)
}

fn prepare_asimov_model_typed<L: ProfileableLikelihood>(
    asimov: &L,
    mu0: f64,
    qtilde: bool,
) -> EngineResult<L> {
    let poi_idx = asimov.primary_poi_index();
    let (cur_lo, cur_hi) = asimov.param_bounds()[poi_idx];
    let new_lo = if mu0 == 0.0 {
        // Keep the background-only Asimov lower bound at 0 so expected crossings search r >= 0
        // cleanly (avoiding Combine's --qtilde 0 `-19.9997` negative-branch bisection bug).
        0.0
    } else if qtilde {
        0.0_f64.min(mu0)
    } else if cur_lo > 0.0_f64.min(mu0) {
        f64::NEG_INFINITY
    } else {
        cur_lo
    };
    let new_hi = if cur_hi < mu0 || (asimov.widen_upper_bound_for_limits() && cur_hi.is_finite()) {
        f64::INFINITY
    } else {
        cur_hi
    };
    if new_lo > new_hi {
        return Err(EngineError::invalid_argument(
            "AsymptoticLimits",
            format!(
                "--rMax ({}) must be >= {} when qtilde={}",
                g(cur_hi, 6),
                g(new_lo, 6),
                if qtilde { 1 } else { 0 }
            ),
        ));
    }
    asimov.with_poi_bounds_typed(new_lo, new_hi)
}

fn prepare_data_model_typed<L: ProfileableLikelihood>(model: &L, qtilde: bool) -> EngineResult<L> {
    let poi_idx = model.primary_poi_index();
    let (cur_lo, cur_hi) = model.param_bounds()[poi_idx];
    let new_lo = if qtilde {
        0.0
    } else if cur_lo >= 0.0 {
        f64::NEG_INFINITY
    } else {
        cur_lo
    };
    let new_hi = if model.widen_upper_bound_for_limits() && cur_hi.is_finite() {
        f64::INFINITY
    } else {
        cur_hi
    };
    if new_lo > new_hi {
        return Err(EngineError::invalid_argument(
            "AsymptoticLimits",
            format!(
                "--rMax ({}) must be >= {} when qtilde={}",
                g(cur_hi, 6),
                g(new_lo, 6),
                if qtilde { 1 } else { 0 }
            ),
        ));
    }
    model.with_poi_bounds_typed(new_lo, new_hi)
}

/// Compute $z_{\text{shift}} = \operatorname{sign}(\mu_0)\sqrt{q_{0,A}}$ on the $\mu_0$-Asimov
/// profile (`0.0` when $\mu_0 = 0$).
pub fn signal_expectation_shift<B: ProfileableLikelihood>(
    pa: &mut ProfileCache<'_, B>,
    mu0: f64,
) -> Result<f64, String> {
    signal_expectation_shift_typed(pa, mu0).map_err(String::from)
}

/// Typed variant of [`signal_expectation_shift`] returning [`EngineError::NonFinite`] (`ARCH-04`).
pub fn signal_expectation_shift_typed<B: ProfileableLikelihood>(
    pa: &mut ProfileCache<'_, B>,
    mu0: f64,
) -> EngineResult<f64> {
    if mu0 == 0.0 {
        return Ok(0.0);
    }
    let nll_zero = pa.nll(0.0);
    if !nll_zero.is_finite() || !pa.min_nll().is_finite() {
        return Err(EngineError::non_finite(
            "",
            format!(
                "cannot evaluate background-only NLL on Asimov dataset generated at r = {}",
                g(mu0, 6)
            ),
        ));
    }
    let q0_a = (2.0 * (nll_zero - pa.min_nll())).max(0.0);
    Ok(if mu0 >= 0.0 {
        q0_a.sqrt()
    } else {
        -q0_a.sqrt()
    })
}

/// Compute the 5 expected-limit quantile crossings (`exp-2`, `exp-1`, `exp0`, `exp+1`, `exp+2`)
/// on `pa_exp` (which holds the Asimov dataset at `opts.signal_for_expected`), using the unified
/// `v1.0.1` `REV-STAT-03` negative-$s_q$ rule and honoring `opts.legacy_pmu_compat`.
pub fn compute_expected_limits<B: ProfileableLikelihood>(
    pa_exp: &mut ProfileCache<'_, B>,
    opts: &LimitsOptions,
    alpha: f64,
    log: &dyn Fn(&str),
) -> Result<[f64; 5], String> {
    compute_expected_limits_typed(pa_exp, opts, alpha, log).map_err(String::from)
}

/// Typed variant of [`compute_expected_limits`] returning [`EngineError`] directly (`ARCH-04`).
pub fn compute_expected_limits_typed<B: ProfileableLikelihood>(
    pa_exp: &mut ProfileCache<'_, B>,
    opts: &LimitsOptions,
    alpha: f64,
    log: &dyn Fn(&str),
) -> EngineResult<[f64; 5]> {
    let mu0 = opts.signal_for_expected;
    let z_shift = signal_expectation_shift_typed(pa_exp, mu0)?;
    let best_r = pa_exp.best_r();
    let poi_lo = pa_exp.backend().param_bounds()[pa_exp.poi_index()].0;
    let mut expected = [f64::NAN; 5];

    for (i, &(_, p)) in QUANTILES.iter().enumerate() {
        let n_q = norm_ppf(p);
        let pb_exp = if mu0 == 0.0 {
            p
        } else {
            norm_cdf(n_q + z_shift)
        };
        let w_q = match opts.rule {
            LimitRule::Cls => pb_exp,
            LimitRule::Pmu => 1.0,
        };
        let s_q = n_q + norm_isf(alpha * w_q);
        let target = s_q * s_q;

        if !opts.legacy_pmu_compat && s_q <= 0.0 {
            // Unified v1.0.1 REV-STAT-03 rule: never square a non-positive s_q onto the
            // right-hand branch and never fall through above best_r.
            let left_anchor = if opts.qtilde {
                0.0_f64.min(best_r)
            } else {
                poi_lo
            };
            if mu0 == 0.0 && left_anchor >= 0.0 {
                // Under the B-only hypothesis (mu0 == 0) on r >= 0, a downward fluctuation with
                // s_q <= 0 saturates strictly at 0.0 (even if discrete AIC penalty switching
                // nudges the Asimov unconstrained best_r slightly above 0).
                expected[i] = 0.0;
                continue;
            }
            if s_q == 0.0 || best_r <= left_anchor {
                expected[i] = best_r.max(left_anchor);
                continue;
            }
            let mut f = |r: f64| target - pa_exp.q(r);
            let solve_left = |f: &mut dyn FnMut(f64) -> f64,
                              step: f64,
                              lo_lim: f64,
                              fallback: f64|
             -> EngineResult<f64> {
                match bracket_below_typed(f, best_r, step, lo_lim) {
                    Ok(lo_cross) => {
                        let f_lo = f(lo_cross);
                        if f_lo.is_finite() && f_lo <= 0.0 {
                            brentq(f, lo_cross, best_r, 1e-9, 1e-7, 100)
                                .map_err(|e| map_brentq_error("expected_limits", e))
                        } else {
                            Ok(lo_cross)
                        }
                    }
                    Err(_) => Ok(fallback),
                }
            };
            expected[i] = if left_anchor.is_finite() {
                let fl = f(left_anchor);
                if fl.is_finite() {
                    if fl <= 0.0 {
                        brentq(&mut f, left_anchor, best_r, 1e-9, 1e-7, 100)
                            .map_err(|e| map_brentq_error("expected_limits", e))?
                    } else {
                        left_anchor
                    }
                } else {
                    let step = (best_r - left_anchor).abs().max(1e-6) * 0.5;
                    solve_left(&mut f, step, left_anchor, left_anchor)?
                }
            } else {
                let step = best_r.abs().max(1.0) * 0.5;
                solve_left(&mut f, step, poi_lo, 0.0_f64.min(best_r))?
            };
            continue;
        }

        if opts.legacy_pmu_compat && mu0 != 0.0 && s_q < 0.0 {
            // Legacy Combine parity path when legacy_pmu_compat == true.
            let mut f = |r: f64| target - pa_exp.q(r);
            let left_anchor = if opts.qtilde {
                0.0_f64.min(best_r)
            } else {
                poi_lo
            };
            if best_r > left_anchor && left_anchor.is_finite() {
                let fl = f(left_anchor);
                if fl.is_finite() && fl < 0.0 {
                    expected[i] = brentq(&mut f, left_anchor, best_r, 1e-9, 1e-7, 100)
                        .map_err(|e| map_brentq_error("expected_limits", e))?;
                    continue;
                }
            }
            if !opts.qtilde {
                let step = best_r.abs().max(1.0) * 0.5;
                if let Ok(lo_cross) = bracket_below_typed(&mut f, best_r, step, poi_lo) {
                    let fl = f(lo_cross);
                    if fl.is_finite() && fl <= 0.0 {
                        expected[i] = brentq(&mut f, lo_cross, best_r, 1e-9, 1e-7, 100)
                            .map_err(|e| map_brentq_error("expected_limits", e))?;
                        continue;
                    }
                }
            }
        }

        let mut f = |r: f64| target - pa_exp.q(r);
        if mu0 == 0.0 {
            // Combine `AsymptoticLimits.cc:436-437` (`REV-STAT-03`, quirk Q003): in legacy Pmu
            // compatibility mode, search each expected quantile upward starting from the previous
            // quantile's limit. When a prior quantile with negative `s_q` squared onto the positive
            // branch (`--rule Pmu --cl 0.9`, where `2.5%` lands at `0.5662`), the next quantile
            // (`16.0%`, target `0.0824`) starts at `r_min = 0.5662` where `q_A >= target` already
            // holds, so Combine's bisection collapses to `prev_lo = 0.5662` instead of a non-monotone
            // `0.2277`. Native mode (`legacy_pmu_compat = false`) handles `s_q <= 0` above and stays
            // exact (`0.0` at `-2σ`, `0.2277` at `-1σ`).
            let lo_search = if opts.legacy_pmu_compat
                && opts.rule == LimitRule::Pmu
                && i > 0
                && expected[i - 1].is_finite()
                && expected[i - 1] > 0.0
            {
                expected[i - 1]
            } else {
                0.0
            };
            if lo_search > 0.0 {
                let fl = f(lo_search);
                if !fl.is_finite() {
                    return Err(EngineError::non_finite(
                        "",
                        format!(
                            "profile fit failed / non-finite Asimov profile at r = {}",
                            g(lo_search, 6)
                        ),
                    ));
                }
                if fl <= 0.0 {
                    expected[i] = lo_search;
                    continue;
                }
            }
            let start = if i > 2 && expected[2].is_finite() {
                expected[2]
            } else {
                1.0
            };
            let hi = bracket_above_typed(&mut f, lo_search, start.max(1e-3))?;
            expected[i] = match brentq(&mut f, lo_search, hi, 1e-9, 1e-7, 100) {
                Ok(limit) => limit,
                // The Asimov dataset's own best fit is above `lo_search` and q at `lo_search` is
                // already past the target (constrained global observables or discrete AIC
                // switching): q falls from `lo_search` to `best_r` and rises after it, so the
                // limit is the crossing above `best_r`.
                Err(_)
                    if best_r > lo_search && {
                        let fl = f(lo_search);
                        fl.is_finite() && fl <= 0.0
                    } =>
                {
                    let hi2 = if hi > best_r {
                        hi
                    } else {
                        bracket_above_typed(&mut f, best_r, best_r.max(1e-3))?
                    };
                    brentq(&mut f, best_r, hi2, 1e-9, 1e-7, 100)
                        .map_err(|e| map_brentq_error("expected_limits", e))?
                }
                Err(e) => return Err(map_brentq_error("expected_limits", e)),
            };
        } else {
            let start_step = if i > 2 && expected[2].is_finite() && expected[2] > best_r {
                expected[2] - best_r
            } else {
                best_r.abs().max(1.0)
            };
            let hi = bracket_above_typed(&mut f, best_r, start_step.max(1e-3))?;
            expected[i] = brentq(&mut f, best_r, hi, 1e-9, 1e-7, 100)
                .map_err(|e| map_brentq_error("expected_limits", e))?;
        }
    }

    let text: Vec<String> = QUANTILES
        .iter()
        .zip(&expected)
        .map(|((k, _), v)| format!("{k} {}", g(*v, 5)))
        .collect();
    log(&format!("  expected: {}", text.join(", ")));
    Ok(expected)
}

/// Compute the observed asymptotic upper limit from the data profile `pd` and background-only
/// Asimov profile `pa_bkg`.
pub fn compute_observed_limit<D: ProfileableLikelihood, A: ProfileableLikelihood>(
    pd: &mut ProfileCache<'_, D>,
    pa_bkg: &mut ProfileCache<'_, A>,
    opts: &LimitsOptions,
    alpha: f64,
    median_hint: f64,
    log: &dyn Fn(&str),
) -> Result<f64, String> {
    compute_observed_limit_typed(pd, pa_bkg, opts, alpha, median_hint, log).map_err(String::from)
}

/// Typed variant of [`compute_observed_limit`] returning [`EngineError::NonFinite`],
/// [`EngineError::OutOfDomain`], or [`EngineError::NonConvergence`] directly (`ARCH-04`).
pub fn compute_observed_limit_typed<D: ProfileableLikelihood, A: ProfileableLikelihood>(
    pd: &mut ProfileCache<'_, D>,
    pa_bkg: &mut ProfileCache<'_, A>,
    opts: &LimitsOptions,
    alpha: f64,
    median_hint: f64,
    log: &dyn Fn(&str),
) -> EngineResult<f64> {
    let best = pd.best_r();
    let poi_name = pd.poi_name().to_string();
    let scale = if median_hint.is_finite() && median_hint > 0.0 {
        median_hint
    } else {
        pd.best_fit()
            .result
            .names
            .iter()
            .position(|n| n == &poi_name)
            .and_then(|i| pd.best_fit().result.errors.get(i).copied())
            .filter(|e| e.is_finite() && *e > 0.0)
            .unwrap_or(1.0)
    };

    let metric_name = match opts.rule {
        LimitRule::Cls => "CLs",
        LimitRule::Pmu => "Pmu",
    };
    let rule = opts.rule;
    let qtilde = opts.qtilde;
    let mut eval_tails = |r: f64| -> (f64, f64, f64) {
        if !qtilde && rule == LimitRule::Pmu {
            let pmu = pmu_at_r::<D, A>(pd, None, r, false);
            (pmu, pmu, 1.0)
        } else {
            cls_at_r(pd, pa_bkg, r, qtilde)
        }
    };
    let pick = |(cls_v, pmu_v, _): (f64, f64, f64)| -> f64 {
        match rule {
            LimitRule::Cls => cls_v,
            LimitRule::Pmu => pmu_v,
        }
    };

    let mut lo = best.max(0.0) + 1e-4 * scale;
    let tails_init = eval_tails(lo);
    let val_init = pick(tails_init);
    if !val_init.is_finite() || (rule == LimitRule::Cls && !tails_init.2.is_finite()) {
        return Err(EngineError::non_finite(
            "",
            format!(
                "profile fit failed / non-finite {metric_name} at r = {}",
                g(lo, 6)
            ),
        ));
    }
    // Under unbounded ATLAS q_mu with rule Pmu and a strong downward fluctuation (best < 0),
    // p_mu(0) may already be <= alpha, so the exact crossing lies in (best, 0).
    if !qtilde && rule == LimitRule::Pmu && best < 0.0 && val_init <= alpha {
        let lo_neg = best + 1e-4 * scale.min((0.0 - best).abs().max(1e-6));
        let mut f_neg = |r: f64| pick(eval_tails(r)) - alpha;
        let v_neg = f_neg(lo_neg);
        let v_hi = f_neg(lo);
        if !v_neg.is_finite() || !v_hi.is_finite() {
            return Err(EngineError::non_finite(
                "",
                format!(
                    "profile fit failed / non-finite {metric_name} in [{}, {}]",
                    g(lo_neg, 6),
                    g(lo, 6)
                ),
            ));
        }
        if v_neg > 0.0 && v_hi <= 0.0 {
            let obs = brentq(&mut f_neg, lo_neg, lo, 1e-9, 1e-7, 100)
                .map_err(|e| map_brentq_error("observed_limit", e))?;
            log(&format!("  observed: {}", g(obs, 5)));
            return Ok(obs);
        }
        lo = lo_neg;
    }

    let tails_lo = eval_tails(lo);
    let just_above_lo = pick(tails_lo);
    let one_minus_pb_lo = tails_lo.2;
    if !just_above_lo.is_finite() || (rule == LimitRule::Cls && !one_minus_pb_lo.is_finite()) {
        return Err(EngineError::non_finite(
            "",
            format!(
                "profile fit failed / non-finite {metric_name} at r = {}",
                g(lo, 6)
            ),
        ));
    }
    if rule == LimitRule::Cls && one_minus_pb_lo == 0.0 {
        return Err(EngineError::out_of_domain(
            "",
            format!(
                "no observed limit: the data are so far below the expectation that the tail probabilities CLs is the ratio of are both 0 to machine precision just above the best fit, {}",
                g(best, 6)
            ),
        ));
    }
    if just_above_lo < alpha {
        let below = if g(alpha, 6) == "1" {
            format!("1 - {}", g(opts.cl, 6))
        } else {
            g(alpha, 6)
        };
        return Err(EngineError::out_of_domain(
            "",
            format!(
                "no observed limit at a confidence level of {}: every r above the best fit, {}, has a {metric_name} below {below}",
                g(opts.cl, 6),
                g(best, 6)
            ),
        ));
    }
    if just_above_lo == alpha {
        log(&format!("  observed: {}", g(lo, 5)));
        return Ok(lo);
    }

    let mut f = |r: f64| pick(eval_tails(r)) - alpha;
    let start_offset = scale.max(lo.abs()).max(1e-3);
    let hi = bracket_above_typed(&mut f, lo, start_offset)?;
    let obs = match brentq(&mut f, lo, hi, 1e-9, 1e-7, 100) {
        Ok(obs) => obs,
        Err(e) => {
            let tails_lo = eval_tails(lo);
            let just_above = pick(tails_lo);
            let one_minus_pb = tails_lo.2;
            if !just_above.is_finite() || (rule == LimitRule::Cls && !one_minus_pb.is_finite()) {
                return Err(EngineError::non_finite(
                    "",
                    format!(
                        "profile fit failed / non-finite {metric_name} at r = {}",
                        g(lo, 6)
                    ),
                ));
            }
            if rule == LimitRule::Cls && one_minus_pb == 0.0 {
                return Err(EngineError::out_of_domain(
                    "",
                    format!(
                        "no observed limit: the data are so far below the expectation that the tail probabilities CLs is the ratio of are both 0 to machine precision just above the best fit, {}",
                        g(best, 6)
                    ),
                ));
            }
            if just_above <= alpha {
                let below = if g(alpha, 6) == "1" {
                    format!("1 - {}", g(opts.cl, 6))
                } else {
                    g(alpha, 6)
                };
                return Err(EngineError::out_of_domain(
                    "",
                    format!(
                        "no observed limit at a confidence level of {}: every r above the best fit, {}, has a {metric_name} below {below}",
                        g(opts.cl, 6),
                        g(best, 6)
                    ),
                ));
            }
            return Err(map_brentq_error("observed_limit", e));
        }
    };
    log(&format!("  observed: {}", g(obs, 5)));
    Ok(obs)
}

/// Core asymptotic limits driver with explicit `(prefit_asimov, compute_expected, compute_observed)`
/// flags, supporting both [`asymptotic_limits_generic`] and legacy [`crate::stats::limits`]
/// (`prefit_asimov = true, observed = true`).
pub fn asymptotic_limits_with_flags<L: ProfileableLikelihood>(
    model: &L,
    opts: &LimitsOptions,
    prefit_asimov: bool,
    compute_expected: bool,
    compute_observed: bool,
    log: &dyn Fn(&str),
) -> Result<Limits, String> {
    asymptotic_limits_with_flags_typed(
        model,
        opts,
        prefit_asimov,
        compute_expected,
        compute_observed,
        log,
    )
    .map_err(String::from)
}

/// Typed variant of [`asymptotic_limits_with_flags`] returning [`EngineError`] directly (`ARCH-04`).
pub fn asymptotic_limits_with_flags_typed<L: ProfileableLikelihood>(
    model: &L,
    opts: &LimitsOptions,
    prefit_asimov: bool,
    compute_expected: bool,
    compute_observed: bool,
    log: &dyn Fn(&str),
) -> EngineResult<Limits> {
    model.validate_likelihood_typed()?;
    let alpha = validate_cl_typed(opts.cl)?;
    if !opts.signal_for_expected.is_finite() {
        return Err(EngineError::invalid_argument(
            "asymptotic_limits",
            format!(
                "signal_for_expected must be finite, got {}",
                opts.signal_for_expected
            ),
        ));
    }

    let poi_name = model.primary_poi_name().to_string();
    let mu0 = opts.signal_for_expected;
    let need_bkg_asimov = (compute_expected && mu0 == 0.0) || compute_observed;

    let asimov_bkg = if need_bkg_asimov {
        let raw = model.generate_asimov_at_typed(0.0, prefit_asimov, log)?;
        Some(prepare_asimov_model_typed(&raw, 0.0, opts.qtilde)?)
    } else {
        None
    };

    let mut pa_bkg = match asimov_bkg.as_ref() {
        Some(m_bkg) => {
            let pa = ProfileCache::new_with_hint(m_bkg, &poi_name, Vec::new(), None)?;
            if let Some(lbl) = &pa.best_fit().label {
                log(&format!(
                    "  Asimov best fit {} = {} (winner [{}])",
                    poi_name,
                    g(pa.best_r(), 4),
                    lbl
                ));
            } else {
                log(&format!(
                    "  Asimov best fit {} = {} (should be ~0)",
                    poi_name,
                    g(pa.best_r(), 4)
                ));
            }
            Some(pa)
        }
        None => None,
    };

    let expected = if compute_expected {
        if mu0 == 0.0 {
            let pa = pa_bkg.as_mut().ok_or_else(|| {
                EngineError::internal("internal error: background Asimov profile missing")
            })?;
            compute_expected_limits_typed(pa, opts, alpha, log)?
        } else {
            let raw_exp = model.generate_asimov_at_typed(mu0, prefit_asimov, log)?;
            let asimov_exp = prepare_asimov_model_typed(&raw_exp, mu0, opts.qtilde)?;
            let mut pa_exp =
                ProfileCache::new_with_hint(&asimov_exp, &poi_name, Vec::new(), Some(mu0))?;
            compute_expected_limits_typed(&mut pa_exp, opts, alpha, log)?
        }
    } else {
        [f64::NAN; 5]
    };

    let observed = if compute_observed {
        let data_model = prepare_data_model_typed(model, opts.qtilde)?;
        let mut pd = ProfileCache::new_with_hint(&data_model, &poi_name, Vec::new(), None)?;
        if let Some(lbl) = &pd.best_fit().label {
            log(&format!(
                "  data best fit {} = {} (winner [{}])",
                poi_name,
                g(pd.best_r(), 4),
                lbl
            ));
        } else {
            log(&format!(
                "  data best fit {} = {}",
                poi_name,
                g(pd.best_r(), 4)
            ));
        }
        let pa = pa_bkg.as_mut().ok_or_else(|| {
            EngineError::internal("internal error: background Asimov profile missing")
        })?;
        Some(compute_observed_limit_typed(
            &mut pd,
            pa,
            opts,
            alpha,
            expected[2],
            log,
        )?)
    } else {
        None
    };

    Ok(Limits { expected, observed })
}

/// Polymorphic asymptotic upper limits (`Combine -M AsymptoticLimits`) for any
/// [`ProfileableLikelihood`] (`Model`, `ParametricModel`, `DiscreteModel`, `DiscreteLikelihood`),
/// supporting `qtilde=1/0`, `CLs`/`Pmu`, `blind`, `expected_only`, `observed_only`,
/// `signal_for_expected`, and `legacy_pmu_compat`.
pub fn asymptotic_limits_generic<L: ProfileableLikelihood>(
    model: &L,
    opts: &LimitsOptions,
    log: &dyn Fn(&str),
) -> Result<Limits, String> {
    asymptotic_limits_generic_typed(model, opts, log).map_err(String::from)
}

/// Typed variant of [`asymptotic_limits_generic`] returning [`EngineError`] directly (`ARCH-04`).
pub fn asymptotic_limits_generic_typed<L: ProfileableLikelihood>(
    model: &L,
    opts: &LimitsOptions,
    log: &dyn Fn(&str),
) -> EngineResult<Limits> {
    if opts.expected_only && opts.observed_only {
        return Err(EngineError::invalid_argument(
            "asymptotic_limits",
            "expected_only and observed_only cannot both be true",
        ));
    }
    if opts.blind && opts.observed_only {
        return Err(EngineError::invalid_argument(
            "asymptotic_limits",
            "blind and observed_only cannot both be true",
        ));
    }
    let compute_expected = !opts.observed_only;
    let compute_observed = !opts.blind && !opts.expected_only;
    asymptotic_limits_with_flags_typed(
        model,
        opts,
        opts.blind,
        compute_expected,
        compute_observed,
        log,
    )
}

/// Compute the 5 expected quantile metrics at a fixed `r` on `pa_exp`.
fn compute_single_point_expected_typed<B: ProfileableLikelihood>(
    pa_exp: &mut ProfileCache<'_, B>,
    r: f64,
    opts: &LimitsOptions,
) -> EngineResult<[f64; 5]> {
    let mu0 = opts.signal_for_expected;
    let z_shift = signal_expectation_shift_typed(pa_exp, mu0)?;
    let qa_raw = pa_exp.q(r);
    if !qa_raw.is_finite() {
        return Err(EngineError::non_finite(
            "single_point",
            format!("non-finite Asimov profile at r = {}", g(r, 6)),
        ));
    }
    let sqrt_qa = if r < pa_exp.best_r() && mu0 != 0.0 {
        -qa_raw.sqrt()
    } else {
        qa_raw.sqrt()
    };
    let mut expected = [f64::NAN; 5];
    for (i, &(_, q)) in QUANTILES.iter().enumerate() {
        let n_q = norm_ppf(q);
        let pb = if mu0 == 0.0 {
            q
        } else {
            norm_cdf(n_q + z_shift)
        };
        let pmu_exp = norm_sf(sqrt_qa - n_q);
        expected[i] = match opts.rule {
            LimitRule::Cls => {
                if pb > 0.0 {
                    pmu_exp / pb
                } else {
                    0.0
                }
            }
            LimitRule::Pmu => pmu_exp,
        };
    }
    Ok(expected)
}

/// Polymorphic asymptotic CLs, CLs+b (`p_mu`), CLb (`1 - p_b`), and 5 expected quantile metrics
/// at a single signal strength `r` (`Combine -M AsymptoticLimits --singlePoint`) for any
/// [`ProfileableLikelihood`].
pub fn single_point_generic<L: ProfileableLikelihood>(
    model: &L,
    r: f64,
    opts: &LimitsOptions,
    log: &dyn Fn(&str),
) -> Result<SinglePointResult, String> {
    single_point_generic_typed(model, r, opts, log).map_err(String::from)
}

/// Typed variant of [`single_point_generic`] returning [`EngineError`] directly (`ARCH-04`).
pub fn single_point_generic_typed<L: ProfileableLikelihood>(
    model: &L,
    r: f64,
    opts: &LimitsOptions,
    log: &dyn Fn(&str),
) -> EngineResult<SinglePointResult> {
    model.validate_likelihood_typed()?;
    if !r.is_finite() {
        return Err(EngineError::invalid_argument(
            "single_point",
            format!("r must be finite, got {r}"),
        ));
    }
    if opts.expected_only && opts.observed_only {
        return Err(EngineError::invalid_argument(
            "single_point",
            "expected_only and observed_only cannot both be true",
        ));
    }
    if opts.blind && opts.observed_only {
        return Err(EngineError::invalid_argument(
            "single_point",
            "blind and observed_only cannot both be true",
        ));
    }
    if !opts.signal_for_expected.is_finite() {
        return Err(EngineError::invalid_argument(
            "single_point",
            format!(
                "signal_for_expected must be finite, got {}",
                opts.signal_for_expected
            ),
        ));
    }

    let poi_name = model.primary_poi_name().to_string();
    let mu0 = opts.signal_for_expected;
    let compute_expected = !opts.observed_only;
    let compute_observed = !opts.blind && !opts.expected_only;
    let need_bkg_asimov = (compute_expected && mu0 == 0.0) || compute_observed;

    let asimov_bkg = if need_bkg_asimov {
        let raw = model.generate_asimov_at_typed(0.0, opts.blind, log)?;
        Some(prepare_asimov_model_typed(&raw, 0.0, opts.qtilde)?)
    } else {
        None
    };
    let mut pa_bkg = match asimov_bkg.as_ref() {
        Some(m_bkg) => Some(ProfileCache::new_with_hint(
            m_bkg,
            &poi_name,
            Vec::new(),
            None,
        )?),
        None => None,
    };

    let expected = if compute_expected {
        if mu0 == 0.0 {
            let pa = pa_bkg.as_mut().ok_or_else(|| {
                EngineError::internal("internal error: background Asimov profile missing")
            })?;
            compute_single_point_expected_typed(pa, r, opts)?
        } else {
            let raw_exp = model.generate_asimov_at_typed(mu0, opts.blind, log)?;
            let asimov_exp = prepare_asimov_model_typed(&raw_exp, mu0, opts.qtilde)?;
            let mut pa_exp =
                ProfileCache::new_with_hint(&asimov_exp, &poi_name, Vec::new(), Some(mu0))?;
            compute_single_point_expected_typed(&mut pa_exp, r, opts)?
        }
    } else {
        [f64::NAN; 5]
    };

    let (cls_val, cls_obs, clsb, clb) = if compute_observed {
        let data_model = prepare_data_model_typed(model, opts.qtilde)?;
        let mut pd = ProfileCache::new_with_hint(&data_model, &poi_name, Vec::new(), None)?;
        let pa = pa_bkg.as_mut().ok_or_else(|| {
            EngineError::internal("internal error: background Asimov profile missing")
        })?;
        let (c, pmu, onempb) = cls_at_r(&mut pd, pa, r, opts.qtilde);
        if !c.is_finite() || !pmu.is_finite() || !onempb.is_finite() {
            return Err(EngineError::non_finite(
                "single_point",
                format!("non-finite data profile at r = {}", g(r, 6)),
            ));
        }
        let obs_metric = match opts.rule {
            LimitRule::Cls => c,
            LimitRule::Pmu => pmu,
        };
        log(&format!(
            "  singlePoint r = {}: CLs = {}, CLs+b = {}, CLb = {}",
            g(r, 5),
            g(c, 5),
            g(pmu, 5),
            g(onempb, 5)
        ));
        (c, obs_metric, pmu, onempb)
    } else {
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    };

    Ok(SinglePointResult {
        r,
        cls: cls_val,
        cls_obs,
        clsb,
        clb,
        expected,
    })
}

/// Interpolate a single crossing `val(r) = alpha` across sorted `(r, val)` grid points using
/// Combine's log-linear rule (`AsymptoticLimits.cc:729`), falling back to linear interpolation
/// when `cl_lo <= 0`.
fn interpolate_grid_crossing_typed(
    mut pairs: Vec<(f64, f64)>,
    alpha: f64,
    label: &str,
) -> EngineResult<f64> {
    pairs.retain(|(r, v)| r.is_finite() && v.is_finite());
    if pairs.is_empty() {
        return Err(EngineError::non_finite(
            "limit_from_grid",
            format!("no finite grid points for {label}"),
        ));
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut r_lo = f64::NAN;
    let mut cl_hi = f64::NAN;
    let mut found_lo = false;
    let mut r_hi = f64::NAN;
    let mut cl_lo = f64::NAN;
    let mut found_hi = false;

    for &(r, v) in &pairs {
        if v > alpha {
            r_lo = r;
            cl_hi = v;
            found_lo = true;
        } else if found_lo {
            r_hi = r;
            cl_lo = v;
            found_hi = true;
            break;
        }
    }

    if !found_lo {
        return Err(EngineError::out_of_domain(
            "limit_from_grid",
            format!(
                "cannot find grid point above alpha = {} for {label} (lowest r = {})",
                g(alpha, 6),
                g(pairs[0].0, 6)
            ),
        ));
    }
    if !found_hi {
        let highest = pairs.last().map(|p| p.0).unwrap_or(f64::NAN);
        return Err(EngineError::out_of_domain(
            "limit_from_grid",
            format!(
                "cannot find grid point at or below alpha = {} for {label} (highest r = {})",
                g(alpha, 6),
                g(highest, 6)
            ),
        ));
    }
    if (cl_lo - alpha).abs() == 0.0 {
        return Ok(r_hi);
    }
    if cl_lo > 0.0 && cl_hi > cl_lo {
        Ok(r_hi + (r_lo - r_hi) * (alpha / cl_lo).ln() / (cl_hi / cl_lo).ln())
    } else {
        Ok(r_lo + (r_hi - r_lo) * (cl_hi - alpha) / (cl_hi - cl_lo))
    }
}

/// Interpolate observed and expected upper limits at confidence level `cl` from a grid of
/// [`SinglePointResult`] points (`Combine -M AsymptoticLimits --getLimitFromGrid`).
pub fn limit_from_grid(
    points: &[SinglePointResult],
    cl: f64,
    rule: LimitRule,
) -> Result<Limits, String> {
    limit_from_grid_typed(points, cl, rule).map_err(String::from)
}

/// Typed variant of [`limit_from_grid`] returning [`EngineError`] directly (`ARCH-04`).
pub fn limit_from_grid_typed(
    points: &[SinglePointResult],
    cl: f64,
    rule: LimitRule,
) -> EngineResult<Limits> {
    let alpha = validate_cl_typed(cl)?;
    if points.is_empty() {
        return Err(EngineError::invalid_argument(
            "limit_from_grid",
            "empty point grid",
        ));
    }

    let mut expected = [f64::NAN; 5];
    let has_any_expected = points
        .iter()
        .any(|p| p.expected.iter().any(|v| v.is_finite()));
    if has_any_expected {
        for (i, &(label, _)) in QUANTILES.iter().enumerate() {
            let pairs: Vec<(f64, f64)> = points.iter().map(|p| (p.r, p.expected[i])).collect();
            expected[i] = interpolate_grid_crossing_typed(pairs, alpha, label)?;
        }
    }

    let obs_pairs: Vec<(f64, f64)> = points
        .iter()
        .filter_map(|p| {
            let v = match rule {
                LimitRule::Cls => {
                    if p.cls.is_finite() {
                        p.cls
                    } else {
                        p.cls_obs
                    }
                }
                LimitRule::Pmu => {
                    if p.clsb.is_finite() {
                        p.clsb
                    } else {
                        p.cls_obs
                    }
                }
            };
            (p.r.is_finite() && v.is_finite()).then_some((p.r, v))
        })
        .collect();
    let observed = if obs_pairs.is_empty() {
        None
    } else {
        Some(interpolate_grid_crossing_typed(
            obs_pairs, alpha, "observed",
        )?)
    };

    if !has_any_expected && observed.is_none() {
        return Err(EngineError::non_finite(
            "limit_from_grid",
            "grid contains neither finite expected nor observed values",
        ));
    }

    Ok(Limits { expected, observed })
}

/// Conditional fit hypothesis used to determine the post-fit nuisance parameters
/// $\hat{\hat\theta}$ when constructing a frequentist Asimov dataset for expected discovery
/// significance (`INF-14`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PostfitAsimovFit {
    /// Fit observed data with the primary POI fixed at `opts.expect_signal` (exact CMS Combine
    /// `-t -1 --toysFrequentist --expectSignal <mu> -M Significance` convention).
    #[default]
    ExpectSignal,
    /// Fit observed data under the background-only hypothesis (`POI = 0`), shift global
    /// observables to those B-only post-fit nuisances $\hat{\hat\theta}(0)$, and generate the
    /// Asimov dataset with `POI = opts.expect_signal` on top of $\hat{\hat\theta}(0)$.
    BackgroundOnly,
}

/// Library-level post-fit (frequentist) Asimov expected discovery significance (`INF-14`),
/// matching CMS Combine `-M Significance -t -1 --toysFrequentist --expectSignal <mu>`:
///
/// 1. Fits the observed data conditionally at `POI = opts.expect_signal` to determine the post-fit
///    nuisance parameters $\hat{\hat\theta}(\mu_{\mathrm{exp}})$ and shifts the global observables.
/// 2. Generates the frequentist post-fit Asimov dataset at those post-fit nuisances.
/// 3. Evaluates the asymptotic profile-likelihood discovery significance ($Z$, $q_0$, $p$-value,
///    and $\hat{r}_A$) on that Asimov dataset (respecting `opts.expect_signal`, `opts.uncapped`,
///    `opts.signal_for_significance`, and `opts.use_minos`).
///
/// Polymorphic over any [`ProfileableLikelihood`] (`Model`, `ParametricModel`, `DiscreteModel`).
pub fn expected_significance_postfit_asimov<L: ProfileableLikelihood>(
    model: &L,
    opts: &SignificanceOptions,
    log: &dyn Fn(&str),
) -> Result<Significance, String> {
    expected_significance_postfit_asimov_typed(model, opts, log).map_err(String::from)
}

/// Typed variant of [`expected_significance_postfit_asimov`] returning [`EngineError`] directly
/// (`ARCH-04`, `INF-14`).
pub fn expected_significance_postfit_asimov_typed<L: ProfileableLikelihood>(
    model: &L,
    opts: &SignificanceOptions,
    log: &dyn Fn(&str),
) -> EngineResult<Significance> {
    let mut pf_opts = *opts;
    pf_opts.expected = true;
    significance_generic_with_asimov_typed(model, &pf_opts, false, log)
}

/// Binned-[`Model`] post-fit Asimov expected significance supporting both conditional S+B
/// (`PostfitAsimovFit::ExpectSignal`, matching Combine `-t -1 --toysFrequentist`) and B-only
/// post-fit nuisance conditioning (`PostfitAsimovFit::BackgroundOnly`) (`INF-14`).
pub fn expected_significance_postfit_asimov_with_mode(
    model: &Model,
    opts: &SignificanceOptions,
    mode: PostfitAsimovFit,
    log: &dyn Fn(&str),
) -> Result<Significance, String> {
    expected_significance_postfit_asimov_with_mode_typed(model, opts, mode, log)
        .map_err(String::from)
}

/// Typed variant of [`expected_significance_postfit_asimov_with_mode`] returning [`EngineError`]
/// directly (`ARCH-04`, `INF-14`).
pub fn expected_significance_postfit_asimov_with_mode_typed(
    model: &Model,
    opts: &SignificanceOptions,
    mode: PostfitAsimovFit,
    log: &dyn Fn(&str),
) -> EngineResult<Significance> {
    model.validate_likelihood_typed()?;
    if !opts.expect_signal.is_finite() {
        return Err(EngineError::invalid_argument(
            "significance",
            format!("expect_signal must be finite, got {}", opts.expect_signal),
        ));
    }
    match mode {
        PostfitAsimovFit::ExpectSignal => {
            expected_significance_postfit_asimov_typed(model, opts, log)
        }
        PostfitAsimovFit::BackgroundOnly => {
            let b_fixed = crate::diagnostics::background_only_fixed(model);
            let (b_point, b_nll, b_converged) = if model.names.len() <= 400 {
                match crate::fit::fit(model, &b_fixed, None, &crate::quiet) {
                    Ok(res) if res.nll.is_finite() => (res.point, res.nll, res.converged),
                    _ => {
                        let fb = minimize_typed(model, &b_fixed, None, None)?;
                        (fb.point, fb.nll, fb.converged)
                    }
                }
            } else {
                let fb = minimize_typed(model, &b_fixed, None, None)?;
                (fb.point, fb.nll, fb.converged)
            };
            if !b_nll.is_finite() {
                return Err(EngineError::non_finite(
                    "asimov",
                    "cannot construct B-only post-fit Asimov dataset: non-finite NLL",
                ));
            }
            // Extract B-only profiled BB-lite shifts and post-fit global observables.
            let (_, x_bb) = model.expected(&b_point);
            let mut gobs = model.gobs.clone();
            for k in model
                .constraints
                .iter()
                .map(|c| c.index)
                .chain(model.poisson.iter().copied())
            {
                if !model.is_constraint_ignored(k) {
                    gobs[k] = b_point[k].clamp(model.gobs_bounds[k].0, model.gobs_bounds[k].1);
                }
            }
            for ex in &model.exotic_constraints {
                let k = ex.param_idx();
                if !model.is_constraint_ignored(k) {
                    if let Some(g_val) = ex.asimov_gobs_for_param(b_point[k], model.gobs_bounds[k])
                    {
                        gobs[k] = g_val;
                    }
                }
            }
            // Inject `opts.expect_signal` at the B-only post-fit nuisance parameters + BB shifts.
            let mut gen_pt = b_point;
            gen_pt[model.primary_poi()] = opts.expect_signal;
            let nu_c = model.cell_coeffs(&gen_pt);
            let nu_b = model.sum_by_bin(model.cell_yields(&gen_pt).into_iter());
            let t_b = model.mc_error(&nu_c);
            let counts: Vec<f64> = (0..model.bins.len())
                .map(|j| {
                    let mu = nu_b[j] + t_b[j] * x_bb[j];
                    if mu.is_nan() {
                        f64::NAN
                    } else {
                        mu.max(0.0)
                    }
                })
                .collect();
            let asimov = model.with_data(Some(counts), Some(gobs), Some(x_bb));
            let status = if b_converged {
                "converged"
            } else {
                "did not converge"
            };
            log(&format!(
                "  Asimov dataset (B-only post-fit nuisances, injected {} = {}): B-only fit NLL {:.4} ({status})",
                model.poi,
                g(opts.expect_signal, 4),
                b_nll
            ));
            let mut eval_opts = *opts;
            eval_opts.expected = false;
            significance_generic_typed(&asimov, &eval_opts, log)
        }
    }
}

/// Polymorphic profile-likelihood discovery significance (`Combine -M Significance`) for any
/// [`ProfileableLikelihood`], supporting capped ($Z \ge 0$), uncapped signed (`--uncapped 1`),
/// expected (`-t -1 --expectSignal`), and arbitrary null signal (`--signalForSignificance`),
/// protected by an IEEE-754 ULP subtraction guard (`8 * f64::EPSILON`).
///
/// Uses a pre-fit Asimov dataset when `opts.expected` is `true`; call
/// [`significance_generic_with_asimov`] with `prefit_asimov = false` to evaluate post-fit
/// (`-t -1 --toysFrequentist`) expected significance directly from library code (`INF-14`).
pub fn significance_generic<L: ProfileableLikelihood>(
    model: &L,
    opts: &SignificanceOptions,
    log: &dyn Fn(&str),
) -> Result<Significance, String> {
    significance_generic_typed(model, opts, log).map_err(String::from)
}

/// Typed variant of [`significance_generic`] returning [`EngineError`] directly (`ARCH-04`).
pub fn significance_generic_typed<L: ProfileableLikelihood>(
    model: &L,
    opts: &SignificanceOptions,
    log: &dyn Fn(&str),
) -> EngineResult<Significance> {
    significance_generic_with_asimov_typed(model, opts, true, log)
}

/// Like [`significance_generic`], with an explicit `prefit_asimov` switch (`true` for pre-fit
/// nominal Asimov `-t -1`, `false` for post-fit conditional Asimov `-t -1 --toysFrequentist`,
/// `INF-14`) so library callers can choose either expected-significance mode directly.
pub fn significance_generic_with_asimov<L: ProfileableLikelihood>(
    model: &L,
    opts: &SignificanceOptions,
    prefit_asimov: bool,
    log: &dyn Fn(&str),
) -> Result<Significance, String> {
    significance_generic_with_asimov_typed(model, opts, prefit_asimov, log).map_err(String::from)
}

/// Typed variant of [`significance_generic_with_asimov`] returning [`EngineError::InvalidArgument`],
/// [`EngineError::OutOfDomain`], or [`EngineError::NonFinite`] directly (`ARCH-04`).
pub fn significance_generic_with_asimov_typed<L: ProfileableLikelihood>(
    model: &L,
    opts: &SignificanceOptions,
    prefit_asimov: bool,
    log: &dyn Fn(&str),
) -> EngineResult<Significance> {
    model.validate_likelihood_typed()?;
    let mu0 = opts.signal_for_significance;
    if !mu0.is_finite() {
        return Err(EngineError::invalid_argument(
            "significance",
            format!("signal_for_significance must be finite, got {mu0}"),
        ));
    }
    if opts.expected && !opts.expect_signal.is_finite() {
        return Err(EngineError::invalid_argument(
            "significance",
            format!("expect_signal must be finite, got {}", opts.expect_signal),
        ));
    }

    let base_work = if opts.expected {
        Some(model.generate_asimov_at_typed(opts.expect_signal, prefit_asimov, log)?)
    } else {
        None
    };
    let target: &L = base_work.as_ref().unwrap_or(model);

    let poi_idx = target.primary_poi_index();
    let poi_name = target.primary_poi_name().to_string();
    let (cur_lo, cur_hi) = target.param_bounds()[poi_idx];
    if cur_hi < mu0 {
        return Err(EngineError::out_of_domain(
            "significance",
            format!(
                "null signal {} exceeds upper bound {} of '{}'",
                g(mu0, 6),
                g(cur_hi, 6),
                poi_name
            ),
        ));
    }

    let new_lo = if opts.uncapped {
        // Lift the default non-negative floor (or any floor >= mu0) so deficits float freely below
        // mu0, while preserving an explicit lower bound below mu0 (e.g. `--rMin -5`).
        if cur_lo >= mu0 || cur_lo == 0.0 {
            f64::NEG_INFINITY
        } else {
            cur_lo
        }
    } else {
        mu0
    };
    let work = target.with_poi_lower_bound_typed(new_lo)?;

    let hint = if opts.expected {
        Some(opts.expect_signal)
    } else if mu0 != 0.0 {
        Some(mu0)
    } else {
        None
    };

    let mut prof = ProfileCache::new_with_hint(&work, &poi_name, Vec::new(), hint)?;
    let null = prof.nll(mu0);
    if !null.is_finite() || !prof.min_nll().is_finite() {
        return Err(EngineError::non_finite(
            "significance",
            format!(
                "non-finite NLL (min = {}, null at {} = {})",
                prof.min_nll(),
                g(mu0, 6),
                null
            ),
        ));
    }

    // IEEE-754 ULP subtraction guard: suppress sub-1e-15 floating-point cancellation noise at
    // null == min_nll so exact deficits/nulls yield Z = 0.0 and p = 0.5 cleanly.
    let nll_tol = 8.0 * f64::EPSILON * null.abs().max(prof.min_nll().abs()).max(1.0);
    let diff = null - prof.min_nll();
    let raw_q = if diff > nll_tol { 2.0 * diff } else { 0.0 };

    let (q0, z) = if opts.uncapped {
        if raw_q > 0.0 {
            let sign = if prof.best_r() < mu0 { -1.0 } else { 1.0 };
            (sign * raw_q, sign * raw_q.sqrt())
        } else {
            (0.0, 0.0)
        }
    } else if raw_q > 0.0 && prof.best_r() > mu0 {
        (raw_q, raw_q.sqrt())
    } else {
        (0.0, 0.0)
    };
    let pvalue = norm_sf(z);

    if let Some(lbl) = &prof.best_fit().label {
        log(&format!(
            "  significance: best fit {} = {} (winner {}), q0 = {}, Z = {}, p = {}",
            poi_name,
            g(prof.best_r(), 4),
            lbl,
            g(q0, 5),
            g(z, 5),
            g(pvalue, 5)
        ));
    } else {
        log(&format!(
            "  significance: best fit {} = {}, q0 = {}, Z = {}, p = {}",
            poi_name,
            g(prof.best_r(), 4),
            g(q0, 5),
            g(z, 5),
            g(pvalue, 5)
        ));
    }

    Ok(Significance {
        significance: z,
        q0,
        best_r: prof.best_r(),
        pvalue,
        uncapped: opts.uncapped,
        null_signal: mu0,
    })
}

// ============================================================================
// 6. Asymptotics-Breakdown Diagnostic (`REV-STAT-09`)
// ============================================================================

/// Diagnostic report assessing whether the asymptotic Cowan–Cranmer–Gross–Vitells (CCGV)
/// Wilks / Wald profile-likelihood approximations are reliable for a likelihood model, or whether
/// frequentist toys (`HybridNew`) should be run instead (`REV-STAT-09`).
#[derive(Debug, Clone, Serialize)]
pub struct AsymptoticValidityReport {
    /// Primary POI name inspected.
    pub poi_name: String,
    /// Confidence level at which tail quadraticity was evaluated.
    pub cl: f64,
    /// `true` when all asymptotic validity checks pass (`severity == "ok"`).
    pub reliable: bool,
    /// Overall severity classification: `"ok"`, `"caution"`, or `"breakdown"`.
    pub severity: &'static str,
    /// Best-fit primary POI value $\hat{r}$.
    pub best_r: f64,
    /// Observed $1\sigma$ uncertainty $\sigma_{\mathrm{obs}}$ on the primary POI (Hesse error when
    /// well-conditioned, otherwise 1-sigma profile half-width).
    pub sigma_obs: f64,
    /// Background-only Asimov uncertainty $\sigma_A$ on the primary POI.
    pub sigma_asimov: f64,
    /// Ratio $\sigma_A / \sigma_{\mathrm{obs}}$ (`1.0` in the constant-variance Gaussian limit).
    pub asimov_curvature_ratio: f64,
    /// Distance from $\hat{r}$ to the nearest finite POI boundary in units of $\sigma_{\mathrm{obs}}$
    /// (`None` if the POI is unbounded on both sides).
    pub boundary_distance_sigma: Option<f64>,
    /// Profile test statistic $q(\hat{r} + \sigma_{\mathrm{obs}})$ (`1.0` for an exact quadratic NLL).
    pub q_plus_1sigma: f64,
    /// Profile test statistic $q(\hat{r} - \sigma_{\mathrm{obs}})$ (`None` if outside the valid domain).
    pub q_minus_1sigma: Option<f64>,
    /// Normalized tail profile statistic $q(\hat{r} + z_{\mathrm{cl}}\sigma_{\mathrm{obs}}) / z_{\mathrm{cl}}^2$
    /// (`1.0` for an exact quadratic NLL).
    pub q_cl_ratio: Option<f64>,
    /// Maximum fractional deviation from quadraticity across the probed points.
    pub non_quadraticity: f64,
    /// Profile asymmetry $|q_+ - q_-| / (q_+ + q_-)$ (`0.0` for a symmetric quadratic NLL).
    pub skewness: f64,
    /// Whether the observed Hesse curvature on the primary POI at $\hat{r}$ was strictly positive
    /// and well-conditioned.
    pub wald_hesse_valid: bool,
    /// Minimum expected count among unmasked signal-sensitive bins (binned [`Model`] only).
    pub min_expected_signal_bin: Option<f64>,
    /// Total expected count summed across unmasked signal-sensitive bins (binned [`Model`] only).
    pub total_expected_signal_bins: Option<f64>,
    /// Number of unmasked signal-sensitive bins with expected count `< 5.0` (binned [`Model`] only).
    pub low_count_signal_bins: Option<usize>,
    /// Actionable human-readable diagnostic warnings advising when to run `HybridNew` toys.
    pub warnings: Vec<String>,
}

/// Estimate the 1-sigma profile half-width ($q(\hat{r} \pm \sigma) = 1$) when Hesse curvature is
/// unavailable or singular (e.g. boundary-pinned zero-count fits or covariance-free profiles).
fn estimate_profile_1sigma<L: ProfileableLikelihood>(
    cache: &mut ProfileCache<'_, L>,
    r0: f64,
    r_lo: f64,
    r_hi: f64,
) -> Option<f64> {
    // Prefer stepping upward from r0 (always valid on standard r >= 0 models)
    if r_hi > r0 + 1e-9 {
        let mut step = r0.abs().max(1.0) * 0.1;
        if r_hi.is_finite() {
            step = step.min(0.25 * (r_hi - r0));
        }
        step = step.max(1e-6);
        let mut a = r0;
        for _ in 0..48 {
            let b = (r0 + step).min(r_hi);
            let qb = cache.q(b);
            if qb.is_finite() && qb >= 1.0 {
                let mut f = |r: f64| cache.q(r) - 1.0;
                if let Ok(root) = brentq(&mut f, a, b, 1e-6, 1e-6, 64) {
                    let dr = (root - r0).abs();
                    if dr.is_finite() && dr > 1e-12 {
                        return Some(dr);
                    }
                }
                return Some((b - r0) / qb.sqrt());
            }
            if r_hi.is_finite() && b >= r_hi - 1e-12 {
                if qb.is_finite() && qb > 1e-12 {
                    return Some((b - r0) / qb.sqrt());
                }
                break;
            }
            a = b;
            step *= 2.0;
        }
    }
    // Fall back to stepping downward if pinned at the upper bound
    if r_lo < r0 - 1e-9 {
        let mut step = r0.abs().max(1.0) * 0.1;
        if r_lo.is_finite() {
            step = step.min(0.25 * (r0 - r_lo));
        }
        step = step.max(1e-6);
        let mut a = r0;
        for _ in 0..48 {
            let b = (r0 - step).max(r_lo);
            let qb = cache.q(b);
            if qb.is_finite() && qb >= 1.0 {
                let mut f = |r: f64| cache.q(r) - 1.0;
                if let Ok(root) = brentq(&mut f, b, a, 1e-6, 1e-6, 64) {
                    let dr = (r0 - root).abs();
                    if dr.is_finite() && dr > 1e-12 {
                        return Some(dr);
                    }
                }
                return Some((r0 - b) / qb.sqrt());
            }
            if r_lo.is_finite() && b <= r_lo + 1e-12 {
                if qb.is_finite() && qb > 1e-12 {
                    return Some((r0 - b) / qb.sqrt());
                }
                break;
            }
            a = b;
            step *= 2.0;
        }
    }
    None
}

/// Diagnose whether asymptotic profile-likelihood formulas (Wilks / Wald / CCGV) are trustworthy
/// for `like` at confidence level `cl`, or whether frequentist `HybridNew` toys are advised
/// (`REV-STAT-09`).
///
/// Evaluates four independent checks:
/// 1. **Boundary proximity**: $|\hat{r} - r_{\mathrm{bound}}| / \sigma_{\mathrm{obs}} < 1.0$.
/// 2. **Likelihood non-quadraticity & skewness**: compares $q(\hat{r} + \sigma_{\mathrm{obs}})$,
///    $q(\hat{r} - \sigma_{\mathrm{obs}})$, and $q(\hat{r} + z_{\mathrm{cl}}\sigma_{\mathrm{obs}}) / z_{\mathrm{cl}}^2$
///    against `1.0` (Wald vs exact profile likelihood).
/// 3. **Asimov vs observed curvature ratio**: compares $\sigma_A / \sigma_{\mathrm{obs}}$ against `1.0`.
/// 4. **Low-count Poisson regime** (for binned [`Model`]): checks expected yields in unmasked
///    signal-sensitive bins against the `< 5` threshold.
pub fn check_asymptotic_validity<L: ProfileableLikelihood>(
    like: &L,
    cl: f64,
    log: &dyn Fn(&str),
) -> Result<AsymptoticValidityReport, String> {
    check_asymptotic_validity_typed(like, cl, log).map_err(String::from)
}

/// Typed variant of [`check_asymptotic_validity`] returning [`EngineError`] directly (`ARCH-04`).
pub fn check_asymptotic_validity_typed<L: ProfileableLikelihood>(
    like: &L,
    cl: f64,
    log: &dyn Fn(&str),
) -> EngineResult<AsymptoticValidityReport> {
    like.validate_likelihood_typed()?;
    let alpha = validate_cl_typed(cl)?;

    let poi_idx = like.primary_poi_index();
    let poi_name = like.primary_poi_name().to_string();
    let (r_lo, r_hi) = like.param_bounds()[poi_idx];

    let mut obs = ProfileCache::new(like)?;
    let best_r = obs.best_r();
    if !best_r.is_finite() || !obs.min_nll().is_finite() {
        return Err(EngineError::non_finite(
            "check_asymptotic_validity",
            format!("non-finite best fit for '{poi_name}'"),
        ));
    }

    // Extract observed Hesse sigma (if well-conditioned and free)
    let hesse_sigma = obs
        .best_fit()
        .result
        .names
        .iter()
        .position(|n| n == &poi_name)
        .map(|pos| obs.best_fit().result.errors[pos])
        .unwrap_or(f64::NAN);
    let wald_hesse_valid = hesse_sigma.is_finite() && hesse_sigma > 1e-12 && hesse_sigma < 1e12;

    let sigma_obs = if wald_hesse_valid {
        hesse_sigma
    } else {
        estimate_profile_1sigma(&mut obs, best_r, r_lo, r_hi).ok_or_else(|| {
            EngineError::non_convergence(
                "check_asymptotic_validity",
                format!("could not determine uncertainty scale for '{poi_name}'"),
            )
        })?
    };

    let mut sev_level: u8 = 0; // 0 = "ok", 1 = "caution", 2 = "breakdown"
    let mut warnings: Vec<String> = Vec::new();
    let mut escalate = |lvl: u8, msg: String| {
        if lvl > sev_level {
            sev_level = lvl;
        }
        warnings.push(msg);
    };

    // (a) Boundary proximity check: |r_hat - r_bound| / sigma_obs < 1.0
    let dist_lo = if r_lo.is_finite() {
        Some((best_r - r_lo).abs() / sigma_obs)
    } else {
        None
    };
    let dist_hi = if r_hi.is_finite() {
        Some((r_hi - best_r).abs() / sigma_obs)
    } else {
        None
    };
    let boundary_distance_sigma = match (dist_lo, dist_hi) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    if let Some(d) = boundary_distance_sigma {
        if d < 1.0 {
            let lvl = if d < 0.25 && !wald_hesse_valid { 2 } else { 1 };
            escalate(
                lvl,
                format!(
                    "boundary proximity: best-fit {poi_name} = {} lies {:.2}σ from a parameter bound (< 1.0σ); boundary truncation alters asymptotic distributions — cross-check with HybridNew toys",
                    g(best_r, 4),
                    d
                ),
            );
        }
    }

    // (b) Likelihood non-quadraticity & skewness check
    let q_plus_1sigma = if best_r + sigma_obs <= r_hi {
        obs.q(best_r + sigma_obs)
    } else {
        f64::NAN
    };
    let q_minus_1sigma = if best_r - sigma_obs >= r_lo {
        let qm = obs.q(best_r - sigma_obs);
        qm.is_finite().then_some(qm)
    } else {
        None
    };

    let z_cl = norm_isf(0.5 * alpha);
    let z_tail = if z_cl < 1.25 && (!wald_hesse_valid || q_minus_1sigma.is_none()) {
        2.0
    } else {
        z_cl
    };
    let q_cl_ratio = if best_r + z_tail * sigma_obs <= r_hi {
        let qt = obs.q(best_r + z_tail * sigma_obs);
        qt.is_finite().then_some(qt / (z_tail * z_tail))
    } else if best_r - z_tail * sigma_obs >= r_lo {
        let qt = obs.q(best_r - z_tail * sigma_obs);
        qt.is_finite().then_some(qt / (z_tail * z_tail))
    } else {
        None
    };

    let mut non_quadraticity = 0.0_f64;
    if q_plus_1sigma.is_finite() {
        non_quadraticity = non_quadraticity.max((q_plus_1sigma - 1.0).abs());
    }
    if let Some(qm) = q_minus_1sigma {
        non_quadraticity = non_quadraticity.max((qm - 1.0).abs());
    }
    if let Some(qr) = q_cl_ratio {
        non_quadraticity = non_quadraticity.max((qr - 1.0).abs());
    }

    let skewness = if let (true, Some(qm)) = (q_plus_1sigma.is_finite(), q_minus_1sigma) {
        (q_plus_1sigma - qm).abs() / (q_plus_1sigma + qm).max(1e-12)
    } else if let Some(qr) = q_cl_ratio {
        (qr - 1.0).abs()
    } else {
        0.0
    };

    if !wald_hesse_valid {
        escalate(
            2,
            format!(
                "singular or boundary-pinned Hessian curvature at {poi_name} = {}; Wald quadratic approximation breaks down — run HybridNew frequentist toys",
                g(best_r, 4)
            ),
        );
    }
    if non_quadraticity > 0.35 {
        escalate(
            2,
            format!(
                "strong likelihood non-quadraticity ({:.0}% deviation from Wald parabola: q(+1σ)={}, q(-1σ)={}, tail ratio={}); run HybridNew frequentist toys",
                100.0 * non_quadraticity,
                if q_plus_1sigma.is_finite() { g(q_plus_1sigma, 3) } else { "n/a".into() },
                q_minus_1sigma.map_or_else(|| "n/a".into(), |v| g(v, 3)),
                q_cl_ratio.map_or_else(|| "n/a".into(), |v| g(v, 3)),
            ),
        );
    } else if non_quadraticity > 0.15 || skewness > 0.15 {
        escalate(
            1,
            format!(
                "moderate profile-likelihood skewness/non-quadraticity (dev={:.0}%, skew={:.0}%, q(+1σ)={}, q(-1σ)={}); consider verifying with HybridNew toys",
                100.0 * non_quadraticity,
                100.0 * skewness,
                if q_plus_1sigma.is_finite() { g(q_plus_1sigma, 3) } else { "n/a".into() },
                q_minus_1sigma.map_or_else(|| "n/a".into(), |v| g(v, 3)),
            ),
        );
    }

    // (c) Asimov vs observed curvature ratio (sigma_A / sigma_obs)
    let asimov_raw = like
        .generate_asimov_at_typed(0.0, false, &crate::quiet)
        .or_else(|_| like.generate_asimov_at_typed(0.0, true, &crate::quiet))?;
    let asimov_work = prepare_asimov_model_typed(&asimov_raw, 0.0, true)?;
    let mut asim = ProfileCache::new(&asimov_work)?;
    let asim_r = asim.best_r();
    let (_, asim_hi) = asimov_work.param_bounds()[poi_idx];
    let asim_probe_step = (0.25 * sigma_obs).max(1e-5).min(if asim_hi.is_finite() {
        0.5 * (asim_hi - asim_r).max(1e-5)
    } else {
        f64::INFINITY
    });
    let qa_probe = asim.q(asim_r + asim_probe_step);
    let sigma_asimov = if qa_probe.is_finite() && qa_probe > 1e-12 {
        asim_probe_step / qa_probe.sqrt()
    } else {
        let asim_hesse = asim
            .best_fit()
            .result
            .names
            .iter()
            .position(|n| n == &poi_name)
            .map(|pos| asim.best_fit().result.errors[pos])
            .unwrap_or(f64::NAN);
        if asim_hesse.is_finite() && asim_hesse > 1e-12 {
            asim_hesse
        } else {
            estimate_profile_1sigma(&mut asim, asim_r, 0.0, asim_hi).unwrap_or(f64::NAN)
        }
    };

    let asimov_curvature_ratio = sigma_asimov / sigma_obs;
    if !asimov_curvature_ratio.is_finite() || !(0.5..=2.0).contains(&asimov_curvature_ratio) {
        escalate(
            2,
            format!(
                "large Asimov-vs-observed curvature discrepancy (σ_A / σ_obs = {:.3}, σ_A = {}, σ_obs = {}); constant-variance Wald approximation breaks down — run HybridNew frequentist toys",
                asimov_curvature_ratio,
                g(sigma_asimov, 4),
                g(sigma_obs, 4),
            ),
        );
    } else if !(0.7..=1.43).contains(&asimov_curvature_ratio) {
        escalate(
            1,
            format!(
                "noticeable Asimov-vs-observed curvature shift (σ_A / σ_obs = {:.3}, σ_A = {}, σ_obs = {}); consider verifying asymptotic intervals with HybridNew toys",
                asimov_curvature_ratio,
                g(sigma_asimov, 4),
                g(sigma_obs, 4),
            ),
        );
    }

    // (d) Low-count Poisson regime indicator (binned Models)
    let (min_expected_signal_bin, total_expected_signal_bins, low_count_signal_bins) = if let Some(
        (min_exp, n_low, total_exp, weighted_exp),
    ) =
        like.low_count_regime_summary(&obs.best_fit().point)
    {
        if total_exp < 5.0 || weighted_exp < 5.0 {
            escalate(
                    2,
                    format!(
                        "low-count Poisson regime: signal-sensitive bins have total expected yield {:.2} (min bin {:.2}, {n_low} bin(s) < 5); discrete Poisson fluctuations invalidate Wilks/Wald asymptotics — run HybridNew frequentist toys",
                        total_exp, min_exp
                    ),
                );
        } else if min_exp < 5.0 && total_exp < 25.0 {
            escalate(
                    1,
                    format!(
                        "sparse signal-sensitive bin(s): minimum expected yield {:.2} < 5 ({n_low} low-count bin(s), total {:.2}); verify asymptotic limits with HybridNew toys",
                        min_exp, total_exp
                    ),
                );
        }
        (Some(min_exp), Some(total_exp), Some(n_low))
    } else {
        (None, None, None)
    };

    let severity = match sev_level {
        0 => "ok",
        1 => "caution",
        _ => "breakdown",
    };
    let reliable = sev_level == 0;

    log(&format!(
        "Asymptotic validity ({poi_name}, CL={:.1}%): {severity} (r̂={}, σ_obs={}, σ_A={}, σ_A/σ_obs={:.3}, non-quad={:.1}%)",
        100.0 * cl,
        g(best_r, 4),
        g(sigma_obs, 4),
        g(sigma_asimov, 4),
        asimov_curvature_ratio,
        100.0 * non_quadraticity
    ));
    for w in &warnings {
        log(&format!("  WARNING: {w}"));
    }

    Ok(AsymptoticValidityReport {
        poi_name,
        cl,
        reliable,
        severity,
        best_r,
        sigma_obs,
        sigma_asimov,
        asimov_curvature_ratio,
        boundary_distance_sigma,
        q_plus_1sigma,
        q_minus_1sigma,
        q_cl_ratio,
        non_quadraticity,
        skewness,
        wald_hesse_valid,
        min_expected_signal_bin,
        total_expected_signal_bins,
        low_count_signal_bins,
        warnings,
    })
}

// ============================================================================
// 7. Per-Result Asymptotic Validity Scoring (Wave 5 Beyond-Combine R&D)
// ============================================================================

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

impl AsymptoticRegime {
    /// Canonical lowercase label for logs and JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            AsymptoticRegime::Reliable => "reliable",
            AsymptoticRegime::Borderline => "borderline",
            AsymptoticRegime::Unreliable => "unreliable",
        }
    }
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
    pub toy_mode: crate::toys::ToyMode,
    /// Test statistic for the optional calibration check (default `Lhc`).
    pub test_stat: crate::toys::TestStatKind,
}

impl Default for AsymptoticValidityOptions {
    fn default() -> Self {
        Self {
            cl: 0.95,
            sensitivity_threshold: 0.05,
            bound_tol: 1e-3,
            toy_check_count: None,
            always_run_toy_check: false,
            toy_seed: 123456,
            toy_mode: crate::toys::ToyMode::Frequentist,
            test_stat: crate::toys::TestStatKind::Lhc,
        }
    }
}

impl AsymptoticValidityOptions {
    /// Enable optional adaptive toy calibration with `n_toys` toys per hypothesis.
    pub fn with_toy_check(mut self, n_toys: usize) -> Self {
        self.toy_check_count = Some(n_toys);
        self
    }

    /// Force the optional toy calibration check to run even in the `Reliable` regime.
    pub fn with_always_run_toy_check(mut self, always: bool) -> Self {
        self.always_run_toy_check = always;
        self
    }

    /// Set the confidence level for probing asymptotic limits and toy calibration.
    pub fn with_cl(mut self, cl: f64) -> Self {
        self.cl = cl;
        self
    }

    /// Set the deterministic RNG seed for the optional toy calibration batch.
    pub fn with_toy_seed(mut self, seed: u64) -> Self {
        self.toy_seed = seed;
        self
    }

    /// Set the optional adaptive toy calibration batch size (`None` disables toy calibration).
    pub fn with_toy_check_count(mut self, count: Option<usize>) -> Self {
        self.toy_check_count = count;
        self
    }

    /// Set the minimum Fisher sensitivity fraction for signal-sensitive bins.
    pub fn with_sensitivity_threshold(mut self, threshold: f64) -> Self {
        self.sensitivity_threshold = threshold;
        self
    }

    /// Set the relative box-boundary tolerance used to detect boundary-active nuisances.
    pub fn with_bound_tol(mut self, bound_tol: f64) -> Self {
        self.bound_tol = bound_tol;
        self
    }

    /// Set the test statistic for the optional calibration check.
    pub fn with_test_stat(mut self, test_stat: crate::toys::TestStatKind) -> Self {
        self.test_stat = test_stat;
        self
    }

    /// Set the toy generation mode for the optional calibration check.
    pub fn with_toy_mode(mut self, mode: crate::toys::ToyMode) -> Self {
        self.toy_mode = mode;
        self
    }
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

impl AsymptoticValidityScore {
    /// Serialize this validity score to an RFC 8259 compliant JSON [`Value`] (representing any
    /// non-finite floats as `null`).
    pub fn to_json(&self) -> Value {
        let opt_num = |v: f64| -> Value {
            if v.is_finite() {
                json!(v)
            } else {
                Value::Null
            }
        };
        let toy_json = match &self.toy_calibration {
            Some(tc) => json!({
                "r_probe": opt_num(tc.r_probe),
                "n_toys": tc.n_toys,
                "n_b_toys": tc.n_b_toys,
                "asymptotic_pb": opt_num(tc.asymptotic_pb),
                "asymptotic_clb": opt_num(tc.asymptotic_clb),
                "toy_pb": opt_num(tc.toy_pb),
                "toy_clb": opt_num(tc.toy_clb),
                "toy_clb_err": opt_num(tc.toy_clb_err),
                "asymptotic_cls": opt_num(tc.asymptotic_cls),
                "toy_cls": opt_num(tc.toy_cls),
                "toy_cls_err": opt_num(tc.toy_cls_err),
                "z_discrepancy": opt_num(tc.z_discrepancy),
            }),
            None => Value::Null,
        };
        json!({
            "poi_name": self.poi_name,
            "cl": opt_num(self.cl),
            "score": opt_num(self.score),
            "regime": self.regime.as_str(),
            "recommend_toys": self.recommend_toys,
            "sensitive_bin_count": self.sensitive_bin_count,
            "sensitive_bin_min_expected_b": opt_num(self.sensitive_bin_min_expected_b),
            "sensitive_bin_min_expected_sb": opt_num(self.sensitive_bin_min_expected_sb),
            "effective_count_n_eff": opt_num(self.effective_count_n_eff),
            "asimov_sigma": opt_num(self.asimov_sigma),
            "asimov_q_1sigma": opt_num(self.asimov_q_1sigma),
            "asimov_q_2sigma": opt_num(self.asimov_q_2sigma),
            "asimov_quadratic_deviation": opt_num(self.asimov_quadratic_deviation),
            "active_bound_nuisances": self.active_bound_nuisances,
            "zero_count_sensitive_bins": self.zero_count_sensitive_bins,
            "warnings": self.warnings,
            "toy_calibration": toy_json,
        })
    }
}

fn is_value_near_bound(val: f64, lo: f64, hi: f64, bound_tol: f64) -> bool {
    if !val.is_finite() {
        return false;
    }
    if lo.is_finite() {
        let span = if hi.is_finite() {
            (hi - lo).abs().max(1e-12)
        } else {
            1.0_f64.max(lo.abs())
        };
        if val - lo <= bound_tol * span {
            return true;
        }
    }
    if hi.is_finite() {
        let span = if lo.is_finite() {
            (hi - lo).abs().max(1e-12)
        } else {
            1.0_f64.max(hi.abs())
        };
        if hi - val <= bound_tol * span {
            return true;
        }
    }
    false
}

/// Assess whether asymptotic (Wilks / Wald / CCGV) profile-likelihood approximations are valid
/// for a binned [`Model`], combining deterministic small-sample, Asimov-quadraticity, and
/// boundary-regularity indicators with an optional small adaptive toy calibration check.
pub fn assess_asymptotic_validity(
    model: &Model,
    opts: &AsymptoticValidityOptions,
) -> Result<AsymptoticValidityScore, String> {
    assess_asymptotic_validity_typed(model, opts).map_err(String::from)
}

/// Typed variant of [`assess_asymptotic_validity`] returning [`EngineError`] directly (`REV-41`).
pub fn assess_asymptotic_validity_typed(
    model: &Model,
    opts: &AsymptoticValidityOptions,
) -> EngineResult<AsymptoticValidityScore> {
    model.validate_likelihood_typed()?;
    let alpha = validate_cl_typed(opts.cl)?;
    if !opts.sensitivity_threshold.is_finite()
        || opts.sensitivity_threshold <= 0.0
        || opts.sensitivity_threshold > 1.0
    {
        return Err(EngineError::invalid_argument(
            "assess_asymptotic_validity",
            format!(
                "sensitivity_threshold must be in (0, 1], got {}",
                opts.sensitivity_threshold
            ),
        ));
    }
    if !opts.bound_tol.is_finite() || opts.bound_tol < 0.0 {
        return Err(EngineError::invalid_argument(
            "assess_asymptotic_validity",
            format!("bound_tol must be finite and >= 0, got {}", opts.bound_tol),
        ));
    }
    if let Some(0) = opts.toy_check_count {
        return Err(EngineError::invalid_argument(
            "assess_asymptotic_validity",
            "toy_check_count must be >= 1 when set",
        ));
    }

    let poi_idx = model.primary_poi();
    let poi_name = model.names[poi_idx].clone();

    // 1. B-only conditional fit (r = 0) and unconstrained S+B fit.
    let bonly_min = minimize_typed(model, &[(poi_name.clone(), 0.0)], None, None)?;
    let sb_min = minimize_typed(model, &[], None, None)?;
    let (exp_b, bb_b) = model.expected(&bonly_min.point);
    let (_, bb_sb) = model.expected(&sb_min.point);

    let mut p_r1 = bonly_min.point.clone();
    p_r1[poi_idx] = 1.0;
    let (exp_r1, _) = model.expected(&p_r1);

    let r_hat_sb = sb_min.point[poi_idx];
    let (exp_sb, _) = if r_hat_sb.is_finite() && r_hat_sb > 1e-6 {
        model.expected(&sb_min.point)
    } else {
        (exp_r1.clone(), bb_b.clone())
    };

    // 2. Per-bin Fisher sensitivity S^2 / max(B, 1e-6), sensitive bin subset, and effective N_eff.
    let n_bins = model.bins.len();
    let mut bin_sens: Vec<(usize, f64, f64, f64)> = Vec::with_capacity(n_bins);
    let mut total_sens = 0.0_f64;
    let mut sum_s2_over_b = 0.0_f64;
    let mut sum_s3_over_b2 = 0.0_f64;
    let mut min_b_over_s = f64::INFINITY;

    for j in 0..n_bins {
        if model.channel_mask[j] {
            continue;
        }
        let b_j = exp_b[j].max(0.0);
        let s_j = (exp_r1[j] - exp_b[j]).abs();
        let b_reg = b_j.max(1e-6);
        let sens_j = (s_j * s_j) / b_reg;
        if sens_j > 0.0 && sens_j.is_finite() {
            total_sens += sens_j;
            sum_s2_over_b += sens_j;
            sum_s3_over_b2 += (s_j * s_j * s_j) / (b_reg * b_reg);
            if b_j > 0.0 && s_j > 0.0 {
                min_b_over_s = min_b_over_s.min(b_j / s_j);
            }
            bin_sens.push((j, sens_j, b_j, exp_sb[j].max(0.0)));
        }
    }

    let mut sensitive_bins: Vec<(usize, f64, f64, f64)> = if total_sens > 0.0 {
        bin_sens
            .iter()
            .copied()
            .filter(|&(_, sens_j, _, _)| sens_j >= opts.sensitivity_threshold * total_sens)
            .collect()
    } else {
        Vec::new()
    };
    // Fallback for finely binned histograms where no single bin exceeds the threshold alone:
    // select the top bins accounting for >= 90% of total Fisher sensitivity.
    if sensitive_bins.is_empty() && !bin_sens.is_empty() {
        let mut sorted = bin_sens.clone();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut accum = 0.0;
        for item in sorted {
            sensitive_bins.push(item);
            accum += item.1;
            if accum >= 0.90 * total_sens {
                break;
            }
        }
    }

    let sensitive_bin_count = sensitive_bins.len();
    let sensitive_bin_min_expected_b = if sensitive_bins.is_empty() {
        f64::NAN
    } else {
        sensitive_bins
            .iter()
            .map(|&(_, _, b_j, _)| b_j)
            .fold(f64::INFINITY, f64::min)
    };
    let sensitive_bin_min_expected_sb = if sensitive_bins.is_empty() {
        f64::NAN
    } else {
        sensitive_bins
            .iter()
            .map(|&(_, _, _, sb_j)| sb_j)
            .fold(f64::INFINITY, f64::min)
    };
    let zero_count_sensitive_bins = sensitive_bins
        .iter()
        .filter(|&&(j, _, b_j, _)| model.n_obs[j] <= 0.0 || b_j < 5.0)
        .count();

    let effective_count_n_eff = if sum_s3_over_b2 > 0.0 && sum_s2_over_b > 0.0 {
        let num = sum_s2_over_b * sum_s2_over_b * sum_s2_over_b;
        let den = sum_s3_over_b2 * sum_s3_over_b2;
        if den > 0.0 && num.is_finite() && den.is_finite() {
            num / den
        } else {
            0.0
        }
    } else {
        0.0
    };

    // 3. Active box-bound nuisances at B-only or S+B best fit (violating Wilks interior regularity).
    let mut active_bound_nuisances: Vec<String> = Vec::new();
    for k in 0..model.names.len() {
        if model.constant.contains(&k) || model.pois.contains(&k) {
            continue;
        }
        let (lo, hi) = model.bounds[k];
        if !lo.is_finite() && !hi.is_finite() {
            continue;
        }
        if is_value_near_bound(bonly_min.point[k], lo, hi, opts.bound_tol)
            || is_value_near_bound(sb_min.point[k], lo, hi, opts.bound_tol)
        {
            active_bound_nuisances.push(model.names[k].clone());
        }
    }
    for j in 0..n_bins {
        if model.bb[j] && model.bb_frozen[j].is_none() {
            let (lo, hi) = model.bb_effective_bounds(j);
            if !lo.is_finite() && !hi.is_finite() {
                continue;
            }
            if is_value_near_bound(bb_b[j], lo, hi, opts.bound_tol)
                || is_value_near_bound(bb_sb[j], lo, hi, opts.bound_tol)
            {
                active_bound_nuisances.push(model.bb_names[j].clone());
            }
        }
    }

    // 4. Exact Asimov quadraticity check at r = r_A + 1*sigma_A and r = r_A + 2*sigma_A.
    let asimov_raw = model
        .generate_asimov_at_typed(0.0, false, &crate::quiet)
        .or_else(|_| model.generate_asimov_at_typed(0.0, true, &crate::quiet))?;
    let (_, orig_hi) = model.bounds[poi_idx];
    let probe_hi = if orig_hi.is_finite() {
        orig_hi.max(1e6)
    } else {
        orig_hi
    };

    // Estimate local Asimov Fisher sigma_A cleanly at r = 0 using an interior-padded Hesse fit
    // (safely keeping B_j + r * S_j > 0 in every bin), falling back to a small-step profile probe.
    let sigma_init = if total_sens > 1e-12 {
        1.0 / total_sens.sqrt()
    } else {
        1.0
    };
    let neg_pad = if min_b_over_s.is_finite() && min_b_over_s > 0.0 {
        (0.05 * min_b_over_s).min(0.1 * sigma_init)
    } else {
        0.05 * sigma_init
    };
    let asimov_work = asimov_raw.try_with_poi_bounds(0.0, probe_hi)?;
    let mut asim = ProfileCache::new(&asimov_work)?;
    let r_a = asim.best_r();

    let mut asimov_sigma = f64::NAN;
    if neg_pad > 1e-12 {
        if let Ok(asim_interior) = asimov_raw.try_with_poi_bounds(-neg_pad, probe_hi) {
            if let Ok(fr) = fit(&asim_interior, &[], Some(&bonly_min.point), &crate::quiet) {
                if let Some(pos) = fr.names.iter().position(|n| n == &poi_name) {
                    let se = fr.errors[pos];
                    if se.is_finite() && se > 1e-12 && se < 1e12 {
                        asimov_sigma = se;
                    }
                }
            }
        }
    }
    if !asimov_sigma.is_finite() {
        let step = (0.05 * sigma_init).max(1e-4);
        let qa_step = asim.q(r_a + step);
        if qa_step.is_finite() && qa_step > 1e-12 {
            asimov_sigma = step / qa_step.sqrt();
        } else if let Some(s1) = estimate_profile_1sigma(&mut asim, r_a, 0.0, probe_hi) {
            asimov_sigma = s1;
        }
    }

    let (asimov_q_1sigma, asimov_q_2sigma, asimov_quadratic_deviation) =
        if asimov_sigma.is_finite() && asimov_sigma > 0.0 {
            let q1 = asim.q(r_a + asimov_sigma);
            let q2 = asim.q(r_a + 2.0 * asimov_sigma);
            let d1 = if q1.is_finite() {
                (q1 - 1.0).abs()
            } else {
                f64::NAN
            };
            let d2 = if q2.is_finite() {
                (q2 / 4.0 - 1.0).abs()
            } else {
                f64::NAN
            };
            let dev = match (d1.is_finite(), d2.is_finite()) {
                (true, true) => d1.max(d2),
                (true, false) => d1,
                (false, true) => d2,
                (false, false) => f64::NAN,
            };
            (q1, q2, dev)
        } else {
            (f64::NAN, f64::NAN, f64::NAN)
        };

    // 5. Composite validity score in [0.0, 1.0] and actionable warnings.
    let mut warnings: Vec<String> = Vec::new();
    let mut score = 1.0_f64;

    if sensitive_bin_count == 0 {
        score *= 0.25;
        warnings.push(
            "no signal-sensitive unmasked bins found; asymptotic limit sensitivity is degenerate"
                .into(),
        );
    } else {
        // (a) Effective Poisson count N_eff and sparse/zero sensitive bins.
        if effective_count_n_eff < 5.0 {
            let frac = (effective_count_n_eff / 5.0).clamp(0.0, 1.0);
            score *= 0.20 + 0.45 * frac;
            warnings.push(format!(
                "low signal-weighted effective count N_eff = {:.2} (< 5.0; min sensitive B = {:.2}, S+B = {:.2}): discrete Poisson regime invalidates Wilks/Wald asymptotics — run HybridNew toys",
                effective_count_n_eff, sensitive_bin_min_expected_b, sensitive_bin_min_expected_sb
            ));
        } else if effective_count_n_eff < 20.0 {
            let frac = ((effective_count_n_eff - 5.0) / 15.0).clamp(0.0, 1.0);
            score *= 0.65 + 0.35 * frac;
            warnings.push(format!(
                "moderate signal-weighted effective count N_eff = {:.2} (< 20.0; min sensitive B = {:.2}): consider cross-checking asymptotic limits with HybridNew toys",
                effective_count_n_eff, sensitive_bin_min_expected_b
            ));
        }

        if zero_count_sensitive_bins > 0 {
            let frac_low = (zero_count_sensitive_bins as f64) / (sensitive_bin_count as f64);
            score *= 1.0 - 0.35 * frac_low;
            let any_zero_obs = sensitive_bins
                .iter()
                .any(|&(j, _, _, _)| model.n_obs[j] <= 0.0);
            if any_zero_obs && sensitive_bin_min_expected_b < 5.0 {
                score *= 0.85;
            }
            warnings.push(format!(
                "{zero_count_sensitive_bins} of {sensitive_bin_count} signal-sensitive bin(s) have n_obs == 0 or expected_b < 5.0 (min expected_b = {:.2})",
                sensitive_bin_min_expected_b
            ));
        }
    }

    // (b) Asimov quadratic deviation (non-Gaussianity / Wilks breakdown).
    if !asimov_quadratic_deviation.is_finite() {
        score *= 0.40;
        warnings.push(
            "could not evaluate Asimov profile quadraticity at 1σ/2σ; run HybridNew toys".into(),
        );
    } else if asimov_quadratic_deviation > 0.35 {
        let factor = (0.65 - 0.9 * (asimov_quadratic_deviation - 0.35)).max(0.20);
        score *= factor;
        warnings.push(format!(
            "strong Asimov non-quadraticity ({:.1}% deviation from Wald parabola: q_A(1σ)={:.3}, q_A(2σ)={:.3}): Wilks/Wald approximation breaks down — run HybridNew toys",
            100.0 * asimov_quadratic_deviation,
            asimov_q_1sigma,
            asimov_q_2sigma
        ));
    } else if asimov_quadratic_deviation > 0.10 {
        let factor = 0.95 - 1.2 * (asimov_quadratic_deviation - 0.10);
        score *= factor;
        if asimov_quadratic_deviation > 0.15 {
            warnings.push(format!(
                "moderate Asimov non-quadraticity ({:.1}% deviation from Wald parabola: q_A(1σ)={:.3}, q_A(2σ)={:.3})",
                100.0 * asimov_quadratic_deviation,
                asimov_q_1sigma,
                asimov_q_2sigma
            ));
        }
    } else {
        score *= 1.0 - 0.5 * asimov_quadratic_deviation;
    }

    // (c) Active box-bound nuisances (Wilks interior-point regularity violation).
    if !active_bound_nuisances.is_empty() {
        let n_active = active_bound_nuisances.len();
        let factor = if n_active == 1 {
            0.72
        } else {
            (0.72 * 0.85_f64.powi((n_active - 1).min(4) as i32)).max(0.35)
        };
        score *= factor;
        warnings.push(format!(
            "{n_active} nuisance parameter(s) sitting on a box bound at best fit ({}): violates Wilks interior-point regularity",
            active_bound_nuisances.join(", ")
        ));
    }

    score = score.clamp(0.0, 1.0);
    let mut regime = if score >= 0.75 {
        AsymptoticRegime::Reliable
    } else if score >= 0.50 {
        AsymptoticRegime::Borderline
    } else {
        AsymptoticRegime::Unreliable
    };

    // 6. Optional small adaptive toy calibration check when not Reliable (or always_run_toy_check).
    let mut toy_calibration: Option<ToyCalibrationCheck> = None;
    if let Some(n_check) = opts.toy_check_count {
        if regime != AsymptoticRegime::Reliable || opts.always_run_toy_check {
            let asym_lim = crate::stats::limits(model, opts.cl, false, true, &crate::quiet)
                .or_else(|_| crate::stats::limits(model, opts.cl, true, true, &crate::quiet))
                .ok();
            let z_cl = norm_isf(alpha);
            let r_probe = asym_lim
                .and_then(|l| l.observed.or(Some(l.expected[2])))
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or_else(|| {
                    let base = if r_hat_sb.is_finite() {
                        r_hat_sb.max(0.0)
                    } else {
                        0.0
                    };
                    let sig = if asimov_sigma.is_finite() && asimov_sigma > 0.0 {
                        asimov_sigma
                    } else {
                        1.0
                    };
                    (base + z_cl * sig).max(0.25)
                });

            let data_work = prepare_data_model_typed(model, true)?;
            let mut obs_cache = ProfileCache::new(&data_work)?;
            let (asymptotic_cls, _asym_clsb, asymptotic_clb) =
                cls_at_r(&mut obs_cache, &mut asim, r_probe, true);
            let asymptotic_pb = 1.0 - asymptotic_clb;

            let toy_opts = crate::toys::HybridNewOptions {
                test_stat: opts.test_stat,
                toy_mode: opts.toy_mode,
                rule: crate::toys::HybridRule::Cls,
                cl: opts.cl,
                toys_per_point: n_check,
                seed: opts.toy_seed,
                cls_acc: 0.0,
                full_b_toys: true,
                ..crate::toys::HybridNewOptions::default()
            };
            let pt = crate::toys::eval_hypo_test_with_clb_refinement(model, r_probe, &toy_opts)
                .map_err(|e| map_likelihood_error("assess_asymptotic_validity", e))?;
            let toy_pb = 1.0 - pt.clb;
            let z_discrepancy =
                if pt.cls.is_finite() && asymptotic_cls.is_finite() && pt.cls_err > 0.0 {
                    (pt.cls - asymptotic_cls).abs() / pt.cls_err
                } else if pt.clb.is_finite() && asymptotic_clb.is_finite() && pt.clb_err > 0.0 {
                    (pt.clb - asymptotic_clb).abs() / pt.clb_err
                } else {
                    f64::NAN
                };

            if z_discrepancy.is_finite()
                && z_discrepancy > 2.5
                && (!pt.cls.is_finite() || (pt.cls - asymptotic_cls).abs() > 0.015)
            {
                warnings.push(format!(
                    "toy calibration discrepancy at r = {}: asymptotic CLs = {:.4} vs toy CLs = {:.4} +/- {:.4} ({:.2}σ discrepancy)",
                    g(r_probe, 4),
                    asymptotic_cls,
                    pt.cls,
                    pt.cls_err,
                    z_discrepancy
                ));
                if z_discrepancy > 3.0 && score >= 0.45 {
                    score = 0.45;
                    regime = AsymptoticRegime::Unreliable;
                }
            }

            toy_calibration = Some(ToyCalibrationCheck {
                r_probe,
                n_toys: pt.q_sb.len(),
                n_b_toys: pt.q_b.len(),
                asymptotic_pb,
                asymptotic_clb,
                toy_pb,
                toy_clb: pt.clb,
                toy_clb_err: pt.clb_err,
                asymptotic_cls,
                toy_cls: pt.cls,
                toy_cls_err: pt.cls_err,
                z_discrepancy,
            });
        }
    }

    let recommend_toys = score < 0.50 || regime == AsymptoticRegime::Unreliable;

    Ok(AsymptoticValidityScore {
        poi_name,
        cl: opts.cl,
        score,
        regime,
        recommend_toys,
        sensitive_bin_count,
        sensitive_bin_min_expected_b,
        sensitive_bin_min_expected_sb,
        effective_count_n_eff,
        asimov_sigma,
        asimov_q_1sigma,
        asimov_q_2sigma,
        asimov_quadratic_deviation,
        active_bound_nuisances,
        zero_count_sensitive_bins,
        warnings,
        toy_calibration,
    })
}
