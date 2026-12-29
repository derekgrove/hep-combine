#![forbid(unsafe_code)]
//! Python bindings for `hep-combine` built with PyO3 `0.30.1`.
//!
//! Kept in a standalone package (`bindings/python/`) so the core `hep-combine` crate remains
//! 100% `#![forbid(unsafe_code)]` with zero Python/C FFI coupling.
//!
//! Every statistical method on [`PyModel`] and [`PyWorkspace`] routes through [`hep_combine::api`]
//! on the already-loaded model (without re-parsing from disk), sharing one uniform,
//! provenance-stamped schema with `None` for non-finite/undefined values (`CLI-06`, `CLI-08`,
//! `CLI-20`).

use std::collections::{BTreeMap, HashMap};

use pyo3::exceptions::{PyNotImplementedError, PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyType};

use ::hep_combine::api::{
    assess_asymptotic_validity as rust_api_asymptotic_validity,
    asymptotic_limits as rust_api_limits, diagnostics as rust_api_diagnostics,
    envelope_scan as rust_api_envelope_scan,
    expected_significance_gradient as rust_api_expected_significance_gradient,
    export_hs3_with_profile as rust_api_export_hs3_with_profile,
    export_pyhf as rust_api_export_pyhf, fit as rust_api_fit,
    fit_poi_gradient as rust_api_fit_poi_gradient, goodness_of_fit as rust_api_goodness_of_fit,
    hybrid_limits as rust_api_hybrid_limits, impacts as rust_api_impacts,
    load_binned as rust_load_binned, load_binned_hs3 as rust_load_binned_hs3,
    load_binned_hs3_json as rust_load_binned_hs3_json, load_workspace as rust_load_workspace,
    profile_scan as rust_api_profile_scan, signal_grid as rust_api_signal_grid,
    significance as rust_api_significance, to_json_pretty, ApiEnvelopeStrategy, ApiGofAlgorithm,
    ApiLimitRule, ApiTestStat, ApiToyMode, BinnedModel, DiagnosticsConfig, EnvelopeConfig,
    FitOptions, FitSummary, GofConfig, HybridConfig, ImpactsConfig, LimitsConfig, ScanConfig,
    SignalGridOptions, SignalPointSpec, SignificanceConfig, WorkspaceLoadOptions, WorkspaceModel,
};
use ::hep_combine::cards::tools::{
    apply_rebin_map as rust_apply_rebin_map, auto_rebin_histogram as rust_auto_rebin, card_to_csv,
    card_to_records_json, AutoRebinOptions, MergeDirection, PruneOptions, RebinnedHistogram,
};
use ::hep_combine::discrete::{
    run_bias_study_typed, BiasStudyConfig, DiscreteModel, EnvelopeStrategy,
};
use ::hep_combine::error::CombineError;
use ::hep_combine::fit::HessianMethod;
use ::hep_combine::hs3::{export_workspace_to_hs3_json_with_profile, Hs3ExportProfile};
use ::hep_combine::html_viewer::render_datacard_viewer_html;
use ::hep_combine::likelihood::AsymptoticValidityOptions;
use ::hep_combine::multidim::{multi_dim_fit_typed, MultiDimAlgo, MultiDimOptions};
use ::hep_combine::provenance::sha256_file;
use ::hep_combine::signal_grid::{load_signal_grid_json, parse_signal_grid_json};
use ::hep_combine::stats::{LimitRule, LimitsOptions, SignificanceOptions};
use ::hep_combine::workspace::export_hs3_json_typed;

/// Map structured [`CombineError`] kinds to idiomatic Python exception classes.
fn combine_err_to_py(err: CombineError) -> PyErr {
    let msg = err.to_string();
    match err {
        CombineError::Io { .. } => PyOSError::new_err(msg),
        CombineError::UnknownName { .. } | CombineError::Cli(_) | CombineError::Schema(_) => {
            PyValueError::new_err(msg)
        }
        CombineError::Unsupported(_) => PyNotImplementedError::new_err(msg),
        CombineError::Numerical(_)
        | CombineError::RootData(_)
        | CombineError::Datacard(_)
        | CombineError::Other(_) => PyRuntimeError::new_err(msg),
        _ => PyRuntimeError::new_err(msg),
    }
}

/// Convert a JSON string produced by `hep_combine::api` into a native Python dict/value via stdlib `json.loads`.
fn json_str_to_py<'py>(py: Python<'py>, json_text: &str) -> PyResult<Bound<'py, PyAny>> {
    py.import("json")?.call_method1("loads", (json_text,))
}

fn finite_opt(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

fn parse_fixed_btree(fixed: Option<HashMap<String, f64>>) -> PyResult<BTreeMap<String, f64>> {
    match fixed {
        Some(map) => {
            let mut out = BTreeMap::new();
            for (name, val) in map {
                if !val.is_finite() {
                    return Err(PyValueError::new_err(format!(
                        "fixed parameter '{name}' must be finite, got {val}"
                    )));
                }
                out.insert(name, val);
            }
            Ok(out)
        }
        None => Ok(BTreeMap::new()),
    }
}

fn parse_hs3_profile(profile: &str) -> PyResult<Hs3ExportProfile> {
    match profile.trim().to_ascii_lowercase().as_str() {
        "portable_exact" | "portable-exact" | "exact" | "portable" => {
            Ok(Hs3ExportProfile::PortableExact)
        }
        "compact_approx" | "compact-approx" | "compact" => Ok(Hs3ExportProfile::CompactApprox),
        "legacy_inline" | "legacy-inline" | "legacy" => Ok(Hs3ExportProfile::LegacyInline),
        other => Err(PyValueError::new_err(format!(
            "unknown HS3 export profile '{other}'; expected 'portable_exact', 'compact_approx', or 'legacy_inline'"
        ))),
    }
}

fn parse_engine_strategy(strategy: &str) -> PyResult<EnvelopeStrategy> {
    let api_strat = ApiEnvelopeStrategy::parse(strategy).map_err(combine_err_to_py)?;
    match api_strat {
        ApiEnvelopeStrategy::Auto => Ok(EnvelopeStrategy::Auto),
        ApiEnvelopeStrategy::Exhaustive => Ok(EnvelopeStrategy::Exhaustive),
        ApiEnvelopeStrategy::CoordDescent => Ok(EnvelopeStrategy::CoordDescent),
        ApiEnvelopeStrategy::BranchAndBound => Ok(EnvelopeStrategy::BranchAndBound),
        other => Err(PyValueError::new_err(format!(
            "unsupported envelope strategy '{other:?}'"
        ))),
    }
}

fn parse_merge_direction(direction: &str) -> PyResult<MergeDirection> {
    match direction.trim().to_ascii_lowercase().as_str() {
        "high_to_low" | "high-to-low" | "htl" => Ok(MergeDirection::HighToLow),
        "low_to_high" | "low-to-high" | "lth" => Ok(MergeDirection::LowToHigh),
        "lowest_content_first" | "lowest-content-first" | "lowest" => {
            Ok(MergeDirection::LowestContentFirst)
        }
        other => Err(PyValueError::new_err(format!(
            "unknown merge direction '{other}' (expected 'high_to_low', 'low_to_high', or 'lowest_content_first')"
        ))),
    }
}

fn build_workspace_load_options(
    ws_name: Option<String>,
    pdf_name: Option<String>,
    data_name: Option<String>,
    pois: Option<Vec<String>>,
    mass: Option<f64>,
    apply_snapshot: Option<String>,
    strict: bool,
) -> WorkspaceLoadOptions {
    let mut opts = WorkspaceLoadOptions::default().with_strict(strict);
    if let Some(n) = ws_name {
        opts = opts.with_workspace_name(n);
    }
    if let Some(p) = pdf_name {
        opts = opts.with_pdf_name(p);
    }
    if let Some(d) = data_name {
        opts = opts.with_data_name(d);
    }
    if let Some(ps) = pois {
        opts = opts.with_pois(ps);
    }
    if let Some(m) = mass {
        opts = opts.with_mass(m);
    }
    if let Some(snap) = apply_snapshot {
        opts = opts.with_apply_snapshot(snap);
    }
    opts
}

fn parse_py_signal_points(
    py: Python<'_>,
    points: &Bound<'_, PyAny>,
) -> PyResult<Vec<SignalPointSpec>> {
    if let Ok(text) = points.extract::<String>() {
        let trimmed = text.trim_start();
        if trimmed.starts_with('[') || trimmed.starts_with('{') {
            return parse_signal_grid_json(&text)
                .map_err(|e| combine_err_to_py(CombineError::from(e)));
        }
        return load_signal_grid_json(&text).map_err(|e| combine_err_to_py(CombineError::from(e)));
    }
    let json_text: String = py
        .import("json")?
        .call_method1("dumps", (points,))?
        .extract()?;
    parse_signal_grid_json(&json_text).map_err(|e| combine_err_to_py(CombineError::from(e)))
}

#[allow(clippy::too_many_arguments)]
fn build_signal_grid_options(
    compute_limits: bool,
    compute_significance: bool,
    blind: bool,
    r_min: Option<f64>,
    r_max: Option<f64>,
    cl: f64,
    qtilde: bool,
    rule: &str,
    expect_signal: f64,
    uncapped: bool,
    parallel: bool,
) -> PyResult<SignalGridOptions> {
    let parsed_rule = match ApiLimitRule::parse(rule).map_err(combine_err_to_py)? {
        ApiLimitRule::Cls => LimitRule::Cls,
        ApiLimitRule::Pmu => LimitRule::Pmu,
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported limit rule '{other:?}'"
            )));
        }
    };
    Ok(SignalGridOptions::default()
        .with_compute_limits(compute_limits)
        .with_compute_significance(compute_significance)
        .with_r_min(r_min)
        .with_r_max(r_max)
        .with_blind(blind)
        .with_parallel(parallel)
        .with_limits_options(
            LimitsOptions::default()
                .with_cl(cl)
                .with_blind(blind)
                .with_qtilde(qtilde)
                .with_rule(parsed_rule),
        )
        .with_significance_options(
            SignificanceOptions::default()
                .with_expect_signal(expect_signal)
                .with_uncapped(uncapped),
        ))
}

fn rebinned_to_dict<'py>(
    py: Python<'py>,
    hist: &RebinnedHistogram,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("edges", hist.edges.clone())?;
    d.set_item("counts", hist.counts.clone())?;
    d.set_item("sumw2", hist.sumw2.clone())?;
    d.set_item("rel_errors", hist.rel_errors())?;
    d.set_item("merge_map", hist.merge_map.clone())?;
    d.set_item("groups", hist.groups.clone())?;
    d.set_item("n_bins", hist.n_bins())?;
    Ok(d)
}

// ============================================================================
// PyFitResult
// ============================================================================

/// Result of a maximum-likelihood fit returned by `Model.fit`, `Workspace.fit`, or
/// `Workspace.parametric_fit`, backed by the unified [`hep_combine::api::FitSummary`] schema.
#[pyclass(name = "FitResult", module = "hep_combine")]
#[derive(Clone)]
pub struct PyFitResult {
    inner: FitSummary,
}

#[pymethods]
impl PyFitResult {
    /// Minimum negative log-likelihood (NLL) value.
    #[getter]
    fn nll(&self) -> f64 {
        self.inner.nll
    }

    /// Estimated distance to the minimum (`0.5 * g^T H^-1 g`), or `None` if Hessian is singular.
    #[getter]
    fn edm(&self) -> Option<f64> {
        self.inner.edm
    }

    /// Whether the fit converged with a positive-definite Hessian.
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    /// Convergence or failure diagnostic message.
    #[getter]
    fn message(&self) -> String {
        self.inner.message.clone()
    }

    /// Wall-clock fit duration in seconds.
    #[getter]
    fn seconds(&self) -> f64 {
        self.inner.seconds
    }

    /// Free parameter names in fit order.
    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner
            .parameters
            .iter()
            .map(|p| p.name.clone())
            .collect()
    }

    /// Best-fit values of each free parameter.
    #[getter]
    fn values(&self) -> Vec<f64> {
        self.inner.parameters.iter().map(|p| p.value).collect()
    }

    /// Symmetric Hesse uncertainties (`None` where singular or unavailable) of each free parameter.
    #[getter]
    fn errors(&self) -> Vec<Option<f64>> {
        self.inner.parameters.iter().map(|p| p.error).collect()
    }

    /// Free parameters that ended held at a bound.
    #[getter]
    fn at_bound(&self) -> Vec<String> {
        self.inner
            .parameters
            .iter()
            .filter(|p| p.at_bound)
            .map(|p| p.name.clone())
            .collect()
    }

    /// Diagnostic warnings emitted at the minimum.
    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.inner.warnings.clone()
    }

    /// Post-fit covariance matrix as a nested list (`n x n`), or `None` when omitted or singular.
    #[getter]
    fn covariance(&self) -> Option<Vec<Vec<f64>>> {
        self.inner.covariance.clone()
    }

    /// Hessian computation method used for the reported covariance (`"FdStraddle"` or `"Exact"`).
    #[getter]
    fn hessian_method(&self) -> &'static str {
        match self.inner.hessian_method {
            HessianMethod::FdStraddle => "FdStraddle",
            HessianMethod::Exact => "Exact",
            _ => "FdStraddle",
        }
    }

    /// Non-smooth likelihood kink and active boundary sites detected within the FD step (`1e-5`)
    /// at the fit optimum.
    #[getter]
    fn kink_sites<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let json_str = to_json_pretty(&self.inner.kink_sites).map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    /// Deterministic run provenance dictionary.
    #[getter]
    fn provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let json_str = to_json_pretty(&self.inner.provenance).map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    /// Convert this fit result into a plain Python dictionary matching the unified `api_fit` schema.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let json_str = to_json_pretty(&self.inner).map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    /// Format a human-readable parameter table (optionally limited to the `top` largest shifts).
    #[pyo3(signature = (*, top = None))]
    fn table(&self, top: Option<usize>) -> String {
        self.inner.table(top)
    }

    /// Render a standalone, zero-CDN offline HTML5 correlation & covariance heatmap viewer.
    #[pyo3(signature = (*, title = "Post-Fit Covariance"))]
    fn covariance_html(&self, title: &str) -> String {
        self.inner.covariance_html(title)
    }

    fn __repr__(&self) -> String {
        let edm_str = match self.inner.edm {
            Some(e) => format!("{e:.3e}"),
            None => "None".to_string(),
        };
        format!(
            "FitResult(converged={}, nll={:.6}, edm={}, n_params={})",
            self.inner.converged,
            self.inner.nll,
            edm_str,
            self.inner.parameters.len()
        )
    }
}

// ============================================================================
// PyModel
// ============================================================================

/// A CMS Combine datacard and compiled statistical likelihood model.
#[pyclass(name = "Model", module = "hep_combine")]
#[derive(Clone)]
pub struct PyModel {
    inner: BinnedModel,
}

#[pymethods]
impl PyModel {
    /// Load a CMS Combine datacard from `path` (expanding ROOT shapes when needed with `$MASS = mass`
    /// and hashing both the datacard and all opened ROOT shape files for provenance).
    #[classmethod]
    #[pyo3(signature = (path, *, mass = "120"))]
    fn load(_cls: &Bound<'_, PyType>, py: Python<'_>, path: &str, mass: &str) -> PyResult<Self> {
        let path_owned = path.to_string();
        let mass_owned = mass.to_string();
        let inner = py
            .detach(move || rust_load_binned(&path_owned, &mass_owned))
            .map_err(combine_err_to_py)?;
        Ok(Self { inner })
    }

    /// Parse an in-memory CMS Combine datacard string and build its counting likelihood model.
    #[classmethod]
    #[pyo3(signature = (text, *, name = "card.txt"))]
    fn from_text(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        text: &str,
        name: &str,
    ) -> PyResult<Self> {
        let text_owned = text.to_string();
        let name_owned = name.to_string();
        let inner = py
            .detach(move || BinnedModel::from_text(&name_owned, &text_owned))
            .map_err(combine_err_to_py)?;
        Ok(Self { inner })
    }

    /// Load a binned HistFactory HS3 `v0.2` JSON file from `path` with SHA-256 provenance.
    #[classmethod]
    #[pyo3(signature = (path))]
    fn load_hs3(_cls: &Bound<'_, PyType>, py: Python<'_>, path: &str) -> PyResult<Self> {
        let path_owned = path.to_string();
        let inner = py
            .detach(move || rust_load_binned_hs3(&path_owned))
            .map_err(combine_err_to_py)?;
        Ok(Self { inner })
    }

    /// Parse an in-memory binned HistFactory HS3 `v0.2` JSON string into a `Model`.
    #[classmethod]
    #[pyo3(signature = (json_str))]
    fn from_hs3_json(_cls: &Bound<'_, PyType>, py: Python<'_>, json_str: &str) -> PyResult<Self> {
        let owned = json_str.to_string();
        let inner = py
            .detach(move || rust_load_binned_hs3_json(&owned))
            .map_err(combine_err_to_py)?;
        Ok(Self { inner })
    }

    /// Run a maximum-likelihood fit via `hep_combine::api::fit` on the held model.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, fixed = None, r_min = None, r_max = None, starts = 0, seed = 1, include_covariance = true))]
    fn fit(
        &self,
        py: Python<'_>,
        fixed: Option<HashMap<String, f64>>,
        r_min: Option<f64>,
        r_max: Option<f64>,
        starts: usize,
        seed: u64,
        include_covariance: bool,
    ) -> PyResult<PyFitResult> {
        let mut opts = FitOptions::default()
            .with_fixed_map(parse_fixed_btree(fixed)?)
            .with_starts(starts)
            .with_seed(seed)
            .with_include_covariance(include_covariance);
        if let Some(lo) = r_min {
            opts = opts.with_r_min(lo);
        }
        if let Some(hi) = r_max {
            opts = opts.with_r_max(hi);
        }
        let bm = &self.inner;
        let summary = py
            .detach(move || rust_api_fit(bm, &opts))
            .map_err(combine_err_to_py)?;
        Ok(PyFitResult { inner: summary })
    }

    /// Compute asymptotic upper limits (`AsymptoticLimits`) via `hep_combine::api::asymptotic_limits`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, cl = 0.95, qtilde = true, rule = "CLs", blind = false, expected_only = false, observed_only = false, signal_for_expected = 0.0, r_min = None))]
    fn limits<'py>(
        &self,
        py: Python<'py>,
        cl: f64,
        qtilde: bool,
        rule: &str,
        blind: bool,
        expected_only: bool,
        observed_only: bool,
        signal_for_expected: f64,
        r_min: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let parsed_rule = ApiLimitRule::parse(rule).map_err(combine_err_to_py)?;
        let mut cfg = LimitsConfig::default()
            .with_cl(cl)
            .with_blind(blind)
            .with_qtilde(qtilde)
            .with_rule(parsed_rule)
            .with_signal_for_expected(signal_for_expected)
            .with_expected_only(expected_only)
            .with_observed_only(observed_only);
        if let Some(lo) = r_min {
            cfg = cfg.with_r_min(lo);
        }
        let bm = &self.inner;
        let json_str = py
            .detach(move || {
                let summary = rust_api_limits(bm, &cfg)?;
                to_json_pretty(&summary)
            })
            .map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    /// Compute profile-likelihood discovery significance via `hep_combine::api::significance`.
    #[pyo3(signature = (*, expected = false, expect_signal = 1.0, uncapped = false, null_signal = 0.0, r_min = None))]
    fn significance<'py>(
        &self,
        py: Python<'py>,
        expected: bool,
        expect_signal: f64,
        uncapped: bool,
        null_signal: f64,
        r_min: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut cfg = SignificanceConfig::default()
            .with_expected(expected)
            .with_expect_signal(expect_signal)
            .with_uncapped(uncapped)
            .with_null_signal(null_signal);
        if let Some(lo) = r_min {
            cfg = cfg.with_r_min(lo);
        }
        let bm = &self.inner;
        let json_str = py
            .detach(move || {
                let summary = rust_api_significance(bm, &cfg)?;
                to_json_pretty(&summary)
            })
            .map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    /// Run `FitDiagnostics` (pre/post-fit yields, pulls, intervals, and saturated chi2) via
    /// `hep_combine::api::diagnostics`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, toys = 0, seed = 1, skip_sb = false, robust_hesse = false, do95 = false, init_from_bonly = false, r_min = None))]
    fn diagnostics<'py>(
        &self,
        py: Python<'py>,
        toys: usize,
        seed: u64,
        skip_sb: bool,
        robust_hesse: bool,
        do95: bool,
        init_from_bonly: bool,
        r_min: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut cfg = DiagnosticsConfig::default()
            .with_toys(toys)
            .with_seed(seed)
            .with_skip_sb(skip_sb)
            .with_robust_hesse(robust_hesse)
            .with_do95(do95)
            .with_init_from_bonly(init_from_bonly);
        if let Some(lo) = r_min {
            cfg = cfg.with_r_min(lo);
        }
        let bm = &self.inner;
        let json_str = py
            .detach(move || {
                let summary = rust_api_diagnostics(bm, &cfg)?;
                to_json_pretty(&summary)
            })
            .map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    /// Compute exact profile-likelihood nuisance impacts via `hep_combine::api::impacts`.
    #[pyo3(signature = (*, poi = None, r_min = 0.0, nuisances = None, expect_signal = None))]
    fn impacts<'py>(
        &self,
        py: Python<'py>,
        poi: Option<String>,
        r_min: f64,
        nuisances: Option<Vec<String>>,
        expect_signal: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut cfg = ImpactsConfig::default().with_r_min(r_min);
        if let Some(p) = poi {
            cfg = cfg.with_poi(p);
        }
        if let Some(ns) = nuisances {
            cfg = cfg.with_nuisances(ns);
        }
        if let Some(es) = expect_signal {
            cfg = cfg.with_expect_signal(es);
        }
        let bm = &self.inner;
        let json_str = py
            .detach(move || {
                let summary = rust_api_impacts(bm, &cfg)?;
                to_json_pretty(&summary)
            })
            .map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    /// Run a shared-background multi-signal hypothesis grid scan on this loaded model.
    ///
    /// `points` may be a Python `list[dict]`, a `dict` with `"points"`, a JSON string, or a path
    /// to a JSON file containing signal point specifications.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        points,
        *,
        compute_limits = true,
        compute_significance = true,
        blind = false,
        r_min = None,
        r_max = None,
        cl = 0.95,
        qtilde = true,
        rule = "CLs",
        expect_signal = 1.0,
        uncapped = false,
        parallel = true
    ))]
    fn signal_grid<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<'py, PyAny>,
        compute_limits: bool,
        compute_significance: bool,
        blind: bool,
        r_min: Option<f64>,
        r_max: Option<f64>,
        cl: f64,
        qtilde: bool,
        rule: &str,
        expect_signal: f64,
        uncapped: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let specs = parse_py_signal_points(py, points)?;
        let opts = build_signal_grid_options(
            compute_limits,
            compute_significance,
            blind,
            r_min,
            r_max,
            cl,
            qtilde,
            rule,
            expect_signal,
            uncapped,
            parallel,
        )?;
        let bm = &self.inner;
        let json_str = py
            .detach(move || -> Result<String, CombineError> {
                let summary = rust_api_signal_grid(bm, &specs, &opts)?;
                to_json_pretty(&summary)
            })
            .map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    /// Compute a 1D profiled `2 * Delta NLL` scan on `poi` (default: primary POI), releasing the GIL.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, poi = None, points = 25, r_min = None, r_max = None, align_edges = true, fast_scan = false))]
    fn profile_scan<'py>(
        &self,
        py: Python<'py>,
        poi: Option<String>,
        points: usize,
        r_min: Option<f64>,
        r_max: Option<f64>,
        align_edges: bool,
        fast_scan: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut cfg = ScanConfig::default()
            .with_points(points)
            .with_align_edges(align_edges)
            .with_fast_scan(fast_scan);
        if let Some(p) = poi {
            cfg = cfg.with_poi(p);
        }
        if let Some(lo) = r_min {
            cfg = cfg.with_r_min(lo);
        }
        if let Some(hi) = r_max {
            cfg = cfg.with_r_max(hi);
        }
        let bm = &self.inner;
        let json_str = py
            .detach(move || {
                let summary = rust_api_profile_scan(bm, &cfg)?;
                to_json_pretty(&summary)
            })
            .map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    /// Compute toy-calibrated Goodness-of-Fit (`saturated`, `KS`, or `AD`) via
    /// `hep_combine::api::goodness_of_fit`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, algorithm = "saturated", toys = 100, seed = 1, toy_mode = "frequentist", fixed_r = None, mass = 120.0))]
    fn goodness_of_fit<'py>(
        &self,
        py: Python<'py>,
        algorithm: &str,
        toys: usize,
        seed: u64,
        toy_mode: &str,
        fixed_r: Option<f64>,
        mass: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let parsed_algo = ApiGofAlgorithm::parse(algorithm).map_err(combine_err_to_py)?;
        let parsed_mode = ApiToyMode::parse(toy_mode).map_err(combine_err_to_py)?;
        let mut cfg = GofConfig::default()
            .with_algorithm(parsed_algo)
            .with_toys(toys)
            .with_seed(seed)
            .with_toy_mode(parsed_mode)
            .with_mass(mass);
        if let Some(r) = fixed_r {
            cfg = cfg.with_fixed_r(r);
        }
        let bm = &self.inner;
        let json_str = py
            .detach(move || {
                let summary = rust_api_goodness_of_fit(bm, &cfg)?;
                to_json_pretty(&summary)
            })
            .map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    /// Compute toy-based `HybridNew` upper limits via `hep_combine::api::hybrid_limits`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, test_stat = "lhc", toy_mode = "frequentist", rule = "CLs", cl = 0.95, toys_per_point = 200, seed = 123456, r_abs_acc = 0.0, r_rel_acc = 0.05, cls_acc = 0.005, expected_quantiles = None, r_min = 0.0, r_max = 20.0, max_iters = 30))]
    fn hybrid_limits<'py>(
        &self,
        py: Python<'py>,
        test_stat: &str,
        toy_mode: &str,
        rule: &str,
        cl: f64,
        toys_per_point: usize,
        seed: u64,
        r_abs_acc: f64,
        r_rel_acc: f64,
        cls_acc: f64,
        expected_quantiles: Option<Vec<f64>>,
        r_min: f64,
        r_max: f64,
        max_iters: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let parsed_ts = ApiTestStat::parse(test_stat).map_err(combine_err_to_py)?;
        let parsed_mode = ApiToyMode::parse(toy_mode).map_err(combine_err_to_py)?;
        let parsed_rule = ApiLimitRule::parse(rule).map_err(combine_err_to_py)?;
        let cfg = HybridConfig::default()
            .with_test_stat(parsed_ts)
            .with_toy_mode(parsed_mode)
            .with_rule(parsed_rule)
            .with_cl(cl)
            .with_toys_per_point(toys_per_point)
            .with_seed(seed)
            .with_r_abs_acc(r_abs_acc)
            .with_r_rel_acc(r_rel_acc)
            .with_cls_acc(cls_acc)
            .with_expected_quantiles(expected_quantiles.unwrap_or_default())
            .with_r_min(r_min)
            .with_r_max(r_max)
            .with_max_iters(max_iters);
        let bm = &self.inner;
        let json_str = py
            .detach(move || {
                let summary = rust_api_hybrid_limits(bm, &cfg)?;
                to_json_pretty(&summary)
            })
            .map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    /// Export this binned model to schema-valid ATLAS/HEPData `pyhf` `v1.0.0` JSON.
    fn export_pyhf(&self, py: Python<'_>) -> PyResult<String> {
        let bm = &self.inner;
        py.detach(move || rust_api_export_pyhf(bm))
            .map_err(combine_err_to_py)
    }

    /// Export this binned model to HS3 `v0.2` JSON (`"portable_exact"` default, `"compact_approx"`,
    /// or `"legacy_inline"`).
    #[pyo3(signature = (*, name = "model", profile = "portable_exact"))]
    fn export_hs3(&self, py: Python<'_>, name: &str, profile: &str) -> PyResult<String> {
        let prof = parse_hs3_profile(profile)?;
        let name_owned = name.to_string();
        let bm = &self.inner;
        let out = py
            .detach(move || rust_api_export_hs3_with_profile(bm, &name_owned, prof))
            .map_err(combine_err_to_py)?;
        Ok(out.json)
    }

    /// Export this binned model to HS3 `v0.2` JSON and return `(json_str, warnings)`.
    #[pyo3(signature = (*, name = "model", profile = "portable_exact"))]
    fn export_hs3_with_warnings(
        &self,
        py: Python<'_>,
        name: &str,
        profile: &str,
    ) -> PyResult<(String, Vec<String>)> {
        let prof = parse_hs3_profile(profile)?;
        let name_owned = name.to_string();
        let bm = &self.inner;
        let out = py
            .detach(move || rust_api_export_hs3_with_profile(bm, &name_owned, prof))
            .map_err(combine_err_to_py)?;
        Ok((out.json, out.warnings))
    }

    /// Report non-smooth likelihood kink and active boundary sites within `tol` of `params`.
    ///
    /// `params` may be `None` (uses `model.initial`), a `{name: value}` mapping overlaying
    /// `model.initial`, or a full sequence matching `model.names`.
    #[pyo3(signature = (params = None, *, tol = 1e-5))]
    fn kink_report<'py>(
        &self,
        py: Python<'py>,
        params: Option<&Bound<'py, PyAny>>,
        tol: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        if !tol.is_finite() || tol < 0.0 {
            return Err(PyValueError::new_err(format!(
                "tol must be finite and >= 0, got {tol}"
            )));
        }
        let model = self.inner.inner();
        let p_vec: Vec<f64> = match params {
            None => model.initial.clone(),
            Some(obj) => {
                if let Ok(map) = obj.extract::<HashMap<String, f64>>() {
                    let mut p = model.initial.clone();
                    for (name, val) in map {
                        if !val.is_finite() {
                            return Err(PyValueError::new_err(format!(
                                "parameter '{name}' must be finite, got {val}"
                            )));
                        }
                        let idx = model.index(&name).ok_or_else(|| {
                            PyValueError::new_err(format!("unknown parameter '{name}'"))
                        })?;
                        p[idx] = val;
                    }
                    p
                } else {
                    let seq: Vec<f64> = obj.extract().map_err(|_| {
                        PyValueError::new_err(
                            "params must be None, a mapping of {name: float}, or a sequence of floats",
                        )
                    })?;
                    if seq.len() != model.names.len() {
                        return Err(PyValueError::new_err(format!(
                            "params length {} does not match model parameter count {}",
                            seq.len(),
                            model.names.len()
                        )));
                    }
                    if let Some((i, &v)) = seq.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                        return Err(PyValueError::new_err(format!(
                            "params[{i}] ('{}') must be finite, got {v}",
                            model.names[i]
                        )));
                    }
                    seq
                }
            }
        };
        let sites = py.detach(move || model.kink_report(&p_vec, tol));
        let json_str = to_json_pretty(&sites).map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    /// Compute 1D profile-likelihood 68% (and optional 95%) intervals (`MultiDimFit --algo singles`).
    #[pyo3(signature = (*, pois = None, do_95 = false, float_other_pois = false))]
    fn multidim_singles<'py>(
        &self,
        py: Python<'py>,
        pois: Option<Vec<String>>,
        do_95: bool,
        float_other_pois: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let opts = MultiDimOptions::default()
            .with_algo(MultiDimAlgo::Singles)
            .with_parameters(pois.unwrap_or_default())
            .with_do_95(do_95)
            .with_float_other_pois(float_other_pois);
        let model = self.inner.inner();
        let res = py
            .detach(move || multi_dim_fit_typed(model, &opts, &::hep_combine::quiet))
            .map_err(|e| combine_err_to_py(CombineError::from(e)))?;

        let d = PyDict::new(py);
        d.set_item("poi_names", res.poi_names.clone())?;
        let best_vals: Vec<Option<f64>> = res
            .best_poi_values
            .iter()
            .copied()
            .map(finite_opt)
            .collect();
        d.set_item("best_poi_values", best_vals)?;
        d.set_item("best_nll", finite_opt(res.best_nll))?;
        d.set_item("converged", res.best_fit.converged)?;

        let ivs = PyList::empty(py);
        for iv in &res.singles_intervals {
            let entry = PyDict::new(py);
            entry.set_item("name", &iv.name)?;
            entry.set_item("best", finite_opt(iv.best))?;
            entry.set_item("lo_68", finite_opt(iv.lo_68))?;
            entry.set_item("hi_68", finite_opt(iv.hi_68))?;
            entry.set_item("err_lo_68", finite_opt(iv.err_lo_68))?;
            entry.set_item("err_hi_68", finite_opt(iv.err_hi_68))?;
            entry.set_item("hesse_err", finite_opt(iv.hesse_err))?;
            let iv95 = iv
                .interval_95
                .and_then(|(lo, hi)| (lo.is_finite() && hi.is_finite()).then_some((lo, hi)));
            entry.set_item("interval_95", iv95)?;
            entry.set_item("hit_lo_bound", iv.hit_lo_bound)?;
            entry.set_item("hit_hi_bound", iv.hit_hi_bound)?;
            ivs.append(entry)?;
        }
        d.set_item("intervals", ivs)?;
        let prov_json = to_json_pretty(&self.inner.provenance_for("multidim_singles"))
            .map_err(combine_err_to_py)?;
        d.set_item("provenance", json_str_to_py(py, &prov_json)?)?;
        Ok(d)
    }

    /// Multi-line human-readable datacard and model summary.
    fn summary(&self) -> String {
        self.inner.summary()
    }

    /// All model parameter names.
    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.parameter_names().to_vec()
    }

    /// Active Parameter of Interest (POI) names.
    #[getter]
    fn pois(&self) -> Vec<String> {
        self.inner.pois()
    }

    /// Channel/bin names in model order.
    #[getter]
    fn bins(&self) -> Vec<String> {
        self.inner.bins().to_vec()
    }

    /// SHA-256 provenance digest of the source datacard bytes, when available.
    #[getter]
    fn sha256(&self) -> Option<String> {
        self.inner.source_sha256().map(String::from)
    }

    /// Digests of all external ROOT shape files opened when loading this model (`CLI-15`).
    #[getter]
    fn shape_files<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for d in self.inner.shape_files() {
            let entry = PyDict::new(py);
            entry.set_item("path", &d.path)?;
            entry.set_item("sha256", &d.sha256)?;
            list.append(entry)?;
        }
        Ok(list)
    }

    /// Render a standalone, zero-CDN offline HTML5 datacard inspector for this model.
    #[pyo3(signature = (*, title = "Datacard Inspector"))]
    fn datacard_html(&self, title: &str) -> String {
        render_datacard_viewer_html(self.inner.card(), Some(self.inner.inner()), title)
    }

    /// Export the datacard as a tidy one-row-per-`(channel, process)` CSV string.
    fn to_csv(&self) -> String {
        card_to_csv(self.inner.card())
    }

    /// Export the datacard as a tidy JSON array of `(channel, process)` records.
    fn to_records_json(&self) -> String {
        card_to_records_json(self.inner.card())
    }

    /// Prune small `lnN` uncertainties and optional zero-rate backgrounds while preserving all
    /// shape templates, `autoMCStats` MC errors, and recomputing the datacard SHA-256 (`CLI-08`).
    #[pyo3(signature = (*, min_lnn_effect = 0.005, drop_empty_systematics = true, drop_zero_rate_backgrounds = false, min_rate = 0.0))]
    fn prune(
        &self,
        py: Python<'_>,
        min_lnn_effect: f64,
        drop_empty_systematics: bool,
        drop_zero_rate_backgrounds: bool,
        min_rate: f64,
    ) -> PyResult<(Self, String)> {
        if !min_lnn_effect.is_finite() || min_lnn_effect < 0.0 {
            return Err(PyValueError::new_err(format!(
                "min_lnn_effect must be finite and >= 0, got {min_lnn_effect}"
            )));
        }
        if !min_rate.is_finite() {
            return Err(PyValueError::new_err(format!(
                "min_rate must be finite, got {min_rate}"
            )));
        }
        let opts = PruneOptions::default()
            .with_min_lnn_effect(min_lnn_effect)
            .with_drop_empty_systematics(drop_empty_systematics)
            .with_drop_zero_rate_backgrounds(drop_zero_rate_backgrounds)
            .with_min_rate(min_rate);
        let bm = &self.inner;
        let (pruned_binned, summary) = py
            .detach(move || -> Result<(BinnedModel, String), CombineError> {
                let (pruned, report) = bm.prune(&opts)?;
                Ok((pruned, report.summary()))
            })
            .map_err(combine_err_to_py)?;
        Ok((
            Self {
                inner: pruned_binned,
            },
            summary,
        ))
    }

    /// Compute exact implicit-differentiation gradients `d(expected significance)/d(yield)` on
    /// the Asimov dataset at `r = expect_signal` (`Wave 5 R&D`).
    #[pyo3(signature = (*, expect_signal = 1.0))]
    fn expected_significance_gradient<'py>(
        &self,
        py: Python<'py>,
        expect_signal: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let bm = &self.inner;
        let json_str = py
            .detach(move || -> Result<String, CombineError> {
                let sens = rust_api_expected_significance_gradient(bm, expect_signal)?;
                Ok(sens.to_json().to_string())
            })
            .map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    /// Compute exact implicit-differentiation gradients `d(poi_hat)/d(n_obs)` and
    /// `d(poi_hat)/d(rate)` via a single adjoint solve with the exact Hessian (`Wave 5 R&D`).
    #[pyo3(signature = (*, poi_name = None))]
    fn fit_poi_gradient<'py>(
        &self,
        py: Python<'py>,
        poi_name: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let bm = &self.inner;
        let json_str = py
            .detach(move || -> Result<String, CombineError> {
                let sens = rust_api_fit_poi_gradient(bm, poi_name.as_deref())?;
                Ok(sens.to_json().to_string())
            })
            .map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    /// Assess whether asymptotic Wilks/Wald approximations are reliable for this model,
    /// optionally running a small adaptive toy calibration check (`Wave 5 R&D`).
    #[pyo3(signature = (*, toy_check_count = None, always_run_toy_check = false, seed = 42))]
    fn asymptotic_validity<'py>(
        &self,
        py: Python<'py>,
        toy_check_count: Option<usize>,
        always_run_toy_check: bool,
        seed: u64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let opts = AsymptoticValidityOptions::default()
            .with_toy_check_count(toy_check_count)
            .with_always_run_toy_check(always_run_toy_check)
            .with_toy_seed(seed);
        let bm = &self.inner;
        let json_str = py
            .detach(move || -> Result<String, CombineError> {
                let score = rust_api_asymptotic_validity(bm, &opts)?;
                Ok(score.to_json().to_string())
            })
            .map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    fn __repr__(&self) -> String {
        format!(
            "Model(path={:?}, bins={}, params={}, pois={:?})",
            self.inner.card().path,
            self.inner.n_bins(),
            self.inner.n_parameters(),
            self.inner.pois(),
        )
    }
}

// ============================================================================
// PyWorkspace
// ============================================================================

/// A parametric / `RooMultiPdf` statistical workspace loaded from binary ROOT `.root`,
/// declarative `.toml`/`.json`, or HS3 `v0.2` `.hs3` JSON, backed by [`WorkspaceModel`].
#[pyclass(name = "Workspace", module = "hep_combine")]
#[derive(Clone)]
pub struct PyWorkspace {
    inner: WorkspaceModel,
}

impl PyWorkspace {
    fn resolve_workspace(
        &self,
        pdf_name: Option<String>,
        data_name: Option<String>,
        pois: Option<Vec<String>>,
        mass: Option<f64>,
        apply_snapshot: Option<String>,
    ) -> Result<WorkspaceModel, CombineError> {
        let has_override = pdf_name.is_some()
            || data_name.is_some()
            || pois.is_some()
            || mass.is_some()
            || apply_snapshot.is_some();
        if !has_override {
            return Ok(self.inner.clone());
        }
        let opts = build_workspace_load_options(
            None,
            pdf_name,
            data_name,
            pois,
            mass,
            apply_snapshot,
            false,
        );
        self.inner.recompile(&opts)
    }
}

#[pymethods]
impl PyWorkspace {
    /// Load and compile any supported workspace file (`.root` `RooWorkspace`, `.toml`, `.json`,
    /// or HS3 `.hs3`), storing its SHA-256 provenance digest and honoring `apply_snapshot`.
    #[classmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (path, *, ws_name = None, pdf_name = None, data_name = None, pois = None, mass = None, apply_snapshot = None, strict = false))]
    fn load_workspace(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        path: &str,
        ws_name: Option<String>,
        pdf_name: Option<String>,
        data_name: Option<String>,
        pois: Option<Vec<String>>,
        mass: Option<f64>,
        apply_snapshot: Option<String>,
        strict: bool,
    ) -> PyResult<Self> {
        let path_owned = path.to_string();
        let opts = build_workspace_load_options(
            ws_name,
            pdf_name,
            data_name,
            pois,
            mass,
            apply_snapshot,
            strict,
        );
        let inner = py
            .detach(move || rust_load_workspace(&path_owned, &opts))
            .map_err(combine_err_to_py)?;
        Ok(Self { inner })
    }

    /// Parse and compile an in-memory declarative TOML workspace string.
    #[classmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (text, *, pdf_name = None, data_name = None, pois = None, mass = None, apply_snapshot = None, strict = false))]
    fn from_toml(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        text: &str,
        pdf_name: Option<String>,
        data_name: Option<String>,
        pois: Option<Vec<String>>,
        mass: Option<f64>,
        apply_snapshot: Option<String>,
        strict: bool,
    ) -> PyResult<Self> {
        let text_owned = text.to_string();
        let opts = build_workspace_load_options(
            None,
            pdf_name,
            data_name,
            pois,
            mass,
            apply_snapshot,
            strict,
        );
        let inner = py
            .detach(move || WorkspaceModel::from_toml(&text_owned, &opts))
            .map_err(combine_err_to_py)?;
        Ok(Self { inner })
    }

    /// Workspace name decoded from the input file.
    #[getter]
    fn name(&self) -> String {
        self.inner.name().to_string()
    }

    /// SHA-256 provenance digest of the source workspace bytes, when available.
    #[getter]
    fn sha256(&self) -> Option<String> {
        self.inner.source_sha256().map(String::from)
    }

    /// All compiled parameter names.
    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.parameter_names().to_vec()
    }

    /// Active POI names in the compiled workspace.
    #[getter]
    fn pois(&self) -> Vec<String> {
        self.inner.pois()
    }

    /// Whether this workspace contains one or more `RooMultiPdf` discrete slots.
    #[getter]
    fn has_multipdf(&self) -> bool {
        self.inner.has_multipdf()
    }

    /// Number of `RooMultiPdf` discrete slots in this workspace.
    #[getter]
    fn n_discrete_slots(&self) -> usize {
        self.inner.n_discrete_slots()
    }

    /// Non-fatal compilation warnings recorded when compiling this workspace.
    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.inner.warnings().to_vec()
    }

    /// Return a human-readable structural summary of variables, PDFs, datasets, and ModelConfigs.
    fn summarize(&self) -> String {
        self.inner.summarize()
    }

    /// Export this workspace as HS3 `v0.2` JSON.
    ///
    /// With `profile=None` (default), emits lossless HS3 `v0.2` JSON (supporting `RooMultiPdf`
    /// round-trips). Passing `profile="portable_exact"` or `"compact_approx"` enforces strict
    /// `pyhs3`/ROOT portability (raising `NotImplementedError` on `RooMultiPdf` discrete slots).
    #[pyo3(signature = (*, profile = None))]
    fn export_hs3_json(&self, py: Python<'_>, profile: Option<&str>) -> PyResult<String> {
        let graph = self.inner.graph();
        match profile {
            None => py
                .detach(move || export_hs3_json_typed(graph))
                .map_err(|e| combine_err_to_py(CombineError::from(e))),
            Some(p) => {
                let prof = parse_hs3_profile(p)?;
                py.detach(move || export_workspace_to_hs3_json_with_profile(graph, prof))
                    .map_err(|msg| {
                        if msg.contains("RooMultiPdf") || msg.contains("no normative HS3") {
                            PyNotImplementedError::new_err(msg)
                        } else {
                            PyValueError::new_err(msg)
                        }
                    })
            }
        }
    }

    /// Run a maximum-likelihood fit via `hep_combine::api::fit` (automatically using discrete
    /// profiling when `has_multipdf` is true).
    #[pyo3(signature = (*, fixed = None, r_min = None, r_max = None, include_covariance = true))]
    fn fit(
        &self,
        py: Python<'_>,
        fixed: Option<HashMap<String, f64>>,
        r_min: Option<f64>,
        r_max: Option<f64>,
        include_covariance: bool,
    ) -> PyResult<PyFitResult> {
        let mut opts = FitOptions::default()
            .with_fixed_map(parse_fixed_btree(fixed)?)
            .with_include_covariance(include_covariance);
        if let Some(lo) = r_min {
            opts = opts.with_r_min(lo);
        }
        if let Some(hi) = r_max {
            opts = opts.with_r_max(hi);
        }
        let ws = &self.inner;
        let summary = py
            .detach(move || rust_api_fit(ws, &opts))
            .map_err(combine_err_to_py)?;
        Ok(PyFitResult { inner: summary })
    }

    /// Run an unbinned/binned/hybrid parametric (or `RooMultiPdf` discrete-profiled) fit via
    /// `hep_combine::api::fit`, honoring optional compilation overrides and `apply_snapshot`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, fixed = None, pdf_name = None, data_name = None, pois = None, mass = None, apply_snapshot = None, r_min = None, r_max = None, include_covariance = true))]
    fn parametric_fit(
        &self,
        py: Python<'_>,
        fixed: Option<HashMap<String, f64>>,
        pdf_name: Option<String>,
        data_name: Option<String>,
        pois: Option<Vec<String>>,
        mass: Option<f64>,
        apply_snapshot: Option<String>,
        r_min: Option<f64>,
        r_max: Option<f64>,
        include_covariance: bool,
    ) -> PyResult<PyFitResult> {
        let mut fit_opts = FitOptions::default()
            .with_fixed_map(parse_fixed_btree(fixed)?)
            .with_include_covariance(include_covariance);
        if let Some(lo) = r_min {
            fit_opts = fit_opts.with_r_min(lo);
        }
        if let Some(hi) = r_max {
            fit_opts = fit_opts.with_r_max(hi);
        }
        let summary = py
            .detach(move || -> Result<FitSummary, CombineError> {
                let ws = self.resolve_workspace(pdf_name, data_name, pois, mass, apply_snapshot)?;
                rust_api_fit(&ws, &fit_opts)
            })
            .map_err(combine_err_to_py)?;
        Ok(PyFitResult { inner: summary })
    }

    /// Compute asymptotic upper limits via `hep_combine::api::asymptotic_limits`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, cl = 0.95, qtilde = true, rule = "CLs", blind = false, expected_only = false, observed_only = false, signal_for_expected = 0.0, r_min = None))]
    fn limits<'py>(
        &self,
        py: Python<'py>,
        cl: f64,
        qtilde: bool,
        rule: &str,
        blind: bool,
        expected_only: bool,
        observed_only: bool,
        signal_for_expected: f64,
        r_min: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let parsed_rule = ApiLimitRule::parse(rule).map_err(combine_err_to_py)?;
        let mut cfg = LimitsConfig::default()
            .with_cl(cl)
            .with_blind(blind)
            .with_qtilde(qtilde)
            .with_rule(parsed_rule)
            .with_signal_for_expected(signal_for_expected)
            .with_expected_only(expected_only)
            .with_observed_only(observed_only);
        if let Some(lo) = r_min {
            cfg = cfg.with_r_min(lo);
        }
        let ws = &self.inner;
        let json_str = py
            .detach(move || {
                let summary = rust_api_limits(ws, &cfg)?;
                to_json_pretty(&summary)
            })
            .map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    /// Compute profile-likelihood discovery significance via `hep_combine::api::significance`.
    #[pyo3(signature = (*, expected = false, expect_signal = 1.0, uncapped = false, null_signal = 0.0, r_min = None))]
    fn significance<'py>(
        &self,
        py: Python<'py>,
        expected: bool,
        expect_signal: f64,
        uncapped: bool,
        null_signal: f64,
        r_min: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut cfg = SignificanceConfig::default()
            .with_expected(expected)
            .with_expect_signal(expect_signal)
            .with_uncapped(uncapped)
            .with_null_signal(null_signal);
        if let Some(lo) = r_min {
            cfg = cfg.with_r_min(lo);
        }
        let ws = &self.inner;
        let json_str = py
            .detach(move || {
                let summary = rust_api_significance(ws, &cfg)?;
                to_json_pretty(&summary)
            })
            .map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    /// Compute a 1D profiled `2 * Delta NLL` scan via `hep_combine::api::profile_scan`
    /// (automatically using discrete profiling when `has_multipdf` is true).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, poi = None, points = 25, r_min = None, r_max = None, align_edges = true, fast_scan = false))]
    fn profile_scan<'py>(
        &self,
        py: Python<'py>,
        poi: Option<String>,
        points: usize,
        r_min: Option<f64>,
        r_max: Option<f64>,
        align_edges: bool,
        fast_scan: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut cfg = ScanConfig::default()
            .with_points(points)
            .with_align_edges(align_edges)
            .with_fast_scan(fast_scan);
        if let Some(p) = poi {
            cfg = cfg.with_poi(p);
        }
        if let Some(lo) = r_min {
            cfg = cfg.with_r_min(lo);
        }
        if let Some(hi) = r_max {
            cfg = cfg.with_r_max(hi);
        }
        let ws = &self.inner;
        let json_str = py
            .detach(move || {
                let summary = rust_api_profile_scan(ws, &cfg)?;
                to_json_pretty(&summary)
            })
            .map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    /// Run a 1D `RooMultiPdf` discrete-profiling envelope scan via `hep_combine::api::envelope_scan`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, poi = None, points = None, n_points = 21, min_val = None, max_val = None, fixed = None, strategy = "auto", pdf_name = None, data_name = None, mass = None, apply_snapshot = None))]
    fn envelope_scan<'py>(
        &self,
        py: Python<'py>,
        poi: Option<String>,
        points: Option<Vec<f64>>,
        n_points: usize,
        min_val: Option<f64>,
        max_val: Option<f64>,
        fixed: Option<HashMap<String, f64>>,
        strategy: &str,
        pdf_name: Option<String>,
        data_name: Option<String>,
        mass: Option<f64>,
        apply_snapshot: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let strat = ApiEnvelopeStrategy::parse(strategy).map_err(combine_err_to_py)?;
        let mut cfg = EnvelopeConfig::default()
            .with_n_points(n_points)
            .with_fixed_map(parse_fixed_btree(fixed)?)
            .with_strategy(strat);
        if let Some(p) = poi.clone() {
            cfg = cfg.with_poi(p);
        }
        if let Some(pts) = points {
            cfg = cfg.with_points(pts);
        }
        if let Some(lo) = min_val {
            cfg = cfg.with_min_val(lo);
        }
        if let Some(hi) = max_val {
            cfg = cfg.with_max_val(hi);
        }

        let recompile_pois = if pdf_name.is_some()
            || data_name.is_some()
            || mass.is_some()
            || apply_snapshot.is_some()
        {
            poi.map(|p| vec![p])
        } else {
            None
        };

        let json_str = py
            .detach(move || -> Result<String, CombineError> {
                let ws = self.resolve_workspace(
                    pdf_name,
                    data_name,
                    recompile_pois,
                    mass,
                    apply_snapshot,
                )?;
                let summary = rust_api_envelope_scan(&ws, &cfg)?;
                to_json_pretty(&summary)
            })
            .map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    /// Run a single-command discrete-profiling bias study over frequentist toys.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, n_toys = 50, injected_signals = None, fit_fixed_combos = true, seed = 42, pull_threshold = 0.14, strategy = "auto", poi = None, pdf_name = None, data_name = None, mass = None, apply_snapshot = None))]
    fn bias_study<'py>(
        &self,
        py: Python<'py>,
        n_toys: usize,
        injected_signals: Option<Vec<f64>>,
        fit_fixed_combos: bool,
        seed: u64,
        pull_threshold: f64,
        strategy: &str,
        poi: Option<String>,
        pdf_name: Option<String>,
        data_name: Option<String>,
        mass: Option<f64>,
        apply_snapshot: Option<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let strat = parse_engine_strategy(strategy)?;
        let cfg = BiasStudyConfig::default()
            .with_truth_combos(Vec::new())
            .with_fit_fixed_combos(fit_fixed_combos)
            .with_injected_signals(injected_signals.unwrap_or_else(|| vec![0.0, 1.0]))
            .with_n_toys(n_toys)
            .with_seed(seed)
            .with_strategy(strat)
            .with_pull_threshold(pull_threshold);
        let recompile_pois = poi.map(|p| vec![p]);

        let (res, prov) = py
            .detach(
                move || -> Result<
                    (
                        ::hep_combine::discrete::BiasStudyResult,
                        ::hep_combine::provenance::RunProvenance,
                    ),
                    CombineError,
                > {
                    let ws = self.resolve_workspace(
                        pdf_name,
                        data_name,
                        recompile_pois,
                        mass,
                        apply_snapshot,
                    )?;
                    if !ws.has_multipdf() {
                        return Err(CombineError::Unsupported(
                            "workspace has no RooMultiPdf discrete slots for bias_study".into(),
                        ));
                    }
                    let dm = DiscreteModel::from_compiled_typed(ws.compiled())?;
                    let bias = run_bias_study_typed(&dm, &cfg, &::hep_combine::quiet)?;
                    let prov = ws.provenance_for("bias_study").with_seed(seed);
                    Ok((bias, prov))
                },
            )
            .map_err(combine_err_to_py)?;

        let d = PyDict::new(py);
        d.set_item("poi", &res.poi)?;
        d.set_item("pull_threshold", finite_opt(res.pull_threshold))?;
        d.set_item("overall_verdict", res.overall_verdict.as_json_str())?;
        d.set_item("all_passed", res.all_passed)?;
        d.set_item("summary_table", res.summary_table())?;
        d.set_item("json", res.to_json())?;

        let cells = PyList::empty(py);
        for c in &res.cells {
            let entry = PyDict::new(py);
            entry.set_item("truth_label", &c.truth_label)?;
            entry.set_item("fit_label", &c.fit_label)?;
            entry.set_item("injected_mu", finite_opt(c.injected_mu))?;
            entry.set_item("n_converged", c.n_converged)?;
            entry.set_item("n_toys", c.n_toys)?;
            entry.set_item("n_at_poi_bound", c.n_at_poi_bound)?;
            entry.set_item("n_no_crossing", c.n_no_crossing)?;
            entry.set_item("mean_pull", finite_opt(c.mean_pull))?;
            entry.set_item("median_pull", finite_opt(c.median_pull))?;
            entry.set_item("pull_width", finite_opt(c.pull_width))?;
            entry.set_item("mean_bias_mu", finite_opt(c.mean_bias_mu))?;
            entry.set_item("coverage_68", finite_opt(c.coverage_68))?;
            entry.set_item("verdict", c.verdict.as_json_str())?;
            entry.set_item("passed", c.passed)?;
            cells.append(entry)?;
        }
        d.set_item("cells", cells)?;
        let prov_json = to_json_pretty(&prov).map_err(combine_err_to_py)?;
        d.set_item("provenance", json_str_to_py(py, &prov_json)?)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        let g = self.inner.graph();
        format!(
            "Workspace(name={:?}, vars={}, pdfs={}, datasets={})",
            g.name,
            g.variables.len(),
            g.pdfs.len(),
            g.datasets.len() + g.data_hists.len(),
        )
    }
}

// ============================================================================
// Top-Level Module Functions & `hep_combine::api` Facade Helpers
// ============================================================================

/// Load and compile any supported workspace file (`.root` `RooWorkspace`, `.toml`, `.json`,
/// or HS3 `.hs3`), storing its SHA-256 provenance digest and honoring `apply_snapshot`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (path, *, ws_name = None, pdf_name = None, data_name = None, pois = None, mass = None, apply_snapshot = None, strict = false))]
fn load_workspace(
    py: Python<'_>,
    path: &str,
    ws_name: Option<String>,
    pdf_name: Option<String>,
    data_name: Option<String>,
    pois: Option<Vec<String>>,
    mass: Option<f64>,
    apply_snapshot: Option<String>,
    strict: bool,
) -> PyResult<PyWorkspace> {
    let path_owned = path.to_string();
    let opts = build_workspace_load_options(
        ws_name,
        pdf_name,
        data_name,
        pois,
        mass,
        apply_snapshot,
        strict,
    );
    let inner = py
        .detach(move || rust_load_workspace(&path_owned, &opts))
        .map_err(combine_err_to_py)?;
    Ok(PyWorkspace { inner })
}

/// Run a maximum-likelihood fit via `hep_combine::api` and return a structured dict with provenance.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (path, *, mass = "120", fixed = None, r_min = None, r_max = None, starts = 0, seed = 1, include_covariance = true))]
fn api_fit<'py>(
    py: Python<'py>,
    path: &str,
    mass: &str,
    fixed: Option<HashMap<String, f64>>,
    r_min: Option<f64>,
    r_max: Option<f64>,
    starts: usize,
    seed: u64,
    include_covariance: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let path_owned = path.to_string();
    let mass_owned = mass.to_string();
    let mut opts = FitOptions::default()
        .with_fixed_map(parse_fixed_btree(fixed)?)
        .with_starts(starts)
        .with_seed(seed)
        .with_include_covariance(include_covariance);
    if let Some(lo) = r_min {
        opts = opts.with_r_min(lo);
    }
    if let Some(hi) = r_max {
        opts = opts.with_r_max(hi);
    }
    let json_str = py
        .detach(move || -> Result<String, CombineError> {
            let model = rust_load_binned(&path_owned, &mass_owned)?;
            let summary = rust_api_fit(&model, &opts)?;
            to_json_pretty(&summary)
        })
        .map_err(combine_err_to_py)?;
    json_str_to_py(py, &json_str)
}

/// Compute asymptotic CLs/Pmu upper limits via `hep_combine::api` and return a structured dict with provenance.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (path, *, mass = "120", cl = 0.95, qtilde = true, rule = "CLs", blind = false, expected_only = false, observed_only = false, signal_for_expected = 0.0, r_min = None))]
fn api_limits<'py>(
    py: Python<'py>,
    path: &str,
    mass: &str,
    cl: f64,
    qtilde: bool,
    rule: &str,
    blind: bool,
    expected_only: bool,
    observed_only: bool,
    signal_for_expected: f64,
    r_min: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let parsed_rule = ApiLimitRule::parse(rule).map_err(combine_err_to_py)?;
    let path_owned = path.to_string();
    let mass_owned = mass.to_string();
    let mut cfg = LimitsConfig::default()
        .with_cl(cl)
        .with_blind(blind)
        .with_qtilde(qtilde)
        .with_rule(parsed_rule)
        .with_signal_for_expected(signal_for_expected)
        .with_expected_only(expected_only)
        .with_observed_only(observed_only);
    if let Some(lo) = r_min {
        cfg = cfg.with_r_min(lo);
    }
    let json_str = py
        .detach(move || -> Result<String, CombineError> {
            let model = rust_load_binned(&path_owned, &mass_owned)?;
            let summary = rust_api_limits(&model, &cfg)?;
            to_json_pretty(&summary)
        })
        .map_err(combine_err_to_py)?;
    json_str_to_py(py, &json_str)
}

/// Compute profile-likelihood discovery significance via `hep_combine::api` and return a structured dict with provenance.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (path, *, mass = "120", expected = false, expect_signal = 1.0, uncapped = false, null_signal = 0.0, r_min = None))]
fn api_significance<'py>(
    py: Python<'py>,
    path: &str,
    mass: &str,
    expected: bool,
    expect_signal: f64,
    uncapped: bool,
    null_signal: f64,
    r_min: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let path_owned = path.to_string();
    let mass_owned = mass.to_string();
    let mut cfg = SignificanceConfig::default()
        .with_expected(expected)
        .with_expect_signal(expect_signal)
        .with_uncapped(uncapped)
        .with_null_signal(null_signal);
    if let Some(lo) = r_min {
        cfg = cfg.with_r_min(lo);
    }
    let json_str = py
        .detach(move || -> Result<String, CombineError> {
            let model = rust_load_binned(&path_owned, &mass_owned)?;
            let summary = rust_api_significance(&model, &cfg)?;
            to_json_pretty(&summary)
        })
        .map_err(combine_err_to_py)?;
    json_str_to_py(py, &json_str)
}

/// Compute the FIPS 180-4 lowercase hexadecimal SHA-256 provenance digest of the file at `path`.
#[pyfunction]
fn provenance_sha256(py: Python<'_>, path: &str) -> PyResult<String> {
    let path_owned = path.to_string();
    py.detach(move || sha256_file(&path_owned))
        .map_err(combine_err_to_py)
}

/// Automatically rebin a histogram until every bin satisfies `count >= min_yield` and
/// `sqrt(sumw2) / count <= max_rel_err` (respecting `min_bins`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (edges, counts, sumw2, *, min_yield = 0.0, max_rel_err = 0.3, min_bins = 1, direction = "high_to_low"))]
fn auto_rebin<'py>(
    py: Python<'py>,
    edges: Vec<f64>,
    counts: Vec<f64>,
    sumw2: Vec<f64>,
    min_yield: f64,
    max_rel_err: f64,
    min_bins: usize,
    direction: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let dir = parse_merge_direction(direction)?;
    let opts = AutoRebinOptions::default()
        .with_min_yield(min_yield)
        .with_max_rel_err(max_rel_err)
        .with_min_bins(min_bins)
        .with_direction(dir);
    let res = rust_auto_rebin(&edges, &counts, &sumw2, &opts).map_err(PyValueError::new_err)?;
    rebinned_to_dict(py, &res)
}

/// Apply a precomputed `merge_map` from `auto_rebin` to another histogram (e.g., signal or systematic).
#[pyfunction]
fn apply_rebin_map<'py>(
    py: Python<'py>,
    edges: Vec<f64>,
    counts: Vec<f64>,
    sumw2: Vec<f64>,
    merge_map: Vec<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let res =
        rust_apply_rebin_map(&edges, &counts, &sumw2, &merge_map).map_err(PyValueError::new_err)?;
    rebinned_to_dict(py, &res)
}

/// Run a shared-background multi-signal hypothesis grid scan against `card_path`.
///
/// `points_json_or_list` may be a Python `list[dict]`, a `dict` with `"points"`, a JSON string,
/// or a filesystem path to a signal-grid JSON file.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    card_path,
    points_json_or_list,
    *,
    mass = "120",
    compute_limits = true,
    compute_significance = true,
    blind = false,
    r_min = None,
    r_max = None,
    cl = 0.95,
    qtilde = true,
    rule = "CLs",
    expect_signal = 1.0,
    uncapped = false,
    parallel = true
))]
fn signal_grid<'py>(
    py: Python<'py>,
    card_path: &str,
    points_json_or_list: &Bound<'py, PyAny>,
    mass: &str,
    compute_limits: bool,
    compute_significance: bool,
    blind: bool,
    r_min: Option<f64>,
    r_max: Option<f64>,
    cl: f64,
    qtilde: bool,
    rule: &str,
    expect_signal: f64,
    uncapped: bool,
    parallel: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let specs = parse_py_signal_points(py, points_json_or_list)?;
    let opts = build_signal_grid_options(
        compute_limits,
        compute_significance,
        blind,
        r_min,
        r_max,
        cl,
        qtilde,
        rule,
        expect_signal,
        uncapped,
        parallel,
    )?;
    let path_owned = card_path.to_string();
    let mass_owned = mass.to_string();
    let json_str = py
        .detach(move || -> Result<String, CombineError> {
            let model = rust_load_binned(&path_owned, &mass_owned)?;
            let summary = rust_api_signal_grid(&model, &specs, &opts)?;
            to_json_pretty(&summary)
        })
        .map_err(combine_err_to_py)?;
    json_str_to_py(py, &json_str)
}

/// Compute exact `d(expected significance)/d(yield)` arrays for a datacard (`Wave 5 R&D`).
#[pyfunction]
#[pyo3(signature = (card_path, *, expect_signal = 1.0, mass = "120"))]
fn expected_significance_gradient<'py>(
    py: Python<'py>,
    card_path: &str,
    expect_signal: f64,
    mass: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let path_owned = card_path.to_string();
    let mass_owned = mass.to_string();
    let json_str = py
        .detach(move || -> Result<String, CombineError> {
            let model = rust_load_binned(&path_owned, &mass_owned)?;
            let sens = rust_api_expected_significance_gradient(&model, expect_signal)?;
            Ok(sens.to_json().to_string())
        })
        .map_err(combine_err_to_py)?;
    json_str_to_py(py, &json_str)
}

/// Assess asymptotic validity for a datacard (`Wave 5 R&D`).
#[pyfunction]
#[pyo3(signature = (card_path, *, toy_check_count = None, always_run_toy_check = false, seed = 42, mass = "120"))]
fn asymptotic_validity<'py>(
    py: Python<'py>,
    card_path: &str,
    toy_check_count: Option<usize>,
    always_run_toy_check: bool,
    seed: u64,
    mass: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let path_owned = card_path.to_string();
    let mass_owned = mass.to_string();
    let opts = AsymptoticValidityOptions::default()
        .with_toy_check_count(toy_check_count)
        .with_always_run_toy_check(always_run_toy_check)
        .with_toy_seed(seed);
    let json_str = py
        .detach(move || -> Result<String, CombineError> {
            let model = rust_load_binned(&path_owned, &mass_owned)?;
            let score = rust_api_asymptotic_validity(&model, &opts)?;
            Ok(score.to_json().to_string())
        })
        .map_err(combine_err_to_py)?;
    json_str_to_py(py, &json_str)
}

/// Load a binned HistFactory HS3 `v0.2` JSON file from `path` into a [`PyModel`].
#[pyfunction]
#[pyo3(signature = (path))]
fn load_binned_hs3(py: Python<'_>, path: &str) -> PyResult<PyModel> {
    let path_owned = path.to_string();
    let inner = py
        .detach(move || rust_load_binned_hs3(&path_owned))
        .map_err(combine_err_to_py)?;
    Ok(PyModel { inner })
}

/// Parse an in-memory binned HistFactory HS3 `v0.2` JSON string into a [`PyModel`].
#[pyfunction]
#[pyo3(signature = (json_str))]
fn load_binned_hs3_json(py: Python<'_>, json_str: &str) -> PyResult<PyModel> {
    let owned = json_str.to_string();
    let inner = py
        .detach(move || rust_load_binned_hs3_json(&owned))
        .map_err(combine_err_to_py)?;
    Ok(PyModel { inner })
}

/// Native PyO3 extension module `_hep_combine` re-exported by `hep_combine`.
#[pymodule]
fn _hep_combine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyModel>()?;
    m.add_class::<PyFitResult>()?;
    m.add_class::<PyWorkspace>()?;
    // Convenience aliases matching Rust wrapper names.
    m.add("PyModel", m.getattr("Model")?)?;
    m.add("PyFitResult", m.getattr("FitResult")?)?;
    m.add("PyWorkspace", m.getattr("Workspace")?)?;
    m.add_function(wrap_pyfunction!(load_binned_hs3, m)?)?;
    m.add_function(wrap_pyfunction!(load_binned_hs3_json, m)?)?;
    m.add_function(wrap_pyfunction!(load_workspace, m)?)?;
    m.add_function(wrap_pyfunction!(api_fit, m)?)?;
    m.add_function(wrap_pyfunction!(api_limits, m)?)?;
    m.add_function(wrap_pyfunction!(api_significance, m)?)?;
    m.add_function(wrap_pyfunction!(signal_grid, m)?)?;
    m.add_function(wrap_pyfunction!(expected_significance_gradient, m)?)?;
    m.add_function(wrap_pyfunction!(asymptotic_validity, m)?)?;
    m.add_function(wrap_pyfunction!(provenance_sha256, m)?)?;
    m.add_function(wrap_pyfunction!(auto_rebin, m)?)?;
    m.add_function(wrap_pyfunction!(apply_rebin_map, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
