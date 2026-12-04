#![forbid(unsafe_code)]
//! Python bindings for `hep-combine` built with PyO3 `0.30.1`.
//!
//! Kept in a standalone package (`bindings/python/`) so the core `hep-combine` crate remains
//! 100% `#![forbid(unsafe_code)]` with zero Python/C FFI coupling.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use pyo3::exceptions::{PyNotImplementedError, PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyType};

use ::hep_combine::api::{
    asymptotic_limits as rust_api_limits, fit as rust_api_fit, load_binned as rust_load_binned,
    profile_scan as rust_api_profile_scan, significance as rust_api_significance, to_json_pretty,
    ApiLimitRule, BinnedModel, FitOptions, LimitsConfig, ScanConfig, SignificanceConfig,
};
use ::hep_combine::cards::tools::{
    apply_rebin_map as rust_apply_rebin_map, auto_rebin_histogram as rust_auto_rebin,
    card_to_csv, card_to_records_json, prune_uncertainties, AutoRebinOptions, MergeDirection,
    PruneOptions, RebinnedHistogram,
};
use ::hep_combine::discrete::{
    profile_envelope_1d, run_bias_study, BiasStudyConfig, DiscreteModel, EnvelopeStrategy,
};
use ::hep_combine::error::CombineError;
use ::hep_combine::fit::{fit as rust_fit, FitResult};
use ::hep_combine::html_viewer::{render_covariance_viewer_html, render_datacard_viewer_html};
use ::hep_combine::impacts::impacts as rust_impacts;
use ::hep_combine::model::Model;
use ::hep_combine::multidim::{multi_dim_fit, MultiDimAlgo, MultiDimOptions};
use ::hep_combine::parametric::fit_parametric;
use ::hep_combine::provenance::sha256_file;
use ::hep_combine::stats::{
    limits_with, significance_with, LimitRule, LimitsOptions, SignificanceOptions, QUANTILES,
};
use ::hep_combine::workspace::{
    compile_workspace, export_hs3_json, load_workspace_any, summarize_workspace, CompileOptions,
    RooWorkspaceGraph,
};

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

/// Classify legacy internal `String` errors into structured [`CombineError`] variants before
/// converting to Python exceptions.
fn legacy_err_to_py(msg: String) -> PyErr {
    combine_err_to_py(CombineError::classify(msg))
}

/// Convert a JSON string produced by `hep_combine::api` into a native Python dict/value via stdlib `json.loads`.
fn json_str_to_py<'py>(py: Python<'py>, json_text: &str) -> PyResult<Bound<'py, PyAny>> {
    py.import("json")?.call_method1("loads", (json_text,))
}

fn parse_fixed(fixed: Option<HashMap<String, f64>>) -> PyResult<Vec<(String, f64)>> {
    match fixed {
        Some(map) => {
            let mut pairs: Vec<(String, f64)> = Vec::with_capacity(map.len());
            for (name, val) in map {
                if !val.is_finite() {
                    return Err(PyValueError::new_err(format!(
                        "fixed parameter '{name}' must be finite, got {val}"
                    )));
                }
                pairs.push((name, val));
            }
            pairs.sort_by(|a, b| a.0.cmp(&b.0));
            Ok(pairs)
        }
        None => Ok(Vec::new()),
    }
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

fn parse_strategy(strategy: &str) -> PyResult<EnvelopeStrategy> {
    match strategy.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(EnvelopeStrategy::Auto),
        "exhaustive" => Ok(EnvelopeStrategy::Exhaustive),
        "coord" | "coord_descent" | "coordinate_descent" | "cascade" => {
            Ok(EnvelopeStrategy::CoordDescent)
        }
        "bnb" | "branch_and_bound" | "branch-and-bound" => Ok(EnvelopeStrategy::BranchAndBound),
        other => Err(PyValueError::new_err(format!(
            "unknown envelope strategy '{other}' (expected 'auto', 'exhaustive', 'coord_descent', or 'branch_and_bound')"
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

fn rebinned_to_dict<'py>(py: Python<'py>, hist: &RebinnedHistogram) -> PyResult<Bound<'py, PyDict>> {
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

/// Result of a maximum-likelihood fit returned by `Model.fit` or `Workspace.parametric_fit`.
#[pyclass(name = "FitResult", module = "hep_combine")]
#[derive(Clone)]
pub struct PyFitResult {
    inner: FitResult,
}

#[pymethods]
impl PyFitResult {
    /// Minimum negative log-likelihood (NLL) value.
    #[getter]
    fn nll(&self) -> f64 {
        self.inner.nll
    }

    /// Estimated distance to the minimum (`0.5 * g^T H^-1 g`).
    #[getter]
    fn edm(&self) -> f64 {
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
        self.inner.names.clone()
    }

    /// Best-fit values of each free parameter.
    #[getter]
    fn values(&self) -> Vec<f64> {
        self.inner.values.clone()
    }

    /// Symmetric Hesse uncertainties (`sqrt(cov_ii)`) of each free parameter.
    #[getter]
    fn errors(&self) -> Vec<f64> {
        self.inner.errors.clone()
    }

    /// Free parameters that ended held at a bound.
    #[getter]
    fn at_bound(&self) -> Vec<String> {
        self.inner.at_bound.clone()
    }

    /// Diagnostic warnings emitted at the minimum.
    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.inner.warnings.clone()
    }

    /// Post-fit covariance matrix as a nested list (`n x n`).
    #[getter]
    fn covariance(&self) -> Vec<Vec<f64>> {
        let nrows = self.inner.covariance.nrows();
        let ncols = self.inner.covariance.ncols();
        (0..nrows)
            .map(|r| (0..ncols).map(|c| self.inner.covariance[(r, c)]).collect())
            .collect()
    }

    /// Convert this fit result into a plain Python dictionary.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("nll", self.inner.nll)?;
        d.set_item("edm", self.inner.edm)?;
        d.set_item("converged", self.inner.converged)?;
        d.set_item("message", &self.inner.message)?;
        d.set_item("seconds", self.inner.seconds)?;
        d.set_item("names", self.inner.names.clone())?;
        d.set_item("values", self.inner.values.clone())?;
        d.set_item("errors", self.inner.errors.clone())?;
        d.set_item("at_bound", self.inner.at_bound.clone())?;
        d.set_item("warnings", self.inner.warnings.clone())?;
        d.set_item("covariance", self.covariance())?;

        let params = PyDict::new(py);
        for (i, name) in self.inner.names.iter().enumerate() {
            let entry = PyDict::new(py);
            entry.set_item("value", self.inner.values.get(i).copied().unwrap_or(f64::NAN))?;
            entry.set_item("error", self.inner.errors.get(i).copied().unwrap_or(f64::NAN))?;
            params.set_item(name, entry)?;
        }
        d.set_item("params", params)?;
        Ok(d)
    }

    /// Format a human-readable parameter table (optionally limited to the `top` largest shifts).
    #[pyo3(signature = (top = None))]
    fn table(&self, top: Option<usize>) -> String {
        self.inner.table(top)
    }

    /// Render a standalone, zero-CDN offline HTML5 correlation & covariance heatmap viewer.
    #[pyo3(signature = (title = "Post-Fit Covariance"))]
    fn covariance_html(&self, title: &str) -> String {
        render_covariance_viewer_html(&self.inner.names, &self.inner.covariance, title)
    }

    fn __repr__(&self) -> String {
        format!(
            "FitResult(converged={}, nll={:.6}, edm={:.3e}, n_params={})",
            self.inner.converged,
            self.inner.nll,
            self.inner.edm,
            self.inner.names.len()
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
    /// Load a CMS Combine datacard from `path` (expanding ROOT shapes when needed with `$MASS = mass`).
    #[classmethod]
    #[pyo3(signature = (path, mass = "120"))]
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
    #[pyo3(signature = (text, name = "card.txt"))]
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

    /// Run a maximum-likelihood fit, optionally fixing parameters given as `{name: value}`.
    #[pyo3(signature = (fixed = None))]
    fn fit(&self, py: Python<'_>, fixed: Option<HashMap<String, f64>>) -> PyResult<PyFitResult> {
        let fixed_vec = parse_fixed(fixed)?;
        let model = self.inner.inner();
        for (name, _) in &fixed_vec {
            if !model.names.iter().any(|n| n == name) {
                return Err(combine_err_to_py(CombineError::unknown_name(
                    "parameter",
                    name,
                )));
            }
        }
        let res = py
            .detach(move || rust_fit(model, &fixed_vec, None, &::hep_combine::quiet))
            .map_err(legacy_err_to_py)?;
        Ok(PyFitResult { inner: res })
    }

    /// Compute asymptotic upper limits (`AsymptoticLimits`) on the primary POI.
    #[pyo3(signature = (cl = 0.95, qtilde = true, rule = "CLs", blind = false))]
    fn limits<'py>(
        &self,
        py: Python<'py>,
        cl: f64,
        qtilde: bool,
        rule: &str,
        blind: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let limit_rule = match rule.trim().to_ascii_lowercase().as_str() {
            "cls" => LimitRule::Cls,
            "pmu" => LimitRule::Pmu,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown limit rule '{other}' (expected 'CLs' or 'Pmu')"
                )));
            }
        };
        let opts = LimitsOptions {
            cl,
            blind,
            qtilde,
            rule: limit_rule,
            ..LimitsOptions::default()
        };
        let model = self.inner.inner();
        let lim = py
            .detach(move || limits_with(model, &opts, &::hep_combine::quiet))
            .map_err(legacy_err_to_py)?;

        let d = PyDict::new(py);
        for (i, &(label, _)) in QUANTILES.iter().enumerate() {
            d.set_item(label, lim.expected[i])?;
        }
        d.set_item("obs", lim.observed)?;
        d.set_item("cl", cl)?;
        d.set_item("qtilde", qtilde)?;
        d.set_item("rule", rule)?;
        d.set_item("blind", blind)?;
        Ok(d)
    }

    /// Compute profile-likelihood discovery significance (`Significance`).
    #[pyo3(signature = (uncapped = false, expected = false, expect_signal = 1.0, signal_for_significance = 0.0))]
    fn significance<'py>(
        &self,
        py: Python<'py>,
        uncapped: bool,
        expected: bool,
        expect_signal: f64,
        signal_for_significance: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let opts = SignificanceOptions {
            expected,
            expect_signal,
            uncapped,
            signal_for_significance,
            ..SignificanceOptions::default()
        };
        let model = self.inner.inner();
        let sig = py
            .detach(move || significance_with(model, &opts, &::hep_combine::quiet))
            .map_err(legacy_err_to_py)?;

        let d = PyDict::new(py);
        d.set_item("significance", sig.significance)?;
        d.set_item("q0", sig.q0)?;
        d.set_item("best_r", sig.best_r)?;
        d.set_item("pvalue", sig.pvalue)?;
        d.set_item("uncapped", sig.uncapped)?;
        d.set_item("null_signal", sig.null_signal)?;
        Ok(d)
    }

    /// Compute exact profile-likelihood nuisance impacts on `poi` (default: primary POI).
    #[pyo3(signature = (poi = None, r_min = 0.0, nuisances = None, expect_signal = None))]
    fn impacts<'py>(
        &self,
        py: Python<'py>,
        poi: Option<&str>,
        r_min: f64,
        nuisances: Option<Vec<String>>,
        expect_signal: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut model = self.inner.inner().clone();
        if let Some(poi_name) = poi {
            let Some(idx) = model.names.iter().position(|n| n == poi_name) else {
                return Err(combine_err_to_py(CombineError::unknown_name(
                    "poi", poi_name,
                )));
            };
            model.poi = poi_name.to_string();
            if let Some(pos) = model.pois.iter().position(|&p| p == idx) {
                model.pois.remove(pos);
            }
            model.pois.insert(0, idx);
        }
        let nuis_list = nuisances.unwrap_or_default();
        for n in &nuis_list {
            if !model.names.iter().any(|name| name == n) {
                return Err(combine_err_to_py(CombineError::unknown_name("nuisance", n)));
            }
        }
        let imp = py
            .detach(move || {
                rust_impacts(&model, r_min, &nuis_list, expect_signal, &::hep_combine::quiet)
            })
            .map_err(legacy_err_to_py)?;

        let d = PyDict::new(py);
        d.set_item("poi", &imp.poi)?;
        d.set_item("poi_fit", imp.poi_fit.to_vec())?;

        let params_list = PyList::empty(py);
        for p in &imp.params {
            let entry = PyDict::new(py);
            entry.set_item("name", &p.name)?;
            entry.set_item("fit", p.fit.to_vec())?;
            entry.set_item("prefit", p.prefit.to_vec())?;
            entry.set_item("constrained", p.constrained)?;
            entry.set_item("groups", p.groups.clone())?;
            entry.set_item(&imp.poi, p.r.to_vec())?;
            entry.set_item("impact", p.impact)?;
            params_list.append(entry)?;
        }
        d.set_item("params", params_list)?;
        Ok(d)
    }

    /// Compute a 1D profiled `2 * Delta NLL` scan on `poi` (default: primary POI), releasing the GIL.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (poi = None, points = 25, r_min = None, r_max = None, align_edges = true, fast_scan = false))]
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
        let cfg = ScanConfig {
            poi,
            points,
            r_min,
            r_max,
            align_edges,
            fast_scan,
        };
        let bm = &self.inner;
        let json_str = py
            .detach(move || {
                let summary = rust_api_profile_scan(bm, &cfg)?;
                to_json_pretty(&summary)
            })
            .map_err(combine_err_to_py)?;
        json_str_to_py(py, &json_str)
    }

    /// Compute 1D profile-likelihood 68% (and optional 95%) intervals (`MultiDimFit --algo singles`).
    #[pyo3(signature = (pois = None, do_95 = false, float_other_pois = false))]
    fn multidim_singles<'py>(
        &self,
        py: Python<'py>,
        pois: Option<Vec<String>>,
        do_95: bool,
        float_other_pois: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let opts = MultiDimOptions {
            algo: MultiDimAlgo::Singles,
            parameters: pois.unwrap_or_default(),
            do_95,
            float_other_pois,
            ..MultiDimOptions::default()
        };
        let model = self.inner.inner();
        let res = py
            .detach(move || multi_dim_fit(model, &opts, &::hep_combine::quiet))
            .map_err(legacy_err_to_py)?;

        let d = PyDict::new(py);
        d.set_item("poi_names", res.poi_names.clone())?;
        d.set_item("best_poi_values", res.best_poi_values.clone())?;
        d.set_item("best_nll", res.best_nll)?;
        d.set_item("converged", res.best_fit.converged)?;

        let ivs = PyList::empty(py);
        for iv in &res.singles_intervals {
            let entry = PyDict::new(py);
            entry.set_item("name", &iv.name)?;
            entry.set_item("best", iv.best)?;
            entry.set_item("lo_68", iv.lo_68)?;
            entry.set_item("hi_68", iv.hi_68)?;
            entry.set_item("err_lo_68", iv.err_lo_68)?;
            entry.set_item("err_hi_68", iv.err_hi_68)?;
            entry.set_item("hesse_err", iv.hesse_err)?;
            entry.set_item("interval_95", iv.interval_95)?;
            entry.set_item("hit_lo_bound", iv.hit_lo_bound)?;
            entry.set_item("hit_hi_bound", iv.hit_hi_bound)?;
            ivs.append(entry)?;
        }
        d.set_item("intervals", ivs)?;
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

    /// Render a standalone, zero-CDN offline HTML5 datacard inspector for this model.
    #[pyo3(signature = (title = "Datacard Inspector"))]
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

    /// Prune small `lnN` uncertainties and optional zero-rate backgrounds, returning `(pruned_model, summary)`.
    #[pyo3(signature = (min_lnn_effect = 0.005, drop_empty_systematics = true, drop_zero_rate_backgrounds = false, min_rate = 0.0))]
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
        let opts = PruneOptions {
            min_lnn_effect,
            drop_empty_systematics,
            drop_zero_rate_backgrounds,
            min_rate,
            ..PruneOptions::default()
        };
        let card = self.inner.card().clone();
        let src_path = self.inner.source_path().map(String::from);
        let src_sha = self.inner.source_sha256().map(String::from);
        let mass = self.inner.mass().to_string();
        let (pruned_binned, summary) = py
            .detach(move || -> Result<(BinnedModel, String), CombineError> {
                let (pruned_card, report) = prune_uncertainties(&card, &opts);
                let pruned_model =
                    Model::new(&pruned_card, None).map_err(CombineError::classify)?;
                Ok((
                    BinnedModel::from_parts(pruned_card, pruned_model, src_path, src_sha, mass),
                    report.summary(),
                ))
            })
            .map_err(combine_err_to_py)?;
        Ok((Self { inner: pruned_binned }, summary))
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
/// declarative `.toml`/`.json`, or HS3 `v0.2` `.hs3` JSON.
#[pyclass(name = "Workspace", module = "hep_combine")]
#[derive(Clone)]
pub struct PyWorkspace {
    graph: RooWorkspaceGraph,
}

#[pymethods]
impl PyWorkspace {
    /// Load any supported workspace file (`.root` `RooWorkspace`, `.toml`, `.json`, or HS3 `.hs3`).
    #[classmethod]
    #[pyo3(signature = (path, ws_name = None))]
    fn load_workspace(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        path: &str,
        ws_name: Option<&str>,
    ) -> PyResult<Self> {
        let path_owned = path.to_string();
        let ws_owned = ws_name.map(String::from);
        let graph = py
            .detach(move || -> Result<RooWorkspaceGraph, CombineError> {
                let p = Path::new(&path_owned);
                // Verify file readability first so missing paths map to OSError.
                let _ = sha256_file(p)?;
                load_workspace_any(p, ws_owned.as_deref()).map_err(CombineError::classify)
            })
            .map_err(combine_err_to_py)?;
        Ok(Self { graph })
    }

    /// Return a human-readable structural summary of variables, PDFs, datasets, and ModelConfigs.
    fn summarize(&self) -> String {
        summarize_workspace(&self.graph)
    }

    /// Export this workspace as lossless pretty-printed HS3 `v0.2` JSON.
    fn export_hs3_json(&self) -> PyResult<String> {
        export_hs3_json(&self.graph).map_err(legacy_err_to_py)
    }

    /// Compile and run an unbinned/binned/hybrid parametric maximum-likelihood fit.
    #[pyo3(signature = (fixed = None, pdf_name = None, data_name = None, pois = None, mass = None))]
    fn parametric_fit(
        &self,
        py: Python<'_>,
        fixed: Option<HashMap<String, f64>>,
        pdf_name: Option<String>,
        data_name: Option<String>,
        pois: Option<Vec<String>>,
        mass: Option<f64>,
    ) -> PyResult<PyFitResult> {
        let opts = CompileOptions {
            pdf_name,
            data_name,
            pois,
            mass,
            apply_snapshot: None,
        };
        let fixed_vec = parse_fixed(fixed)?;
        let graph = &self.graph;
        let res = py
            .detach(move || -> Result<FitResult, CombineError> {
                let compiled = compile_workspace(graph, &opts).map_err(CombineError::classify)?;
                for (name, _) in &fixed_vec {
                    if compiled.model.index(name).is_none() {
                        return Err(CombineError::unknown_name("parameter", name));
                    }
                }
                fit_parametric(&compiled.model, &fixed_vec, None, &::hep_combine::quiet)
                    .map_err(CombineError::classify)
            })
            .map_err(combine_err_to_py)?;
        Ok(PyFitResult { inner: res })
    }

    /// Run a 1D `RooMultiPdf` discrete-profiling envelope scan (with Laplace-BMA diagnostics).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (poi = None, points = None, n_points = 21, min_val = None, max_val = None, fixed = None, strategy = "auto", pdf_name = None, data_name = None, mass = None))]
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
    ) -> PyResult<Bound<'py, PyDict>> {
        let strat = parse_strategy(strategy)?;
        let opts = CompileOptions {
            pdf_name,
            data_name,
            pois: poi.as_ref().map(|p| vec![p.clone()]),
            mass,
            apply_snapshot: None,
        };
        let fixed_vec = parse_fixed(fixed)?;
        let graph = &self.graph;

        let env = py
            .detach(move || -> Result<::hep_combine::discrete::EnvelopeScanResult, CombineError> {
                let compiled = compile_workspace(graph, &opts).map_err(CombineError::classify)?;
                if !compiled.has_multipdf() {
                    return Err(CombineError::Unsupported(
                        "workspace has no RooMultiPdf discrete slots for envelope_scan".into(),
                    ));
                }
                let dm = DiscreteModel::from_compiled(&compiled).map_err(CombineError::classify)?;
                let poi_idx = match &poi {
                    Some(name) => dm
                        .base
                        .index(name)
                        .ok_or_else(|| CombineError::unknown_name("poi", name))?,
                    None => dm.base.primary_poi().map_err(CombineError::classify)?,
                };
                let poi_name = dm
                    .base
                    .names
                    .get(poi_idx)
                    .cloned()
                    .ok_or_else(|| CombineError::Schema("invalid POI index".to_string()))?;
                let scan_pts = match points {
                    Some(p) if !p.is_empty() => p,
                    _ => {
                        let (lo_b, hi_b) = dm
                            .base
                            .bounds
                            .get(poi_idx)
                            .copied()
                            .unwrap_or((0.0, 5.0));
                        let lo = min_val.unwrap_or_else(|| if lo_b.is_finite() { lo_b } else { -2.0 });
                        let hi = max_val.unwrap_or_else(|| if hi_b.is_finite() { hi_b } else { 5.0 });
                        let k = n_points.max(2);
                        (0..k)
                            .map(|i| lo + (hi - lo) * (i as f64) / ((k - 1) as f64))
                            .collect()
                    }
                };
                profile_envelope_1d(
                    &dm,
                    &poi_name,
                    &scan_pts,
                    &fixed_vec,
                    strat,
                    &::hep_combine::quiet,
                )
                .map_err(CombineError::classify)
            })
            .map_err(combine_err_to_py)?;

        let d = PyDict::new(py);
        d.set_item("poi", &env.poi)?;
        d.set_item("best_combo", env.best_fit.best_combo.clone())?;
        d.set_item("best_labels", env.best_fit.best_labels.clone())?;
        d.set_item("penalized_nll", env.best_fit.penalized_nll)?;
        d.set_item("raw_nll", env.best_fit.raw_nll)?;
        d.set_item("penalty", env.best_fit.penalty)?;
        d.set_item("interval_68", env.interval_68)?;
        d.set_item("interval_95", env.interval_95)?;
        d.set_item("combo_labels", env.combo_labels.clone())?;
        d.set_item("json", env.to_json())?;

        let pts_list = PyList::empty(py);
        for p in &env.points {
            let entry = PyDict::new(py);
            entry.set_item("poi_val", p.poi_val)?;
            entry.set_item("delta_2nll", p.delta_2nll)?;
            entry.set_item("bma_delta_2nll", p.bma_delta_2nll)?;
            entry.set_item("winning_combo", p.winning_combo.clone())?;
            entry.set_item("winning_label", &p.winning_label)?;
            pts_list.append(entry)?;
        }
        d.set_item("points", pts_list)?;
        Ok(d)
    }

    /// Run a single-command discrete-profiling bias study over frequentist toys.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (n_toys = 50, injected_signals = None, fit_fixed_combos = true, seed = 42, pull_threshold = 0.14, strategy = "auto", poi = None, pdf_name = None, data_name = None, mass = None))]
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
    ) -> PyResult<Bound<'py, PyDict>> {
        let strat = parse_strategy(strategy)?;
        let opts = CompileOptions {
            pdf_name,
            data_name,
            pois: poi.as_ref().map(|p| vec![p.clone()]),
            mass,
            apply_snapshot: None,
        };
        let cfg = BiasStudyConfig {
            truth_combos: Vec::new(),
            fit_fixed_combos,
            injected_signals: injected_signals.unwrap_or_else(|| vec![0.0, 1.0]),
            n_toys,
            seed,
            strategy: strat,
            pull_threshold,
        };
        let graph = &self.graph;

        let res = py
            .detach(move || -> Result<::hep_combine::discrete::BiasStudyResult, CombineError> {
                let compiled = compile_workspace(graph, &opts).map_err(CombineError::classify)?;
                if !compiled.has_multipdf() {
                    return Err(CombineError::Unsupported(
                        "workspace has no RooMultiPdf discrete slots for bias_study".into(),
                    ));
                }
                let dm = DiscreteModel::from_compiled(&compiled).map_err(CombineError::classify)?;
                run_bias_study(&dm, &cfg, &::hep_combine::quiet).map_err(CombineError::classify)
            })
            .map_err(combine_err_to_py)?;

        let d = PyDict::new(py);
        d.set_item("poi", &res.poi)?;
        d.set_item("pull_threshold", res.pull_threshold)?;
        d.set_item("all_passed", res.all_passed)?;
        d.set_item("summary_table", res.summary_table())?;
        d.set_item("json", res.to_json())?;

        let cells = PyList::empty(py);
        for c in &res.cells {
            let entry = PyDict::new(py);
            entry.set_item("truth_label", &c.truth_label)?;
            entry.set_item("fit_label", &c.fit_label)?;
            entry.set_item("injected_mu", c.injected_mu)?;
            entry.set_item("n_converged", c.n_converged)?;
            entry.set_item("n_toys", c.n_toys)?;
            entry.set_item("mean_pull", c.mean_pull)?;
            entry.set_item("median_pull", c.median_pull)?;
            entry.set_item("pull_width", c.pull_width)?;
            entry.set_item("mean_bias_mu", c.mean_bias_mu)?;
            entry.set_item("coverage_68", c.coverage_68)?;
            entry.set_item("passed", c.passed)?;
            cells.append(entry)?;
        }
        d.set_item("cells", cells)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "Workspace(name={:?}, vars={}, pdfs={}, datasets={})",
            self.graph.name,
            self.graph.variables.len(),
            self.graph.pdfs.len(),
            self.graph.datasets.len() + self.graph.data_hists.len(),
        )
    }
}

// ============================================================================
// Top-Level Module Functions & `hep_combine::api` Facade Helpers
// ============================================================================

/// Load any supported workspace file (`.root` `RooWorkspace`, `.toml`, `.json`, or HS3 `.hs3`).
#[pyfunction]
#[pyo3(signature = (path, ws_name = None))]
fn load_workspace(py: Python<'_>, path: &str, ws_name: Option<&str>) -> PyResult<PyWorkspace> {
    let path_owned = path.to_string();
    let ws_owned = ws_name.map(String::from);
    let graph = py
        .detach(move || -> Result<RooWorkspaceGraph, CombineError> {
            let p = Path::new(&path_owned);
            let _ = sha256_file(p)?;
            load_workspace_any(p, ws_owned.as_deref()).map_err(CombineError::classify)
        })
        .map_err(combine_err_to_py)?;
    Ok(PyWorkspace { graph })
}

/// Run a maximum-likelihood fit via `hep_combine::api` and return a structured dict with provenance.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (path, mass = "120", fixed = None, r_min = None, r_max = None, starts = 0, seed = 1, include_covariance = true))]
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
    let opts = FitOptions {
        fixed: parse_fixed_btree(fixed)?,
        r_min,
        r_max,
        starts,
        seed,
        include_covariance,
    };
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
#[pyo3(signature = (path, mass = "120", cl = 0.95, qtilde = true, rule = "CLs", blind = false, expected_only = false, observed_only = false, signal_for_expected = 0.0, r_min = None))]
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
    let cfg = LimitsConfig {
        cl,
        blind,
        qtilde,
        rule: parsed_rule,
        signal_for_expected,
        expected_only,
        observed_only,
        r_min,
    };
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
#[pyo3(signature = (path, mass = "120", expected = false, expect_signal = 1.0, uncapped = false, null_signal = 0.0, r_min = None))]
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
    let cfg = SignificanceConfig {
        expected,
        expect_signal,
        uncapped,
        null_signal,
        r_min,
    };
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
#[pyo3(signature = (edges, counts, sumw2, min_yield = 0.0, max_rel_err = 0.3, min_bins = 1, direction = "high_to_low"))]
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
    let opts = AutoRebinOptions {
        min_yield,
        max_rel_err,
        min_bins,
        direction: dir,
    };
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
    m.add_function(wrap_pyfunction!(load_workspace, m)?)?;
    m.add_function(wrap_pyfunction!(api_fit, m)?)?;
    m.add_function(wrap_pyfunction!(api_limits, m)?)?;
    m.add_function(wrap_pyfunction!(api_significance, m)?)?;
    m.add_function(wrap_pyfunction!(provenance_sha256, m)?)?;
    m.add_function(wrap_pyfunction!(auto_rebin, m)?)?;
    m.add_function(wrap_pyfunction!(apply_rebin_map, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
