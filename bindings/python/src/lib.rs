//! Python bindings for `combine-fit` built with PyO3 `0.30.1`.
//!
//! Kept in a standalone package (`bindings/python/`) so the core `combine-fit` crate remains
//! 100% `#![forbid(unsafe_code)]` with zero Python/C FFI coupling.

use std::collections::HashMap;
use std::path::Path;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyType};

use ::combine_fit::cards::tools::{
    apply_rebin_map as rust_apply_rebin_map, auto_rebin_histogram as rust_auto_rebin,
    card_to_csv, card_to_records_json, prune_uncertainties, AutoRebinOptions, MergeDirection,
    PruneOptions, RebinnedHistogram,
};
use ::combine_fit::datacard::{self, Datacard};
use ::combine_fit::discrete::{
    profile_envelope_1d, run_bias_study, BiasStudyConfig, DiscreteModel, EnvelopeStrategy,
};
use ::combine_fit::fit::{fit as rust_fit, FitResult};
use ::combine_fit::html_viewer::{render_covariance_viewer_html, render_datacard_viewer_html};
use ::combine_fit::impacts::impacts as rust_impacts;
use ::combine_fit::model::Model;
use ::combine_fit::multidim::{multi_dim_fit, MultiDimAlgo, MultiDimOptions};
use ::combine_fit::parametric::fit_parametric;
use ::combine_fit::stats::{
    limits_with, significance_with, LimitRule, LimitsOptions, SignificanceOptions, QUANTILES,
};
use ::combine_fit::workspace::{
    compile_workspace, export_hs3_json, load_workspace_any, summarize_workspace, CompileOptions,
    RooWorkspaceGraph,
};

fn to_py_runtime_err(msg: String) -> PyErr {
    PyRuntimeError::new_err(msg)
}

fn parse_fixed(fixed: Option<HashMap<String, f64>>) -> Vec<(String, f64)> {
    match fixed {
        Some(map) => {
            let mut pairs: Vec<(String, f64)> = map.into_iter().collect();
            pairs.sort_by(|a, b| a.0.cmp(&b.0));
            pairs
        }
        None => Vec::new(),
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
#[pyclass(name = "FitResult")]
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
#[pyclass(name = "Model")]
#[derive(Clone)]
pub struct PyModel {
    card: Datacard,
    model: Model,
}

#[pymethods]
impl PyModel {
    /// Load a CMS Combine datacard from `path` (expanding ROOT shapes when needed with `$MASS = mass`).
    #[classmethod]
    #[pyo3(signature = (path, mass = "120"))]
    fn load(_cls: &Bound<'_, PyType>, py: Python<'_>, path: &str, mass: &str) -> PyResult<Self> {
        let path_owned = path.to_string();
        let mass_owned = mass.to_string();
        let (card, model) = py
            .detach(move || ::combine_fit::load(&path_owned, &mass_owned, &::combine_fit::quiet))
            .map_err(to_py_runtime_err)?;
        Ok(Self { card, model })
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
        let (card, model) = py
            .detach(move || -> Result<(Datacard, Model), String> {
                let card = datacard::parse(&name_owned, &text_owned).map_err(|e| e.to_string())?;
                let model = Model::new(&card, None)?;
                Ok((card, model))
            })
            .map_err(to_py_runtime_err)?;
        Ok(Self { card, model })
    }

    /// Run a maximum-likelihood fit, optionally fixing parameters given as `{name: value}`.
    #[pyo3(signature = (fixed = None))]
    fn fit(&self, py: Python<'_>, fixed: Option<HashMap<String, f64>>) -> PyResult<PyFitResult> {
        let fixed_vec = parse_fixed(fixed);
        let model = &self.model;
        let res = py
            .detach(move || rust_fit(model, &fixed_vec, None, &::combine_fit::quiet))
            .map_err(to_py_runtime_err)?;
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
        let model = &self.model;
        let lim = py
            .detach(move || limits_with(model, &opts, &::combine_fit::quiet))
            .map_err(to_py_runtime_err)?;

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
        let model = &self.model;
        let sig = py
            .detach(move || significance_with(model, &opts, &::combine_fit::quiet))
            .map_err(to_py_runtime_err)?;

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
        let mut model = self.model.clone();
        if let Some(poi_name) = poi {
            let Some(idx) = model.names.iter().position(|n| n == poi_name) else {
                return Err(PyValueError::new_err(format!(
                    "unknown POI '{poi_name}'"
                )));
            };
            model.poi = poi_name.to_string();
            if let Some(pos) = model.pois.iter().position(|&p| p == idx) {
                model.pois.remove(pos);
            }
            model.pois.insert(0, idx);
        }
        let nuis_list = nuisances.unwrap_or_default();
        let imp = py
            .detach(move || rust_impacts(&model, r_min, &nuis_list, expect_signal, &::combine_fit::quiet))
            .map_err(to_py_runtime_err)?;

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
        let model = &self.model;
        let res = py
            .detach(move || multi_dim_fit(model, &opts, &::combine_fit::quiet))
            .map_err(to_py_runtime_err)?;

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
        format!(
            "{}\n  model: {} parameters ({} POIs: {}), {} bins",
            self.card.summary(),
            self.model.names.len(),
            self.model.pois.len(),
            self.pois().join(", "),
            self.model.bins.len(),
        )
    }

    /// All model parameter names.
    #[getter]
    fn names(&self) -> Vec<String> {
        self.model.names.clone()
    }

    /// Active Parameter of Interest (POI) names.
    #[getter]
    fn pois(&self) -> Vec<String> {
        self.model
            .pois
            .iter()
            .filter_map(|&idx| self.model.names.get(idx).cloned())
            .collect()
    }

    /// Channel/bin names in model order.
    #[getter]
    fn bins(&self) -> Vec<String> {
        self.model.bins.clone()
    }

    /// Render a standalone, zero-CDN offline HTML5 datacard inspector for this model.
    #[pyo3(signature = (title = "Datacard Inspector"))]
    fn datacard_html(&self, title: &str) -> String {
        render_datacard_viewer_html(&self.card, Some(&self.model), title)
    }

    /// Export the datacard as a tidy one-row-per-`(channel, process)` CSV string.
    fn to_csv(&self) -> String {
        card_to_csv(&self.card)
    }

    /// Export the datacard as a tidy JSON array of `(channel, process)` records.
    fn to_records_json(&self) -> String {
        card_to_records_json(&self.card)
    }

    /// Prune small `lnN` uncertainties and optional zero-rate backgrounds, returning `(pruned_model, summary)`.
    #[pyo3(signature = (min_lnn_effect = 0.005, drop_empty_systematics = true, drop_zero_rate_backgrounds = false, min_rate = 0.0))]
    fn prune(
        &self,
        min_lnn_effect: f64,
        drop_empty_systematics: bool,
        drop_zero_rate_backgrounds: bool,
        min_rate: f64,
    ) -> PyResult<(Self, String)> {
        let opts = PruneOptions {
            min_lnn_effect,
            drop_empty_systematics,
            drop_zero_rate_backgrounds,
            min_rate,
            ..PruneOptions::default()
        };
        let (pruned_card, report) = prune_uncertainties(&self.card, &opts);
        let pruned_model = Model::new(&pruned_card, None).map_err(to_py_runtime_err)?;
        Ok((
            Self {
                card: pruned_card,
                model: pruned_model,
            },
            report.summary(),
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "Model(path={:?}, bins={}, params={}, pois={:?})",
            self.card.path,
            self.model.bins.len(),
            self.model.names.len(),
            self.pois(),
        )
    }
}

// ============================================================================
// PyWorkspace
// ============================================================================

/// A parametric / `RooMultiPdf` statistical workspace loaded from binary ROOT `.root`,
/// declarative `.toml`/`.json`, or HS3 `v0.2` `.hs3` JSON.
#[pyclass(name = "Workspace")]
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
            .detach(move || load_workspace_any(Path::new(&path_owned), ws_owned.as_deref()))
            .map_err(to_py_runtime_err)?;
        Ok(Self { graph })
    }

    /// Return a human-readable structural summary of variables, PDFs, datasets, and ModelConfigs.
    fn summarize(&self) -> String {
        summarize_workspace(&self.graph)
    }

    /// Export this workspace as lossless pretty-printed HS3 `v0.2` JSON.
    fn export_hs3_json(&self) -> PyResult<String> {
        export_hs3_json(&self.graph).map_err(to_py_runtime_err)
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
        let fixed_vec = parse_fixed(fixed);
        let graph = &self.graph;
        let res = py
            .detach(move || -> Result<FitResult, String> {
                let compiled = compile_workspace(graph, &opts)?;
                fit_parametric(&compiled.model, &fixed_vec, None, &::combine_fit::quiet)
            })
            .map_err(to_py_runtime_err)?;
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
        let fixed_vec = parse_fixed(fixed);
        let graph = &self.graph;

        let env = py
            .detach(move || -> Result<::combine_fit::discrete::EnvelopeScanResult, String> {
                let compiled = compile_workspace(graph, &opts)?;
                if !compiled.has_multipdf() {
                    return Err(
                        "workspace has no RooMultiPdf discrete slots for envelope_scan".into(),
                    );
                }
                let dm = DiscreteModel::from_compiled(&compiled)?;
                let poi_idx = match &poi {
                    Some(name) => dm
                        .base
                        .index(name)
                        .ok_or_else(|| format!("unknown POI '{name}'"))?,
                    None => dm.base.primary_poi()?,
                };
                let poi_name = dm
                    .base
                    .names
                    .get(poi_idx)
                    .cloned()
                    .ok_or_else(|| "invalid POI index".to_string())?;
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
                profile_envelope_1d(&dm, &poi_name, &scan_pts, &fixed_vec, strat, &::combine_fit::quiet)
            })
            .map_err(to_py_runtime_err)?;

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
            .detach(move || -> Result<::combine_fit::discrete::BiasStudyResult, String> {
                let compiled = compile_workspace(graph, &opts)?;
                if !compiled.has_multipdf() {
                    return Err("workspace has no RooMultiPdf discrete slots for bias_study".into());
                }
                let dm = DiscreteModel::from_compiled(&compiled)?;
                run_bias_study(&dm, &cfg, &::combine_fit::quiet)
            })
            .map_err(to_py_runtime_err)?;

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
// Top-Level Module Functions
// ============================================================================

/// Load any supported workspace file (`.root` `RooWorkspace`, `.toml`, `.json`, or HS3 `.hs3`).
#[pyfunction]
#[pyo3(signature = (path, ws_name = None))]
fn load_workspace(py: Python<'_>, path: &str, ws_name: Option<&str>) -> PyResult<PyWorkspace> {
    let path_owned = path.to_string();
    let ws_owned = ws_name.map(String::from);
    let graph = py
        .detach(move || load_workspace_any(Path::new(&path_owned), ws_owned.as_deref()))
        .map_err(to_py_runtime_err)?;
    Ok(PyWorkspace { graph })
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

/// Python bindings module `combine_fit`.
#[pymodule]
fn combine_fit(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyModel>()?;
    m.add_class::<PyFitResult>()?;
    m.add_class::<PyWorkspace>()?;
    // Convenience aliases matching Rust wrapper names.
    m.add("PyModel", m.getattr("Model")?)?;
    m.add("PyFitResult", m.getattr("FitResult")?)?;
    m.add("PyWorkspace", m.getattr("Workspace")?)?;
    m.add_function(wrap_pyfunction!(load_workspace, m)?)?;
    m.add_function(wrap_pyfunction!(auto_rebin, m)?)?;
    m.add_function(wrap_pyfunction!(apply_rebin_map, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
