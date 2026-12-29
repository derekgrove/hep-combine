//! Shared-background signal-grid engine for rapid multi-mass / multi-signal hypothesis scans
//! (Wave 5 Beyond-Combine R&D).
//!
//! When scanning tens to hundreds of signal hypotheses (mass grids, coupling points, signal
//! templates) against a single shared background model, CMS Combine repeats the entire
//! workspace build, background-only fit, Asimov dataset construction, and Hessian factorization
//! from scratch for every signal point. For a **fixed model structure** — specifically counting
//! cards, shape cards using merged `autoMCStats 0` Barlow–Beeston-lite, and per-point
//! `signal_lnn_overrides` — signal cells vanish identically at $r = 0$ (including their merged
//! BB-lite quadrature contribution $r \cdot s_i \cdot \delta_i = 0$), so the background-only
//! optimum $\hat{\theta}_b$, its objective $\mathrm{NLL}_b$, the background-only Asimov dataset,
//! and the nuisance-block Hessian $H_{\theta\theta}(0, \hat{\theta}_b)$ are mathematically
//! invariant across the entire grid (exact to `< 1e-6` relative vs independent cold runs).
//!
//! ## Structural Invariance Contract (`REV-10`, `REV-11`)
//!
//! Model features whose parameter set or morph definitions depend on the base signal hypothesis
//! are **not** invariant under signal substitution and fail closed with [`EngineError::Unsupported`]:
//! - per-process `autoMCStats` (`CellStat`) parameters in bins carrying signal cells
//!   (`autoMCStats N` with `N > 0` below threshold);
//! - `autoMCStats` channels with `include-signal = 1` and `threshold > 0` (where signal yields can
//!   toggle bins between merged BB-lite and per-process stat parameters);
//! - vertical shape morphing systematics (`Template::morphs`) on signal templates.
//!
//! For cards with those features, switch to merged `autoMCStats 0` (plus `signal_lnn_overrides`)
//! or run each per-mass datacard independently.
//!
//! This module computes the shared background quantities **once** in [`SharedBackgroundCache`]
//! (factoring $H_{\theta\theta}$ via equilibrated Cholesky), then evaluates every signal point in
//! parallel with `rayon` using:
//! - in-memory signal overlays (zero card reparsing, zero ROOT I/O),
//! - a single forward-over-reverse Hessian-vector product along $e_r$ per point to obtain the
//!   exact first-order profile tangent $d\hat{\theta}/dr = -H_{\theta\theta}^{-1} H_{\theta r}$
//!   and profiled Fisher curvature $I_r = H_{rr} - H_{r\theta} H_{\theta\theta}^{-1} H_{\theta r}$,
//! - Hessian-preconditioned, tangent-warm-started profile fits reusing the cached background
//!   [`Metric`],
//! - bimodal-safe global S+B minimization (checking both the KKT-stationary $r = 0$ seed and an
//!   independent S+B fit from `model.initial` to prevent local-basin trapping, `REV-09`),
//! - exact analytical Asimov-minimum short-circuiting whenever Gibbs' inequality guarantees
//!   $(r = \mu_0, \hat{\theta})$ is the strict global minimum, and
//! - shared unconstrained data fits across limits, $(\hat{r}, \sigma_r)$, and discovery
//!   significance.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use nalgebra::{Cholesky, DMatrix, DVector, Dyn};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::error::{EngineError, EngineResult};
use crate::fit::{fit, hesse_typed, minimize_typed, Metric};
use crate::krylov::{hinv_solve, nll_grad_hvp, poi_covariance_matrix_free};
use crate::lbfgs;
use crate::likelihood::{
    bracket_above_typed, bracket_below_typed, cls_from_q, map_brentq_error, norm_cdf, norm_isf,
    norm_ppf, norm_sf, validate_cl_typed, Likelihood,
};
use crate::model::{DataOverlay, Model, TemplateMode, YieldScale};
use crate::provenance::RunProvenance;
use crate::pyfmt::g;
use crate::roots::brentq;
use crate::stats::{LimitRule, LimitsOptions, SignificanceOptions, QUANTILES};

// ============================================================================
// Public Specification, Options, and Result Types
// ============================================================================

/// Signal yield specification for a single point in a signal grid.
///
/// Accepts either a positional `Vec<f64>` matching the canonical signal-cell order of the base
/// model (`Model::is_signal`), or a keyed map (`"bin/proc"` or `"bin"` when a bin contains a
/// single signal process; omitted signal cells default to `0.0`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SignalRates {
    /// Positional per-signal-cell yields (must match the base model's signal cell count exactly).
    ByCell(Vec<f64>),
    /// Keyed per-signal-cell yields (`"bin/proc"` or unambiguous `"bin"`).
    ByKey(BTreeMap<String, f64>),
}

impl From<Vec<f64>> for SignalRates {
    fn from(rates: Vec<f64>) -> Self {
        Self::ByCell(rates)
    }
}

impl From<BTreeMap<String, f64>> for SignalRates {
    fn from(map: BTreeMap<String, f64>) -> Self {
        Self::ByKey(map)
    }
}

/// Specification of one signal hypothesis (mass point / template) in a signal-grid scan.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignalPointSpec {
    /// Human-readable identifier (e.g. `"m300_250"` or `"Higgs_m125"`).
    pub label: String,
    /// Per-signal-cell expected yields at $r = 1$.
    pub signal_rates: SignalRates,
    /// Optional per-signal-cell relative MC statistical uncertainties ($\sigma_i / s_i$) for
    /// models with `autoMCStats` / Barlow–Beeston-lite.
    #[serde(default)]
    pub signal_rel_errs: Option<Vec<f64>>,
    /// Optional per-point `lnN` systematic overrides keyed by systematic name, providing
    /// `(kappa_down, kappa_up)` per signal cell (`None` retains the base model's entry;
    /// `Some((1.0, 1.0))` removes the effect on that signal cell).
    #[serde(default)]
    pub signal_lnn_overrides: BTreeMap<String, Vec<Option<(f64, f64)>>>,
    /// Arbitrary numeric metadata (e.g. `mass`, `m_lsp`, `xsec`) carried through to output JSON.
    #[serde(default)]
    pub metadata: BTreeMap<String, f64>,
}

impl SignalPointSpec {
    /// Construct a signal point from any [`SignalRates`] input.
    pub fn new(label: impl Into<String>, signal_rates: impl Into<SignalRates>) -> Self {
        Self {
            label: label.into(),
            signal_rates: signal_rates.into(),
            signal_rel_errs: None,
            signal_lnn_overrides: BTreeMap::new(),
            metadata: BTreeMap::new(),
        }
    }

    /// Construct a signal point from positional per-signal-cell yields.
    pub fn from_rates(label: impl Into<String>, rates: Vec<f64>) -> Self {
        Self::new(label, SignalRates::ByCell(rates))
    }

    /// Construct a signal point from a `"bin/proc"` or `"bin"` yield map.
    pub fn from_map(label: impl Into<String>, map: BTreeMap<String, f64>) -> Self {
        Self::new(label, SignalRates::ByKey(map))
    }

    /// Attach per-signal-cell relative MC uncertainties.
    pub fn with_rel_errs(mut self, errs: Vec<f64>) -> Self {
        self.signal_rel_errs = Some(errs);
        self
    }

    /// Add an `lnN` systematic override on signal cells (`(kappa_down, kappa_up)` per signal cell).
    pub fn with_lnn_override(
        mut self,
        syst_name: impl Into<String>,
        kappas: Vec<Option<(f64, f64)>>,
    ) -> Self {
        self.signal_lnn_overrides.insert(syst_name.into(), kappas);
        self
    }

    /// Attach numeric metadata entries.
    pub fn with_metadata(mut self, metadata: BTreeMap<String, f64>) -> Self {
        self.metadata = metadata;
        self
    }
}

/// Configuration for [`run_signal_grid`] / [`run_signal_grid_typed`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct SignalGridOptions {
    /// Compute observed and 5 expected asymptotic upper-limit quantiles (`-2σ..+2σ`, default `true`).
    pub compute_limits: bool,
    /// Compute observed, pre-fit Asimov expected, and post-fit Asimov expected discovery
    /// significances (default `true`).
    pub compute_significance: bool,
    /// Optional lower bound override on the primary POI.
    pub r_min: Option<f64>,
    /// Optional upper bound override on the primary POI.
    pub r_max: Option<f64>,
    /// Blind mode (`--run blind`): never fit observed data; compute only pre-fit expected limits
    /// and pre-fit expected significance (default `false`).
    pub blind: bool,
    /// Evaluate signal points in parallel across CPU cores via `rayon` (default `true`).
    pub parallel: bool,
    /// Asymptotic limit configuration (`cl`, `qtilde`, `rule`, `signal_for_expected`, etc.).
    pub limits_options: LimitsOptions,
    /// Discovery significance configuration (`expect_signal`, `uncapped`, `signal_for_significance`).
    pub significance_options: SignificanceOptions,
}

impl Default for SignalGridOptions {
    fn default() -> Self {
        Self {
            compute_limits: true,
            compute_significance: true,
            r_min: None,
            r_max: None,
            blind: false,
            parallel: true,
            limits_options: LimitsOptions::default(),
            significance_options: SignificanceOptions::default(),
        }
    }
}

impl SignalGridOptions {
    /// Enable or disable observed and expected asymptotic upper-limit computation.
    pub fn with_compute_limits(mut self, compute_limits: bool) -> Self {
        self.compute_limits = compute_limits;
        self
    }

    /// Enable or disable observed and expected discovery significance computation.
    pub fn with_compute_significance(mut self, compute_significance: bool) -> Self {
        self.compute_significance = compute_significance;
        self
    }

    /// Override the primary POI lower bound.
    pub fn with_r_min(mut self, r_min: Option<f64>) -> Self {
        self.r_min = r_min;
        self
    }

    /// Override the primary POI upper bound.
    pub fn with_r_max(mut self, r_max: Option<f64>) -> Self {
        self.r_max = r_max;
        self
    }

    /// Enable or disable blind mode (pre-fit expected limits/significance only).
    pub fn with_blind(mut self, blind: bool) -> Self {
        self.blind = blind;
        self
    }

    /// Enable or disable parallel evaluation across signal points via `rayon`.
    pub fn with_parallel(mut self, parallel: bool) -> Self {
        self.parallel = parallel;
        self
    }

    /// Set the asymptotic limits options used at each signal point.
    pub fn with_limits_options(mut self, limits_options: LimitsOptions) -> Self {
        self.limits_options = limits_options;
        self
    }

    /// Set the discovery significance options used at each signal point.
    pub fn with_significance_options(mut self, significance_options: SignificanceOptions) -> Self {
        self.significance_options = significance_options;
        self
    }
}

/// Per-point statistical inference results from a shared-background signal-grid scan.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignalGridPointResult {
    /// Signal hypothesis label copied from [`SignalPointSpec::label`].
    pub label: String,
    /// Numeric metadata copied from [`SignalPointSpec::metadata`].
    pub metadata: BTreeMap<String, f64>,
    /// Observed upper limit on the primary POI (`None` when blind, disabled, or unbracketable).
    pub observed_limit: Option<f64>,
    /// Expected upper limits in canonical [`QUANTILES`] order:
    /// `[exp-2 (2.5%), exp-1 (16%), exp0 (50%), exp+1 (84%), exp+2 (97.5%)]`.
    pub expected_limits: Option<[f64; 5]>,
    /// Unconstrained best-fit signal strength $\hat{r}$ on observed data (`None` when blind or flat).
    pub r_hat: Option<f64>,
    /// Symmetric Hesse uncertainty $\sigma_{\hat{r}}$ on $\hat{r}$ (`None` when blind or singular).
    pub r_err: Option<f64>,
    /// Observed profile-likelihood discovery significance $Z_{\mathrm{obs}}$ (`None` when blind or disabled).
    pub observed_significance: Option<f64>,
    /// Post-fit frequentist Asimov expected significance (`-t -1 --toysFrequentist --expectSignal`,
    /// `None` when blind or disabled).
    pub expected_significance_postfit: Option<f64>,
    /// Pre-fit nominal Asimov expected significance (`-t -1 --expectSignal`, `None` when disabled).
    pub expected_significance_prefit: Option<f64>,
    /// Total NLL/gradient/HVP optimization evaluations performed for this signal point.
    pub eval_count: usize,
    /// Wall-clock duration in milliseconds for this signal point.
    pub elapsed_ms: f64,
    /// Whether all requested inferences for this signal point succeeded cleanly.
    pub converged: bool,
    /// Optional diagnostic message when a point has zero signal or an unbracketable limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic: Option<String>,
}

/// Complete output of a shared-background signal-grid scan.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignalGridResult {
    /// Wall-clock time (ms) spent fitting and factoring the shared background model once.
    pub shared_bg_fit_ms: f64,
    /// Number of observed background-only ($r = 0$) fits executed (`1` for standard unblinded
    /// grids, `0` when blind or empty).
    pub shared_bg_fits: usize,
    /// Total wall-clock time (ms) for the entire grid scan (shared setup + all points).
    pub total_ms: f64,
    /// Number of evaluated signal points (`points.len()`).
    pub n_points: usize,
    /// Per-point results in the exact input order of `points`.
    pub points: Vec<SignalGridPointResult>,
    /// Optional deterministic run provenance metadata (populated by `api::signal_grid`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<RunProvenance>,
}

impl SignalGridResult {
    /// Convert this result into a schema-clean [`serde_json::Value`] (zero `NaN` / `Infinity`).
    pub fn to_json(&self) -> Value {
        let mut points_json = Vec::with_capacity(self.points.len());
        for pt in &self.points {
            let mut m = Map::new();
            m.insert("label".into(), json!(pt.label));
            let mut meta = Map::new();
            for (k, v) in &pt.metadata {
                if v.is_finite() {
                    meta.insert(k.clone(), json!(v));
                }
            }
            m.insert("metadata".into(), Value::Object(meta));
            m.insert("observed_limit".into(), opt_f64_json(pt.observed_limit));
            m.insert(
                "expected_limits".into(),
                match pt.expected_limits {
                    Some(arr) if arr.iter().all(|v| v.is_finite()) => json!(arr),
                    _ => Value::Null,
                },
            );
            m.insert("r_hat".into(), opt_f64_json(pt.r_hat));
            m.insert("r_err".into(), opt_f64_json(pt.r_err));
            m.insert(
                "observed_significance".into(),
                opt_f64_json(pt.observed_significance),
            );
            m.insert(
                "expected_significance_postfit".into(),
                opt_f64_json(pt.expected_significance_postfit),
            );
            m.insert(
                "expected_significance_prefit".into(),
                opt_f64_json(pt.expected_significance_prefit),
            );
            m.insert("eval_count".into(), json!(pt.eval_count));
            m.insert("elapsed_ms".into(), json!(pt.elapsed_ms));
            m.insert("converged".into(), json!(pt.converged));
            if let Some(diag) = &pt.diagnostic {
                m.insert("diagnostic".into(), json!(diag));
            }
            points_json.push(Value::Object(m));
        }

        let mut root = Map::new();
        root.insert("shared_bg_fit_ms".into(), json!(self.shared_bg_fit_ms));
        root.insert("shared_bg_fits".into(), json!(self.shared_bg_fits));
        root.insert("total_ms".into(), json!(self.total_ms));
        root.insert("n_points".into(), json!(self.n_points));
        root.insert("points".into(), Value::Array(points_json));
        if let Some(prov) = &self.provenance {
            if let Ok(pv) = serde_json::to_value(prov) {
                root.insert("provenance".into(), pv);
            }
        }
        Value::Object(root)
    }

    /// Format a compact human-readable ASCII table summarizing all grid points.
    pub fn summary_table(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "Signal Grid: {} points | shared_bg_fits={} ({:.2} ms) | total={:.2} ms\n",
            self.n_points, self.shared_bg_fits, self.shared_bg_fit_ms, self.total_ms
        ));
        out.push_str(&format!(
            "{:<20} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>8} {:>8}\n",
            "label", "obs_lim", "exp_med", "r_hat", "r_err", "Z_obs", "Z_exp_pf", "evals", "ok"
        ));
        let fmt_opt = |v: Option<f64>| -> String {
            match v {
                Some(x) if x.is_finite() => g(x, 5),
                _ => "-".to_string(),
            }
        };
        for pt in &self.points {
            let exp_med = pt.expected_limits.map(|a| a[2]);
            out.push_str(&format!(
                "{:<20} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>8} {:>8}\n",
                pt.label,
                fmt_opt(pt.observed_limit),
                fmt_opt(exp_med),
                fmt_opt(pt.r_hat),
                fmt_opt(pt.r_err),
                fmt_opt(pt.observed_significance),
                fmt_opt(pt.expected_significance_postfit),
                pt.eval_count,
                if pt.converged { "yes" } else { "no" },
            ));
        }
        out
    }
}

fn opt_f64_json(v: Option<f64>) -> Value {
    match v {
        Some(x) if x.is_finite() => json!(x),
        _ => Value::Null,
    }
}

// ============================================================================
// Equilibrated Cholesky Factorization of Cached Background Hessian
// ============================================================================

/// Equilibrated Cholesky factor $L L^T = D H_{\theta\theta} D$ of the shared background-only
/// nuisance Hessian block, enabling $O(N^2)$ profile-tangent solves per signal point.
#[derive(Debug, Clone)]
struct CachedCholesky {
    diag_scale: Vec<f64>,
    chol: Cholesky<f64, Dyn>,
    free: Vec<usize>,
}

impl CachedCholesky {
    fn from_metric(metric: &Metric) -> Option<Self> {
        let h = metric.hessian();
        let free = metric.free();
        let m = free.len();
        if m == 0 || h.nrows() != m || h.ncols() != m {
            return None;
        }
        let mut diag_scale = Vec::with_capacity(m);
        for i in 0..m {
            let hii = h[(i, i)];
            if !hii.is_finite() || hii <= 1e-18 {
                return None;
            }
            diag_scale.push(1.0 / hii.sqrt());
        }
        let eq = DMatrix::from_fn(m, m, |r, c| diag_scale[r] * h[(r, c)] * diag_scale[c]);
        if !eq.iter().all(|v| v.is_finite()) {
            return None;
        }
        let chol = eq.cholesky()?;
        let l = chol.l();
        for i in 0..m {
            let piv = l[(i, i)];
            if !piv.is_finite() || piv <= 1e-8 {
                return None;
            }
        }
        Some(Self {
            diag_scale,
            chol,
            free: free.to_vec(),
        })
    }

    /// Solve $v_\theta = -H_{\theta\theta}^{-1} H_{\theta r}$ and compute exact Schur-complement
    /// profiled Fisher information $I_r = H_{rr} - H_{r\theta} H_{\theta\theta}^{-1} H_{\theta r}$.
    fn solve_tangent(
        &self,
        hv: &[f64],
        poi_idx: usize,
        n_params: usize,
    ) -> Option<(Vec<f64>, f64)> {
        let m = self.free.len();
        if hv.len() != n_params || poi_idx >= n_params {
            return None;
        }
        let h_rr = hv[poi_idx];
        if !h_rr.is_finite() {
            return None;
        }
        let rhs_eq = DVector::from_fn(m, |i, _| self.diag_scale[i] * hv[self.free[i]]);
        if !rhs_eq.iter().all(|v| v.is_finite()) {
            return None;
        }
        let sol_eq = self.chol.solve(&rhs_eq);
        if !sol_eq.iter().all(|v| v.is_finite()) {
            return None;
        }
        let schur = rhs_eq.dot(&sol_eq);
        let info_r = h_rr - schur;
        if !info_r.is_finite() || info_r <= 0.0 {
            return None;
        }
        let mut tangent = vec![0.0; n_params];
        for (i, &idx) in self.free.iter().enumerate() {
            let v = -self.diag_scale[i] * sol_eq[i];
            if !v.is_finite() {
                return None;
            }
            tangent[idx] = v;
        }
        tangent[poi_idx] = 1.0;
        Some((tangent, info_r))
    }
}

/// Evaluate `(nll, grad, H * e_poi)` at `point` using a single forward-over-reverse HVP.
fn eval_poi_hvp(model: &Model, point: &[f64], poi_idx: usize) -> (f64, Vec<f64>, Option<Vec<f64>>) {
    let n = model.names.len();
    let mut e_poi = vec![0.0; n];
    e_poi[poi_idx] = 1.0;
    if model.exotic_constraints.is_empty() {
        let (v, g, hv) = nll_grad_hvp(model, point, &e_poi);
        let hv_opt = (v.is_finite() && hv.iter().all(|x| x.is_finite())).then_some(hv);
        (v, g, hv_opt)
    } else {
        let (v, g) = model.nll_and_grad(point);
        let hv_opt = Likelihood::hvp(model, point, &e_poi)
            .filter(|hv| v.is_finite() && hv.iter().all(|x| x.is_finite()));
        (v, g, hv_opt)
    }
}

/// Compute exact first-order profile tangent $d\hat{\theta}/dr$, profiled Fisher information
/// $I_r$, and the raw HVP column $H e_r$ at $(r = 0, \hat{\theta}_b)$ via ONE HVP call plus the
/// cached background Cholesky.
#[allow(clippy::type_complexity)]
fn compute_tangent_info_and_hvp(
    model: &Model,
    theta_b: &[f64],
    poi_idx: usize,
    chol: Option<&CachedCholesky>,
    has_free_nuisances: bool,
) -> (f64, Option<Vec<f64>>, Option<f64>, Option<Vec<f64>>) {
    let (nll, grad, hv_opt) = eval_poi_hvp(model, theta_b, poi_idx);
    let g_r = if nll.is_finite() {
        grad.get(poi_idx).copied().unwrap_or(f64::NAN)
    } else {
        f64::NAN
    };
    let Some(hv) = hv_opt else {
        return (g_r, None, None, None);
    };
    if !has_free_nuisances {
        let h_rr = hv[poi_idx];
        if h_rr.is_finite() && h_rr > 0.0 {
            let mut tangent = vec![0.0; model.names.len()];
            tangent[poi_idx] = 1.0;
            return (g_r, Some(tangent), Some(h_rr), Some(hv));
        }
        return (g_r, None, None, Some(hv));
    }
    if let Some(c) = chol {
        if let Some((tangent, info_r)) = c.solve_tangent(&hv, poi_idx, model.names.len()) {
            return (g_r, Some(tangent), Some(info_r), Some(hv));
        }
    }
    (g_r, None, None, Some(hv))
}

/// Assemble the exact bordered full-space Hessian on all non-constant parameters (`free_all`) by
/// combining the cached shared-background nuisance block $H_{\theta\theta}$ with the per-point
/// 1-HVP POI column $[H_{\theta r}; H_{rr}]$ (zero extra HVPs!).
fn build_bordered_hessian(
    model: &Model,
    poi_idx: usize,
    metric_nuis: &Metric,
    hv_poi: &[f64],
) -> Option<(Vec<usize>, DMatrix<f64>)> {
    let n_params = model.names.len();
    if hv_poi.len() != n_params {
        return None;
    }
    let free_all: Vec<usize> = (0..n_params)
        .filter(|k| !model.constant.contains(k))
        .collect();
    if free_all.is_empty() {
        return None;
    }
    let mut nuis_pos = vec![None; n_params];
    for (pos, &idx) in metric_nuis.free().iter().enumerate() {
        if idx < n_params {
            nuis_pos[idx] = Some(pos);
        }
    }
    let h_nuis = metric_nuis.hessian();
    let m = free_all.len();
    let mut h_full = DMatrix::zeros(m, m);
    for (r, &ir) in free_all.iter().enumerate() {
        for (c, &ic) in free_all.iter().enumerate() {
            let val = if ir == poi_idx {
                hv_poi[ic]
            } else if ic == poi_idx {
                hv_poi[ir]
            } else {
                let pr = nuis_pos[ir]?;
                let pc = nuis_pos[ic]?;
                h_nuis[(pr, pc)]
            };
            if !val.is_finite() {
                return None;
            }
            h_full[(r, c)] = val;
        }
    }
    let sym = (&h_full + h_full.transpose()) * 0.5;
    Some((free_all, sym))
}

/// Run an unconstrained global minimization over all non-constant parameters of `model`, using the
/// exact bordered Hessian preconditioner `h_full` whenever available (falling back to
/// `minimize_typed` if needed).
fn minimize_global_with_bordered_hessian(
    model: &Model,
    start: Option<&[f64]>,
    bordered: Option<&(Vec<usize>, DMatrix<f64>)>,
    evals: &mut usize,
) -> EngineResult<(Vec<f64>, f64, Vec<usize>)> {
    if let Some((free_all, h_full)) = bordered {
        let mut full = start
            .map(<[f64]>::to_vec)
            .unwrap_or_else(|| model.initial.clone());
        let bounds: Vec<(f64, f64)> = free_all.iter().map(|&i| model.bounds[i]).collect();
        for (k, &idx) in free_all.iter().enumerate() {
            full[idx] = full[idx].clamp(bounds[k].0, bounds[k].1);
        }
        let x0: Vec<f64> = free_all.iter().map(|&i| full[i]).collect();
        let expand = |x: &[f64]| {
            let mut p = full.clone();
            for (k, &i) in free_all.iter().enumerate() {
                p[i] = x[k];
            }
            p
        };
        let mut full_buf = full.clone();
        let mut nll_scratch = model.new_scratch();
        let mut fg = |x: &[f64]| {
            for (k, &i) in free_all.iter().enumerate() {
                full_buf[i] = x[k];
            }
            let (v, gr) = model.nll_and_grad_with_scratch(&full_buf, &mut nll_scratch);
            let g_free: Vec<f64> = free_all.iter().map(|&i| gr[i]).collect();
            if !v.is_finite() || g_free.iter().any(|c| !c.is_finite()) {
                (f64::INFINITY, vec![0.0; free_all.len()])
            } else {
                (v, g_free)
            }
        };
        let lbfgs_opts = lbfgs::Options {
            max_evaluations: 120,
            ..lbfgs::Options::default()
        };
        let out = lbfgs::minimize_preconditioned(&mut fg, &x0, &bounds, &lbfgs_opts, h_full);
        *evals += out.evaluations;
        let pt = expand(&out.x);
        if out.f.is_finite()
            && out.message.starts_with("CONVERGENCE")
            && crate::fit::is_stationary_with_hessian(
                model,
                free_all,
                h_full,
                &out.x,
                &out.gradient,
                &bounds,
                out.f,
            )
        {
            let at_bound = compute_bound_held_indices(model, &pt);
            return Ok((pt, out.f, at_bound));
        }
        // Fallback from best preconditioned iterate so progress is never wasted
        let seed_pt = if out.f.is_finite() { Some(pt) } else { None };
        let fb = minimize_typed(model, &[], seed_pt.as_deref().or(start), None)?;
        *evals += fb.evaluations;
        return Ok((fb.point, fb.nll, fb.at_bound));
    }

    let res = minimize_typed(model, &[], start, None)?;
    *evals += res.evaluations;
    Ok((res.point, res.nll, res.at_bound))
}

/// Matrix-free quadratic Newton polish (`krylov::hinv_solve`) on the non-bound-held subspace,
/// driving gradient residuals from ~1e-6 down to ~1e-11 in 1-2 matrix-free solves so `r_hat`
/// matches dense Newton `fit::fit` to well below `1e-6` relative even under strong correlations.
fn polish_global_minimum(
    model: &Model,
    point: &mut Vec<f64>,
    nll: &mut f64,
    at_bound: &mut Vec<usize>,
    evals: &mut usize,
) {
    if !nll.is_finite() {
        return;
    }
    let n = model.names.len();
    let mut scratch = model.new_scratch();
    for _step in 0..3 {
        let (cur_nll, grad) = model.nll_and_grad_with_scratch(point, &mut scratch);
        *evals += 1;
        if !cur_nll.is_finite() || grad.iter().any(|g| !g.is_finite()) {
            break;
        }
        *nll = cur_nll;
        *at_bound = compute_bound_held_indices(model, point);

        let mut max_free_g = 0.0_f64;
        let mut n_free_move = 0usize;
        for (k, &gk) in grad.iter().enumerate() {
            if !model.constant.contains(&k) && !at_bound.contains(&k) {
                max_free_g = max_free_g.max(gk.abs());
                n_free_move += 1;
            }
        }
        if n_free_move == 0 || max_free_g <= 1e-10 {
            break;
        }

        if !model.exotic_constraints.is_empty() {
            if let Ok(pol) = fit(model, &[], Some(point), &crate::quiet) {
                *evals += 2;
                if pol.nll.is_finite() && pol.nll <= *nll + 1e-12 {
                    *point = pol.point;
                    *nll = pol.nll;
                    *at_bound = compute_bound_held_indices(model, point);
                }
            }
            break;
        }

        let mut fixed: Vec<usize> = model.constant.clone();
        for &idx in at_bound.iter() {
            if !fixed.contains(&idx) {
                fixed.push(idx);
            }
        }
        let mut neg_g = vec![0.0; n];
        for (k, &gk) in grad.iter().enumerate() {
            if !fixed.contains(&k) {
                neg_g[k] = -gk;
            }
        }
        let max_cg = (2 * n_free_move).clamp(30, 500);
        let Ok(pcg) = hinv_solve(model, point, &fixed, &neg_g, 1e-10, max_cg) else {
            break;
        };
        *evals += pcg.iterations + 1;
        if pcg.negative_curvature || !pcg.solution.iter().all(|v| v.is_finite()) {
            // Fall back to damped dense Newton `fit` if local curvature is indefinite
            if max_free_g > 1e-7 {
                if let Ok(pol) = fit(model, &[], Some(point), &crate::quiet) {
                    *evals += 2;
                    if pol.nll.is_finite() && pol.nll <= *nll + 1e-12 {
                        *point = pol.point;
                        *nll = pol.nll;
                        *at_bound = compute_bound_held_indices(model, point);
                    }
                }
            }
            break;
        }

        let mut accepted = false;
        let poi_idx = model.primary_poi();
        let exact_edm: f64 = (0..n)
            .filter(|k| !fixed.contains(k))
            .map(|k| -0.5 * grad[k] * pcg.solution[k])
            .sum();
        let poi_step = pcg.solution.get(poi_idx).copied().unwrap_or(0.0).abs();
        let poi_scale = point[poi_idx].abs().max(1.0);
        if (0.0..=1e-14).contains(&exact_edm) && poi_step <= 1e-9 * poi_scale {
            break;
        }
        let nll_tol = 1e-14 * cur_nll.abs().max(1.0);
        for alpha in [1.0_f64, 0.5, 0.25, 0.125, 0.0625] {
            let mut cand = point.clone();
            for k in 0..n {
                if !fixed.contains(&k) {
                    let (lo, hi) = model.bounds[k];
                    cand[k] = (point[k] + alpha * pcg.solution[k]).clamp(lo, hi);
                }
            }
            let (cand_nll, cand_g) = model.nll_and_grad_with_scratch(&cand, &mut scratch);
            *evals += 1;
            if !cand_nll.is_finite() {
                continue;
            }
            let cand_max_g = cand_g
                .iter()
                .enumerate()
                .filter(|&(k, _)| !fixed.contains(&k))
                .map(|(_, &v)| v.abs())
                .fold(0.0_f64, f64::max);
            if cand_nll < cur_nll || (cand_nll <= cur_nll + nll_tol && cand_max_g < max_free_g) {
                *point = cand;
                *nll = cand_nll;
                *at_bound = compute_bound_held_indices(model, point);
                accepted = true;
                break;
            }
        }
        if !accepted {
            break;
        }
    }
}

// ============================================================================
// Shared Background Cache (Computed ONCE per Grid!)
// ============================================================================

/// Pre-computed background-only ($r = 0$) fit, Asimov datasets, and factored nuisance Hessians
/// shared across every signal point in a grid scan.
#[derive(Debug, Clone)]
pub struct SharedBackgroundCache {
    work_base: Model,
    poi_idx: usize,
    poi_name: String,
    sig_cells: Vec<usize>,
    bg_invariant: bool,
    has_free_nuisances: bool,
    shared_bg_fits: usize,
    shared_bg_fit_ms: f64,

    // Observed background-only (r = 0) cache (None when blind or not bg_invariant)
    theta_b_obs: Option<Vec<f64>>,
    nll_b_obs: Option<f64>,
    bg_obs_diagnostic: Option<String>,
    metric_b_obs: Option<Arc<Metric>>,
    chol_b_obs: Option<CachedCholesky>,

    // Post-fit background-only Asimov cache (None when blind or not bg_invariant)
    asimov_postfit_data: Option<DataOverlay>,
    nll_b_asimov_postfit: Option<f64>,
    postfit_asimov_exact_at_zero: bool,
    metric_b_asimov_postfit: Option<Arc<Metric>>,
    chol_b_asimov_postfit: Option<CachedCholesky>,

    // Pre-fit background-only Asimov cache (when blind / pre-fit needed and bg_invariant)
    theta_b_prefit: Option<Vec<f64>>,
    asimov_prefit_data: Option<DataOverlay>,
    nll_b_asimov_prefit: Option<f64>,
    prefit_asimov_exact_at_zero: bool,
    metric_b_asimov_prefit: Option<Arc<Metric>>,
    chol_b_asimov_prefit: Option<CachedCholesky>,
}

impl SharedBackgroundCache {
    /// Build the shared background-only cache ONCE for `base_model` and `opts`.
    pub fn build(base_model: &Model, opts: &SignalGridOptions) -> EngineResult<Self> {
        let t0 = Instant::now();
        validate_options_and_model(base_model, opts)?;

        let mut work_base = base_model.clone();
        if work_base.lnn_groups().is_none() {
            work_base.rebuild_lnn_groups();
        }
        let poi_idx = work_base.primary_poi();
        let poi_name = work_base.poi.clone();
        apply_poi_bounds(&mut work_base, opts.r_min, opts.r_max)?;

        let sig_cells = signal_cell_indices(&work_base);
        let bg_invariant = sig_cells
            .iter()
            .all(|&c| work_base.cell_yield_scale[c] == YieldScale::Param(poi_idx));
        let has_free_nuisances =
            (0..work_base.names.len()).any(|k| k != poi_idx && !work_base.constant.contains(&k));

        let blind_limits = opts.blind || opts.limits_options.blind;
        let need_obs_bg =
            !opts.blind && (opts.compute_significance || !opts.compute_limits || !blind_limits);
        let need_prefit_bg = (opts.compute_limits && blind_limits) || opts.compute_significance;

        let mut shared_bg_fits = 0usize;
        let mut theta_b_obs = None;
        let mut nll_b_obs = None;
        let mut bg_obs_diagnostic = None;
        let mut metric_b_obs = None;
        let mut chol_b_obs = None;

        let mut asimov_postfit_data = None;
        let mut nll_b_asimov_postfit = None;
        let mut postfit_asimov_exact_at_zero = false;
        let mut metric_b_asimov_postfit = None;
        let mut chol_b_asimov_postfit = None;

        let fixed_r0 = [(poi_name.clone(), 0.0)];

        if need_obs_bg && bg_invariant {
            let b_fit = fit(&work_base, &fixed_r0, None, &crate::quiet)?;
            let (b_point, b_nll) = if b_fit.nll.is_finite() {
                if !b_fit.converged {
                    bg_obs_diagnostic = Some(format!(
                        "shared background-only fit at {} = 0 did not converge ({}; EDM = {})",
                        poi_name,
                        b_fit.message,
                        g(b_fit.edm, 4)
                    ));
                }
                (b_fit.point, b_fit.nll)
            } else {
                let fallback = minimize_typed(&work_base, &fixed_r0, None, None)?;
                if !fallback.nll.is_finite() {
                    return Err(EngineError::non_finite(
                        "signal_grid",
                        format!(
                            "background-only fit at {} = 0 produced non-finite NLL",
                            poi_name
                        ),
                    ));
                }
                if !fallback.converged {
                    bg_obs_diagnostic = Some(format!(
                        "shared background-only fallback fit at {} = 0 did not converge",
                        poi_name
                    ));
                }
                (fallback.point, fallback.nll)
            };
            shared_bg_fits = 1;

            let m_obs = Metric::from_model(&work_base, &b_point, &fixed_r0).map(Arc::new);
            let c_obs = m_obs.as_deref().and_then(CachedCholesky::from_metric);

            // Build shared post-fit background-only Asimov dataset at (r = 0, theta_b_obs)
            let (data_overlay, clipped_gobs, clamped_counts) =
                build_postfit_asimov_overlay(&work_base, &b_point);
            let asimov_model = work_base.with_data_overlay(data_overlay.clone());
            let (nll_a, grad_a) = asimov_model.nll_and_grad(&b_point);
            let exact_a = is_asimov_exact_minimum(
                &asimov_model,
                &b_point,
                0.0,
                nll_a,
                &grad_a,
                clipped_gobs,
                clamped_counts,
            );

            let m_asimov = Metric::from_model(&asimov_model, &b_point, &fixed_r0).map(Arc::new);
            let c_asimov = m_asimov.as_deref().and_then(CachedCholesky::from_metric);

            theta_b_obs = Some(b_point);
            nll_b_obs = Some(b_nll);
            metric_b_obs = m_obs;
            chol_b_obs = c_obs;

            asimov_postfit_data = Some(data_overlay);
            nll_b_asimov_postfit = Some(nll_a);
            postfit_asimov_exact_at_zero = exact_a;
            metric_b_asimov_postfit = m_asimov;
            chol_b_asimov_postfit = c_asimov;
        }

        let mut theta_b_prefit = None;
        let mut asimov_prefit_data = None;
        let mut nll_b_asimov_prefit = None;
        let mut prefit_asimov_exact_at_zero = false;
        let mut metric_b_asimov_prefit = None;
        let mut chol_b_asimov_prefit = None;

        if need_prefit_bg && bg_invariant {
            let nom0 = work_base.nominal(0.0);
            let counts_pre = work_base.bin_yields(&nom0, true);
            let clamped_pre = counts_pre.iter().any(|&v| !v.is_finite() || v < 0.0);
            let data_pre = DataOverlay {
                n_obs: counts_pre,
                gobs: work_base.gobs.clone(),
                bb_gobs: work_base.bb_gobs.clone(),
            };
            let asimov_pre = work_base.with_data_overlay(data_pre.clone());
            let (nll_pre, grad_pre) = asimov_pre.nll_and_grad(&nom0);
            let exact_pre = is_asimov_exact_minimum(
                &asimov_pre,
                &nom0,
                0.0,
                nll_pre,
                &grad_pre,
                false,
                clamped_pre,
            );
            let m_pre = Metric::from_model(&asimov_pre, &nom0, &fixed_r0).map(Arc::new);
            let c_pre = m_pre.as_deref().and_then(CachedCholesky::from_metric);

            theta_b_prefit = Some(nom0);
            asimov_prefit_data = Some(data_pre);
            nll_b_asimov_prefit = Some(nll_pre);
            prefit_asimov_exact_at_zero = exact_pre;
            metric_b_asimov_prefit = m_pre;
            chol_b_asimov_prefit = c_pre;
        }

        let shared_bg_fit_ms = t0.elapsed().as_secs_f64() * 1e3;

        Ok(Self {
            work_base,
            poi_idx,
            poi_name,
            sig_cells,
            bg_invariant,
            has_free_nuisances,
            shared_bg_fits,
            shared_bg_fit_ms,
            theta_b_obs,
            nll_b_obs,
            bg_obs_diagnostic,
            metric_b_obs,
            chol_b_obs,
            asimov_postfit_data,
            nll_b_asimov_postfit,
            postfit_asimov_exact_at_zero,
            metric_b_asimov_postfit,
            chol_b_asimov_postfit,
            theta_b_prefit,
            asimov_prefit_data,
            nll_b_asimov_prefit,
            prefit_asimov_exact_at_zero,
            metric_b_asimov_prefit,
            chol_b_asimov_prefit,
        })
    }

    /// Number of observed background-only fits executed during cache construction.
    pub fn shared_bg_fits(&self) -> usize {
        self.shared_bg_fits
    }

    /// Wall-clock duration (ms) of shared background cache construction.
    pub fn shared_bg_fit_ms(&self) -> f64 {
        self.shared_bg_fit_ms
    }

    /// Whether all signal cells scale strictly as `YieldScale::Param(primary_poi)`, guaranteeing
    /// exact mathematical invariance of the $r = 0$ background-only model across all points.
    pub fn is_bg_invariant(&self) -> bool {
        self.bg_invariant
    }

    /// Cached converged observed background-only parameter vector $\hat{\theta}_b$.
    pub fn theta_b_obs(&self) -> Option<&[f64]> {
        self.theta_b_obs.as_deref()
    }

    /// Cached observed background-only minimum $\mathrm{NLL}(0, \hat{\theta}_b)$.
    pub fn nll_b_obs(&self) -> Option<f64> {
        self.nll_b_obs
    }

    /// Optional diagnostic recorded if the shared background-only fit at $r = 0$ did not converge
    /// cleanly (`REV-50`).
    pub fn bg_obs_diagnostic(&self) -> Option<&str> {
        self.bg_obs_diagnostic.as_deref()
    }

    /// Cached post-fit background-only Asimov minimum $\mathrm{NLL}_A(0, \hat{\theta}_b)$.
    pub fn nll_b_asimov_postfit(&self) -> Option<f64> {
        self.nll_b_asimov_postfit
    }

    /// Cached pre-fit background-only Asimov minimum $\mathrm{NLL}_{A,\text{pre}}(0, \theta_0)$.
    pub fn nll_b_asimov_prefit(&self) -> Option<f64> {
        self.nll_b_asimov_prefit
    }

    /// Cached observed background-only nuisance curvature [`Metric`].
    pub fn metric_b_obs(&self) -> Option<&Arc<Metric>> {
        self.metric_b_obs.as_ref()
    }

    /// Cached post-fit background-only Asimov nuisance curvature [`Metric`].
    pub fn metric_b_asimov_postfit(&self) -> Option<&Arc<Metric>> {
        self.metric_b_asimov_postfit.as_ref()
    }

    /// Cached pre-fit background-only Asimov nuisance curvature [`Metric`].
    pub fn metric_b_asimov_prefit(&self) -> Option<&Arc<Metric>> {
        self.metric_b_asimov_prefit.as_ref()
    }

    /// Indices into `Model::cells` that carry signal processes.
    pub fn signal_cell_indices(&self) -> &[usize] {
        &self.sig_cells
    }
}

/// Build the post-fit Asimov [`DataOverlay`] at parameter vector `point`, returning
/// `(overlay, any_gobs_clipped, any_count_clamped)`.
fn build_postfit_asimov_overlay(model: &Model, point: &[f64]) -> (DataOverlay, bool, bool) {
    let nu_c = model.cell_coeffs(point);
    let nu_b = model.sum_by_bin(model.cell_yields(point).into_iter());
    let (x, t) = model.bb_profile(&nu_c, &nu_b);
    let mut clamped_counts = false;
    let counts: Vec<f64> = (0..model.bins.len())
        .map(|j| {
            let raw = nu_b[j] + t[j] * x[j];
            if !raw.is_finite() || raw < 0.0 {
                clamped_counts = true;
                if raw.is_nan() {
                    f64::NAN
                } else {
                    0.0
                }
            } else {
                raw
            }
        })
        .collect();

    let mut gobs = model.gobs.clone();
    let mut clipped_gobs = false;
    for k in model
        .constraints
        .iter()
        .map(|c| c.index)
        .chain(model.poisson.iter().copied())
    {
        if !model.is_constraint_ignored(k) {
            let clamped = point[k].clamp(model.gobs_bounds[k].0, model.gobs_bounds[k].1);
            if (clamped - point[k]).abs() > 1e-12 {
                clipped_gobs = true;
            }
            gobs[k] = clamped;
        }
    }

    (
        DataOverlay {
            n_obs: counts,
            gobs,
            bb_gobs: x,
        },
        clipped_gobs,
        clamped_counts,
    )
}

/// Verify via Gibbs' inequality + stationarity whether `(poi = target_r, point)` is provably the
/// exact global minimum of `asimov_model`.
fn is_asimov_exact_minimum(
    asimov_model: &Model,
    point: &[f64],
    target_r: f64,
    nll: f64,
    grad: &[f64],
    clipped_gobs: bool,
    clamped_counts: bool,
) -> bool {
    if clipped_gobs || clamped_counts || !nll.is_finite() {
        return false;
    }
    if !asimov_model.formula_constraints.is_empty()
        || !asimov_model.exotic_constraints.is_empty()
        || asimov_model.flat_param_prior
        || asimov_model.bb_frozen.iter().any(Option::is_some)
    {
        return false;
    }
    let poi_idx = asimov_model.primary_poi();
    let (poi_lo, poi_hi) = asimov_model.bounds[poi_idx];
    if target_r < poi_lo || target_r > poi_hi {
        return false;
    }
    for (k, (&v, &(lo, hi))) in point.iter().zip(&asimov_model.bounds).enumerate() {
        if !v.is_finite() || v < lo - 1e-12 || v > hi + 1e-12 {
            return false;
        }
        if k != poi_idx && !asimov_model.constant.contains(&k) {
            if let Some(&gk) = grad.get(k) {
                if !gk.is_finite() {
                    return false;
                }
                let at_lo = v <= lo + 1e-12 && gk >= -1e-9;
                let at_hi = v >= hi - 1e-12 && gk <= 1e-9;
                if gk.abs() > 1e-8 && !at_lo && !at_hi {
                    return false;
                }
            }
        }
    }
    // Every Gaussian and Poisson constraint (including any `param` line on `r` itself) must be
    // centered exactly on `point[k]`.
    for c in &asimov_model.constraints {
        if !asimov_model.is_constraint_ignored(c.index)
            && (point[c.index] - asimov_model.gobs[c.index]).abs() > 1e-12
        {
            return false;
        }
    }
    for &k in &asimov_model.poisson {
        if !asimov_model.is_constraint_ignored(k) && (point[k] - asimov_model.gobs[k]).abs() > 1e-12
        {
            return false;
        }
    }
    true
}

// ============================================================================
// Signal Overlay Construction & Validation
// ============================================================================

/// Return the canonical indices of all signal cells in `model` (`model.is_signal[i] == true`).
pub fn signal_cell_indices(model: &Model) -> Vec<usize> {
    model
        .is_signal
        .iter()
        .enumerate()
        .filter_map(|(i, &is_sig)| is_sig.then_some(i))
        .collect()
}

/// Resolve and validate a [`SignalPointSpec`] against `base_model`, returning the positional
/// signal rates vector (length = `sig_cells.len()`).
fn validate_and_resolve_point(
    base_model: &Model,
    sig_cells: &[usize],
    spec: &SignalPointSpec,
) -> EngineResult<Vec<f64>> {
    let n_sig = sig_cells.len();
    if n_sig == 0 {
        return Err(EngineError::invalid_argument(
            "signal_grid",
            "base model has no signal cells",
        ));
    }
    for (k, &v) in &spec.metadata {
        if !v.is_finite() {
            return Err(EngineError::invalid_argument(
                "signal_grid",
                format!(
                    "point '{}': metadata '{}' must be finite, got {v}",
                    spec.label, k
                ),
            ));
        }
    }

    let rates = match &spec.signal_rates {
        SignalRates::ByCell(vec) => {
            if vec.len() != n_sig {
                return Err(EngineError::invalid_argument(
                    "signal_grid",
                    format!(
                        "point '{}': signal_rates length ({}) does not match base model signal cell count ({n_sig})",
                        spec.label,
                        vec.len()
                    ),
                ));
            }
            for (idx, &v) in vec.iter().enumerate() {
                if !v.is_finite() || v < 0.0 {
                    return Err(EngineError::invalid_argument(
                        "signal_grid",
                        format!(
                            "point '{}': signal_rates[{idx}] must be finite and >= 0, got {v}",
                            spec.label
                        ),
                    ));
                }
            }
            vec.clone()
        }
        SignalRates::ByKey(map) => {
            let mut by_bin_proc: HashMap<(&str, &str), usize> = HashMap::with_capacity(n_sig);
            let mut by_bin: HashMap<&str, Vec<usize>> = HashMap::new();
            for (sig_pos, &cell_idx) in sig_cells.iter().enumerate() {
                let (ref bin, ref proc_name) = base_model.cells[cell_idx];
                by_bin_proc.insert((bin.as_str(), proc_name.as_str()), sig_pos);
                by_bin.entry(bin.as_str()).or_default().push(sig_pos);
            }
            let mut out = vec![0.0_f64; n_sig];
            let mut assigned = vec![false; n_sig];
            for (key, &val) in map {
                if !val.is_finite() || val < 0.0 {
                    return Err(EngineError::invalid_argument(
                        "signal_grid",
                        format!(
                            "point '{}': signal rate for '{key}' must be finite and >= 0, got {val}",
                            spec.label
                        ),
                    ));
                }
                let sig_pos = if let Some((bin_k, proc_k)) = key.split_once('/') {
                    by_bin_proc.get(&(bin_k, proc_k)).copied().ok_or_else(|| {
                        EngineError::invalid_argument(
                            "signal_grid",
                            format!(
                                "point '{}': unknown signal cell key '{key}' (no matching signal bin/process)",
                                spec.label
                            ),
                        )
                    })?
                } else {
                    match by_bin.get(key.as_str()) {
                        Some(list) if list.len() == 1 => list[0],
                        Some(list) => {
                            return Err(EngineError::invalid_argument(
                                "signal_grid",
                                format!(
                                    "point '{}': ambiguous bin key '{key}' has {} signal processes; qualify as 'bin/process'",
                                    spec.label,
                                    list.len()
                                ),
                            ));
                        }
                        None => {
                            return Err(EngineError::invalid_argument(
                                "signal_grid",
                                format!("point '{}': unknown signal bin key '{key}'", spec.label),
                            ));
                        }
                    }
                };
                if assigned[sig_pos] {
                    let (ref bin, ref proc_name) = base_model.cells[sig_cells[sig_pos]];
                    return Err(EngineError::invalid_argument(
                        "signal_grid",
                        format!(
                            "point '{}': duplicate signal rate specified for '{bin}/{proc_name}'",
                            spec.label
                        ),
                    ));
                }
                assigned[sig_pos] = true;
                out[sig_pos] = val;
            }
            out
        }
    };

    if let Some(errs) = &spec.signal_rel_errs {
        if errs.len() != n_sig {
            return Err(EngineError::invalid_argument(
                "signal_grid",
                format!(
                    "point '{}': signal_rel_errs length ({}) does not match base model signal cell count ({n_sig})",
                    spec.label,
                    errs.len()
                ),
            ));
        }
        for (idx, &e) in errs.iter().enumerate() {
            if !e.is_finite() || e < 0.0 {
                return Err(EngineError::invalid_argument(
                    "signal_grid",
                    format!(
                        "point '{}': signal_rel_errs[{idx}] must be finite and >= 0, got {e}",
                        spec.label
                    ),
                ));
            }
        }
    }

    for (syst_name, overrides) in &spec.signal_lnn_overrides {
        if !base_model.lnn_names.iter().any(|n| n == syst_name) {
            return Err(EngineError::invalid_argument(
                "signal_grid",
                format!(
                    "point '{}': signal_lnn_overrides references unknown lnN systematic '{syst_name}'",
                    spec.label
                ),
            ));
        }
        if overrides.len() != n_sig {
            return Err(EngineError::invalid_argument(
                "signal_grid",
                format!(
                    "point '{}': signal_lnn_overrides['{syst_name}'] length ({}) does not match signal cell count ({n_sig})",
                    spec.label,
                    overrides.len()
                ),
            ));
        }
        for (idx, opt_k) in overrides.iter().enumerate() {
            if let Some((kd, ku)) = *opt_k {
                if !kd.is_finite() || kd <= 0.0 || !ku.is_finite() || ku <= 0.0 {
                    return Err(EngineError::invalid_argument(
                        "signal_grid",
                        format!(
                            "point '{}': signal_lnn_overrides['{syst_name}'][{idx}] must have finite positive (kappa_down, kappa_up), got ({kd}, {ku})",
                            spec.label
                        ),
                    ));
                }
            }
        }
    }

    Ok(rates)
}

/// Apply a [`SignalPointSpec`] onto `base_model` in memory (zero card reparsing or disk I/O),
/// updating signal cell rates, signal template shapes/morphs, relative MC errors, and optional
/// per-point `lnN` overrides while leaving all background cells and systematics identical.
pub fn apply_signal_point(base_model: &Model, spec: &SignalPointSpec) -> EngineResult<Model> {
    let sig_cells = signal_cell_indices(base_model);
    let resolved_rates = validate_and_resolve_point(base_model, &sig_cells, spec)?;
    apply_resolved_signal_point(base_model, &sig_cells, &resolved_rates, spec)
}

fn apply_resolved_signal_point(
    base_model: &Model,
    sig_cells: &[usize],
    resolved_rates: &[f64],
    spec: &SignalPointSpec,
) -> EngineResult<Model> {
    let mut m = base_model.clone();
    let n_cells = m.cells.len();
    let mut sig_pos_of_cell = vec![None; n_cells];
    for (pos, &cell_idx) in sig_cells.iter().enumerate() {
        sig_pos_of_cell[cell_idx] = Some(pos);
    }

    let st = m.structure_mut();
    let mut in_template = vec![false; n_cells];

    // 1. Update signal templates (preserving relative shape morphs & per-bin relative MC errors)
    for t in &mut st.templates {
        let has_sig = t.cells.iter().any(|&c| sig_pos_of_cell[c].is_some());
        if !has_sig {
            continue;
        }
        let mut new_bin_yields = Vec::with_capacity(t.cells.len());
        for &c in &t.cells {
            in_template[c] = true;
            let y = match sig_pos_of_cell[c] {
                Some(pos) => resolved_rates[pos],
                None => st.rate[c],
            };
            new_bin_yields.push(y);
        }
        let new_integral: f64 = new_bin_yields.iter().sum();
        let old_h0 = t.h0.clone();
        let old_integral = t.integral;
        let old_rel_errs: Vec<f64> = t.cells.iter().map(|&c| st.rel_err[c]).collect();

        if new_integral > 0.0 {
            t.integral = new_integral;
            for (b, &c) in t.cells.iter().enumerate() {
                st.rate[c] = new_integral;
                let new_y = new_bin_yields[b];
                let new_h0_b = match t.mode {
                    TemplateMode::Density => new_y / new_integral,
                    TemplateMode::Events | TemplateMode::Unnormalized => new_y,
                };
                t.h0[b] = new_h0_b;

                let new_err_coeff = if let Some(errs) = &spec.signal_rel_errs {
                    match sig_pos_of_cell[c] {
                        Some(pos) => errs[pos] * (new_y / new_integral),
                        None => old_rel_errs[b],
                    }
                } else {
                    let old_y = match t.mode {
                        TemplateMode::Density => old_h0[b] * old_integral,
                        TemplateMode::Events | TemplateMode::Unnormalized => old_h0[b],
                    };
                    if old_y > 0.0 && old_integral > 0.0 {
                        let old_rel_bin = (old_rel_errs[b] * old_integral) / old_y;
                        old_rel_bin * (new_y / new_integral)
                    } else {
                        0.0
                    }
                };
                st.rel_err[c] = new_err_coeff;
                if b < t.err.len() {
                    t.err[b] = new_err_coeff;
                }

                if !t.log {
                    for morph in &mut t.morphs {
                        if old_h0[b] > 0.0 {
                            let scale = new_h0_b / old_h0[b];
                            morph.diff[b] *= scale;
                            morph.sum[b] *= scale;
                        } else {
                            morph.diff[b] = 0.0;
                            morph.sum[b] = 0.0;
                        }
                    }
                }
            }
        } else {
            for (b, &c) in t.cells.iter().enumerate() {
                st.rate[c] = 0.0;
                if spec.signal_rel_errs.is_some() {
                    st.rel_err[c] = 0.0;
                    if b < t.err.len() {
                        t.err[b] = 0.0;
                    }
                }
            }
        }
    }

    // 2. Update plain counting signal cells (not inside any Template)
    for (sig_pos, &cell_idx) in sig_cells.iter().enumerate() {
        if in_template[cell_idx] {
            continue;
        }
        st.rate[cell_idx] = resolved_rates[sig_pos];
        if let Some(errs) = &spec.signal_rel_errs {
            st.rel_err[cell_idx] = errs[sig_pos];
        }
    }

    // 3. Apply optional signal-cell `lnN` systematic overrides (keeping `cells` sorted ascending)
    for (syst_name, overrides) in &spec.signal_lnn_overrides {
        let lnn_idx = st
            .lnn_names
            .iter()
            .position(|n| n == syst_name)
            .ok_or_else(|| {
                EngineError::invalid_argument(
                    "signal_grid",
                    format!(
                        "point '{}': unknown lnN systematic '{syst_name}'",
                        spec.label
                    ),
                )
            })?;
        let col = &mut st.lnn[lnn_idx];
        for (sig_pos, opt_k) in overrides.iter().enumerate() {
            let Some((kd, ku)) = *opt_k else {
                continue;
            };
            let cell_u32 = sig_cells[sig_pos] as u32;
            let (log_hi, log_lo) = (ku.ln(), -kd.ln());
            if log_hi == 0.0 && log_lo == 0.0 {
                if let Ok(pos) = col.cells.binary_search(&cell_u32) {
                    col.cells.remove(pos);
                    col.log_hi.remove(pos);
                    col.log_lo.remove(pos);
                    col.avg.remove(pos);
                    col.halfdiff.remove(pos);
                }
            } else {
                let avg = 0.5 * (log_hi + log_lo);
                let halfdiff = 0.5 * (log_hi - log_lo);
                match col.cells.binary_search(&cell_u32) {
                    Ok(pos) => {
                        col.log_hi[pos] = log_hi;
                        col.log_lo[pos] = log_lo;
                        col.avg[pos] = avg;
                        col.halfdiff[pos] = halfdiff;
                    }
                    Err(pos) => {
                        col.cells.insert(pos, cell_u32);
                        col.log_hi.insert(pos, log_hi);
                        col.log_lo.insert(pos, log_lo);
                        col.avg.insert(pos, avg);
                        col.halfdiff.insert(pos, halfdiff);
                    }
                }
            }
        }
    }

    m.rebuild_lnn_groups();
    Ok(m)
}

// ============================================================================
// Options & Bounds Validation Helpers
// ============================================================================

/// Verify that `base_model` satisfies the shared-background structural invariance contract
/// (`REV-10`): no per-process `autoMCStats` (`CellStat`) parameters in bins carrying signal cells
/// and no vertical shape morphing systematics (`Template::morphs`) on signal templates.
fn validate_signal_grid_structural_invariance(base_model: &Model) -> EngineResult<()> {
    let n_bins = base_model.bins.len();
    let mut sig_bins = vec![false; n_bins];
    for (c, &is_sig) in base_model.is_signal.iter().enumerate() {
        if is_sig {
            let b = base_model.cell_bin[c];
            if b < n_bins {
                sig_bins[b] = true;
            }
        }
    }

    // 1. Per-process `autoMCStats` (`CellStat`) in any bin carrying a signal cell.
    // Checking the bin (not only `is_signal[cs.cell]`) also catches base cards whose signal is
    // empty in a below-threshold bin (`mcs1e9` empty-base-signal bins) while another point in the
    // grid populates that bin and would need its own per-process signal stat parameter.
    let mut bad_cell_stats: Vec<String> = Vec::new();
    let mut bad_cell_stat_count = 0usize;
    for cs in &base_model.cell_stats {
        let in_sig_cell = base_model.is_signal.get(cs.cell).copied().unwrap_or(false);
        let in_sig_bin = base_model
            .cell_bin
            .get(cs.cell)
            .and_then(|&b| sig_bins.get(b).copied())
            .unwrap_or(false);
        if in_sig_cell || in_sig_bin {
            bad_cell_stat_count += 1;
            if bad_cell_stats.len() < 4 {
                let pname = base_model
                    .names
                    .get(cs.param)
                    .cloned()
                    .unwrap_or_else(|| format!("param#{}", cs.param));
                bad_cell_stats.push(pname);
            }
        }
    }
    if bad_cell_stat_count > 0 {
        return Err(EngineError::unsupported(
            "signal_grid_per_process_mc_stats",
            format!(
                "signal-grid does not support base models with per-process signal autoMCStats (CellStat) parameters in signal bins (found {bad_cell_stat_count}, e.g. {}); per-process Gaussian/Poisson stat kinds and counts depend on the base signal hypothesis. Switch to merged `autoMCStats 0` (BB-lite) or run each per-signal datacard independently.",
                bad_cell_stats.join(", ")
            ),
        ));
    }

    // 2. Vertical shape morphing systematics on signal templates.
    let mut sig_morph_names: Vec<String> = Vec::new();
    for t in &base_model.templates {
        if t.morphs.is_empty() {
            continue;
        }
        let touches_signal = t
            .cells
            .iter()
            .any(|&c| base_model.is_signal.get(c).copied().unwrap_or(false));
        if touches_signal {
            for m in &t.morphs {
                if !sig_morph_names.contains(&m.name) {
                    sig_morph_names.push(m.name.clone());
                }
            }
        }
    }
    if !sig_morph_names.is_empty() {
        let preview: Vec<&str> = sig_morph_names.iter().take(6).map(String::as_str).collect();
        let suffix = if sig_morph_names.len() > 6 {
            ", ..."
        } else {
            ""
        };
        return Err(EngineError::unsupported(
            "signal_grid_signal_shape_morphs",
            format!(
                "signal-grid does not support signal shape systematics (vertical morphs on signal templates: {}{suffix}); per-point overlays cannot vary signal shape morphs independently of the base card. Use merged `autoMCStats 0` with `signal_lnn_overrides` or run each per-signal datacard independently.",
                preview.join(", ")
            ),
        ));
    }

    Ok(())
}

/// Validate that `card` does not declare `autoMCStats <threshold> 1` (`include_signal = true`
/// with `threshold > 0`) on any channel carrying a signal process (`REV-10`).
///
/// Varying signal yields across signal-grid points can flip bins across `threshold` between merged
/// Barlow–Beeston-lite and per-process MC-stat parameters, breaking the shared-background model
/// structure assumption.
pub(crate) fn validate_card_auto_mc_stats_for_signal_grid(
    card: &crate::datacard::Datacard,
    base_model: &Model,
    point_label: Option<&str>,
) -> EngineResult<()> {
    if card.shapes.is_empty() || card.auto_mc_stats.is_empty() {
        return Ok(());
    }
    let mut sig_channels: Vec<&str> = Vec::new();
    for (c, &is_sig) in base_model.is_signal.iter().enumerate() {
        if is_sig {
            let ch = base_model.channel_of[base_model.cell_bin[c]].as_str();
            if !sig_channels.contains(&ch) {
                sig_channels.push(ch);
            }
        }
    }
    for a in &card.auto_mc_stats {
        if a.include_signal
            && a.threshold > 0.0
            && sig_channels
                .iter()
                .any(|ch| glob_match_channel(&a.channel, ch))
        {
            let prefix = point_label
                .map(|lbl| format!("point '{lbl}': "))
                .unwrap_or_default();
            return Err(EngineError::unsupported(
                "signal_grid_auto_mc_stats_include_signal",
                format!(
                    "{prefix}signal-grid does not support `autoMCStats {} 1` (include-signal=1 with threshold > 0 on channel '{}') because signal yields can switch bins between merged BB-lite and per-process MC-stat parameters across points. Use merged `autoMCStats 0` or run each per-signal datacard independently.",
                    g(a.threshold, 6),
                    a.channel
                ),
            ));
        }
    }
    Ok(())
}

fn validate_options_and_model(base_model: &Model, opts: &SignalGridOptions) -> EngineResult<()> {
    base_model.validate_likelihood_typed()?;
    validate_signal_grid_structural_invariance(base_model)?;
    if let Some(lo) = opts.r_min {
        if !lo.is_finite() {
            return Err(EngineError::invalid_argument(
                "signal_grid",
                format!("r_min must be finite, got {lo}"),
            ));
        }
    }
    if let Some(hi) = opts.r_max {
        if !hi.is_finite() {
            return Err(EngineError::invalid_argument(
                "signal_grid",
                format!("r_max must be finite, got {hi}"),
            ));
        }
    }
    if let (Some(lo), Some(hi)) = (opts.r_min, opts.r_max) {
        if lo > hi {
            return Err(EngineError::invalid_argument(
                "signal_grid",
                format!("r_min ({lo}) must be <= r_max ({hi})"),
            ));
        }
    }
    if opts.compute_limits {
        validate_cl_typed(opts.limits_options.cl)?;
        if !opts.limits_options.signal_for_expected.is_finite() {
            return Err(EngineError::invalid_argument(
                "signal_grid",
                format!(
                    "limits_options.signal_for_expected must be finite, got {}",
                    opts.limits_options.signal_for_expected
                ),
            ));
        }
        if opts.limits_options.expected_only && opts.limits_options.observed_only {
            return Err(EngineError::invalid_argument(
                "signal_grid",
                "limits_options: expected_only and observed_only cannot both be true",
            ));
        }
        if (opts.blind || opts.limits_options.blind) && opts.limits_options.observed_only {
            return Err(EngineError::invalid_argument(
                "signal_grid",
                "blind and observed_only cannot both be true",
            ));
        }
    }
    if opts.compute_significance {
        if !opts.significance_options.expect_signal.is_finite() {
            return Err(EngineError::invalid_argument(
                "signal_grid",
                format!(
                    "significance_options.expect_signal must be finite, got {}",
                    opts.significance_options.expect_signal
                ),
            ));
        }
        if !opts
            .significance_options
            .signal_for_significance
            .is_finite()
        {
            return Err(EngineError::invalid_argument(
                "signal_grid",
                format!(
                    "significance_options.signal_for_significance must be finite, got {}",
                    opts.significance_options.signal_for_significance
                ),
            ));
        }
    }
    Ok(())
}

fn apply_poi_bounds(model: &mut Model, r_min: Option<f64>, r_max: Option<f64>) -> EngineResult<()> {
    let idx = model.primary_poi();
    let (mut lo, mut hi) = model.bounds[idx];
    if let Some(new_lo) = r_min {
        lo = new_lo;
    }
    if let Some(new_hi) = r_max {
        hi = new_hi;
    }
    if lo > hi {
        return Err(EngineError::invalid_argument(
            "signal_grid",
            format!("POI bounds [{}, {}] are inverted", g(lo, 6), g(hi, 6)),
        ));
    }
    model.bounds[idx] = (lo, hi);
    Ok(())
}

fn prepare_asimov_poi_bounds(model: &Model, mu0: f64, qtilde: bool) -> EngineResult<Model> {
    let poi_idx = model.primary_poi();
    let (cur_lo, cur_hi) = model.bounds[poi_idx];
    let new_lo = if mu0 == 0.0 {
        0.0
    } else if qtilde {
        0.0_f64.min(mu0)
    } else if cur_lo > 0.0_f64.min(mu0) {
        f64::NEG_INFINITY
    } else {
        cur_lo
    };
    let new_hi = if cur_hi < mu0 { f64::INFINITY } else { cur_hi };
    if new_lo > new_hi {
        return Err(EngineError::invalid_argument(
            "signal_grid",
            format!(
                "r_max ({}) must be >= {} when qtilde={}",
                g(cur_hi, 6),
                g(new_lo, 6),
                if qtilde { 1 } else { 0 }
            ),
        ));
    }
    let mut out = model.clone();
    out.bounds[poi_idx] = (new_lo, new_hi);
    Ok(out)
}

fn prepare_data_poi_bounds(model: &Model, qtilde: bool) -> EngineResult<Model> {
    let poi_idx = model.primary_poi();
    let (cur_lo, cur_hi) = model.bounds[poi_idx];
    let new_lo = if qtilde {
        0.0
    } else if cur_lo >= 0.0 {
        f64::NEG_INFINITY
    } else {
        cur_lo
    };
    if new_lo > cur_hi {
        return Err(EngineError::invalid_argument(
            "signal_grid",
            format!(
                "r_max ({}) must be >= {} when qtilde={}",
                g(cur_hi, 6),
                g(new_lo, 6),
                if qtilde { 1 } else { 0 }
            ),
        ));
    }
    let mut out = model.clone();
    out.bounds[poi_idx] = (new_lo, cur_hi);
    Ok(out)
}

// ============================================================================
// Warm-Started Profile Cache Using Shared Background Metric & 1-HVP Tangent
// ============================================================================

/// Check whether a conditional profile fit at `r` should be retried from the global best fit to
/// protect against multi-basin trapping (matching `crate::likelihood::should_retry_from_best`).
fn should_retry_from_best(
    r: f64,
    first_nll: Option<f64>,
    first_converged: bool,
    best_r: f64,
    min_nll: f64,
    memo: &[(f64, f64)],
) -> bool {
    let Some(nll) = first_nll else {
        return true;
    };
    if !nll.is_finite() || !first_converged {
        return true;
    }
    let scale = min_nll.abs().max(nll.abs()).max(1.0);
    let tol = 1e-6 * scale;
    if min_nll.is_finite() && nll < min_nll - tol {
        return true;
    }
    let mut inner: Option<(f64, f64)> = None;
    let mut outer: Option<(f64, f64)> = None;
    if r > best_r {
        for &(x, y) in memo {
            if !y.is_finite() {
                continue;
            }
            if x >= best_r && x < r && inner.is_none_or(|(bx, _)| x > bx) {
                inner = Some((x, y));
            }
            if x > r && outer.is_none_or(|(bx, _)| x < bx) {
                outer = Some((x, y));
            }
        }
    } else if r < best_r {
        for &(x, y) in memo {
            if !y.is_finite() {
                continue;
            }
            if x <= best_r && x > r && inner.is_none_or(|(bx, _)| x < bx) {
                inner = Some((x, y));
            }
            if x < r && outer.is_none_or(|(bx, _)| x > bx) {
                outer = Some((x, y));
            }
        }
    }
    if let Some((_, y_in)) = inner {
        if nll < y_in - tol {
            return true;
        }
    }
    if let Some((_, y_out)) = outer {
        if nll > y_out + tol {
            return true;
        }
    }
    if let (Some((x_in, y_in)), Some((x_out, y_out))) = (inner, outer) {
        let span = x_out - x_in;
        if span.abs() > 1e-12 {
            let t = (r - x_in) / span;
            if t > 1e-6 && t < 1.0 - 1e-6 {
                let secant = y_in + t * (y_out - y_in);
                let chord_scale = (y_out - y_in).abs().max(tol);
                if nll > secant + 1e-3 * chord_scale + tol {
                    return true;
                }
            }
        }
    }
    false
}

/// Fast memoized 1D profile-NLL cache pre-seeded with the shared background-only optimum,
/// cached nuisance curvature [`Metric`], and 1-HVP profile tangent $d\hat{\theta}/dr$.
struct WarmProfile<'a> {
    model: &'a Model,
    poi_name: String,
    poi_idx: usize,
    best_r: f64,
    best_point: Vec<f64>,
    best_at_bound: Vec<usize>,
    min_nll: f64,
    metric: Option<&'a Metric>,
    tangent_dr: Option<Vec<f64>>,
    info_r: Option<f64>,
    solutions: Vec<(f64, Vec<f64>)>,
    memo: Vec<(f64, f64)>,
    evals: usize,
    diagnostics: Vec<String>,
    scratch: crate::model::NllScratch,
}

impl<'a> WarmProfile<'a> {
    /// Construct a profile whose global minimum is already known analytically (e.g., an Asimov
    /// dataset at its generating point where Gibbs' inequality guarantees exact global optimality).
    #[allow(clippy::too_many_arguments)]
    fn from_exact_minimum(
        model: &'a Model,
        best_r: f64,
        best_point: Vec<f64>,
        min_nll: f64,
        metric: Option<&'a Metric>,
        tangent_dr: Option<Vec<f64>>,
        info_r: Option<f64>,
        initial_evals: usize,
    ) -> Self {
        let poi_idx = model.primary_poi();
        let poi_name = model.poi.clone();
        Self {
            model,
            poi_name,
            poi_idx,
            best_r,
            best_point: best_point.clone(),
            best_at_bound: Vec::new(),
            min_nll,
            metric,
            tangent_dr,
            info_r,
            solutions: vec![(best_r, best_point)],
            memo: vec![(best_r, min_nll)],
            evals: initial_evals,
            diagnostics: Vec::new(),
            scratch: model.new_scratch(),
        }
    }

    /// Construct a profile by solving the unconstrained global minimum warm-started from a
    /// pre-solved $(r = 0, \hat{\theta}_b)$ point, cached Cholesky, and 1-HVP quadratic predictor.
    #[allow(clippy::too_many_arguments)]
    fn solve_global_warm(
        model: &'a Model,
        bg_seed: Option<(&[f64], f64)>,
        metric: Option<&'a Metric>,
        chol: Option<&CachedCholesky>,
        has_free_nuisances: bool,
        hint_r: Option<f64>,
    ) -> EngineResult<Self> {
        let poi_idx = model.primary_poi();
        let poi_name = model.poi.clone();
        let (lo, hi) = model.bounds[poi_idx];
        let mut evals = 0usize;
        let mut scratch = model.new_scratch();

        let mut tangent_dr: Option<Vec<f64>> = None;
        let mut info_r: Option<f64> = None;
        let mut bordered_h: Option<(Vec<usize>, DMatrix<f64>)> = None;
        let mut pred_start: Option<Vec<f64>> = None;
        let mut bg_is_kkt_stationary = false;

        if let Some((theta_b, nll_b)) = bg_seed {
            let (g_r, tan, info, hv_opt) =
                compute_tangent_info_and_hvp(model, theta_b, poi_idx, chol, has_free_nuisances);
            evals += 1;
            tangent_dr = tan;
            info_r = info;
            if let (Some(m_nuis), Some(ref hv)) = (metric, &hv_opt) {
                bordered_h = build_bordered_hessian(model, poi_idx, m_nuis, hv);
            }

            // Check if (r = 0, theta_b) is already a KKT stationary point on the full (r, theta) space
            if 0.0 >= lo - 1e-12 && 0.0 <= hi + 1e-12 && g_r.is_finite() {
                let poi_kkt = (0.0 <= lo + 1e-12 && g_r >= 0.0)
                    || (0.0 >= hi - 1e-12 && g_r <= 0.0)
                    || g_r == 0.0;
                if poi_kkt {
                    bg_is_kkt_stationary = true;
                }
            }

            // Build quadratic Newton prediction (with backtracking so start is always finite & <= nll_b)
            if !bg_is_kkt_stationary && g_r.is_finite() {
                if let (Some(ref tan_v), Some(ir)) = (&tangent_dr, info_r) {
                    if ir > 1e-12 {
                        let raw_r = (-g_r / ir).clamp(lo, hi);
                        if raw_r.is_finite() && raw_r.abs() > 0.0 {
                            for alpha in [1.0_f64, 0.5, 0.25, 0.125] {
                                let cand = tangent_step(model, theta_b, tan_v, alpha * raw_r);
                                let v = model.nll_with_scratch(&cand, &mut scratch);
                                evals += 1;
                                if v.is_finite() && (!nll_b.is_finite() || v <= nll_b + 1e-9) {
                                    pred_start = Some(cand);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Primary global optimization using exact bordered Hessian preconditioner!
        let mut best_point;
        let mut best_nll;
        let mut best_at_bound;
        let mut prof_diagnostics: Vec<String> = Vec::new();
        let mut ran_initial_sb = false;

        if bg_is_kkt_stationary {
            if let Some((theta_b, nll_b)) = bg_seed {
                // REV-09: Never treat first-order KKT stationarity at (r = 0, theta_b) as global
                // optimality on potentially bimodal profiles! Keep (0, theta_b, NLL_b) as one
                // candidate, ALWAYS run an S+B fit starting from `model.initial` (unbiased by
                // the r = 0 basin's Hessian, as `ProfileCache::new_with_hint_typed` does), and
                // retain whichever point has the strictly lower finite NLL.
                ran_initial_sb = true;
                let cand_a_pt = theta_b.to_vec();
                let cand_a_nll = nll_b;
                let cand_a_ab = compute_bound_held_indices(model, &cand_a_pt);

                match minimize_typed(model, &[], None, None) {
                    Ok(sb) if sb.nll.is_finite() => {
                        evals += sb.evaluations;
                        let mut sb_pt = sb.point;
                        let mut sb_nll = sb.nll;
                        let mut sb_ab = sb.at_bound;
                        polish_global_minimum(
                            model,
                            &mut sb_pt,
                            &mut sb_nll,
                            &mut sb_ab,
                            &mut evals,
                        );

                        if cand_a_nll.is_finite() && (sb_nll - cand_a_nll).abs() > 1e-6 {
                            if sb_nll < cand_a_nll {
                                prof_diagnostics.push(format!(
                                    "bimodal profile: S+B fit from initial ({} = {}, NLL = {}) beat KKT-stationary r = 0 minimum (NLL = {}, dNLL = {})",
                                    poi_name,
                                    g(sb_pt[poi_idx], 6),
                                    g(sb_nll, 8),
                                    g(cand_a_nll, 8),
                                    g(cand_a_nll - sb_nll, 6)
                                ));
                            } else {
                                prof_diagnostics.push(format!(
                                    "bimodal profile: KKT-stationary r = 0 minimum (NLL = {}) beat S+B fit from initial ({} = {}, NLL = {}, dNLL = {})",
                                    g(cand_a_nll, 8),
                                    poi_name,
                                    g(sb_pt[poi_idx], 6),
                                    g(sb_nll, 8),
                                    g(sb_nll - cand_a_nll, 6)
                                ));
                            }
                        }

                        if !cand_a_nll.is_finite() || sb_nll < cand_a_nll {
                            best_point = sb_pt;
                            best_nll = sb_nll;
                            best_at_bound = sb_ab;
                        } else {
                            best_point = cand_a_pt;
                            best_nll = cand_a_nll;
                            best_at_bound = cand_a_ab;
                        }
                    }
                    Ok(sb) => {
                        evals += sb.evaluations;
                        if cand_a_nll.is_finite() {
                            best_point = cand_a_pt;
                            best_nll = cand_a_nll;
                            best_at_bound = cand_a_ab;
                        } else {
                            let (pt, nll_v, ab) = minimize_global_with_bordered_hessian(
                                model,
                                None,
                                bordered_h.as_ref(),
                                &mut evals,
                            )?;
                            best_point = pt;
                            best_nll = nll_v;
                            best_at_bound = ab;
                        }
                    }
                    Err(_) if cand_a_nll.is_finite() => {
                        best_point = cand_a_pt;
                        best_nll = cand_a_nll;
                        best_at_bound = cand_a_ab;
                    }
                    Err(e) => return Err(e),
                }
            } else {
                let (pt, nll_v, ab) = minimize_global_with_bordered_hessian(
                    model,
                    None,
                    bordered_h.as_ref(),
                    &mut evals,
                )?;
                best_point = pt;
                best_nll = nll_v;
                best_at_bound = ab;
            }
        } else {
            let primary_start = pred_start.as_deref().or_else(|| bg_seed.map(|(p, _)| p));
            let (pt, nll_v, ab) = minimize_global_with_bordered_hessian(
                model,
                primary_start,
                bordered_h.as_ref(),
                &mut evals,
            )?;
            best_point = pt;
            best_nll = nll_v;
            best_at_bound = ab;
        }

        // Ensure r = 0 background seed is never worse than best_nll when 0 is in bounds
        if let Some((theta_b, nll_b)) = bg_seed {
            if 0.0 >= lo - 1e-12
                && 0.0 <= hi + 1e-12
                && nll_b.is_finite()
                && (!best_nll.is_finite() || nll_b < best_nll - 1e-9)
            {
                best_point = theta_b.to_vec();
                best_nll = nll_b;
                best_at_bound = compute_bound_held_indices(model, &best_point);
            }
        }

        // Secondary multi-start check for basin safety (matching ProfileCache), preconditioned with H_full
        let alt_start = if let Some(hr) = hint_r {
            let hr_c = hr.clamp(lo, hi);
            if (hr_c - best_point[poi_idx]).abs() > 1e-3 {
                Some(make_start_at_r(
                    model,
                    bg_seed.map(|(p, _)| p),
                    tangent_dr.as_deref(),
                    hr_c,
                ))
            } else {
                None
            }
        } else if best_point[poi_idx] <= lo + 1e-6
            && hi > lo + 1e-3
            && (!ran_initial_sb || model.initial[poi_idx] <= lo + 1e-6)
        {
            let r_probe = match info_r {
                Some(ir) if ir > 1e-12 => (1.0 / ir.sqrt()).clamp(lo + 1e-3, hi.min(100.0)),
                _ => 1.0_f64.clamp(lo, hi),
            };
            Some(make_start_at_r(
                model,
                bg_seed.map(|(p, _)| p),
                tangent_dr.as_deref(),
                r_probe,
            ))
        } else if bg_seed.is_none() {
            let r0 = 0.0_f64.clamp(lo, hi);
            if (r0 - best_point[poi_idx]).abs() > 1e-3 {
                Some(make_start_at_r(model, None, None, r0))
            } else {
                None
            }
        } else {
            None
        };

        if let Some(alt_pt) = alt_start {
            if let Ok((alt_point, alt_nll, alt_ab)) = minimize_global_with_bordered_hessian(
                model,
                Some(&alt_pt),
                bordered_h.as_ref(),
                &mut evals,
            ) {
                if alt_nll.is_finite() && (!best_nll.is_finite() || alt_nll < best_nll - 1e-7) {
                    best_point = alt_point;
                    best_nll = alt_nll;
                    best_at_bound = alt_ab;
                }
            }
        }

        // Matrix-free quadratic Newton polish so r_hat matches dense Newton `fit::fit` to < 1e-9
        polish_global_minimum(
            model,
            &mut best_point,
            &mut best_nll,
            &mut best_at_bound,
            &mut evals,
        );

        let best_r = best_point[poi_idx];
        let mut solutions = vec![(best_r, best_point.clone())];
        let mut memo = vec![(best_r, best_nll)];
        if let Some((theta_b, nll_b)) = bg_seed {
            if best_r != 0.0 && nll_b.is_finite() {
                solutions.push((0.0, theta_b.to_vec()));
                memo.push((0.0, nll_b));
            }
        }

        Ok(Self {
            model,
            poi_name,
            poi_idx,
            best_r,
            best_point,
            best_at_bound,
            min_nll: best_nll,
            metric,
            tangent_dr,
            info_r,
            solutions,
            memo,
            evals,
            diagnostics: prof_diagnostics,
            scratch,
        })
    }

    fn nll(&mut self, r: f64) -> f64 {
        if !r.is_finite() {
            return f64::NAN;
        }
        if let Some(&(_, cached)) = self.memo.iter().find(|&&(x, _)| x == r) {
            return cached;
        }

        // Fast path: zero free nuisance parameters -> single direct NLL evaluation
        let any_free_nuis = (0..self.model.names.len())
            .any(|k| k != self.poi_idx && !self.model.constant.contains(&k));
        if !any_free_nuis {
            let mut pt = self.best_point.clone();
            pt[self.poi_idx] = r;
            let v = self.model.nll_with_scratch(&pt, &mut self.scratch);
            self.evals += 1;
            if v.is_finite() {
                self.solutions.push((r, pt));
                self.memo.push((r, v));
            }
            return v;
        }

        // Pick nearest previously solved point, then compare raw copy vs tangent-extrapolated start
        let mut near = 0usize;
        for (i, &(x, _)) in self.solutions.iter().enumerate() {
            if (x - r).abs() < (self.solutions[near].0 - r).abs() {
                near = i;
            }
        }
        let (near_r, near_pt) = (&self.solutions[near].0, &self.solutions[near].1);
        let mut raw_start = near_pt.clone();
        raw_start[self.poi_idx] = r;

        let chosen_start = if let Some(ref tan_v) = self.tangent_dr {
            let tan_cand = tangent_step(self.model, near_pt, tan_v, r - *near_r);
            let nll_raw = self.model.nll_with_scratch(&raw_start, &mut self.scratch);
            let nll_tan = self.model.nll_with_scratch(&tan_cand, &mut self.scratch);
            self.evals += 2;
            if nll_tan.is_finite() && (!nll_raw.is_finite() || nll_tan < nll_raw) {
                tan_cand
            } else {
                raw_start
            }
        } else {
            raw_start
        };

        let mut best_res = minimize_fixed_poi_warm(
            self.model,
            &self.poi_name,
            r,
            Some(&chosen_start),
            self.metric,
            false,
            &mut self.evals,
        )
        .ok();

        if (*near_r - self.best_r).abs() > 0.0 {
            let (first_nll, first_conv) = match &best_res {
                Some(cur) => (Some(cur.nll), cur.converged),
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
                if let Ok(alt) = minimize_fixed_poi_warm(
                    self.model,
                    &self.poi_name,
                    r,
                    Some(&self.best_point),
                    self.metric,
                    false,
                    &mut self.evals,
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

    fn q(&mut self, r: f64) -> f64 {
        let nll = self.nll(r);
        if !nll.is_finite() || !self.min_nll.is_finite() {
            return f64::NAN;
        }
        (2.0 * (nll - self.min_nll)).max(0.0)
    }

    fn q_tilde(&mut self, r: f64) -> f64 {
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

fn tangent_step(model: &Model, base: &[f64], tangent: &[f64], dr: f64) -> Vec<f64> {
    let mut out = base.to_vec();
    for (k, (&b, &t)) in base.iter().zip(tangent).enumerate() {
        if model.constant.contains(&k) {
            continue;
        }
        let (lo, hi) = model.bounds[k];
        let v = b + dr * t;
        if v.is_finite() {
            out[k] = v.clamp(lo, hi);
        }
    }
    let poi_idx = model.primary_poi();
    let (lo, hi) = model.bounds[poi_idx];
    out[poi_idx] = (base[poi_idx] + dr).clamp(lo, hi);
    out
}

fn make_start_at_r(
    model: &Model,
    bg_seed: Option<&[f64]>,
    tangent: Option<&[f64]>,
    r: f64,
) -> Vec<f64> {
    if let (Some(base), Some(tan_v)) = (bg_seed, tangent) {
        let cand = tangent_step(model, base, tan_v, r);
        if model.nll(&cand).is_finite() {
            return cand;
        }
    }
    let mut pt = bg_seed
        .map(<[f64]>::to_vec)
        .unwrap_or_else(|| model.initial.clone());
    pt[model.primary_poi()] = r;
    pt
}

fn compute_bound_held_indices(model: &Model, point: &[f64]) -> Vec<usize> {
    let (_, grad) = model.nll_and_grad(point);
    let mut out = Vec::new();
    for (k, (&x, &(lo, hi))) in point.iter().zip(&model.bounds).enumerate() {
        if model.constant.contains(&k) {
            continue;
        }
        let gk = grad.get(k).copied().unwrap_or(0.0);
        let scale = x.abs().max(1.0);
        let tol = 1e-8 * scale;
        if (lo.is_finite() && x <= lo + tol && gk > 0.0)
            || (hi.is_finite() && x >= hi - tol && gk < 0.0)
        {
            out.push(k);
        }
    }
    out
}

/// Run a conditional fixed-POI minimization reusing the cached background `metric` preconditioner.
///
/// `fit::minimize_typed` already performs Step-4 local HVP Hessian refresh and a full Newton `fit`
/// fallback whenever its preconditioned L-BFGS-B run fails EDM/gradient convergence. When
/// `check_bound_basin` is `true` and the warm-started optimum pins a parameter on a box bound
/// (`!res.at_bound.is_empty()`), we also check a cold start from `model.initial` so collinear
/// bounded `rateParam` corners cannot trap a post-fit Asimov dataset in a suboptimal basin.
fn minimize_fixed_poi_warm(
    model: &Model,
    poi_name: &str,
    r: f64,
    start: Option<&[f64]>,
    metric: Option<&Metric>,
    check_bound_basin: bool,
    evals: &mut usize,
) -> EngineResult<crate::fit::MinimizeResult> {
    let fixed = [(poi_name.to_string(), r)];
    let mut res = minimize_typed(model, &fixed, start, metric)?;
    *evals += res.evaluations;

    if check_bound_basin && start.is_some() && !res.at_bound.is_empty() {
        if let Ok(alt) = minimize_typed(model, &fixed, None, None) {
            *evals += alt.evaluations;
            if alt.nll.is_finite() && (!res.nll.is_finite() || alt.nll < res.nll - 1e-7) {
                res = alt;
            }
        }
    }
    Ok(res)
}

/// Compute exact Hesse uncertainty $\sigma_{\hat{r}}$ on the primary POI at `best_point`,
/// using a single matrix-free PCG solve (`krylov::poi_covariance_matrix_free`) whenever possible.
///
/// `REV-50`: returns `(None, opt_diag)` whenever $\hat{r}$ sits on an active/finite bound or when
/// the profiled POI Fisher information $I_r$ is singular/flat (never `Some(0.0)`!).
fn compute_poi_error(
    model: &Model,
    best_point: &[f64],
    at_bound: &[usize],
    poi_idx: usize,
    info_r_hint: Option<f64>,
) -> (Option<f64>, Option<String>) {
    let (lo, hi) = model.bounds[poi_idx];
    let r_val = best_point[poi_idx];
    let tol = 1e-8 * r_val.abs().max(1.0);
    let sitting_on_bound = at_bound.contains(&poi_idx)
        || (lo.is_finite() && r_val <= lo + tol)
        || (hi.is_finite() && r_val >= hi - tol);
    if sitting_on_bound {
        // Distinguish a genuine bound-held optimum from a flat/non-identifiable POI resting at the bound
        let (_, grad) = model.nll_and_grad(best_point);
        let g_r = grad.get(poi_idx).copied().unwrap_or(f64::NAN);
        let flat_at_bound = g_r.is_finite()
            && g_r.abs() <= 1e-6
            && info_r_hint.is_none_or(|ir| !ir.is_finite() || ir <= 1e-12);
        let diag = if flat_at_bound {
            // Confirm via dense Hesse (with POI free) whether profiled I_r is truly singular
            let mut free_poi_model = model.clone();
            free_poi_model.bounds[poi_idx] = (f64::NEG_INFINITY, f64::INFINITY);
            let singular = match hesse_typed(&free_poi_model, best_point, &[]) {
                Ok(cov) => {
                    !cov.positive_definite
                        || cov
                            .names
                            .iter()
                            .position(|n| n == &model.poi)
                            .and_then(|pos| cov.errors.get(pos).copied())
                            .is_none_or(|e| !e.is_finite() || e <= 0.0)
                }
                Err(_) => true,
            };
            singular.then(|| {
                format!(
                    "singular profiled POI information I_r on '{}' (flat or non-identifiable POI at bound); r_err unavailable",
                    model.poi
                )
            })
        } else {
            None
        };
        return (None, diag);
    }

    let any_free_nuis = (0..model.names.len())
        .any(|k| k != poi_idx && !model.constant.contains(&k) && !at_bound.contains(&k));
    if !any_free_nuis {
        let (_, _, hv_opt) = eval_poi_hvp(model, best_point, poi_idx);
        if let Some(h_rr) = hv_opt.and_then(|hv| hv.get(poi_idx).copied()) {
            if h_rr.is_finite() && h_rr > 1e-12 {
                return (Some((1.0 / h_rr).sqrt()), None);
            }
        }
        return (
            None,
            Some(format!(
                "singular profiled POI information I_r on '{}'; r_err unavailable",
                model.poi
            )),
        );
    }

    // Check matrix-free PCG covariance when free Hessian is non-singular and no exotic constraints
    let info_looks_singular = info_r_hint.is_some_and(|ir| !ir.is_finite() || ir <= 1e-12);
    if model.exotic_constraints.is_empty() && !info_looks_singular {
        let mut fixed: Vec<usize> = model.constant.clone();
        for &idx in at_bound {
            if !fixed.contains(&idx) {
                fixed.push(idx);
            }
        }
        if let Ok(cov) = poi_covariance_matrix_free(model, best_point, &fixed, &[poi_idx], 1e-10) {
            let var = cov[(0, 0)];
            if var.is_finite() && var > 0.0 {
                return (Some(var.sqrt()), None);
            }
        }
    }

    // Fallback to dense Hesse (verifies strict positive definiteness via `check_spd_and_invert_free`)
    match hesse_typed(model, best_point, &[]) {
        Ok(cov) if cov.positive_definite => {
            if let Some(err) = cov
                .names
                .iter()
                .position(|n| n == &model.poi)
                .and_then(|pos| cov.errors.get(pos).copied())
            {
                if err.is_finite() && err > 0.0 {
                    return (Some(err), None);
                }
            }
            (
                None,
                Some(format!(
                    "singular profiled POI information I_r on '{}'; r_err unavailable",
                    model.poi
                )),
            )
        }
        _ => (
            None,
            Some(format!(
                "singular profiled POI information I_r on '{}' (Hessian not positive definite); r_err unavailable",
                model.poi
            )),
        ),
    }
}

// ============================================================================
// Asymptotic Limits & Significance Over WarmProfile
// ============================================================================

fn signal_expectation_shift_warm(pa: &mut WarmProfile<'_>, mu0: f64) -> EngineResult<f64> {
    if mu0 == 0.0 {
        return Ok(0.0);
    }
    let nll_zero = pa.nll(0.0);
    if !nll_zero.is_finite() || !pa.min_nll.is_finite() {
        return Err(EngineError::non_finite(
            "signal_grid",
            format!(
                "cannot evaluate background-only NLL on Asimov dataset generated at r = {}",
                g(mu0, 6)
            ),
        ));
    }
    let diff = nll_zero - pa.min_nll;
    let q0_a = if diff > 0.0 { 2.0 * diff } else { 0.0 };
    Ok(if mu0 >= 0.0 {
        q0_a.sqrt()
    } else {
        -q0_a.sqrt()
    })
}

/// Bracket and solve `f(r) = 0` (`f(lo) > 0`, decreasing in `r`) using an analytic estimate `r_est`
/// to shrink the initial bracket before running Brent's method (`brentq`).
fn solve_decreasing_root_with_hint(
    f: &mut dyn FnMut(f64) -> f64,
    lo_anchor: f64,
    r_est: Option<f64>,
    fallback_step: f64,
    context: &str,
) -> EngineResult<f64> {
    if let Some(est) = r_est {
        if est.is_finite() && est > lo_anchor {
            let f_est = f(est);
            if f_est.is_finite() {
                if f_est == 0.0 {
                    return Ok(est);
                } else if f_est < 0.0 {
                    // `est` is already an upper bracket; probe 0.82 * est for a tighter lower bracket
                    let inner = lo_anchor + 0.82 * (est - lo_anchor);
                    if inner > lo_anchor && inner < est {
                        let f_in = f(inner);
                        if f_in.is_finite() && f_in > 0.0 {
                            return brentq(f, inner, est, 1e-10, 1e-8, 100)
                                .map_err(|e| map_brentq_error(context, e));
                        } else if f_in.is_finite() && f_in == 0.0 {
                            return Ok(inner);
                        } else if f_in.is_finite() && f_in < 0.0 {
                            return brentq(f, lo_anchor, inner, 1e-10, 1e-8, 100)
                                .map_err(|e| map_brentq_error(context, e));
                        }
                    }
                    return brentq(f, lo_anchor, est, 1e-10, 1e-8, 100)
                        .map_err(|e| map_brentq_error(context, e));
                } else {
                    // `f_est > 0`: `est` is a tighter lower bracket; try 1.18 * est first
                    let outer = lo_anchor + 1.18 * (est - lo_anchor);
                    let f_out = f(outer);
                    if f_out.is_finite() && f_out <= 0.0 {
                        if f_out == 0.0 {
                            return Ok(outer);
                        }
                        return brentq(f, est, outer, 1e-10, 1e-8, 100)
                            .map_err(|e| map_brentq_error(context, e));
                    }
                    let hi = bracket_above_typed(
                        f,
                        if f_out.is_finite() { outer } else { est },
                        (est - lo_anchor).max(1e-3),
                    )?;
                    let lo_b = if f_out.is_finite() { outer } else { est };
                    return brentq(f, lo_b, hi, 1e-10, 1e-8, 100)
                        .map_err(|e| map_brentq_error(context, e));
                }
            }
        }
    }

    let hi = bracket_above_typed(f, lo_anchor, fallback_step.max(1e-3))?;
    brentq(f, lo_anchor, hi, 1e-10, 1e-8, 100).map_err(|e| map_brentq_error(context, e))
}

fn compute_expected_limits_warm(
    pa_exp: &mut WarmProfile<'_>,
    opts: &LimitsOptions,
    alpha: f64,
) -> EngineResult<[f64; 5]> {
    let mu0 = opts.signal_for_expected;
    let z_shift = signal_expectation_shift_warm(pa_exp, mu0)?;
    let best_r = pa_exp.best_r;
    let poi_lo = pa_exp.model.bounds[pa_exp.poi_idx].0;
    let info_r = pa_exp.info_r;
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
            let left_anchor = if opts.qtilde {
                0.0_f64.min(best_r)
            } else {
                poi_lo
            };
            if mu0 == 0.0 && left_anchor >= 0.0 {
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
                            brentq(f, lo_cross, best_r, 1e-10, 1e-8, 100)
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
                        brentq(&mut f, left_anchor, best_r, 1e-10, 1e-8, 100)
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
            let mut f = |r: f64| target - pa_exp.q(r);
            let left_anchor = if opts.qtilde {
                0.0_f64.min(best_r)
            } else {
                poi_lo
            };
            if best_r > left_anchor && left_anchor.is_finite() {
                let fl = f(left_anchor);
                if fl.is_finite() && fl < 0.0 {
                    expected[i] = brentq(&mut f, left_anchor, best_r, 1e-10, 1e-8, 100)
                        .map_err(|e| map_brentq_error("expected_limits", e))?;
                    continue;
                }
            }
            if !opts.qtilde {
                let step = best_r.abs().max(1.0) * 0.5;
                if let Ok(lo_cross) = bracket_below_typed(&mut f, best_r, step, poi_lo) {
                    let fl = f(lo_cross);
                    if fl.is_finite() && fl <= 0.0 {
                        expected[i] = brentq(&mut f, lo_cross, best_r, 1e-10, 1e-8, 100)
                            .map_err(|e| map_brentq_error("expected_limits", e))?;
                        continue;
                    }
                }
            }
        }

        let mut f = |r: f64| target - pa_exp.q(r);
        let fisher_est = info_r
            .filter(|&ir| ir > 1e-18 && s_q.abs() > 0.0)
            .map(|ir| best_r.max(0.0) + s_q.abs() / ir.sqrt());

        if mu0 == 0.0 {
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
                        "expected_limits",
                        format!("non-finite Asimov profile at r = {}", g(lo_search, 6)),
                    ));
                }
                if fl <= 0.0 {
                    expected[i] = lo_search;
                    continue;
                }
            }
            let fallback_step = if i > 2 && expected[2].is_finite() {
                expected[2]
            } else {
                fisher_est.unwrap_or(1.0)
            };
            expected[i] = match solve_decreasing_root_with_hint(
                &mut f,
                lo_search,
                fisher_est,
                fallback_step,
                "expected_limits",
            ) {
                Ok(limit) => limit,
                Err(_)
                    if best_r > lo_search && {
                        let fl = f(lo_search);
                        fl.is_finite() && fl <= 0.0
                    } =>
                {
                    let hi2 = bracket_above_typed(&mut f, best_r, best_r.max(1e-3))?;
                    brentq(&mut f, best_r, hi2, 1e-10, 1e-8, 100)
                        .map_err(|e| map_brentq_error("expected_limits", e))?
                }
                Err(e) => return Err(e),
            };
        } else {
            let start_step = if i > 2 && expected[2].is_finite() && expected[2] > best_r {
                expected[2] - best_r
            } else {
                best_r.abs().max(1.0)
            };
            expected[i] = solve_decreasing_root_with_hint(
                &mut f,
                best_r,
                fisher_est,
                start_step,
                "expected_limits",
            )?;
        }
    }

    Ok(expected)
}

fn cls_at_r_warm(
    pd: &mut WarmProfile<'_>,
    pa: &mut WarmProfile<'_>,
    r: f64,
    qtilde: bool,
) -> (f64, f64, f64) {
    let qmu = pd.q_tilde(r);
    let qa = pa.q(r);
    cls_from_q(qmu, qa, qtilde)
}

fn pmu_at_r_warm(
    pd: &mut WarmProfile<'_>,
    pa: Option<&mut WarmProfile<'_>>,
    r: f64,
    qtilde: bool,
) -> f64 {
    let qmu = pd.q_tilde(r);
    if !qmu.is_finite() {
        return f64::NAN;
    }
    if !qtilde {
        return if qmu >= 0.0 {
            norm_sf(qmu.sqrt())
        } else {
            f64::NAN
        };
    }
    match pa {
        Some(pa_p) => cls_from_q(qmu, pa_p.q(r), true).1,
        None => f64::NAN,
    }
}

fn compute_observed_limit_warm(
    pd: &mut WarmProfile<'_>,
    pa_bkg: &mut WarmProfile<'_>,
    opts: &LimitsOptions,
    alpha: f64,
    median_hint: f64,
    r_err_hint: Option<f64>,
) -> EngineResult<f64> {
    let best = pd.best_r;
    let scale = if median_hint.is_finite() && median_hint > 0.0 {
        median_hint
    } else if let Some(e) = r_err_hint.filter(|e| e.is_finite() && *e > 0.0) {
        e
    } else if let Some(ir) = pd.info_r.filter(|&v| v > 1e-18) {
        1.0 / ir.sqrt()
    } else {
        1.0
    };

    let metric_name = match opts.rule {
        LimitRule::Cls => "CLs",
        LimitRule::Pmu => "Pmu",
    };
    let rule = opts.rule;
    let qtilde = opts.qtilde;
    let mut eval_tails = |r: f64| -> (f64, f64, f64) {
        if !qtilde && rule == LimitRule::Pmu {
            let pmu = pmu_at_r_warm(pd, None, r, false);
            (pmu, pmu, 1.0)
        } else {
            cls_at_r_warm(pd, pa_bkg, r, qtilde)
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
            "observed_limit",
            format!("non-finite {metric_name} at r = {}", g(lo, 6)),
        ));
    }

    if !qtilde && rule == LimitRule::Pmu && best < 0.0 && val_init <= alpha {
        let lo_neg = best + 1e-4 * scale.min((0.0 - best).abs().max(1e-6));
        let mut f_neg = |r: f64| pick(eval_tails(r)) - alpha;
        let v_neg = f_neg(lo_neg);
        let v_hi = f_neg(lo);
        if !v_neg.is_finite() || !v_hi.is_finite() {
            return Err(EngineError::non_finite(
                "observed_limit",
                format!(
                    "non-finite {metric_name} in [{}, {}]",
                    g(lo_neg, 6),
                    g(lo, 6)
                ),
            ));
        }
        if v_neg > 0.0 && v_hi <= 0.0 {
            return brentq(&mut f_neg, lo_neg, lo, 1e-10, 1e-8, 100)
                .map_err(|e| map_brentq_error("observed_limit", e));
        }
        lo = lo_neg;
    }

    let tails_lo = eval_tails(lo);
    let just_above_lo = pick(tails_lo);
    let one_minus_pb_lo = tails_lo.2;
    if !just_above_lo.is_finite() || (rule == LimitRule::Cls && !one_minus_pb_lo.is_finite()) {
        return Err(EngineError::non_finite(
            "observed_limit",
            format!("non-finite {metric_name} at r = {}", g(lo, 6)),
        ));
    }
    if rule == LimitRule::Cls && one_minus_pb_lo == 0.0 {
        return Err(EngineError::out_of_domain(
            "observed_limit",
            format!(
                "no observed limit: tail probabilities underflowed to 0 just above best fit {}",
                g(best, 6)
            ),
        ));
    }
    if just_above_lo < alpha {
        return Err(EngineError::out_of_domain(
            "observed_limit",
            format!(
                "no observed limit at CL {}: every r above {} has {metric_name} below alpha",
                g(opts.cl, 6),
                g(best, 6)
            ),
        ));
    }
    if just_above_lo == alpha {
        return Ok(lo);
    }

    let obs_est = if median_hint.is_finite() && median_hint > 0.0 {
        Some((best.max(0.0) + median_hint).max(lo * 1.05))
    } else {
        None
    };

    let mut f = |r: f64| pick(eval_tails(r)) - alpha;
    let start_offset = scale.max(lo.abs()).max(1e-3);
    solve_decreasing_root_with_hint(&mut f, lo, obs_est, start_offset, "observed_limit")
}

/// Convert `(null_nll, min_nll, best_r)` into profile-likelihood significance $Z$ with the exact
/// IEEE-754 ULP subtraction guard of [`crate::likelihood::significance_generic_with_asimov_typed`].
fn z_from_nlls(
    null: f64,
    min_nll: f64,
    best_r: f64,
    mu0: f64,
    uncapped: bool,
) -> EngineResult<f64> {
    if !null.is_finite() || !min_nll.is_finite() || !best_r.is_finite() {
        return Err(EngineError::non_finite(
            "significance",
            format!(
                "non-finite NLL (min = {min_nll}, null at r = {} = {null})",
                g(mu0, 6)
            ),
        ));
    }
    let nll_tol = 8.0 * f64::EPSILON * null.abs().max(min_nll.abs()).max(1.0);
    let diff = null - min_nll;
    let raw_q = if diff > nll_tol { 2.0 * diff } else { 0.0 };
    let z = if uncapped {
        if raw_q > 0.0 {
            let sign = if best_r < mu0 { -1.0 } else { 1.0 };
            sign * raw_q.sqrt()
        } else {
            0.0
        }
    } else if raw_q > 0.0 && best_r > mu0 {
        raw_q.sqrt()
    } else {
        0.0
    };
    Ok(z)
}

/// Evaluate significance on an Asimov dataset generated at `(gen_r, gen_point)`, short-circuiting
/// the global fit whenever Gibbs' inequality proves `(gen_r, gen_point)` is the exact global
/// minimum, and preconditioning the conditional fit at `mu0` with `metric`.
#[allow(clippy::too_many_arguments)]
fn eval_asimov_significance(
    asimov_model: &Model,
    gen_r: f64,
    gen_point: &[f64],
    clipped_gobs: bool,
    clamped_counts: bool,
    sig_opts: &SignificanceOptions,
    null_warm_hint: Option<&[f64]>,
    metric: Option<&Metric>,
    chol: Option<&CachedCholesky>,
    has_free_nuisances: bool,
    evals: &mut usize,
) -> EngineResult<f64> {
    let poi_idx = asimov_model.primary_poi();
    let poi_name = asimov_model.poi.clone();
    let mu0 = sig_opts.signal_for_significance;
    let (cur_lo, cur_hi) = asimov_model.bounds[poi_idx];
    if cur_hi < mu0 {
        return Err(EngineError::out_of_domain(
            "significance",
            format!(
                "null signal {} exceeds upper bound {} of '{poi_name}'",
                g(mu0, 6),
                g(cur_hi, 6)
            ),
        ));
    }
    let new_lo = if sig_opts.uncapped {
        if cur_lo >= mu0 || cur_lo == 0.0 {
            f64::NEG_INFINITY
        } else {
            cur_lo
        }
    } else {
        mu0
    };
    let mut work = asimov_model.clone();
    work.bounds[poi_idx] = (new_lo, cur_hi);

    let (nll_gen, grad_gen) = work.nll_and_grad(gen_point);
    *evals += 1;
    let exact_gen = is_asimov_exact_minimum(
        &work,
        gen_point,
        gen_r,
        nll_gen,
        &grad_gen,
        clipped_gobs,
        clamped_counts,
    );

    if exact_gen {
        if (gen_r - mu0).abs() == 0.0 {
            return Ok(0.0);
        }
        // Only ONE conditional fit at r = mu0 needed!
        let any_free_nuis =
            (0..work.names.len()).any(|k| k != poi_idx && !work.constant.contains(&k));
        let null_nll = if !any_free_nuis {
            let mut pt = gen_point.to_vec();
            pt[poi_idx] = mu0;
            *evals += 1;
            work.nll(&pt)
        } else {
            let mut start_gen = gen_point.to_vec();
            start_gen[poi_idx] = mu0;
            let chosen = if let Some(hint) = null_warm_hint {
                let mut start_hint = hint.to_vec();
                start_hint[poi_idx] = mu0;
                let v_gen = work.nll(&start_gen);
                let v_hint = work.nll(&start_hint);
                *evals += 2;
                if v_hint.is_finite() && (!v_gen.is_finite() || v_hint < v_gen) {
                    start_hint
                } else {
                    start_gen
                }
            } else {
                start_gen
            };
            let res =
                minimize_fixed_poi_warm(&work, &poi_name, mu0, Some(&chosen), metric, true, evals)?;
            res.nll
        };
        z_from_nlls(null_nll, nll_gen, gen_r, mu0, sig_opts.uncapped)
    } else {
        let mut prof = WarmProfile::solve_global_warm(
            &work,
            None,
            metric,
            chol,
            has_free_nuisances,
            Some(gen_r),
        )?;
        let null_nll = prof.nll(mu0);
        *evals += prof.evals;
        z_from_nlls(null_nll, prof.min_nll, prof.best_r, mu0, sig_opts.uncapped)
    }
}

// ============================================================================
// Per-Point Evaluation Kernel
// ============================================================================

fn evaluate_single_point(
    cache: &SharedBackgroundCache,
    spec: &SignalPointSpec,
    resolved_rates: &[f64],
    opts: &SignalGridOptions,
) -> SignalGridPointResult {
    let t0 = Instant::now();
    let is_zero_signal = resolved_rates.iter().all(|&v| v == 0.0);

    if is_zero_signal {
        let z_zero = if opts.compute_significance {
            Some(0.0)
        } else {
            None
        };
        let z_obs = if opts.blind { None } else { z_zero };
        let z_pf = if opts.blind { None } else { z_zero };
        return SignalGridPointResult {
            label: spec.label.clone(),
            metadata: spec.metadata.clone(),
            observed_limit: None,
            expected_limits: None,
            r_hat: None,
            r_err: None,
            observed_significance: z_obs,
            expected_significance_postfit: z_pf,
            expected_significance_prefit: z_zero,
            eval_count: 0,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            converged: !opts.compute_limits,
            diagnostic: Some(
                "zero signal yield across all signal cells; exclusion limits undefined".into(),
            ),
        };
    }

    let point_model =
        match apply_resolved_signal_point(&cache.work_base, &cache.sig_cells, resolved_rates, spec)
        {
            Ok(m) => m,
            Err(e) => {
                return SignalGridPointResult {
                    label: spec.label.clone(),
                    metadata: spec.metadata.clone(),
                    observed_limit: None,
                    expected_limits: None,
                    r_hat: None,
                    r_err: None,
                    observed_significance: None,
                    expected_significance_postfit: None,
                    expected_significance_prefit: None,
                    eval_count: 0,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                    converged: false,
                    diagnostic: Some(e.to_string()),
                };
            }
        };

    let poi_idx = cache.poi_idx;
    let poi_name = &cache.poi_name;
    let mut eval_count = 0usize;
    let mut diagnostics: Vec<String> = Vec::new();
    let mut all_ok = true;

    // REV-50: propagate non-converged shared background-only fit into every point's diagnostic
    if !opts.blind {
        if let Some(ref bg_diag) = cache.bg_obs_diagnostic {
            diagnostics.push(bg_diag.clone());
        }
    }

    // Resolve per-point B-only seed if model was NOT bg_invariant
    let local_bg_obs: Option<(Vec<f64>, f64, DataOverlay, bool, bool)> =
        if !opts.blind && !cache.bg_invariant {
            let fixed0 = [(poi_name.clone(), 0.0)];
            match minimize_typed(&point_model, &fixed0, None, None) {
                Ok(res) if res.nll.is_finite() => {
                    eval_count += res.evaluations;
                    let (ov, cg, cc) = build_postfit_asimov_overlay(&point_model, &res.point);
                    Some((res.point, res.nll, ov, cg, cc))
                }
                _ => None,
            }
        } else {
            None
        };

    let bg_obs_seed: Option<(&[f64], f64)> = if cache.bg_invariant {
        cache.theta_b_obs.as_deref().zip(cache.nll_b_obs)
    } else {
        local_bg_obs.as_ref().map(|(p, n, ..)| (p.as_slice(), *n))
    };

    let metric_obs = cache.metric_b_obs.as_deref();
    let chol_obs = cache.chol_b_obs.as_ref();

    let mut observed_limit: Option<f64> = None;
    let mut expected_limits: Option<[f64; 5]> = None;
    let mut r_hat: Option<f64> = None;
    let mut r_err: Option<f64> = None;
    let mut observed_significance: Option<f64> = None;
    let mut expected_significance_postfit: Option<f64> = None;
    let mut expected_significance_prefit: Option<f64> = None;

    // Cache observed global fit so limits and significance share it (0 duplicate fits!)
    struct CachedObsFit {
        poi_bounds: (f64, f64),
        best_r: f64,
        best_point: Vec<f64>,
        min_nll: f64,
        solutions: Vec<(f64, Vec<f64>)>,
        tangent_dr: Option<Vec<f64>>,
    }
    let mut obs_fit_cache: Option<CachedObsFit> = None;

    // ------------------------------------------------------------------------
    // 1. Asymptotic Upper Limits (Expected + Observed)
    // ------------------------------------------------------------------------
    if opts.compute_limits {
        let mut lim_opts = opts.limits_options;
        if opts.blind {
            lim_opts.blind = true;
        }
        let compute_expected = !lim_opts.observed_only;
        let compute_observed = !lim_opts.blind && !lim_opts.expected_only;
        let prefit_asimov = lim_opts.blind;
        let mu0 = lim_opts.signal_for_expected;
        let alpha = 1.0 - lim_opts.cl;
        let need_bkg_asimov = (compute_expected && mu0 == 0.0) || compute_observed;

        // Build background-only Asimov model & profile
        let asimov_bkg_model: Option<Model> = if need_bkg_asimov {
            let raw_opt = if prefit_asimov {
                if cache.bg_invariant {
                    cache
                        .asimov_prefit_data
                        .as_ref()
                        .map(|ov| point_model.with_data_overlay(ov.clone()))
                } else {
                    Some(crate::stats::asimov_signal(&point_model, 0.0))
                }
            } else if cache.bg_invariant {
                cache
                    .asimov_postfit_data
                    .as_ref()
                    .map(|ov| point_model.with_data_overlay(ov.clone()))
            } else {
                local_bg_obs
                    .as_ref()
                    .map(|(_, _, ov, ..)| point_model.with_data_overlay(ov.clone()))
            };
            match raw_opt {
                Some(raw) => match prepare_asimov_poi_bounds(&raw, 0.0, lim_opts.qtilde) {
                    Ok(m) => Some(m),
                    Err(e) => {
                        all_ok = false;
                        diagnostics.push(e.to_string());
                        None
                    }
                },
                None => {
                    all_ok = false;
                    diagnostics.push("background Asimov overlay unavailable".into());
                    None
                }
            }
        } else {
            None
        };

        let mut pa_bkg: Option<WarmProfile<'_>> = asimov_bkg_model.as_ref().and_then(|m_bkg| {
            if prefit_asimov {
                let metric_a = cache.metric_b_asimov_prefit.as_deref();
                let chol_a = cache.chol_b_asimov_prefit.as_ref();
                if cache.bg_invariant && cache.prefit_asimov_exact_at_zero {
                    if let (Some(theta0), Some(nll0)) =
                        (cache.theta_b_prefit.as_ref(), cache.nll_b_asimov_prefit)
                    {
                        let (_, tan, ir, _) = compute_tangent_info_and_hvp(
                            m_bkg,
                            theta0,
                            poi_idx,
                            chol_a,
                            cache.has_free_nuisances,
                        );
                        return Some(WarmProfile::from_exact_minimum(
                            m_bkg,
                            0.0,
                            theta0.clone(),
                            nll0,
                            metric_a,
                            tan,
                            ir,
                            1,
                        ));
                    }
                }
                match WarmProfile::solve_global_warm(
                    m_bkg,
                    cache
                        .theta_b_prefit
                        .as_deref()
                        .zip(cache.nll_b_asimov_prefit),
                    metric_a,
                    chol_a,
                    cache.has_free_nuisances,
                    Some(0.0),
                ) {
                    Ok(p) => Some(p),
                    Err(e) => {
                        all_ok = false;
                        diagnostics.push(e.to_string());
                        None
                    }
                }
            } else {
                let metric_a = cache.metric_b_asimov_postfit.as_deref();
                let chol_a = cache.chol_b_asimov_postfit.as_ref();
                if cache.bg_invariant && cache.postfit_asimov_exact_at_zero {
                    if let (Some(theta_b), Some(nll_a0)) =
                        (cache.theta_b_obs.as_ref(), cache.nll_b_asimov_postfit)
                    {
                        let (_, tan, ir, _) = compute_tangent_info_and_hvp(
                            m_bkg,
                            theta_b,
                            poi_idx,
                            chol_a,
                            cache.has_free_nuisances,
                        );
                        return Some(WarmProfile::from_exact_minimum(
                            m_bkg,
                            0.0,
                            theta_b.clone(),
                            nll_a0,
                            metric_a,
                            tan,
                            ir,
                            1,
                        ));
                    }
                }
                match WarmProfile::solve_global_warm(
                    m_bkg,
                    cache.theta_b_obs.as_deref().zip(cache.nll_b_asimov_postfit),
                    metric_a,
                    chol_a,
                    cache.has_free_nuisances,
                    Some(0.0),
                ) {
                    Ok(p) => Some(p),
                    Err(e) => {
                        all_ok = false;
                        diagnostics.push(e.to_string());
                        None
                    }
                }
            }
        });

        let mut median_hint = f64::NAN;
        if compute_expected {
            if mu0 == 0.0 {
                if let Some(pa) = pa_bkg.as_mut() {
                    match compute_expected_limits_warm(pa, &lim_opts, alpha) {
                        Ok(arr) if arr.iter().all(|v| v.is_finite()) => {
                            median_hint = arr[2];
                            expected_limits = Some(arr);
                        }
                        Ok(_) => {
                            all_ok = false;
                            diagnostics.push("expected limits produced non-finite value".into());
                        }
                        Err(e) => {
                            all_ok = false;
                            diagnostics.push(format!("expected limits: {e}"));
                        }
                    }
                }
            } else {
                // Non-zero signal_for_expected: construct Asimov at r = mu0
                let asimov_exp_res: EngineResult<(Model, Vec<f64>, bool, bool)> = (|| {
                    if prefit_asimov {
                        let nom = point_model.nominal(mu0);
                        let raw = crate::stats::asimov_signal(&point_model, mu0);
                        let m_exp = prepare_asimov_poi_bounds(&raw, mu0, lim_opts.qtilde)?;
                        Ok((m_exp, nom, false, false))
                    } else {
                        let start = bg_obs_seed.map(|(p, _)| p);
                        let cond = minimize_fixed_poi_warm(
                            &point_model,
                            poi_name,
                            mu0,
                            start,
                            metric_obs,
                            true,
                            &mut eval_count,
                        )?;
                        if !cond.nll.is_finite() {
                            Err(EngineError::non_finite(
                                "expected_limits",
                                format!("conditional fit at r = {} non-finite", g(mu0, 6)),
                            ))
                        } else {
                            let (ov, cg, cc) =
                                build_postfit_asimov_overlay(&point_model, &cond.point);
                            let raw = point_model.with_data_overlay(ov);
                            let m_exp = prepare_asimov_poi_bounds(&raw, mu0, lim_opts.qtilde)?;
                            Ok((m_exp, cond.point, cg, cc))
                        }
                    }
                })(
                );
                match asimov_exp_res {
                    Ok((m_exp, gen_pt, cg, cc)) => {
                        let metric_e = if prefit_asimov {
                            cache.metric_b_asimov_prefit.as_deref()
                        } else {
                            cache.metric_b_asimov_postfit.as_deref()
                        };
                        let chol_e = if prefit_asimov {
                            cache.chol_b_asimov_prefit.as_ref()
                        } else {
                            cache.chol_b_asimov_postfit.as_ref()
                        };
                        let (nll_g, grad_g) = m_exp.nll_and_grad(&gen_pt);
                        eval_count += 1;
                        let mut pa_exp = if is_asimov_exact_minimum(
                            &m_exp, &gen_pt, mu0, nll_g, &grad_g, cg, cc,
                        ) {
                            WarmProfile::from_exact_minimum(
                                &m_exp, mu0, gen_pt, nll_g, metric_e, None, None, 0,
                            )
                        } else {
                            match WarmProfile::solve_global_warm(
                                &m_exp,
                                None,
                                metric_e,
                                chol_e,
                                cache.has_free_nuisances,
                                Some(mu0),
                            ) {
                                Ok(p) => p,
                                Err(e) => {
                                    all_ok = false;
                                    diagnostics.push(format!("expected limits: {e}"));
                                    // Skip below
                                    WarmProfile::from_exact_minimum(
                                        &m_exp,
                                        mu0,
                                        gen_pt,
                                        f64::NAN,
                                        metric_e,
                                        None,
                                        None,
                                        0,
                                    )
                                }
                            }
                        };
                        if pa_exp.min_nll.is_finite() {
                            match compute_expected_limits_warm(&mut pa_exp, &lim_opts, alpha) {
                                Ok(arr) if arr.iter().all(|v| v.is_finite()) => {
                                    median_hint = arr[2];
                                    expected_limits = Some(arr);
                                }
                                Ok(_) => {
                                    all_ok = false;
                                    diagnostics
                                        .push("expected limits produced non-finite value".into());
                                }
                                Err(e) => {
                                    all_ok = false;
                                    diagnostics.push(format!("expected limits: {e}"));
                                }
                            }
                        }
                        eval_count += pa_exp.evals;
                    }
                    Err(e) => {
                        all_ok = false;
                        diagnostics.push(format!("expected limits: {e}"));
                    }
                }
            }
        }

        if compute_observed {
            match prepare_data_poi_bounds(&point_model, lim_opts.qtilde) {
                Ok(data_model) => {
                    match WarmProfile::solve_global_warm(
                        &data_model,
                        bg_obs_seed,
                        metric_obs,
                        chol_obs,
                        cache.has_free_nuisances,
                        None,
                    ) {
                        Ok(mut pd) => {
                            diagnostics.extend(std::mem::take(&mut pd.diagnostics));
                            if pd.best_r.is_finite() {
                                r_hat = Some(pd.best_r);
                                let (err_opt, err_diag) = compute_poi_error(
                                    &data_model,
                                    &pd.best_point,
                                    &pd.best_at_bound,
                                    poi_idx,
                                    pd.info_r,
                                );
                                r_err = err_opt;
                                if let Some(d) = err_diag {
                                    diagnostics.push(d);
                                }
                            }
                            if let Some(pa) = pa_bkg.as_mut() {
                                match compute_observed_limit_warm(
                                    &mut pd,
                                    pa,
                                    &lim_opts,
                                    alpha,
                                    median_hint,
                                    r_err,
                                ) {
                                    Ok(obs) if obs.is_finite() => {
                                        observed_limit = Some(obs);
                                    }
                                    Ok(_) => {
                                        all_ok = false;
                                        diagnostics.push(
                                            "observed limit produced non-finite value".into(),
                                        );
                                    }
                                    Err(e) => {
                                        all_ok = false;
                                        diagnostics.push(format!("observed limit: {e}"));
                                    }
                                }
                            }
                            eval_count += pd.evals;
                            obs_fit_cache = Some(CachedObsFit {
                                poi_bounds: data_model.bounds[poi_idx],
                                best_r: pd.best_r,
                                best_point: pd.best_point,
                                min_nll: pd.min_nll,
                                solutions: pd.solutions,
                                tangent_dr: pd.tangent_dr,
                            });
                        }
                        Err(e) => {
                            all_ok = false;
                            diagnostics.push(format!("observed data fit: {e}"));
                        }
                    }
                }
                Err(e) => {
                    all_ok = false;
                    diagnostics.push(format!("observed limit bounds: {e}"));
                }
            }
        }

        if let Some(pa) = pa_bkg {
            eval_count += pa.evals;
        }
    }

    // ------------------------------------------------------------------------
    // 2. Discovery Significance (Observed, Pre-fit Expected, Post-fit Expected)
    // ------------------------------------------------------------------------
    if opts.compute_significance {
        let sig_opts = opts.significance_options;
        let mu0 = sig_opts.signal_for_significance;
        let expect_sig = sig_opts.expect_signal;

        // 2a. Observed significance (unblinded only) — reuses `obs_fit_cache` & cached `nll_b_obs`!
        if !opts.blind {
            let (cur_lo, cur_hi) = point_model.bounds[poi_idx];
            if cur_hi < mu0 {
                all_ok = false;
                diagnostics.push(format!(
                    "observed significance: null signal {} exceeds upper bound {}",
                    g(mu0, 6),
                    g(cur_hi, 6)
                ));
            } else {
                let sig_lo = if sig_opts.uncapped {
                    if cur_lo >= mu0 || cur_lo == 0.0 {
                        f64::NEG_INFINITY
                    } else {
                        cur_lo
                    }
                } else {
                    mu0
                };
                let can_reuse_obs = obs_fit_cache
                    .as_ref()
                    .is_some_and(|c| c.poi_bounds.0 == sig_lo && c.poi_bounds.1 == cur_hi);

                let (best_r_sig, min_nll_sig, null_nll_sig) = if can_reuse_obs {
                    // Zero extra global fits!
                    if let Some(ref c) = obs_fit_cache {
                        let null_nll = if mu0 == 0.0 {
                            if let Some((_, n0)) = bg_obs_seed {
                                n0
                            } else {
                                match minimize_fixed_poi_warm(
                                    &point_model,
                                    poi_name,
                                    0.0,
                                    Some(&c.best_point),
                                    metric_obs,
                                    true,
                                    &mut eval_count,
                                ) {
                                    Ok(r0) => r0.nll,
                                    Err(_) => f64::NAN,
                                }
                            }
                        } else {
                            match minimize_fixed_poi_warm(
                                &point_model,
                                poi_name,
                                mu0,
                                Some(&c.best_point),
                                metric_obs,
                                true,
                                &mut eval_count,
                            ) {
                                Ok(rm) => rm.nll,
                                Err(_) => f64::NAN,
                            }
                        };
                        (c.best_r, c.min_nll, null_nll)
                    } else {
                        (f64::NAN, f64::NAN, f64::NAN)
                    }
                } else {
                    let mut sig_work = point_model.clone();
                    sig_work.bounds[poi_idx] = (sig_lo, cur_hi);
                    let hint = if mu0 != 0.0 { Some(mu0) } else { None };
                    match WarmProfile::solve_global_warm(
                        &sig_work,
                        bg_obs_seed,
                        metric_obs,
                        chol_obs,
                        cache.has_free_nuisances,
                        hint,
                    ) {
                        Ok(mut prof) => {
                            diagnostics.extend(std::mem::take(&mut prof.diagnostics));
                            if r_hat.is_none() && prof.best_r.is_finite() {
                                r_hat = Some(prof.best_r);
                                let (err_opt, err_diag) = compute_poi_error(
                                    &sig_work,
                                    &prof.best_point,
                                    &prof.best_at_bound,
                                    poi_idx,
                                    prof.info_r,
                                );
                                r_err = err_opt;
                                if let Some(d) = err_diag {
                                    diagnostics.push(d);
                                }
                            }
                            let null_nll = if mu0 == 0.0 {
                                bg_obs_seed
                                    .map(|(_, n0)| n0)
                                    .unwrap_or_else(|| prof.nll(0.0))
                            } else {
                                prof.nll(mu0)
                            };
                            eval_count += prof.evals;
                            let br = prof.best_r;
                            let mn = prof.min_nll;
                            if obs_fit_cache.is_none() {
                                obs_fit_cache = Some(CachedObsFit {
                                    poi_bounds: (sig_lo, cur_hi),
                                    best_r: br,
                                    best_point: prof.best_point,
                                    min_nll: mn,
                                    solutions: prof.solutions,
                                    tangent_dr: prof.tangent_dr,
                                });
                            }
                            (br, mn, null_nll)
                        }
                        Err(e) => {
                            all_ok = false;
                            diagnostics.push(format!("observed significance: {e}"));
                            (f64::NAN, f64::NAN, f64::NAN)
                        }
                    }
                };

                if best_r_sig.is_finite() && min_nll_sig.is_finite() && null_nll_sig.is_finite() {
                    match z_from_nlls(
                        null_nll_sig,
                        min_nll_sig,
                        best_r_sig,
                        mu0,
                        sig_opts.uncapped,
                    ) {
                        Ok(z) => observed_significance = Some(z),
                        Err(e) => {
                            all_ok = false;
                            diagnostics.push(format!("observed significance: {e}"));
                        }
                    }
                }
            }
        }

        // 2b. Pre-fit expected significance (works in both blinded and unblinded modes)
        {
            let gen_pt = point_model.nominal(expect_sig);
            let asimov_pre = crate::stats::asimov_signal(&point_model, expect_sig);
            let clamped_pre = asimov_pre.n_obs.iter().any(|&v| !v.is_finite() || v < 0.0);
            let null_hint = if mu0 == 0.0 {
                cache.theta_b_prefit.as_deref()
            } else {
                None
            };
            match eval_asimov_significance(
                &asimov_pre,
                expect_sig,
                &gen_pt,
                false,
                clamped_pre,
                &sig_opts,
                null_hint,
                cache.metric_b_asimov_prefit.as_deref(),
                cache.chol_b_asimov_prefit.as_ref(),
                cache.has_free_nuisances,
                &mut eval_count,
            ) {
                Ok(z) if z.is_finite() => expected_significance_prefit = Some(z),
                Ok(_) => {
                    all_ok = false;
                    diagnostics.push("pre-fit expected significance non-finite".into());
                }
                Err(e) => {
                    all_ok = false;
                    diagnostics.push(format!("pre-fit expected significance: {e}"));
                }
            }
        }

        // 2c. Post-fit frequentist expected significance (`-t -1 --toysFrequentist --expectSignal`)
        if !opts.blind {
            let cond_pt_res: EngineResult<Vec<f64>> = (|| {
                if expect_sig == 0.0 {
                    if let Some((tb, _)) = bg_obs_seed {
                        Ok(tb.to_vec())
                    } else {
                        let fixed0 = [(poi_name.clone(), 0.0)];
                        let res = minimize_typed(&point_model, &fixed0, None, metric_obs)?;
                        eval_count += res.evaluations;
                        Ok(res.point)
                    }
                } else {
                    // Warm-start conditional data fit at r = expect_sig from nearest solved point / tangent
                    let start_cond = if let Some(ref c) = obs_fit_cache {
                        let mut best_near = &c.best_point;
                        let mut best_dist = (c.best_r - expect_sig).abs();
                        let mut near_r = c.best_r;
                        for (xr, pt) in &c.solutions {
                            let d = (*xr - expect_sig).abs();
                            if d < best_dist {
                                best_dist = d;
                                best_near = pt;
                                near_r = *xr;
                            }
                        }
                        if let Some(ref tan_v) = c.tangent_dr {
                            let cand =
                                tangent_step(&point_model, best_near, tan_v, expect_sig - near_r);
                            let mut raw = best_near.clone();
                            raw[poi_idx] = expect_sig;
                            let v_cand = point_model.nll(&cand);
                            let v_raw = point_model.nll(&raw);
                            eval_count += 2;
                            if v_cand.is_finite() && (!v_raw.is_finite() || v_cand < v_raw) {
                                Some(cand)
                            } else {
                                Some(raw)
                            }
                        } else {
                            let mut raw = best_near.clone();
                            raw[poi_idx] = expect_sig;
                            Some(raw)
                        }
                    } else {
                        bg_obs_seed.map(|(tb, _)| {
                            let mut s = tb.to_vec();
                            s[poi_idx] = expect_sig;
                            s
                        })
                    };
                    let res = minimize_fixed_poi_warm(
                        &point_model,
                        poi_name,
                        expect_sig,
                        start_cond.as_deref(),
                        metric_obs,
                        true,
                        &mut eval_count,
                    )?;
                    if !res.nll.is_finite() {
                        Err(EngineError::non_finite(
                            "postfit_expected_significance",
                            format!(
                                "conditional fit at r = {} produced non-finite NLL",
                                g(expect_sig, 6)
                            ),
                        ))
                    } else {
                        Ok(res.point)
                    }
                }
            })();

            match cond_pt_res {
                Ok(cond_pt) => {
                    let (ov, cg, cc) = build_postfit_asimov_overlay(&point_model, &cond_pt);
                    let asimov_pf = point_model.with_data_overlay(ov);
                    let null_hint = if mu0 == 0.0 {
                        bg_obs_seed.map(|(tb, _)| tb)
                    } else {
                        None
                    };
                    match eval_asimov_significance(
                        &asimov_pf,
                        expect_sig,
                        &cond_pt,
                        cg,
                        cc,
                        &sig_opts,
                        null_hint,
                        cache.metric_b_asimov_postfit.as_deref(),
                        cache.chol_b_asimov_postfit.as_ref(),
                        cache.has_free_nuisances,
                        &mut eval_count,
                    ) {
                        Ok(z) if z.is_finite() => expected_significance_postfit = Some(z),
                        Ok(_) => {
                            all_ok = false;
                            diagnostics.push("post-fit expected significance non-finite".into());
                        }
                        Err(e) => {
                            all_ok = false;
                            diagnostics.push(format!("post-fit expected significance: {e}"));
                        }
                    }
                }
                Err(e) => {
                    all_ok = false;
                    diagnostics.push(format!("post-fit expected significance: {e}"));
                }
            }
        }
    }

    // If unblinded and neither limits nor significance produced r_hat yet, compute global fit once
    if !opts.blind && r_hat.is_none() && !opts.compute_limits && !opts.compute_significance {
        if let Ok(mut prof) = WarmProfile::solve_global_warm(
            &point_model,
            bg_obs_seed,
            metric_obs,
            chol_obs,
            cache.has_free_nuisances,
            None,
        ) {
            eval_count += prof.evals;
            diagnostics.extend(std::mem::take(&mut prof.diagnostics));
            if prof.best_r.is_finite() {
                r_hat = Some(prof.best_r);
                let (err_opt, err_diag) = compute_poi_error(
                    &point_model,
                    &prof.best_point,
                    &prof.best_at_bound,
                    poi_idx,
                    prof.info_r,
                );
                r_err = err_opt;
                if let Some(d) = err_diag {
                    diagnostics.push(d);
                }
            }
        }
    }

    let diagnostic = if diagnostics.is_empty() {
        None
    } else {
        Some(diagnostics.join("; "))
    };

    SignalGridPointResult {
        label: spec.label.clone(),
        metadata: spec.metadata.clone(),
        observed_limit,
        expected_limits,
        r_hat,
        r_err,
        observed_significance,
        expected_significance_postfit,
        expected_significance_prefit,
        eval_count,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        converged: all_ok,
        diagnostic,
    }
}

// ============================================================================
// Top-Level Grid Runners
// ============================================================================

/// Run a shared-background signal-grid scan over `points` using a pre-built
/// [`SharedBackgroundCache`].
pub fn run_signal_grid_with_cache(
    cache: &SharedBackgroundCache,
    points: &[SignalPointSpec],
    opts: &SignalGridOptions,
) -> EngineResult<SignalGridResult> {
    let t_total = Instant::now();
    validate_options_and_model(&cache.work_base, opts)?;

    if points.is_empty() {
        return Ok(SignalGridResult {
            shared_bg_fit_ms: cache.shared_bg_fit_ms,
            shared_bg_fits: cache.shared_bg_fits,
            total_ms: t_total.elapsed().as_secs_f64() * 1e3,
            n_points: 0,
            points: Vec::new(),
            provenance: None,
        });
    }

    // Validate ALL signal point specs upfront before launching parallel workers
    let mut resolved: Vec<Vec<f64>> = Vec::with_capacity(points.len());
    for spec in points {
        resolved.push(validate_and_resolve_point(
            &cache.work_base,
            &cache.sig_cells,
            spec,
        )?);
    }

    let results: Vec<SignalGridPointResult> = if opts.parallel && points.len() > 1 {
        points
            .par_iter()
            .zip(resolved.par_iter())
            .map(|(spec, rates)| evaluate_single_point(cache, spec, rates, opts))
            .collect()
    } else {
        points
            .iter()
            .zip(resolved.iter())
            .map(|(spec, rates)| evaluate_single_point(cache, spec, rates, opts))
            .collect()
    };

    Ok(SignalGridResult {
        shared_bg_fit_ms: cache.shared_bg_fit_ms,
        shared_bg_fits: cache.shared_bg_fits,
        total_ms: cache.shared_bg_fit_ms + t_total.elapsed().as_secs_f64() * 1e3,
        n_points: results.len(),
        points: results,
        provenance: None,
    })
}

/// Typed shared-background signal-grid entry point returning [`EngineResult`].
pub fn run_signal_grid_typed(
    base_model: &Model,
    points: &[SignalPointSpec],
    opts: &SignalGridOptions,
) -> EngineResult<SignalGridResult> {
    let t_total = Instant::now();
    validate_options_and_model(base_model, opts)?;

    if points.is_empty() {
        return Ok(SignalGridResult {
            shared_bg_fit_ms: 0.0,
            shared_bg_fits: 0,
            total_ms: t_total.elapsed().as_secs_f64() * 1e3,
            n_points: 0,
            points: Vec::new(),
            provenance: None,
        });
    }

    // Validate all point specs before spending time on the shared background fit
    let sig_cells = signal_cell_indices(base_model);
    let mut resolved: Vec<Vec<f64>> = Vec::with_capacity(points.len());
    for spec in points {
        resolved.push(validate_and_resolve_point(base_model, &sig_cells, spec)?);
    }

    let cache = SharedBackgroundCache::build(base_model, opts)?;

    let results: Vec<SignalGridPointResult> = if opts.parallel && points.len() > 1 {
        points
            .par_iter()
            .zip(resolved.par_iter())
            .map(|(spec, rates)| evaluate_single_point(&cache, spec, rates, opts))
            .collect()
    } else {
        points
            .iter()
            .zip(resolved.iter())
            .map(|(spec, rates)| evaluate_single_point(&cache, spec, rates, opts))
            .collect()
    };

    Ok(SignalGridResult {
        shared_bg_fit_ms: cache.shared_bg_fit_ms,
        shared_bg_fits: cache.shared_bg_fits,
        total_ms: t_total.elapsed().as_secs_f64() * 1e3,
        n_points: results.len(),
        points: results,
        provenance: None,
    })
}

/// Run a shared-background signal-grid scan over `points`, returning `Result<_, String>` for
/// legacy callers.
pub fn run_signal_grid(
    base_model: &Model,
    points: &[SignalPointSpec],
    opts: &SignalGridOptions,
) -> Result<SignalGridResult, String> {
    run_signal_grid_typed(base_model, points, opts).map_err(String::from)
}

// ============================================================================
// JSON & Datacard Grid Loaders
// ============================================================================

#[derive(Deserialize)]
#[serde(untagged)]
enum GridJsonInput {
    List(Vec<SignalPointSpec>),
    Wrapper { points: Vec<SignalPointSpec> },
}

/// Parse a signal-grid JSON specification (either a bare JSON array `[...]` of
/// [`SignalPointSpec`] objects or a wrapper object `{"points": [...]}`).
pub fn parse_signal_grid_json(text: &str) -> EngineResult<Vec<SignalPointSpec>> {
    let parsed: GridJsonInput = serde_json::from_str(text).map_err(|e| {
        EngineError::invalid_argument(
            "signal_grid_json",
            format!("failed to parse signal grid JSON: {e}"),
        )
    })?;
    let points = match parsed {
        GridJsonInput::List(v) => v,
        GridJsonInput::Wrapper { points } => points,
    };
    Ok(points)
}

/// Load a signal-grid JSON specification from disk.
pub fn load_signal_grid_json(path: impl AsRef<Path>) -> EngineResult<Vec<SignalPointSpec>> {
    let path_ref = path.as_ref();
    let path_str = path_ref.display().to_string();
    let text =
        std::fs::read_to_string(path_ref).map_err(|e| EngineError::io_with_path(path_str, e))?;
    parse_signal_grid_json(&text)
}

/// Compute the pre-scale per-cell rate (before any `rateParam`, `lnN`, or `YieldScale`
/// multipliers) for every cell in `model`:
/// - plain counting cell -> `model.rate[c]`,
/// - template cell `c` at bin `b` -> `model.rate[c] * (h0[b] / denom)` where `denom` is
///   `sum(h0)` for `TemplateMode::Density` and `t.integral` for `Events`/`Unnormalized`.
fn prescale_cell_rates(model: &Model) -> Vec<f64> {
    let mut out = model.rate.clone();
    for t in &model.templates {
        let denom = if t.mode == TemplateMode::Density {
            t.h0.iter()
                .map(|&v| if v.is_finite() && v > 0.0 { v } else { 0.0 })
                .sum::<f64>()
        } else {
            t.integral
        };
        for (b, &c) in t.cells.iter().enumerate() {
            if c < out.len() && b < t.h0.len() {
                let h0_b = if t.h0[b].is_finite() && t.h0[b] > 0.0 {
                    t.h0[b]
                } else {
                    0.0
                };
                out[c] = if denom > 0.0 {
                    model.rate[c] * (h0_b / denom)
                } else {
                    0.0
                };
            }
        }
    }
    out
}

/// Simple wildcard matcher matching Combine's `autoMCStats` channel patterns (`*`, `?`).
fn glob_match_channel(pattern: &str, name: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let s: Vec<char> = name.chars().collect();
    let (mut pi, mut si) = (0usize, 0usize);
    let (mut star_pi, mut star_si) = (None, 0usize);
    while si < s.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == s[si]) {
            pi += 1;
            si += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            star_si = si;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_si += 1;
            si = star_si;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn f64_close(a: f64, b: f64, rtol: f64, atol: f64) -> bool {
    if a == b {
        return true;
    }
    if !(a.is_finite() && b.is_finite()) {
        return false;
    }
    let diff = (a - b).abs();
    let scale = a.abs().max(b.abs());
    diff <= atol || diff <= rtol * scale
}

/// Strictly validate that `point_model` shares the exact background model, observations,
/// MC-stat structure, and non-signal parameter definitions of `base_model` (`REV-10`, `REV-11`).
fn validate_base_point_consistency(
    label: &str,
    base_model: &Model,
    point_model: &Model,
) -> EngineResult<()> {
    validate_signal_grid_structural_invariance(base_model)?;
    validate_signal_grid_structural_invariance(point_model)?;

    if base_model.poi != point_model.poi {
        return Err(EngineError::invalid_argument(
            "signal_grid",
            format!(
                "point '{label}': primary POI '{}' does not match base model '{}'",
                point_model.poi, base_model.poi
            ),
        ));
    }
    if base_model.bins != point_model.bins {
        return Err(EngineError::invalid_argument(
            "signal_grid",
            format!(
                "point '{label}': bin layout ({} bins) does not match base model ({} bins)",
                point_model.bins.len(),
                base_model.bins.len()
            ),
        ));
    }
    if base_model.channel_mask != point_model.channel_mask {
        return Err(EngineError::invalid_argument(
            "signal_grid",
            format!("point '{label}': channel_mask differs from base model"),
        ));
    }
    for (j, (&bo, &po)) in base_model.n_obs.iter().zip(&point_model.n_obs).enumerate() {
        if !f64_close(bo, po, 1e-12, 1e-12) {
            return Err(EngineError::invalid_argument(
                "signal_grid",
                format!(
                    "point '{label}': observation in bin '{}' ({}) differs from base model ({})",
                    base_model.bins[j],
                    g(po, 8),
                    g(bo, 8)
                ),
            ));
        }
    }
    if base_model.cells != point_model.cells || base_model.is_signal != point_model.is_signal {
        return Err(EngineError::invalid_argument(
            "signal_grid",
            format!("point '{label}': cell/process layout differs from base model"),
        ));
    }
    if base_model.bb != point_model.bb || base_model.mc_stat_model != point_model.mc_stat_model {
        return Err(EngineError::unsupported(
            "signal_grid_mc_stat_mismatch",
            format!(
                "point '{label}': Barlow-Beeston-lite bin activation or MC-stat model differs from base model"
            ),
        ));
    }
    if base_model.cell_stats.len() != point_model.cell_stats.len() {
        return Err(EngineError::unsupported(
            "signal_grid_mc_stat_mismatch",
            format!(
                "point '{label}': per-process CellStat count ({}) differs from base model ({})",
                point_model.cell_stats.len(),
                base_model.cell_stats.len()
            ),
        ));
    }

    // Check for any point-only `lnN` systematics (especially touching signal cells, REV-11)
    for (pt_idx, pt_lnn) in point_model.lnn_names.iter().enumerate() {
        if !base_model.lnn_names.iter().any(|n| n == pt_lnn) {
            let touches_sig = point_model.lnn[pt_idx].cells.iter().any(|&c| {
                point_model
                    .is_signal
                    .get(c as usize)
                    .copied()
                    .unwrap_or(false)
            });
            let kind = if touches_sig {
                "signal-affecting lnN systematic"
            } else {
                "background lnN systematic"
            };
            return Err(EngineError::invalid_argument(
                "signal_grid",
                format!(
                    "point '{label}': introduces {kind} '{pt_lnn}' absent from base model; declare it in the base card (or run independent per-card fits)"
                ),
            ));
        }
    }

    // Check full parameter list compatibility: no extra parameters in point, and no missing
    // non-signal parameters (e.g. background lnN, rateParam, prop_* MC stat, formula/exotic params).
    for pt_name in &point_model.names {
        if !base_model.names.iter().any(|n| n == pt_name) {
            return Err(EngineError::invalid_argument(
                "signal_grid",
                format!("point '{label}': introduces parameter '{pt_name}' absent from base model"),
            ));
        }
    }
    for (b_idx, base_name) in base_model.names.iter().enumerate() {
        if !point_model.names.iter().any(|n| n == base_name) {
            // A base-only signal-only lnN systematic is representable via `(1.0, 1.0)` override;
            // any other missing parameter (background lnN, rateParam, stat param, POI) is an error.
            let is_sig_only_lnn = b_idx < base_model.n_lnn
                && base_model.lnn[b_idx].cells.iter().all(|&c| {
                    base_model
                        .is_signal
                        .get(c as usize)
                        .copied()
                        .unwrap_or(false)
                });
            if !is_sig_only_lnn {
                return Err(EngineError::invalid_argument(
                    "signal_grid",
                    format!(
                        "point '{label}': missing non-signal parameter '{base_name}' present in base model"
                    ),
                ));
            }
        }
    }

    // Validate background pre-scale rates and relative MC errors
    let base_prescale = prescale_cell_rates(base_model);
    let pt_prescale = prescale_cell_rates(point_model);
    for (c, &is_sig) in base_model.is_signal.iter().enumerate() {
        if is_sig {
            continue;
        }
        if !f64_close(base_prescale[c], pt_prescale[c], 1e-9, 1e-12) {
            return Err(EngineError::invalid_argument(
                "signal_grid",
                format!(
                    "point '{label}': background rate for cell {:?} ({}) differs from base model ({})",
                    base_model.cells[c],
                    g(pt_prescale[c], 8),
                    g(base_prescale[c], 8)
                ),
            ));
        }
        let base_err = base_model.rel_err[c] * base_model.rate[c];
        let pt_err = point_model.rel_err[c] * point_model.rate[c];
        if !f64_close(base_err, pt_err, 1e-9, 1e-12) {
            return Err(EngineError::invalid_argument(
                "signal_grid",
                format!(
                    "point '{label}': background MC uncertainty for cell {:?} ({}) differs from base model ({})",
                    base_model.cells[c],
                    g(pt_err, 8),
                    g(base_err, 8)
                ),
            ));
        }
    }

    // Validate background `lnN` kappas on every shared lnN systematic
    for (base_idx, syst_name) in base_model.lnn_names.iter().enumerate() {
        let base_col = &base_model.lnn[base_idx];
        let pt_col_opt = point_model
            .lnn_names
            .iter()
            .position(|n| n == syst_name)
            .map(|i| &point_model.lnn[i]);
        for (c, &is_sig) in base_model.is_signal.iter().enumerate() {
            if is_sig {
                continue;
            }
            let b_pair = base_col
                .cells
                .binary_search(&(c as u32))
                .ok()
                .map(|p| (base_col.log_lo[p], base_col.log_hi[p]));
            let p_pair = pt_col_opt.and_then(|col| {
                col.cells
                    .binary_search(&(c as u32))
                    .ok()
                    .map(|p| (col.log_lo[p], col.log_hi[p]))
            });
            let matches_pair = match (b_pair, p_pair) {
                (None, None) => true,
                (Some((bl, bh)), Some((pl, ph))) => {
                    f64_close(bl, pl, 1e-9, 1e-12) && f64_close(bh, ph, 1e-9, 1e-12)
                }
                _ => false,
            };
            if !matches_pair {
                return Err(EngineError::invalid_argument(
                    "signal_grid",
                    format!(
                        "point '{label}': background lnN systematic '{syst_name}' on cell {:?} differs from base model",
                        base_model.cells[c]
                    ),
                ));
            }
        }
    }

    // Validate `rateParam` assignments and parameter initial/bounds (for both background and signal)
    if base_model.rp_names != point_model.rp_names
        || base_model.cell_rate_params != point_model.cell_rate_params
    {
        return Err(EngineError::invalid_argument(
            "signal_grid",
            format!(
                "point '{label}': rateParam definitions or cell assignments differ from base model"
            ),
        ));
    }
    for rp_name in &base_model.rp_names {
        let Some(bi) = base_model.names.iter().position(|n| n == rp_name) else {
            continue;
        };
        let Some(pi) = point_model.names.iter().position(|n| n == rp_name) else {
            return Err(EngineError::invalid_argument(
                "signal_grid",
                format!("point '{label}': missing rateParam '{rp_name}'"),
            ));
        };
        if !f64_close(
            base_model.initial[bi],
            point_model.initial[pi],
            1e-12,
            1e-12,
        ) || !f64_close(
            base_model.bounds[bi].0,
            point_model.bounds[pi].0,
            1e-12,
            1e-12,
        ) || !f64_close(
            base_model.bounds[bi].1,
            point_model.bounds[pi].1,
            1e-12,
            1e-12,
        ) {
            return Err(EngineError::invalid_argument(
                "signal_grid",
                format!(
                    "point '{label}': rateParam '{rp_name}' initial value or bounds differ from base model"
                ),
            ));
        }
    }

    Ok(())
}

/// Extract a [`SignalPointSpec`] from a per-point [`Model`] sharing the same cell layout and
/// background structure as `base_model` (capturing pre-scale signal yields, relative MC errors,
/// and any signal `lnN` differences, `REV-10`, `REV-11`).
pub fn signal_point_from_model(
    label: impl Into<String>,
    base_model: &Model,
    point_model: &Model,
    metadata: BTreeMap<String, f64>,
) -> EngineResult<SignalPointSpec> {
    let label = label.into();
    validate_base_point_consistency(&label, base_model, point_model)?;

    let base_sig = signal_cell_indices(base_model);
    let pt_sig = signal_cell_indices(point_model);
    if base_sig.len() != pt_sig.len() {
        return Err(EngineError::invalid_argument(
            "signal_grid",
            format!(
                "point '{label}': signal cell count ({}) does not match base model ({})",
                pt_sig.len(),
                base_sig.len()
            ),
        ));
    }

    // REV-11: Extract PRE-SCALE signal rates (`point_model.rate` / nominal template bin yields)
    // rather than `cell_yields(&nominal)`, which already multiplies by any signal `rateParam`!
    let prescale = prescale_cell_rates(point_model);
    let mut rates = Vec::with_capacity(pt_sig.len());
    let mut rel_errs = Vec::with_capacity(pt_sig.len());
    let mut any_rel_err = false;

    for (&bc, &pc) in base_sig.iter().zip(&pt_sig) {
        if base_model.cells[bc] != point_model.cells[pc] {
            return Err(EngineError::invalid_argument(
                "signal_grid",
                format!(
                    "point '{label}': signal cell {:?} does not match base model {:?}",
                    point_model.cells[pc], base_model.cells[bc]
                ),
            ));
        }
        let y = prescale[pc];
        if !y.is_finite() {
            return Err(EngineError::non_finite(
                "signal_grid",
                format!(
                    "point '{label}': non-finite pre-scale rate for signal cell {:?}",
                    point_model.cells[pc]
                ),
            ));
        }
        rates.push(if y >= 0.0 { y } else { 0.0 });
        let abs_err_prescale = point_model.rel_err[pc] * point_model.rate[pc];
        let re = if y > 0.0 && abs_err_prescale.is_finite() && abs_err_prescale > 0.0 {
            any_rel_err = true;
            abs_err_prescale / y
        } else {
            0.0
        };
        rel_errs.push(re);
    }

    let mut lnn_overrides: BTreeMap<String, Vec<Option<(f64, f64)>>> = BTreeMap::new();
    for (base_idx, syst_name) in base_model.lnn_names.iter().enumerate() {
        let pt_col_opt = point_model
            .lnn_names
            .iter()
            .position(|n| n == syst_name)
            .map(|i| &point_model.lnn[i]);
        let base_col = &base_model.lnn[base_idx];
        let mut row: Vec<Option<(f64, f64)>> = vec![None; base_sig.len()];
        let mut differs = false;
        for (pos, (&bc, &pc)) in base_sig.iter().zip(&pt_sig).enumerate() {
            let base_pair = base_col
                .cells
                .binary_search(&(bc as u32))
                .ok()
                .map(|p| ((-base_col.log_lo[p]).exp(), base_col.log_hi[p].exp()));
            let pt_pair = pt_col_opt.and_then(|col| {
                col.cells
                    .binary_search(&(pc as u32))
                    .ok()
                    .map(|p| ((-col.log_lo[p]).exp(), col.log_hi[p].exp()))
            });
            if base_pair != pt_pair {
                differs = true;
                row[pos] = Some(pt_pair.unwrap_or((1.0, 1.0)));
            }
        }
        if differs {
            lnn_overrides.insert(syst_name.clone(), row);
        }
    }

    Ok(SignalPointSpec {
        label,
        signal_rates: SignalRates::ByCell(rates),
        signal_rel_errs: any_rel_err.then_some(rel_errs),
        signal_lnn_overrides: lnn_overrides,
        metadata,
    })
}

/// Load a list of per-mass datacards and extract [`SignalPointSpec`] entries relative to
/// `base_model`.
pub fn load_signal_grid_from_cards(
    base_model: &Model,
    card_paths: &[impl AsRef<Path>],
    mass: &str,
) -> EngineResult<Vec<SignalPointSpec>> {
    validate_signal_grid_structural_invariance(base_model)?;

    let mut sig_channels: Vec<&str> = Vec::new();
    for (c, &is_sig) in base_model.is_signal.iter().enumerate() {
        if is_sig {
            let ch = base_model.channel_of[base_model.cell_bin[c]].as_str();
            if !sig_channels.contains(&ch) {
                sig_channels.push(ch);
            }
        }
    }

    let mut specs = Vec::with_capacity(card_paths.len());
    for path in card_paths {
        let p = path.as_ref();
        let p_str = p.display().to_string();
        let label = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("point")
            .to_string();
        let (pt_card, pt_model) = crate::load(&p_str, mass, &crate::quiet)?;

        // REV-10: Refuse `autoMCStats` with `include-signal = 1` and `threshold > 0` on any
        // signal channel because varying signal yields can toggle bins across the threshold.
        validate_card_auto_mc_stats_for_signal_grid(&pt_card, base_model, Some(&label))?;

        let mut meta = BTreeMap::new();
        if let Ok(masses) = crate::names::masses(&label) {
            meta.insert("m_parent".into(), masses.0);
            meta.insert("m_lsp".into(), masses.1);
        }
        specs.push(signal_point_from_model(label, base_model, &pt_model, meta)?);
    }
    Ok(specs)
}
