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
//!   [`Metric`](crate::fit::Metric),
//! - bimodal-safe global S+B minimization (checking both the KKT-stationary $r = 0$ seed and an
//!   independent S+B fit from `model.initial` to prevent local-basin trapping, `REV-09`),
//! - exact analytical Asimov-minimum short-circuiting whenever Gibbs' inequality guarantees
//!   $(r = \mu_0, \hat{\theta})$ is the strict global minimum, and
//! - shared unconstrained data fits across limits, $(\hat{r}, \sigma_r)$, and discovery
//!   significance.

mod background;
mod best_fit;
mod cards;
mod evaluate;
mod points;
mod structure;

use std::collections::BTreeMap;
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub use background::SharedBackgroundCache;
pub use cards::{
    load_signal_grid_from_cards, load_signal_grid_json, parse_signal_grid_json,
    signal_point_from_model,
};
use evaluate::evaluate_point;
pub use points::apply_signal_point;
use points::SignalYields;
use structure::check_structure;
pub(crate) use structure::validate_card_auto_mc_stats_for_signal_grid;

use crate::error::{EngineError, EngineResult};
use crate::likelihood::{validate_cl_typed, Likelihood};
use crate::model::Model;
use crate::provenance::RunProvenance;
use crate::pyfmt::g;
use crate::stats::{LimitsOptions, SignificanceOptions};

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
    /// Expected upper limits in canonical [`crate::stats::QUANTILES`] order:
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

impl SignalGridPointResult {
    /// No results yet.
    fn new(spec: &SignalPointSpec) -> Self {
        Self {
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
            elapsed_ms: 0.0,
            converged: true,
            diagnostic: None,
        }
    }

    /// (numbers that are not finite become `null`)
    fn to_json(&self) -> Value {
        let metadata: BTreeMap<_, _> = self
            .metadata
            .iter()
            .filter(|(_, v)| v.is_finite())
            .collect();
        let is_finite = |limits: &[f64; 5]| limits.iter().all(|limit| limit.is_finite());
        let mut point = json!({
            "label": self.label,
            "metadata": metadata,
            "observed_limit": self.observed_limit,
            "expected_limits": self.expected_limits.filter(is_finite),
            "r_hat": self.r_hat,
            "r_err": self.r_err,
            "observed_significance": self.observed_significance,
            "expected_significance_postfit": self.expected_significance_postfit,
            "expected_significance_prefit": self.expected_significance_prefit,
            "eval_count": self.eval_count,
            "elapsed_ms": self.elapsed_ms,
            "converged": self.converged,
        });
        if let Some(diagnostic) = &self.diagnostic {
            point["diagnostic"] = json!(diagnostic);
        }
        point
    }
}

impl SignalGridResult {
    /// Convert this result into a schema-clean [`serde_json::Value`] (zero `NaN` / `Infinity`).
    pub fn to_json(&self) -> Value {
        let points: Vec<Value> = self
            .points
            .iter()
            .map(SignalGridPointResult::to_json)
            .collect();
        let mut grid = json!({
            "shared_bg_fit_ms": self.shared_bg_fit_ms,
            "shared_bg_fits": self.shared_bg_fits,
            "total_ms": self.total_ms,
            "n_points": self.n_points,
            "points": points,
        });
        if let Some(provenance) = &self.provenance {
            grid["provenance"] = json!(provenance);
        }
        grid
    }

    /// Format a compact human-readable ASCII table summarizing all grid points.
    pub fn summary_table(&self) -> String {
        let mut table = format!(
            "Signal Grid: {} points | shared_bg_fits={} ({:.2} ms) | total={:.2} ms\n",
            self.n_points, self.shared_bg_fits, self.shared_bg_fit_ms, self.total_ms
        );
        let mut row = |label: &str, columns: [String; 8]| {
            let [results @ .., evaluations, ok] = columns;
            table += &format!("{label:<20}");
            for result in results {
                table += &format!(" {result:>10}");
            }
            table += &format!(" {evaluations:>8} {ok:>8}\n");
        };
        let titles = [
            "obs_lim", "exp_med", "r_hat", "r_err", "Z_obs", "Z_exp_pf", "evals", "ok",
        ];
        row("label", titles.map(String::from));
        let number = |value: Option<f64>| match value {
            Some(value) if value.is_finite() => g(value, 5),
            _ => "-".to_string(),
        };
        for point in &self.points {
            let columns = [
                number(point.observed_limit),
                number(point.expected_limits.map(|limits| limits[2])),
                number(point.r_hat),
                number(point.r_err),
                number(point.observed_significance),
                number(point.expected_significance_postfit),
                point.eval_count.to_string(),
                if point.converged { "yes" } else { "no" }.to_string(),
            ];
            row(&point.label, columns);
        }
        table
    }
}

/// The indices of all signal cells in `model`, ascending.
pub fn signal_cell_indices(model: &Model) -> Vec<usize> {
    (0..model.cells.len())
        .filter(|&cell| model.is_signal[cell])
        .collect()
}

fn refused(what: impl Into<String>) -> EngineError {
    EngineError::invalid_argument("signal_grid", what)
}

fn validate_options(model: &Model, opts: &SignalGridOptions) -> EngineResult<()> {
    model.validate_likelihood_typed()?;
    check_structure(model)?;
    let (limits, significance) = (&opts.limits_options, &opts.significance_options);
    let mut numbers = vec![("r_min", opts.r_min), ("r_max", opts.r_max)];
    if opts.compute_limits {
        validate_cl_typed(limits.cl)?;
        let signal = Some(limits.signal_for_expected);
        numbers.push(("limits_options.signal_for_expected", signal));
        for (flag, name) in [
            (limits.expected_only, "limits_options: expected_only"),
            (opts.blind || limits.blind, "blind"),
        ] {
            if flag && limits.observed_only {
                return Err(refused(format!(
                    "{name} and observed_only cannot both be true"
                )));
            }
        }
    }
    if opts.compute_significance {
        let null = Some(significance.signal_for_significance);
        numbers.push((
            "significance_options.expect_signal",
            Some(significance.expect_signal),
        ));
        numbers.push(("significance_options.signal_for_significance", null));
    }
    for (name, number) in numbers {
        if let Some(number) = number.filter(|number| !number.is_finite()) {
            return Err(refused(format!("{name} must be finite, got {number}")));
        }
    }
    Ok(())
}

/// Give the POI of `model` the range from the options.
fn apply_poi_range(model: &mut Model, opts: &SignalGridOptions) -> EngineResult<()> {
    let poi = model.primary_poi();
    let (lo, hi) = model.bounds[poi];
    let range = (opts.r_min.unwrap_or(lo), opts.r_max.unwrap_or(hi));
    if range.0 > range.1 {
        return Err(refused(format!(
            "the lower bound of {}, {}, is above the upper one, {}",
            model.poi,
            g(range.0, 6),
            g(range.1, 6)
        )));
    }
    model.bounds[poi] = range;
    Ok(())
}

/// The results of all points with yields that are checked already.
fn evaluate_points(
    cache: &SharedBackgroundCache,
    points: &[SignalPointSpec],
    signals: &[SignalYields<'_>],
    opts: &SignalGridOptions,
) -> Vec<SignalGridPointResult> {
    let evaluate = |(spec, signal)| evaluate_point(cache, spec, signal, opts);
    if opts.parallel {
        points.par_iter().zip(signals).map(evaluate).collect()
    } else {
        points.iter().zip(signals).map(evaluate).collect()
    }
}

/// Check the yields of all points, so that a wrong one is an error before anything is fitted.
fn check_points<'s>(
    model: &Model,
    signal_cells: &[usize],
    points: &'s [SignalPointSpec],
) -> EngineResult<Vec<SignalYields<'s>>> {
    points
        .iter()
        .map(|spec| SignalYields::new(model, signal_cells, spec))
        .collect()
}

/// Run a shared-background signal-grid scan over `points` using a pre-built
/// [`SharedBackgroundCache`].
pub fn run_signal_grid_with_cache(
    cache: &SharedBackgroundCache,
    points: &[SignalPointSpec],
    opts: &SignalGridOptions,
) -> EngineResult<SignalGridResult> {
    let start = Instant::now();
    validate_options(&cache.model, opts)?;
    let signals = check_points(&cache.model, &cache.signal_cells, points)?;
    let points = evaluate_points(cache, points, &signals, opts);
    Ok(SignalGridResult {
        shared_bg_fit_ms: cache.shared_bg_fit_ms(),
        shared_bg_fits: cache.shared_bg_fits(),
        total_ms: cache.shared_bg_fit_ms() + start.elapsed().as_secs_f64() * 1e3,
        n_points: points.len(),
        points,
        provenance: None,
    })
}

/// Typed shared-background signal-grid entry point returning [`EngineResult`].
pub fn run_signal_grid_typed(
    base_model: &Model,
    points: &[SignalPointSpec],
    opts: &SignalGridOptions,
) -> EngineResult<SignalGridResult> {
    let start = Instant::now();
    validate_options(base_model, opts)?;
    let mut result = SignalGridResult {
        shared_bg_fit_ms: 0.0,
        shared_bg_fits: 0,
        total_ms: 0.0,
        n_points: points.len(),
        points: Vec::new(),
        provenance: None,
    };
    if !points.is_empty() {
        let signals = check_points(base_model, &signal_cell_indices(base_model), points)?;
        let cache = SharedBackgroundCache::build(base_model, opts)?;
        result.shared_bg_fit_ms = cache.shared_bg_fit_ms();
        result.shared_bg_fits = cache.shared_bg_fits();
        result.points = evaluate_points(&cache, points, &signals, opts);
    }
    result.total_ms = start.elapsed().as_secs_f64() * 1e3;
    Ok(result)
}

/// [`run_signal_grid_typed`] with the error as text.
pub fn run_signal_grid(
    base_model: &Model,
    points: &[SignalPointSpec],
    opts: &SignalGridOptions,
) -> Result<SignalGridResult, String> {
    run_signal_grid_typed(base_model, points, opts).map_err(String::from)
}
