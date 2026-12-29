//! Tikhonov-regularized likelihood unfolding (`G3.01`).
//!
//! Implements Combine-compatible forward-folding multi-POI likelihood unfolding with:
//! - 0th-order ridge, 1st-order slope, and 2nd-order curvature (Tikhonov / SVD) regularization
//!   injected via exact reverse-mode differentiable [`FormulaConstraint`](crate::model::FormulaConstraint)s,
//!   including exact non-uniform bin-width finite-difference weights
//! - Marginalized truth-POI covariance & correlation matrices and **global correlation coefficients**
//!   $\rho_i = \sqrt{1 - [C_{ii}(C^{-1})_{ii}]^{-1}}$ and $\bar\rho_{\text{global}}$
//! - Parallel (`rayon`) regularization scans over $\delta$ ($\tau = 1/\delta^2$), returning optimal
//!   $\delta^*$ minimizing $\bar\rho_{\text{global}}$ AND full L-curve coordinates & Menger curvature corner
//! - Exact Asimov / injected-spectrum bias closure tests (`bias_test`)
//! - Column-normalized response (`P(reco|gen)`) & row-normalized purity (`P(gen|reco)`) matrix diagnostics

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
use serde_json::{json, Value};

use crate::fit::{fit, hessian_fg, FitResult, Rng};
use crate::formula::Expr;
use crate::model::{Model, YieldScale};
use crate::physics_model::{ensure_parameter, freeze_unused_params};

const REG_CONSTRAINT_PREFIX: &str = "__tikhonov_reg_";

/// Derivative order of the Tikhonov regularization penalty operator $\mathbf{A}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegOrder {
    /// 0th-order ridge penalty toward a reference $r_0$ (default $r_0 = 1.0$ for SM-normalized
    /// POIs, configurable via [`unfold_with_reference`]): $\sum_{i=0}^{K-1} w_i (r_i - r_0)^2$.
    Zeroth,
    /// 1st-order slope penalty: $\sum_{i=0}^{K-2} (r_{i+1} - r_i)^2 / \Delta x_{i+1/2}$.
    First,
    /// 2nd-order curvature (SVD / Tikhonov) penalty: $\sum_{i=1}^{K-2} w_i (r''(x_i))^2$
    /// (reduces identically to $\sum_{i=1}^{K-2} (r_{i-1} - 2 r_i + r_{i+1})^2$ for uniform bins).
    Second,
}

impl RegOrder {
    /// Parse a regularization order name (`"0"`, `"zeroth"`, `"ridge"`, `"1"`, `"first"`, `"slope"`,
    /// `"2"`, `"second"`, `"curvature"`, `"tikhonov"`, `"svd"`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "0th" | "zeroth" | "ridge" => Ok(RegOrder::Zeroth),
            "1" | "1st" | "first" | "slope" => Ok(RegOrder::First),
            "2" | "2nd" | "second" | "curvature" | "tikhonov" | "svd" => Ok(RegOrder::Second),
            other => Err(format!(
                "unknown regularization order '{other}' (expected zeroth/0, first/1, or second/2)"
            )),
        }
    }

    /// Minimum number of truth bins required to form at least one penalty row.
    pub fn min_bins(self) -> usize {
        match self {
            RegOrder::Zeroth => 1,
            RegOrder::First => 2,
            RegOrder::Second => 3,
        }
    }
}

/// Configuration for Tikhonov-regularized likelihood unfolding.
#[derive(Debug, Clone, PartialEq)]
pub struct UnfoldConfig {
    /// Ordered list of truth-bin POI names (either existing POIs in `model`, or truth signal
    /// process names / `r_<process>` names to be wired as POIs automatically).
    pub truth_pois: Vec<String>,
    /// Tikhonov regularization derivative order (`Zeroth`, `First`, `Second`).
    pub reg_order: RegOrder,
    /// Regularization Gaussian width $\delta$ ($\tau = 1 / \delta^2$, matching Combine `constr ... <delta>`).
    /// `None` (or `Some(f64::INFINITY)`) performs unregularized maximum-likelihood unfolding.
    pub delta: Option<f64>,
    /// Whether truth-bin POIs are allowed to float negative (recommended `true` to prevent boundary clipping).
    pub allow_negative: bool,
    /// Optional positive physical truth-bin widths $w_i$ (`len == truth_pois.len()`) for non-uniform
    /// finite-difference weighting. When `None`, unit bin widths are used.
    pub bin_widths: Option<Vec<f64>>,
}

impl UnfoldConfig {
    /// Convenience constructor for standard 2nd-order Tikhonov unfolding with unbounded truth POIs.
    pub fn new(truth_pois: Vec<String>, reg_order: RegOrder, delta: Option<f64>) -> Self {
        Self {
            truth_pois,
            reg_order,
            delta,
            allow_negative: true,
            bin_widths: None,
        }
    }
}

/// Complete result of a single regularized (or unregularized) unfolding fit.
#[derive(Debug, Clone)]
pub struct UnfoldResult {
    /// Truth-bin POI names in `UnfoldConfig::truth_pois` order.
    pub poi_names: Vec<String>,
    /// Best-fit unfolded values $\hat{\vec r}$.
    pub values: Vec<f64>,
    /// Combine-compatible 1-sigma inverse penalized-Hessian errors $\sigma_i = \sqrt{(H_{\text{pen}}^{-1})_{ii}}$.
    /// Note: these shrink with stronger regularization and exclude regularization bias; see also
    /// [`sandwich_errors`](Self::sandwich_errors).
    pub errors: Vec<f64>,
    /// Combine-compatible $K \times K$ truth-POI block of the inverse penalized Hessian $H_{\text{pen}}^{-1}$.
    pub covariance: DMatrix<f64>,
    /// Correlation matrix derived from `covariance` ($H_{\text{pen}}^{-1}$).
    pub correlation: DMatrix<f64>,
    /// Per-bin global correlation coefficients from `covariance` ($H_{\text{pen}}^{-1}$):
    /// $\rho_{i,\text{global}} = \sqrt{1 - [C_{ii}(C^{-1})_{ii}]^{-1}}$.
    pub global_correlations: Vec<f64>,
    /// Mean global correlation coefficient from `covariance` ($H_{\text{pen}}^{-1}$).
    pub mean_global_corr: f64,
    /// Maximum global correlation coefficient from `covariance` ($H_{\text{pen}}^{-1}$).
    pub max_global_corr: f64,
    /// Frequentist data-propagated sandwich covariance
    /// $C_{\text{sand}} = H_{\text{pen}}^{-1} H_{\text{data}} H_{\text{pen}}^{-1}$ (truth-POI block,
    /// matching TUnfold). Equals `covariance` when unregularized (`delta = None`).
    pub sandwich_covariance: DMatrix<f64>,
    /// 1-sigma frequentist sandwich errors $\sqrt{(C_{\text{sand}})_{ii}}$.
    pub sandwich_errors: Vec<f64>,
    /// Correlation matrix derived from `sandwich_covariance`.
    pub sandwich_correlation: DMatrix<f64>,
    /// Per-bin global correlation coefficients from `sandwich_covariance`.
    pub sandwich_global_correlations: Vec<f64>,
    /// Mean global correlation coefficient from `sandwich_covariance`.
    pub sandwich_mean_global_corr: f64,
    /// Maximum global correlation coefficient from `sandwich_covariance`.
    pub sandwich_max_global_corr: f64,
    /// Truth-to-reco migration/response matrix and condition number (when truth POIs map to processes).
    pub migration: Option<MigrationMatrix>,
    /// Total regularized NLL at the minimum (`data_nll + reg_nll`).
    pub total_nll: f64,
    /// Data + nuisance-constraint NLL excluding the Tikhonov penalty.
    pub data_nll: f64,
    /// Non-negative saturated Poisson + nuisance deviance $2\Delta\text{NLL}_{\text{data}} \ge 0$ (for L-curve x-axis).
    pub data_deviance: f64,
    /// Tikhonov regularization NLL contribution $\frac{1}{2\delta^2}\|\mathbf{A}\hat{\vec r}\|_2^2$.
    pub reg_nll: f64,
    /// Tikhonov regularization penalty in $-2\ln L$ units: $2 \cdot \text{reg\_nll} = \|\mathbf{A}\hat{\vec r}\|_2^2 / \delta^2$.
    pub reg_penalty: f64,
    /// Unweighted squared regularization operator norm $\|\mathbf{A}\hat{\vec r}\|_2^2$.
    pub reg_norm_sq: f64,
    /// Effective $\delta$ used (`None` if unregularized).
    pub delta: Option<f64>,
    /// Equivalent Tikhonov weight $\tau = 1/\delta^2$ (`0.0` if unregularized).
    pub tau: f64,
    /// Underlying full [`FitResult`].
    pub fit: FitResult,
}

impl UnfoldResult {
    /// Serialize the unfolding result into a structured JSON value.
    pub fn to_json(&self) -> Value {
        let k = self.poi_names.len();
        let mat_to_vec = |m: &DMatrix<f64>| -> Vec<Vec<f64>> {
            (0..m.nrows())
                .map(|r| (0..m.ncols()).map(|c| m[(r, c)]).collect())
                .collect()
        };
        let _ = k;
        let cov = mat_to_vec(&self.covariance);
        let corr = mat_to_vec(&self.correlation);
        let sand_cov = mat_to_vec(&self.sandwich_covariance);
        let sand_corr = mat_to_vec(&self.sandwich_correlation);
        let migration_json = self.migration.as_ref().map(|m| m.to_json());
        json!({
            "poi_names": self.poi_names,
            "values": self.values,
            "errors": self.errors,
            "covariance": cov,
            "correlation": corr,
            "global_correlations": self.global_correlations,
            "mean_global_corr": self.mean_global_corr,
            "max_global_corr": self.max_global_corr,
            "covariance_convention": "inverse_penalized_hessian (Combine constraint-term compatible; shrinks with regularization and excludes bias; see sandwich_covariance for frequentist data-propagated covariance E * H_data * E)",
            "sandwich_errors": self.sandwich_errors,
            "sandwich_covariance": sand_cov,
            "sandwich_correlation": sand_corr,
            "sandwich_global_correlations": self.sandwich_global_correlations,
            "sandwich_mean_global_corr": self.sandwich_mean_global_corr,
            "sandwich_max_global_corr": self.sandwich_max_global_corr,
            "migration_matrix": migration_json,
            "total_nll": self.total_nll,
            "data_nll": self.data_nll,
            "data_deviance": self.data_deviance,
            "reg_nll": self.reg_nll,
            "reg_penalty": self.reg_penalty,
            "reg_norm_sq": self.reg_norm_sq,
            "delta": self.delta,
            "tau": self.tau,
            "converged": self.fit.converged,
        })
    }
}

/// One point of a regularization strength scan over $\delta$ ($\tau = 1/\delta^2$).
#[derive(Debug, Clone)]
pub struct RegularizationPoint {
    pub delta: f64,
    pub tau: f64,
    pub data_nll: f64,
    pub data_deviance: f64,
    pub reg_nll: f64,
    pub reg_penalty: f64,
    pub reg_norm_sq: f64,
    /// L-curve horizontal coordinate $\ln(\max(D_{\text{data}}, 10^{-30}))$.
    pub l_curve_x: f64,
    /// L-curve vertical coordinate $\ln(\max(\|\mathbf{A}\hat{\vec r}\|_2^2, 10^{-30}))$.
    pub l_curve_y: f64,
    /// Mean global correlation from the frequentist sandwich covariance $C_{\text{sand}} = E H_{\text{data}} E$
    /// (avoids order-0 diagonal shrinkage degeneracy).
    pub mean_global_corr: f64,
    /// Maximum global correlation from `sandwich_covariance`.
    pub max_global_corr: f64,
    /// Per-bin global correlations from `sandwich_covariance`.
    pub global_correlations: Vec<f64>,
    /// Mean global correlation from the Combine-compatible inverse penalized Hessian $H_{\text{pen}}^{-1}$.
    pub penalized_mean_global_corr: f64,
    pub values: Vec<f64>,
    pub errors: Vec<f64>,
    /// 1-sigma frequentist sandwich errors $\sqrt{(C_{\text{sand}})_{ii}}$.
    pub sandwich_errors: Vec<f64>,
    pub converged: bool,
}

/// Complete regularization scan across $\delta$ values with optimal $\delta^*$ selection.
#[derive(Debug, Clone)]
pub struct RegularizationScan {
    /// Scan points sorted by ascending $\delta$ (descending $\tau$).
    pub points: Vec<RegularizationPoint>,
    /// Unregularized baseline fit ($\delta = \infty$, $\tau = 0$).
    pub unregularized: UnfoldResult,
    /// Optimal $\delta^*$ minimizing sandwich $\bar\rho_{\text{global}}$ over converged scan points.
    pub optimal_delta: f64,
    /// Index into `points` of `optimal_delta`.
    pub optimal_index: usize,
    /// Whether `optimal_index` is strictly interior to the scanned grid (`0 < optimal_index < points.len() - 1`).
    pub optimal_is_interior: bool,
    /// Minimum achieved sandwich $\bar\rho_{\text{global}}$ at `optimal_delta`.
    pub min_mean_global_corr: f64,
    /// Optimal $\delta$ identified by maximum strictly positive discrete Menger curvature along the L-curve
    /// (`None` if `< 3` converged points or no strictly positive interior corner exists).
    pub l_curve_corner_delta: Option<f64>,
    /// Index into `points` of `l_curve_corner_delta`.
    pub l_curve_corner_index: Option<usize>,
    /// Diagnostic warnings (e.g. boundary optimum or zero unregularized deviance).
    pub warnings: Vec<String>,
}

impl RegularizationScan {
    /// Serialize the scan into structured JSON.
    pub fn to_json(&self) -> Value {
        let pts: Vec<Value> = self
            .points
            .iter()
            .map(|p| {
                json!({
                    "delta": p.delta,
                    "tau": p.tau,
                    "data_nll": p.data_nll,
                    "data_deviance": p.data_deviance,
                    "reg_nll": p.reg_nll,
                    "reg_penalty": p.reg_penalty,
                    "reg_norm_sq": p.reg_norm_sq,
                    "l_curve_x": p.l_curve_x,
                    "l_curve_y": p.l_curve_y,
                    "mean_global_corr": p.mean_global_corr,
                    "max_global_corr": p.max_global_corr,
                    "global_correlations": p.global_correlations,
                    "penalized_mean_global_corr": p.penalized_mean_global_corr,
                    "values": p.values,
                    "errors": p.errors,
                    "sandwich_errors": p.sandwich_errors,
                    "converged": p.converged,
                })
            })
            .collect();
        json!({
            "optimal_delta": self.optimal_delta,
            "optimal_index": self.optimal_index,
            "optimal_is_interior": self.optimal_is_interior,
            "min_mean_global_corr": self.min_mean_global_corr,
            "l_curve_corner_delta": self.l_curve_corner_delta,
            "l_curve_corner_index": self.l_curve_corner_index,
            "warnings": self.warnings,
            "unregularized": self.unregularized.to_json(),
            "points": pts,
        })
    }
}

/// Result of an Asimov / injected-truth bias closure check (`bias_test`).
#[derive(Debug, Clone)]
pub struct BiasTestResult {
    pub poi_names: Vec<String>,
    pub injected: Vec<f64>,
    pub fitted: Vec<f64>,
    /// Unregularized 1-sigma errors used to normalize `pull` and `chi2_bias` (avoids inflation from
    /// regularization shrinkage of the penalized Hessian covariance).
    pub errors: Vec<f64>,
    /// Penalized-Hessian 1-sigma errors from the regularized fit.
    pub penalized_errors: Vec<f64>,
    /// Frequentist sandwich 1-sigma errors from the regularized fit.
    pub sandwich_errors: Vec<f64>,
    /// Per-bin bias `fitted[i] - injected[i]`.
    pub bias: Vec<f64>,
    /// Per-bin pull `(fitted[i] - injected[i]) / errors[i]` (normalized by unregularized errors).
    pub pull: Vec<f64>,
    pub max_abs_bias: f64,
    pub rms_bias: f64,
    pub max_abs_pull: f64,
    pub rms_pull: f64,
    /// Multivariate Mahalanobis bias $\chi^2 = (\hat{\vec r} - \vec r_{\text{inj}})^\top C_{\text{unreg}}^{-1} (\hat{\vec r} - \vec r_{\text{inj}})$.
    pub chi2_bias: f64,
    pub result: UnfoldResult,
}

impl BiasTestResult {
    /// Serialize the bias closure test into structured JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "poi_names": self.poi_names,
            "injected": self.injected,
            "fitted": self.fitted,
            "errors": self.errors,
            "penalized_errors": self.penalized_errors,
            "sandwich_errors": self.sandwich_errors,
            "error_normalization": "unregularized",
            "bias": self.bias,
            "pull": self.pull,
            "max_abs_bias": self.max_abs_bias,
            "rms_bias": self.rms_bias,
            "max_abs_pull": self.max_abs_pull,
            "rms_pull": self.rms_pull,
            "chi2_bias": self.chi2_bias,
            "delta": self.result.delta,
            "converged": self.result.fit.converged,
        })
    }
}

/// Frequentist toy-based unfolding bias, pull distribution, and 68% interval coverage study (`VAL-19`).
#[derive(Debug, Clone)]
pub struct ToyBiasTestResult {
    pub poi_names: Vec<String>,
    pub injected: Vec<f64>,
    pub n_toys: usize,
    pub n_converged: usize,
    pub delta: Option<f64>,
    /// Per-bin mean fitted value across converged toys.
    pub mean_fitted: Vec<f64>,
    /// Per-bin mean bias `mean_fitted[i] - injected[i]`.
    pub mean_bias: Vec<f64>,
    /// Per-bin empirical standard deviation of fitted values across toys.
    pub std_fitted: Vec<f64>,
    /// Per-bin mean of `(fitted[i] - injected[i]) / penalized_error[i]`.
    pub pull_mean_penalized: Vec<f64>,
    /// Per-bin std of `(fitted[i] - injected[i]) / penalized_error[i]`.
    pub pull_std_penalized: Vec<f64>,
    /// Per-bin 68% coverage fraction using penalized-Hessian errors (`|fitted - injected| <= error`).
    pub coverage_68_penalized: Vec<f64>,
    /// Per-bin mean of `(fitted[i] - injected[i]) / sandwich_error[i]`.
    pub pull_mean_sandwich: Vec<f64>,
    /// Per-bin std of `(fitted[i] - injected[i]) / sandwich_error[i]`.
    pub pull_std_sandwich: Vec<f64>,
    /// Per-bin 68% coverage fraction using sandwich errors (`|fitted - injected| <= sandwich_error`).
    pub coverage_68_sandwich: Vec<f64>,
}

impl ToyBiasTestResult {
    /// Serialize the toy bias & coverage study into structured JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "poi_names": self.poi_names,
            "injected": self.injected,
            "n_toys": self.n_toys,
            "n_converged": self.n_converged,
            "delta": self.delta,
            "mean_fitted": self.mean_fitted,
            "mean_bias": self.mean_bias,
            "std_fitted": self.std_fitted,
            "pull_mean_penalized": self.pull_mean_penalized,
            "pull_std_penalized": self.pull_std_penalized,
            "coverage_68_penalized": self.coverage_68_penalized,
            "pull_mean_sandwich": self.pull_mean_sandwich,
            "pull_std_sandwich": self.pull_std_sandwich,
            "coverage_68_sandwich": self.coverage_68_sandwich,
        })
    }
}

/// Truth-to-reco yield matrix, column-normalized response matrix $P(\text{reco}\mid\text{gen}, \text{reconstructed})$
/// (conditional on reconstruction, since datacards carry reconstructed yields rather than generator-level efficiencies),
/// and row-normalized purity matrix $P(\text{gen}\mid\text{reco})$ over the listed `truth_processes`.
#[derive(Debug, Clone)]
pub struct MigrationMatrix {
    pub reco_bins: Vec<String>,
    pub truth_processes: Vec<String>,
    /// Raw expected reconstructed yield matrix $M_{ij}$ (`n_reco x n_truth`).
    pub yields: DMatrix<f64>,
    /// Column-normalized response matrix $P(\text{reco } i \mid \text{gen } j, \text{reconstructed})$,
    /// conditional on reconstruction (columns sum to 1 over the card's reconstructed bins).
    pub response: DMatrix<f64>,
    /// Row-normalized purity matrix $P(\text{gen } j \mid \text{reco } i)$ over the listed `truth_processes`
    /// (rows sum to 1; backgrounds and out-of-fiducial signal are excluded).
    pub purity: DMatrix<f64>,
    /// Condition number $\sigma_{\max} / \sigma_{\min}$ of `yields`.
    pub condition_number: f64,
}

impl MigrationMatrix {
    /// Serialize the migration matrix diagnostics into structured JSON.
    pub fn to_json(&self) -> Value {
        let to_rows = |m: &DMatrix<f64>| -> Vec<Vec<f64>> {
            (0..m.nrows())
                .map(|r| (0..m.ncols()).map(|c| m[(r, c)]).collect())
                .collect()
        };
        json!({
            "reco_bins": self.reco_bins,
            "truth_processes": self.truth_processes,
            "yields": to_rows(&self.yields),
            "response": to_rows(&self.response),
            "purity": to_rows(&self.purity),
            "condition_number": if self.condition_number.is_finite() { json!(self.condition_number) } else { Value::Null },
            "normalization": "conditional_on_reconstruction",
        })
    }
}

/// Build an unfolding [`Model`] from `model` and `cfg`:
/// - Maps `cfg.truth_pois` to POIs (either reusing existing POIs or wiring matching signal processes)
/// - Configures negative or non-negative POI bounds according to `cfg.allow_negative`
/// - Removes any previously injected `__tikhonov_reg_*` constraints (idempotent) and injects
///   the exact Tikhonov [`FormulaConstraint`](crate::model::FormulaConstraint) rows for `cfg.reg_order` and `cfg.delta`.
///
/// For [`RegOrder::Zeroth`], regularizes toward the SM reference `1.0` (`REV-PHYS-09.1`). Use
/// [`build_unfolding_model_with_reference`] to specify a custom zeroth-order ridge target.
pub fn build_unfolding_model(model: &Model, cfg: &UnfoldConfig) -> Result<Model, String> {
    build_unfolding_model_with_reference(model, cfg, 1.0)
}

/// Variant of [`build_unfolding_model`] with a configurable zeroth-order ridge reference value
/// `zero_reference` (penalizing $\sqrt{w_i}(r_i - \text{zero\_reference})$ for [`RegOrder::Zeroth`]).
pub fn build_unfolding_model_with_reference(
    model: &Model,
    cfg: &UnfoldConfig,
    zero_reference: f64,
) -> Result<Model, String> {
    if !zero_reference.is_finite() {
        return Err(format!(
            "unfolding: zero_reference must be finite, got {zero_reference}"
        ));
    }
    let k = cfg.truth_pois.len();
    if k == 0 {
        return Err("unfolding: truth_pois must not be empty".into());
    }
    if let Some(widths) = &cfg.bin_widths {
        if widths.len() != k {
            return Err(format!(
                "unfolding: bin_widths has length {}, expected {} (matching truth_pois)",
                widths.len(),
                k
            ));
        }
        for (i, &w) in widths.iter().enumerate() {
            if !(w > 0.0 && w.is_finite()) {
                return Err(format!(
                    "unfolding: bin_widths[{i}] must be finite and > 0, got {w}"
                ));
            }
        }
    }

    let active_delta = match cfg.delta {
        None => None,
        Some(d) if d.is_infinite() && d.is_sign_positive() => None,
        Some(d) if d > 0.0 && d.is_finite() => Some(d),
        Some(d) => {
            return Err(format!(
                "unfolding: regularization delta must be > 0 (or +inf / None), got {d}"
            ));
        }
    };

    if active_delta.is_some() && k < cfg.reg_order.min_bins() {
        return Err(format!(
            "unfolding: {:?} regularization requires at least {} truth bins, got {k}",
            cfg.reg_order,
            cfg.reg_order.min_bins()
        ));
    }

    let mut out = model.clone();
    // Idempotency: strip any prior Tikhonov regularization constraints injected by this module
    out.structure_mut()
        .formula_constraints
        .retain(|fc| !fc.name.starts_with(REG_CONSTRAINT_PREFIX));

    let old_pois = out.pois.clone();
    let mut poi_indices = Vec::with_capacity(k);

    for poi_name in &cfg.truth_pois {
        if let Some(existing) = out.names.iter().position(|n| n == poi_name) {
            // Adjust lower bound cleanly for allow_negative
            let (lo, hi) = out.bounds[existing];
            if cfg.allow_negative && lo >= 0.0 {
                out.bounds[existing] = (f64::NEG_INFINITY, hi);
            } else if !cfg.allow_negative && lo < 0.0 {
                out.bounds[existing] = (0.0, hi);
                out.initial[existing] = out.initial[existing].max(0.0);
            }
            out.constant.retain(|&c| c != existing);
            poi_indices.push(existing);
        } else {
            // Try wiring a truth signal process named `poi_name` or `poi_name.strip_prefix("r_")`
            let proc_target = if out.cells.iter().any(|(_, p)| p == poi_name) {
                poi_name.as_str()
            } else if let Some(stripped) = poi_name.strip_prefix("r_") {
                if out.cells.iter().any(|(_, p)| p == stripped) {
                    stripped
                } else {
                    return Err(format!(
                        "unfolding: truth POI '{poi_name}' not found as parameter or process in model"
                    ));
                }
            } else {
                return Err(format!(
                    "unfolding: truth POI '{poi_name}' not found as parameter or process in model"
                ));
            };
            let bounds = if cfg.allow_negative {
                (f64::NEG_INFINITY, f64::INFINITY)
            } else {
                (0.0, f64::INFINITY)
            };
            let (idx, _) = ensure_parameter(&mut out, poi_name, 1.0, bounds, false, true)?;
            for c in 0..out.cells.len() {
                if out.cells[c].1 == proc_target {
                    out.structure_mut().cell_yield_scale[c] = YieldScale::Param(idx);
                }
            }
            poi_indices.push(idx);
        }
    }

    out.redefine_pois(poi_indices.clone())?;
    // `VAL-01`: freeze EVERY former POI not retained in `poi_indices` at its nominal value so any
    // out-of-acceptance signal process still scaled by the old POI (`r`) does not leave an
    // unconstrained degenerate parameter in the fit.
    for &k in &old_pois {
        if !poi_indices.contains(&k) && !out.constant.contains(&k) {
            out.constant.push(k);
        }
    }
    freeze_unused_params(&mut out, &old_pois);

    // Inject Tikhonov FormulaConstraint rows when delta is finite
    if let Some(delta) = active_delta {
        let rows = build_regularization_rows(
            &poi_indices,
            cfg.reg_order,
            cfg.bin_widths.as_deref(),
            zero_reference,
        );
        for (row_idx, (expr, args)) in rows.into_iter().enumerate() {
            out.add_formula_constraint(
                format!("{REG_CONSTRAINT_PREFIX}{row_idx}"),
                expr,
                args,
                delta,
            )?;
        }
    }

    Ok(out)
}

/// Build the `(Expr, args)` rows of the regularization operator $\mathbf{A}(\vec r - \vec r_0)$.
fn build_regularization_rows(
    poi_indices: &[usize],
    order: RegOrder,
    bin_widths: Option<&[f64]>,
    zero_reference: f64,
) -> Vec<(Expr, Vec<usize>)> {
    let k = poi_indices.len();
    let w: Vec<f64> = match bin_widths {
        Some(bw) => bw.to_vec(),
        None => vec![1.0; k],
    };
    let mut rows = Vec::new();
    match order {
        RegOrder::Zeroth => {
            // `REV-PHYS-09.1`: regularize toward `zero_reference` (default `1.0` for SM-normalized
            // POIs) instead of biasing downward toward `0.0`.
            for i in 0..k {
                let sw = w[i].sqrt();
                let shifted = if zero_reference == 0.0 {
                    Expr::Arg(0)
                } else {
                    Expr::Binary(
                        '-',
                        Box::new(Expr::Arg(0)),
                        Box::new(Expr::Number(zero_reference)),
                    )
                };
                let expr = if (sw - 1.0).abs() < 1e-15 {
                    shifted
                } else {
                    Expr::Binary('*', Box::new(Expr::Number(sw)), Box::new(shifted))
                };
                rows.push((expr, vec![poi_indices[i]]));
            }
        }
        RegOrder::First => {
            for i in 0..k.saturating_sub(1) {
                let dx = 0.5 * (w[i] + w[i + 1]);
                let scale = 1.0 / dx.sqrt();
                let diff = Expr::Binary('-', Box::new(Expr::Arg(1)), Box::new(Expr::Arg(0)));
                let expr = if (scale - 1.0).abs() < 1e-15 {
                    diff
                } else {
                    Expr::Binary('*', Box::new(Expr::Number(scale)), Box::new(diff))
                };
                rows.push((expr, vec![poi_indices[i], poi_indices[i + 1]]));
            }
        }
        RegOrder::Second => {
            for i in 1..k.saturating_sub(1) {
                // Exact 3-point finite-difference second derivative on non-uniform bin centers:
                // r''(x_i) = (1/h_avg) * ((r_{i+1} - r_i)/h_+ - (r_i - r_{i-1})/h_-)
                // multiplied by sqrt(w_i) for L2 integral int (r'')^2 dx.
                // Reduces identically to `r_{i-1} - 2*r_i + r_{i+1}` when all w_i == 1!
                let h_minus = 0.5 * (w[i - 1] + w[i]);
                let h_plus = 0.5 * (w[i] + w[i + 1]);
                let h_avg = 0.5 * (h_minus + h_plus);
                let pref = w[i].sqrt() / h_avg;
                let c_prev = pref / h_minus;
                let c_curr = -pref * (1.0 / h_minus + 1.0 / h_plus);
                let c_next = pref / h_plus;

                let t0 = Expr::Binary('*', Box::new(Expr::Number(c_prev)), Box::new(Expr::Arg(0)));
                let t1 = Expr::Binary('*', Box::new(Expr::Number(c_curr)), Box::new(Expr::Arg(1)));
                let t2 = Expr::Binary('*', Box::new(Expr::Number(c_next)), Box::new(Expr::Arg(2)));
                let expr = Expr::Binary(
                    '+',
                    Box::new(Expr::Binary('+', Box::new(t0), Box::new(t1))),
                    Box::new(t2),
                );
                rows.push((
                    expr,
                    vec![poi_indices[i - 1], poi_indices[i], poi_indices[i + 1]],
                ));
            }
        }
    }
    rows
}

/// Compute global correlation coefficients from a $K \times K$ covariance matrix $C$:
/// $\rho_i = \sqrt{1 - [C_{ii}(C^{-1})_{ii}]^{-1}}$.
pub fn global_correlations_from_cov(cov: &DMatrix<f64>) -> (Vec<f64>, f64, f64) {
    let k = cov.nrows();
    if k == 0 {
        return (Vec::new(), 0.0, 0.0);
    }
    if k == 1 {
        return (vec![0.0], 0.0, 0.0);
    }
    let Some(inv) = cov.clone().try_inverse() else {
        return (vec![f64::NAN; k], f64::NAN, f64::NAN);
    };
    let mut rhos = Vec::with_capacity(k);
    for i in 0..k {
        let prod = cov[(i, i)] * inv[(i, i)];
        if !prod.is_finite() || prod <= 0.0 {
            rhos.push(f64::NAN);
        } else {
            let arg = (1.0 - 1.0 / prod).clamp(0.0, 1.0);
            rhos.push(arg.sqrt());
        }
    }
    let mean = rhos.iter().sum::<f64>() / k as f64;
    let max = rhos.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (rhos, mean, max)
}

/// Compute non-negative saturated Poisson + nuisance deviance $2\Delta\text{NLL}_{\text{data}} \ge 0$
/// at `params` (excluding Tikhonov regularization constraints).
fn data_saturated_deviance(model: &Model, params: &[f64]) -> f64 {
    let (counts, bb_x) = model.expected(params);
    let mut dev = 0.0;
    for j in 0..model.bins.len() {
        if model.channel_mask[j] {
            continue;
        }
        let n = model.n_obs[j];
        let mu = counts[j].max(1e-300);
        if n > 0.0 {
            dev += 2.0 * (mu - n + n * (n / mu).ln());
        } else {
            dev += 2.0 * mu;
        }
        if model.bb[j] {
            dev += (bb_x[j] - model.bb_gobs[j]).powi(2);
        }
    }
    for c in &model.constraints {
        if model.ignored_constraints.contains(&c.index) {
            continue;
        }
        let (cnll, _) = c.nll_and_grad(params[c.index], model.gobs[c.index]);
        dev += 2.0 * cnll;
    }
    for &k in &model.poisson {
        if model.ignored_constraints.contains(&k) {
            continue;
        }
        let v = params[k].max(1e-300);
        let g = model.gobs[k];
        if g > 0.0 {
            dev += 2.0 * (v - g + g * (g / v).ln());
        } else {
            dev += 2.0 * v;
        }
    }
    for fc in &model.formula_constraints {
        if fc.name.starts_with(REG_CONSTRAINT_PREFIX) {
            continue;
        }
        let args: Vec<f64> = fc.args.iter().map(|&k| params[k]).collect();
        let val = fc.expr.eval_value(&args);
        dev += (val / fc.sigma).powi(2);
    }
    dev.max(0.0)
}

fn correlation_from_cov(cov: &DMatrix<f64>) -> DMatrix<f64> {
    let k = cov.nrows();
    DMatrix::from_fn(k, k, |r, c| {
        let denom = (cov[(r, r)].max(0.0) * cov[(c, c)].max(0.0)).sqrt();
        if denom > 0.0 {
            (cov[(r, c)] / denom).clamp(-1.0, 1.0)
        } else if r == c {
            1.0
        } else {
            0.0
        }
    })
}

/// Resolve each truth POI name to its corresponding signal process name in `model`, if all map cleanly.
fn resolve_truth_processes(model: &Model, truth_pois: &[String]) -> Option<Vec<String>> {
    let mut procs = Vec::with_capacity(truth_pois.len());
    for poi_name in truth_pois {
        if model.cells.iter().any(|(_, p)| p == poi_name) {
            procs.push(poi_name.clone());
        } else if let Some(stripped) = poi_name.strip_prefix("r_") {
            if model.cells.iter().any(|(_, p)| p == stripped) {
                procs.push(stripped.to_string());
            } else {
                return None;
            }
        } else {
            return None;
        }
    }
    Some(procs)
}

/// Compute the frequentist data-propagated sandwich covariance
/// $C_{\text{sand}} = H_{\text{pen}}^{-1} H_{\text{data}} H_{\text{pen}}^{-1}$ (truth-POI block)
/// by evaluating the unregularized data+nuisance Hessian $H_{\text{data}}$ at the penalized minimum.
fn compute_sandwich_covariance(
    unfold_model: &Model,
    fit_res: &FitResult,
    poi_fit_pos: &[usize],
) -> DMatrix<f64> {
    let k = poi_fit_pos.len();
    let mut data_model = unfold_model.clone();
    data_model
        .structure_mut()
        .formula_constraints
        .retain(|fc| !fc.name.starts_with(REG_CONSTRAINT_PREFIX));

    let Some(free_indices): Option<Vec<usize>> =
        fit_res.names.iter().map(|n| data_model.index(n)).collect()
    else {
        return DMatrix::zeros(k, k);
    };
    let base_point = fit_res.point.clone();
    let free_x: Vec<f64> = free_indices.iter().map(|&idx| base_point[idx]).collect();
    let free_bounds: Vec<(f64, f64)> = free_indices
        .iter()
        .map(|&idx| data_model.bounds[idx])
        .collect();

    let fg = |xf: &[f64]| -> (f64, Vec<f64>) {
        let mut full = base_point.clone();
        for (pos, &idx) in free_indices.iter().enumerate() {
            full[idx] = xf[pos];
        }
        let (v, g) = data_model.nll_and_grad(&full);
        let gf: Vec<f64> = free_indices.iter().map(|&idx| g[idx]).collect();
        (v, gf)
    };
    let h_data = hessian_fg(&fg, &free_x, 1e-5, Some(&free_bounds));
    let e_mat = &fit_res.covariance;
    let full_sand = e_mat * &h_data * e_mat;
    DMatrix::from_fn(k, k, |r, c| {
        0.5 * (full_sand[(poi_fit_pos[r], poi_fit_pos[c])]
            + full_sand[(poi_fit_pos[c], poi_fit_pos[r])])
    })
}

/// Run a single Tikhonov-regularized (or unregularized) unfolding fit (defaulting [`RegOrder::Zeroth`]
/// ridge regularization to the SM reference `1.0`).
pub fn unfold(
    model: &Model,
    cfg: &UnfoldConfig,
    log: &dyn Fn(&str),
) -> Result<UnfoldResult, String> {
    unfold_with_reference(model, cfg, 1.0, log)
}

/// Run a single Tikhonov-regularized unfolding fit with an explicit zeroth-order ridge reference
/// `zero_reference` (ignored for [`RegOrder::First`] and [`RegOrder::Second`]).
pub fn unfold_with_reference(
    model: &Model,
    cfg: &UnfoldConfig,
    zero_reference: f64,
    log: &dyn Fn(&str),
) -> Result<UnfoldResult, String> {
    let unfold_model = build_unfolding_model_with_reference(model, cfg, zero_reference)?;
    let fit_res = fit(&unfold_model, &[], None, log)?;

    let k = cfg.truth_pois.len();
    let mut poi_fit_pos = Vec::with_capacity(k);
    for name in &cfg.truth_pois {
        let pos = fit_res
            .names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| format!("unfolding: truth POI '{name}' was not floated in fit"))?;
        poi_fit_pos.push(pos);
    }

    let values: Vec<f64> = poi_fit_pos.iter().map(|&p| fit_res.values[p]).collect();
    let errors: Vec<f64> = poi_fit_pos.iter().map(|&p| fit_res.errors[p]).collect();
    let covariance = DMatrix::from_fn(k, k, |r, c| {
        fit_res.covariance[(poi_fit_pos[r], poi_fit_pos[c])]
    });
    if covariance.iter().any(|v| !v.is_finite()) || errors.iter().any(|e| !e.is_finite()) {
        return Err(format!(
            "unfolding: POI covariance is non-finite (singular or ill-conditioned Hessian; fit status: {})",
            fit_res.message
        ));
    }
    let correlation = correlation_from_cov(&covariance);
    let (global_correlations, mean_global_corr, max_global_corr) =
        global_correlations_from_cov(&covariance);

    let active_delta = cfg.delta.filter(|d| d.is_finite());
    let sandwich_covariance = if active_delta.is_some() {
        compute_sandwich_covariance(&unfold_model, &fit_res, &poi_fit_pos)
    } else {
        covariance.clone()
    };
    let sandwich_errors: Vec<f64> = (0..k)
        .map(|i| sandwich_covariance[(i, i)].max(0.0).sqrt())
        .collect();
    let sandwich_correlation = correlation_from_cov(&sandwich_covariance);
    let (sandwich_global_correlations, sandwich_mean_global_corr, sandwich_max_global_corr) =
        global_correlations_from_cov(&sandwich_covariance);

    let migration = resolve_truth_processes(model, &cfg.truth_pois)
        .and_then(|procs| migration_matrix(model, &procs, None).ok());

    // Evaluate Tikhonov regularization norm and penalty at the fitted point
    let poi_indices: Vec<usize> = cfg
        .truth_pois
        .iter()
        .map(|n| {
            unfold_model
                .index(n)
                .ok_or_else(|| format!("unfolding: unknown truth POI '{n}'"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let reg_rows = build_regularization_rows(
        &poi_indices,
        cfg.reg_order,
        cfg.bin_widths.as_deref(),
        zero_reference,
    );
    let mut reg_norm_sq = 0.0;
    for (expr, args) in &reg_rows {
        let vals: Vec<f64> = args.iter().map(|&idx| fit_res.point[idx]).collect();
        let v = expr.eval_value(&vals);
        reg_norm_sq += v * v;
    }

    let (tau, reg_nll, reg_penalty) = match active_delta {
        Some(d) => {
            let t = 1.0 / (d * d);
            let pen = reg_norm_sq * t;
            (t, 0.5 * pen, pen)
        }
        None => (0.0, 0.0, 0.0),
    };

    let total_nll = fit_res.nll;
    let data_nll = total_nll - reg_nll;
    let data_deviance = data_saturated_deviance(&unfold_model, &fit_res.point);

    Ok(UnfoldResult {
        poi_names: cfg.truth_pois.clone(),
        values,
        errors,
        covariance,
        correlation,
        global_correlations,
        mean_global_corr,
        max_global_corr,
        sandwich_covariance,
        sandwich_errors,
        sandwich_correlation,
        sandwich_global_correlations,
        sandwich_mean_global_corr,
        sandwich_max_global_corr,
        migration,
        total_nll,
        data_nll,
        data_deviance,
        reg_nll,
        reg_penalty,
        reg_norm_sq,
        delta: active_delta,
        tau,
        fit: fit_res,
    })
}

/// Scan Tikhonov regularization strength across `deltas` in parallel via `rayon`, finding
/// the optimal $\delta^*$ minimizing sandwich $\bar\rho_{\text{global}}$ and computing L-curve coordinates
/// and corner curvature.
pub fn scan_regularization(
    model: &Model,
    cfg: &UnfoldConfig,
    deltas: &[f64],
    log: &dyn Fn(&str),
) -> Result<RegularizationScan, String> {
    if deltas.is_empty() {
        return Err("scan_regularization: deltas slice must not be empty".into());
    }
    let mut sorted_deltas = deltas.to_vec();
    for &d in &sorted_deltas {
        if !(d > 0.0 && d.is_finite()) {
            return Err(format!(
                "scan_regularization: all delta values must be finite and > 0, got {d}"
            ));
        }
    }
    sorted_deltas.sort_by(|a, b| a.total_cmp(b));

    // Unregularized baseline
    let mut unreg_cfg = cfg.clone();
    unreg_cfg.delta = None;
    let unregularized = unfold(model, &unreg_cfg, &crate::quiet)?;

    // Parallel scan across all deltas
    let results: Vec<Result<UnfoldResult, String>> = sorted_deltas
        .par_iter()
        .map(|&d| {
            let mut c = cfg.clone();
            c.delta = Some(d);
            unfold(model, &c, &crate::quiet)
        })
        .collect();

    let mut points = Vec::with_capacity(sorted_deltas.len());
    for (d, r) in sorted_deltas.into_iter().zip(results) {
        let u = r?;
        let l_curve_x = u.data_deviance.max(1e-30).ln();
        let l_curve_y = u.reg_norm_sq.max(1e-30).ln();
        points.push(RegularizationPoint {
            delta: d,
            tau: u.tau,
            data_nll: u.data_nll,
            data_deviance: u.data_deviance,
            reg_nll: u.reg_nll,
            reg_penalty: u.reg_penalty,
            reg_norm_sq: u.reg_norm_sq,
            l_curve_x,
            l_curve_y,
            mean_global_corr: u.sandwich_mean_global_corr,
            max_global_corr: u.sandwich_max_global_corr,
            global_correlations: u.sandwich_global_correlations,
            penalized_mean_global_corr: u.mean_global_corr,
            values: u.values,
            errors: u.errors,
            sandwich_errors: u.sandwich_errors,
            converged: u.fit.converged,
        });
    }

    // Optimal delta minimizing sandwich mean_global_corr (preferring converged finite points)
    let mut optimal_index = 0usize;
    let mut best_gcc = f64::INFINITY;
    for (idx, p) in points.iter().enumerate() {
        if p.converged && p.mean_global_corr.is_finite() && p.mean_global_corr < best_gcc {
            best_gcc = p.mean_global_corr;
            optimal_index = idx;
        }
    }
    if !best_gcc.is_finite() {
        for (idx, p) in points.iter().enumerate() {
            if p.mean_global_corr.is_finite() && p.mean_global_corr < best_gcc {
                best_gcc = p.mean_global_corr;
                optimal_index = idx;
            }
        }
    }
    let optimal_delta = points[optimal_index].delta;
    let min_mean_global_corr = points[optimal_index].mean_global_corr;
    let optimal_is_interior =
        points.len() >= 3 && optimal_index > 0 && optimal_index + 1 < points.len();

    let mut warnings = Vec::new();
    if points.len() >= 3 && !optimal_is_interior {
        let edge = if optimal_index == 0 { "lower" } else { "upper" };
        let w = format!(
            "no interior minimum in sandwich mean_global_corr: optimal delta = {} sits on the {edge} grid boundary",
            crate::pyfmt::g(optimal_delta, 4)
        );
        log(&format!("warning: {w}"));
        warnings.push(w);
    }
    if unregularized.data_deviance < 1e-6 {
        let w = format!(
            "unregularized data deviance is ~0 ({:.3e}, e.g. reco bins <= truth bins); L-curve may lack a positive curvature corner",
            unregularized.data_deviance
        );
        log(&format!("warning: {w}"));
        warnings.push(w);
    }

    // L-curve corner via strictly positive discrete Menger curvature along increasing tau
    let (l_curve_corner_index, l_curve_corner_delta) = find_l_curve_corner(&points);

    log(&format!(
        "regularization scan ({} points): optimal delta = {} (tau = {}, sandwich mean_rho_global = {:.4}, unreg = {:.4}{})",
        points.len(),
        crate::pyfmt::g(optimal_delta, 4),
        crate::pyfmt::g(1.0 / (optimal_delta * optimal_delta), 4),
        min_mean_global_corr,
        unregularized.mean_global_corr,
        if points.len() >= 3 && !optimal_is_interior {
            "; no interior minimum"
        } else {
            ""
        }
    ));

    Ok(RegularizationScan {
        points,
        unregularized,
        optimal_delta,
        optimal_index,
        optimal_is_interior,
        min_mean_global_corr,
        l_curve_corner_delta,
        l_curve_corner_index,
        warnings,
    })
}

/// Find the discrete L-curve corner (maximum strictly positive signed Menger curvature along
/// increasing $\tau$). Returns `(None, None)` when fewer than 3 converged points exist or when no
/// interior point exhibits strictly positive curvature (`VAL-03`).
fn find_l_curve_corner(points: &[RegularizationPoint]) -> (Option<usize>, Option<f64>) {
    // Traverse in decreasing delta (= increasing tau) order over converged finite points
    let valid: Vec<usize> = (0..points.len())
        .rev()
        .filter(|&i| {
            points[i].converged
                && points[i].l_curve_x.is_finite()
                && points[i].l_curve_y.is_finite()
        })
        .collect();
    if valid.len() < 3 {
        return (None, None);
    }
    let mut best_curv = 0.0_f64;
    let mut best_idx: Option<usize> = None;
    for w in valid.windows(3) {
        let (p1, p2, p3) = (&points[w[0]], &points[w[1]], &points[w[2]]);
        let dx1 = p2.l_curve_x - p1.l_curve_x;
        let dy1 = p2.l_curve_y - p1.l_curve_y;
        let dx2 = p3.l_curve_x - p2.l_curve_x;
        let dy2 = p3.l_curve_y - p2.l_curve_y;
        let dx3 = p3.l_curve_x - p1.l_curve_x;
        let dy3 = p3.l_curve_y - p1.l_curve_y;
        let denom =
            ((dx1 * dx1 + dy1 * dy1) * (dx2 * dx2 + dy2 * dy2) * (dx3 * dx3 + dy3 * dy3)).sqrt();
        if denom > 1e-24 {
            let signed_curv = 2.0 * (dx1 * dy2 - dy1 * dx2) / denom;
            if signed_curv > best_curv {
                best_curv = signed_curv;
                best_idx = Some(w[1]);
            }
        }
    }
    (best_idx, best_idx.map(|i| points[i].delta))
}

/// Build an Asimov model at `injected_truth` (exact noise-free expectation with `bb_gobs = 0`).
fn build_asimov_unfolding_model(
    model: &Model,
    cfg: &UnfoldConfig,
    injected_truth: &[f64],
) -> Result<(Model, Vec<f64>), String> {
    if injected_truth.len() != cfg.truth_pois.len() {
        return Err(format!(
            "bias_test: injected_truth length {} != truth_pois length {}",
            injected_truth.len(),
            cfg.truth_pois.len()
        ));
    }

    let mut gen_cfg = cfg.clone();
    gen_cfg.delta = None;
    let gen_model = build_unfolding_model(model, &gen_cfg)?;

    let mut truth_params = gen_model.initial.clone();
    truth_params[..gen_model.n_lnn].copy_from_slice(&gen_model.gobs[..gen_model.n_lnn]);
    for (name, &val) in cfg.truth_pois.iter().zip(injected_truth) {
        let idx = gen_model
            .index(name)
            .ok_or_else(|| format!("unfolding: unknown truth POI '{name}'"))?;
        truth_params[idx] = val;
    }

    // Generate purely synthetic Asimov data at `x = 0` (`bb_gobs = 0`) without invoking
    // `Model::expected` / `bb_profile`, which would read observed `n_obs` (`REV-STAT-07.2`).
    let cell_y = gen_model.cell_yields(&truth_params);
    let mut asimov_obs = vec![0.0; gen_model.bins.len()];
    for (c_idx, &y) in cell_y.iter().enumerate() {
        asimov_obs[gen_model.cell_bin[c_idx]] += y;
    }
    for obs in &mut asimov_obs {
        if *obs < 0.0 {
            *obs = 0.0;
        }
    }
    let asimov_bb_gobs = vec![0.0; gen_model.bins.len()];
    let asimov_model = gen_model.with_data(
        Some(asimov_obs.clone()),
        Some(gen_model.gobs.clone()),
        Some(asimov_bb_gobs),
    );
    Ok((asimov_model, asimov_obs))
}

/// Perform an Asimov / injected-spectrum bias closure test for `cfg`:
/// generates an exact noise-free Asimov dataset with truth POIs set to `injected_truth`,
/// unfolds it under `cfg` (with its regularization strength `cfg.delta`), and reports per-bin
/// biases, pulls (normalized by unregularized errors so regularization shrinkage does not inflate
/// pulls), and multivariate Mahalanobis $\chi^2_{\text{bias}}$.
pub fn bias_test(
    model: &Model,
    cfg: &UnfoldConfig,
    injected_truth: &[f64],
    log: &dyn Fn(&str),
) -> Result<BiasTestResult, String> {
    let (asimov_model, _) = build_asimov_unfolding_model(model, cfg, injected_truth)?;
    let result = unfold(&asimov_model, cfg, log)?;

    // Unregularized reference covariance/errors on the exact same Asimov dataset (`VAL-06`)
    let (ref_errors, ref_cov) = if result.delta.is_some() {
        let mut unreg_cfg = cfg.clone();
        unreg_cfg.delta = None;
        match unfold(&asimov_model, &unreg_cfg, &crate::quiet) {
            Ok(unreg) => (unreg.errors, unreg.covariance),
            Err(_) => (
                result.sandwich_errors.clone(),
                result.sandwich_covariance.clone(),
            ),
        }
    } else {
        (result.errors.clone(), result.covariance.clone())
    };

    let k = injected_truth.len();
    let bias: Vec<f64> = (0..k)
        .map(|i| result.values[i] - injected_truth[i])
        .collect();
    let pull: Vec<f64> = (0..k)
        .map(|i| {
            if ref_errors[i] > 0.0 && ref_errors[i].is_finite() {
                bias[i] / ref_errors[i]
            } else {
                f64::NAN
            }
        })
        .collect();
    let max_abs_bias = bias.iter().map(|b| b.abs()).fold(0.0, f64::max);
    let rms_bias = (bias.iter().map(|b| b * b).sum::<f64>() / k as f64).sqrt();
    let max_abs_pull = pull
        .iter()
        .filter(|p| p.is_finite())
        .map(|p| p.abs())
        .fold(0.0, f64::max);
    let rms_pull = (pull
        .iter()
        .filter(|p| p.is_finite())
        .map(|p| p * p)
        .sum::<f64>()
        / k as f64)
        .sqrt();

    let chi2_bias = match ref_cov.try_inverse() {
        Some(inv) => {
            let bvec = DVector::from_column_slice(&bias);
            bvec.dot(&(&inv * &bvec))
        }
        None => f64::NAN,
    };

    Ok(BiasTestResult {
        poi_names: cfg.truth_pois.clone(),
        injected: injected_truth.to_vec(),
        fitted: result.values.clone(),
        errors: ref_errors,
        penalized_errors: result.errors.clone(),
        sandwich_errors: result.sandwich_errors.clone(),
        bias,
        pull,
        max_abs_bias,
        rms_bias,
        max_abs_pull,
        rms_pull,
        chi2_bias,
        result,
    })
}

/// Run a frequentist toy-based unfolding bias, pull distribution, and 68% coverage study (`VAL-19`).
///
/// Generates `n_toys` Poisson pseudo-datasets around the expected bin yields at `injected_truth`
/// (with auxiliary global observables fluctuated from their constraint distributions), unfolds each
/// toy in parallel under `cfg`, and aggregates empirical mean bias, spread, pull mean/std, and 68%
/// interval coverage for both penalized-Hessian and sandwich uncertainties.
pub fn toy_bias_test(
    model: &Model,
    cfg: &UnfoldConfig,
    injected_truth: &[f64],
    n_toys: usize,
    seed: u64,
    log: &dyn Fn(&str),
) -> Result<ToyBiasTestResult, String> {
    if n_toys == 0 {
        return Err("toy_bias_test: n_toys must be >= 1".into());
    }
    let (asimov_model, asimov_obs) = build_asimov_unfolding_model(model, cfg, injected_truth)?;
    let k = injected_truth.len();

    // Generate deterministic per-toy seeds so parallel execution is reproducible.
    let toy_datasets: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = (0..n_toys)
        .map(|t| {
            let mut rng =
                Rng::new(seed.wrapping_add((t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let obs: Vec<f64> = asimov_obs
                .iter()
                .map(|&mu| if mu > 0.0 { rng.poisson(mu) } else { 0.0 })
                .collect();
            let mut gobs = asimov_model.gobs.clone();
            for c in &asimov_model.constraints {
                if asimov_model.ignored_constraints.contains(&c.index) {
                    continue;
                }
                gobs[c.index] = c.sample_gobs(c.mean, &mut rng);
            }
            for &p_idx in &asimov_model.poisson {
                if asimov_model.ignored_constraints.contains(&p_idx) {
                    continue;
                }
                let mean = asimov_model.gobs[p_idx];
                gobs[p_idx] = if mean > 0.0 { rng.poisson(mean) } else { 0.0 };
            }
            let bb_gobs: Vec<f64> = asimov_model
                .bb
                .iter()
                .map(|&has_bb| if has_bb { rng.normal(0.0, 1.0) } else { 0.0 })
                .collect();
            (obs, gobs, bb_gobs)
        })
        .collect();

    type ToySample = (Vec<f64>, Vec<f64>, Vec<f64>);
    let toy_results: Vec<Option<ToySample>> = toy_datasets
        .into_par_iter()
        .map(|(obs, gobs, bb_gobs)| {
            let toy_model = asimov_model.with_data(Some(obs), Some(gobs), Some(bb_gobs));
            match unfold(&toy_model, cfg, &crate::quiet) {
                Ok(u) if u.fit.converged => Some((u.values, u.errors, u.sandwich_errors)),
                _ => None,
            }
        })
        .collect();

    let mut fitted_samples: Vec<Vec<f64>> = vec![Vec::new(); k];
    let mut pull_pen_samples: Vec<Vec<f64>> = vec![Vec::new(); k];
    let mut pull_sand_samples: Vec<Vec<f64>> = vec![Vec::new(); k];
    let mut cov_pen_hits = vec![0usize; k];
    let mut cov_sand_hits = vec![0usize; k];
    let mut n_converged = 0usize;

    for res in toy_results.into_iter().flatten() {
        let (vals, pen_errs, sand_errs) = res;
        n_converged += 1;
        for i in 0..k {
            let diff = vals[i] - injected_truth[i];
            fitted_samples[i].push(vals[i]);
            if pen_errs[i] > 0.0 && pen_errs[i].is_finite() {
                pull_pen_samples[i].push(diff / pen_errs[i]);
                if diff.abs() <= pen_errs[i] {
                    cov_pen_hits[i] += 1;
                }
            }
            if sand_errs[i] > 0.0 && sand_errs[i].is_finite() {
                pull_sand_samples[i].push(diff / sand_errs[i]);
                if diff.abs() <= sand_errs[i] {
                    cov_sand_hits[i] += 1;
                }
            }
        }
    }

    if n_converged == 0 {
        return Err(format!(
            "toy_bias_test: 0 of {n_toys} toy unfolding fits converged"
        ));
    }

    let mean_and_std = |xs: &[f64]| -> (f64, f64) {
        if xs.is_empty() {
            return (f64::NAN, f64::NAN);
        }
        let m = xs.iter().sum::<f64>() / xs.len() as f64;
        let var = if xs.len() > 1 {
            xs.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / (xs.len() - 1) as f64
        } else {
            0.0
        };
        (m, var.sqrt())
    };

    let mut mean_fitted = Vec::with_capacity(k);
    let mut mean_bias = Vec::with_capacity(k);
    let mut std_fitted = Vec::with_capacity(k);
    let mut pull_mean_penalized = Vec::with_capacity(k);
    let mut pull_std_penalized = Vec::with_capacity(k);
    let mut coverage_68_penalized = Vec::with_capacity(k);
    let mut pull_mean_sandwich = Vec::with_capacity(k);
    let mut pull_std_sandwich = Vec::with_capacity(k);
    let mut coverage_68_sandwich = Vec::with_capacity(k);

    let denom = n_converged as f64;
    for i in 0..k {
        let (mf, sf) = mean_and_std(&fitted_samples[i]);
        let (pmp, psp) = mean_and_std(&pull_pen_samples[i]);
        let (pms, pss) = mean_and_std(&pull_sand_samples[i]);
        mean_fitted.push(mf);
        mean_bias.push(mf - injected_truth[i]);
        std_fitted.push(sf);
        pull_mean_penalized.push(pmp);
        pull_std_penalized.push(psp);
        coverage_68_penalized.push(cov_pen_hits[i] as f64 / denom);
        pull_mean_sandwich.push(pms);
        pull_std_sandwich.push(pss);
        coverage_68_sandwich.push(cov_sand_hits[i] as f64 / denom);
    }

    log(&format!(
        "toy_bias_test ({n_converged}/{n_toys} converged): mean_bias = {:?}, cov68(sand) = {:?}",
        mean_bias, coverage_68_sandwich
    ));

    Ok(ToyBiasTestResult {
        poi_names: cfg.truth_pois.clone(),
        injected: injected_truth.to_vec(),
        n_toys,
        n_converged,
        delta: cfg.delta.filter(|d| d.is_finite()),
        mean_fitted,
        mean_bias,
        std_fitted,
        pull_mean_penalized,
        pull_std_penalized,
        coverage_68_penalized,
        pull_mean_sandwich,
        pull_std_sandwich,
        coverage_68_sandwich,
    })
}

/// Extract the truth-to-reco migration/response matrix (`P(reco|gen, reconstructed)`, column-normalized
/// conditional on reconstruction since the datacard carries reconstructed yields rather than
/// generator-level selection efficiency) AND purity matrix (`P(gen|reco)`, row-normalized over the
/// listed `truth_processes`) at `params` (default: nominal).
pub fn migration_matrix(
    model: &Model,
    truth_processes: &[String],
    params: Option<&[f64]>,
) -> Result<MigrationMatrix, String> {
    if truth_processes.is_empty() {
        return Err("migration_matrix: truth_processes must not be empty".into());
    }
    let p = params.unwrap_or(&model.initial);
    let cell_y = model.cell_yields(p);
    let n_reco = model.bins.len();
    let n_truth = truth_processes.len();

    let mut yields = DMatrix::zeros(n_reco, n_truth);
    for (c_idx, (_, proc_name)) in model.cells.iter().enumerate() {
        if let Some(t_idx) = truth_processes.iter().position(|tp| tp == proc_name) {
            let r_idx = model.cell_bin[c_idx];
            yields[(r_idx, t_idx)] += cell_y[c_idx];
        }
    }

    let mut response = DMatrix::zeros(n_reco, n_truth);
    for col in 0..n_truth {
        let sum: f64 = (0..n_reco).map(|r| yields[(r, col)]).sum();
        if sum > 0.0 {
            for r in 0..n_reco {
                response[(r, col)] = yields[(r, col)] / sum;
            }
        }
    }

    let mut purity = DMatrix::zeros(n_reco, n_truth);
    for row in 0..n_reco {
        let sum: f64 = (0..n_truth).map(|c| yields[(row, c)]).sum();
        if sum > 0.0 {
            for c in 0..n_truth {
                purity[(row, c)] = yields[(row, c)] / sum;
            }
        }
    }

    let svd = yields.clone().svd(false, false);
    let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let s_min = svd
        .singular_values
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let condition_number = if s_min > 0.0 {
        s_max / s_min
    } else {
        f64::INFINITY
    };

    Ok(MigrationMatrix {
        reco_bins: model.bins.clone(),
        truth_processes: truth_processes.to_vec(),
        yields,
        response,
        purity,
        condition_number,
    })
}
