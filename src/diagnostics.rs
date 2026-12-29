//! What Combine's FitDiagnostics produces, from the card alone: the background-only and signal-plus-background
//! fits, every nuisance's pull, and the pre-fit and post-fit yield of every process in every bin with its
//! uncertainty.
//!
//! Uncertainties on yields, two ways:
//! - linear (default): J C J^T, with J the derivative of each yield with respect to the parameters and C their
//!   covariance (post-fit: the fit's; pre-fit: each constraint's width). Exact for small changes, deterministic.
//! - toys = N: Combine's way (FitDiagnostics `--saveWithUncertainties`, 200 toys by default): draw N parameter sets
//!   from a Gaussian with that covariance, and take the RMS of each yield around its central value. With extreme
//!   lnN factors this can be far larger than the linear value (one draw at theta = 3 of a x2920 factor dominates).
//!
//! The two agree where every yield is close to linear in the parameters over their uncertainties. They do not on a
//! control-region fit whose fake-rate scale factors (`rateParam`, known to 20-40%) are almost fully anti-correlated
//! with the lepton-efficiency lnN nuisances: the first-order terms cancel to a few percent of their size, the
//! second-order ones do not, and the linear error comes out 5-28% below Combine's in the median bin. In linear mode
//! `fit_diagnostics` therefore checks each post-fit fit against [`LINEARITY_CHECK_DRAWS`] draws of the same
//! covariance and warns ([`LinearityCheck`], `fit_b.warnings`) when the two differ; `diagnostics.json` records which
//! mode made its numbers (`yield_uncertainty`).
//!
//! Bin totals also carry the MC-statistical uncertainty when the card has autoMCStats (T_b times the width of the
//! bin's Barlow-Beeston parameter: 1 pre-fit, 1 / sqrt(1 + n T^2 / mu^2) post-fit).
//!
//! Data uncertainty in the CSV is `TGraphAsymmErrors::GetErrorY` of Combine's data graph, i.e. sqrt((lo^2 + hi^2) / 2) of the 68% Garwood (Poisson) interval.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use nalgebra::DMatrix;
use serde_json::{json, Map, Value};
use statrs::distribution::{ChiSquared, ContinuousCDF};

use crate::fit::{fit, minimize, FitResult, Metric, MinimizeResult, Rng};
use crate::likelihood::should_retry_from_best;
use crate::model::{BbBinSens, Model};
use crate::pyfmt::g;
use crate::roots::brentq;

/// Profile NLL rise corresponding to a 1D 68.27% CL interval (`0.5 * chi2_1^{-1}(0.6827) = 0.5`).
pub const DELTA_NLL_68: f64 = 0.5;

/// Profile NLL rise corresponding to a 1D 95% CL interval (`0.5 * chi2_1^{-1}(0.95) ≈ 1.92072941`).
pub fn delta_nll_95() -> f64 {
    ChiSquared::new(1.0).map_or(1.9207294103470626, |c| 0.5 * c.inverse_cdf(0.95))
}

/// Exact analytic Jacobian `d(yield of cell c) / d(parameter k)` (`cells x parameters`),
/// routed through [`Model`]'s shared generic-scalar yield kernel (`ARCH-02`, `INF-15`).
pub fn jacobian(model: &Model, params: &[f64]) -> DMatrix<f64> {
    let jac = model.sparse_yield_jacobian(params);
    jac.effective_cell_jacobian(model, &[], None, true)
}

/// Exact analytic effective Jacobian `d(yield_i) / d(theta_k)` for linear uncertainty propagation
/// given parameter covariance `cov`, routed through [`Model`]'s shared yield & Barlow–Beeston-lite
/// kernel for both `GaussianBbLite` and `GammaBbLite` (`ARCH-02`, `INF-08`, `INF-15`).
///
/// Skips fixed/zero-variance columns (`cov[(k, k)] <= 0`) and, for post-fit yields (`!prefit`),
/// includes each cell's share of the profiled Barlow–Beeston-lite shift and its exact implicit
/// derivative `dx_hat_b / dtheta`.
pub fn effective_jacobian(
    model: &Model,
    params: &[f64],
    cov: &DMatrix<f64>,
    prefit: bool,
) -> DMatrix<f64> {
    let n_params = model.names.len();
    let n_bins = model.bins.len();
    let active_col: Vec<bool> = (0..n_params)
        .map(|k| {
            let (lo, hi) = model.bounds[k];
            cov[(k, k)].is_finite() && cov[(k, k)] > 0.0 && lo != hi
        })
        .collect();
    let jac = model.sparse_yield_jacobian(params);
    let bb_sens: Vec<BbBinSens> = if prefit {
        Vec::new()
    } else {
        (0..n_bins)
            .map(|b| model.bb_bin_sensitivity(b, jac.nu_b[b], jac.t_b[b], false))
            .collect()
    };
    jac.effective_cell_jacobian(model, &bb_sens, Some(&active_col), prefit)
}

/// Checked 68% Poisson (Garwood) interval of a count: `(lower_error, upper_error)`.
///
/// Returns an error when `n` is negative or non-finite (`INF-02`).
pub fn try_garwood(n: f64) -> Result<(f64, f64), String> {
    if !n.is_finite() || n < 0.0 {
        return Err(format!(
            "garwood: observed count must be finite and non-negative, got {n}"
        ));
    }
    let lo = if n > 0.0 {
        let dof = 2.0 * n;
        let chi2 = ChiSquared::new(dof)
            .map_err(|e| format!("garwood: invalid lower chi-squared dof {dof}: {e}"))?;
        n - chi2.inverse_cdf(0.158655) / 2.0
    } else {
        0.0
    };
    let dof_hi = 2.0 * n + 2.0;
    let chi2_hi = ChiSquared::new(dof_hi)
        .map_err(|e| format!("garwood: invalid upper chi-squared dof {dof_hi}: {e}"))?;
    let hi = chi2_hi.inverse_cdf(0.841345) / 2.0 - n;
    Ok((lo, hi))
}

/// The 68% Poisson (Garwood) interval of a count: `(lower_error, upper_error)`.
///
/// Returns `(NaN, NaN)` when `n` is negative or non-finite (never panics). Use [`try_garwood`]
/// when an explicit error is required.
pub fn garwood(n: f64) -> (f64, f64) {
    try_garwood(n).unwrap_or((f64::NAN, f64::NAN))
}

/// Checked CSV data error: `sqrt((lo^2 + hi^2) / 2)` of the 68% Garwood interval.
///
/// Returns an error when `n` is negative or non-finite (`INF-02`).
pub fn try_data_error(n: f64) -> Result<f64, String> {
    let (lo, hi) = try_garwood(n)?;
    Ok((0.5 * (lo * lo + hi * hi)).sqrt())
}

/// The CSV's data error: `sqrt((lo^2 + hi^2) / 2)` of the Garwood interval, or `NaN` for
/// negative or non-finite counts.
pub fn data_error(n: f64) -> f64 {
    try_data_error(n).unwrap_or(f64::NAN)
}

/// A value and its uncertainty.
pub type Yield = [f64; 2];

/// The yields of one bin.
#[derive(Debug, Clone, PartialEq)]
pub struct BinYields {
    /// Each process in the bin (in the order of the rate line), with its yield.
    pub processes: Vec<(String, Yield)>,
    /// All background processes, with the MC-statistical shift and uncertainty.
    pub total_background: Yield,
    /// All signal processes.
    pub total_signal: Yield,
    /// Everything, with the MC-statistical shift and uncertainty.
    pub total: Yield,
}

/// One set of yields: per cell (value, error), and per bin.
#[derive(Debug, Clone, PartialEq)]
pub struct Yields {
    /// Each cell's yield and error, in the order of `Model::cells`.
    pub cells: Vec<Yield>,
    /// Each bin's yields, in the order of `Model::bins`.
    pub bins: Vec<BinYields>,
    /// The covariance of the bins' totals within each channel (Combine's `total_covar`): for each bin, in the order of
    /// `Model::bins`, its covariance with every bin of its channel (`Model::channel_of`), in the same order. Its
    /// diagonal is the square of `BinYields::total`'s error, computed the same way: from the same draws (deviations
    /// from the central value, averaged over the draws), or by linear propagation.
    pub total_covariance: Vec<Vec<f64>>,
}

/// Which of the three per-bin sums a cell enters.
#[derive(Clone, Copy, PartialEq)]
enum Sum {
    Background,
    Signal,
    Total,
}

impl Sum {
    const ALL: [Sum; 3] = [Sum::Background, Sum::Signal, Sum::Total];

    fn includes(self, is_signal: bool) -> bool {
        match self {
            Sum::Background => !is_signal,
            Sum::Signal => is_signal,
            Sum::Total => true,
        }
    }
}

/// One integrated normalization entry in `norm_prefit` / `norm_fit_b` / `norm_fit_s` (`--saveNormalizations`):
/// the sum of a process's expected yields across all bins of its original channel, with correlated uncertainty.
#[derive(Debug, Clone, PartialEq)]
pub struct NormEntry {
    /// Original channel name (from `Model::channel_of`).
    pub channel: String,
    /// Process name.
    pub process: String,
    /// Whether this process is a signal process.
    pub is_signal: bool,
    /// Integrated yield across all bins of `channel` (including MC-stat shift).
    pub value: f64,
    /// Correlated uncertainty on `value` (from linear propagation or toy resampling).
    pub error: f64,
}

impl NormEntry {
    /// Serialize as JSON matching Combine's per-(channel, process) norm summary.
    pub fn to_json(&self) -> Value {
        json!({
            "channel": self.channel,
            "process": self.process,
            "is_signal": self.is_signal,
            "value": self.value,
            "error": self.error,
        })
    }
}

/// Process-by-process integrated yield covariance and correlation matrices within one original channel.
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelProcessCovariance {
    /// Original channel name.
    pub channel: String,
    /// Processes present in `channel`, in first-seen datacard order.
    pub processes: Vec<String>,
    /// Process-by-process integrated yield covariance matrix (`n_proc x n_proc`).
    pub covariance: Vec<Vec<f64>>,
    /// Process-by-process integrated yield correlation matrix (`n_proc x n_proc`).
    pub correlation: Vec<Vec<f64>>,
}

/// Predicted yields recorded for one toy draw (`--savePredictionsPerToy`).
#[derive(Debug, Clone, PartialEq)]
pub struct ToyPrediction {
    /// Zero-based toy index.
    pub toy: usize,
    /// Total expected yield in each bin (in `Model::bins` order) for this toy draw.
    pub bin_totals: Vec<f64>,
    /// Integrated yield per `(channel, process)` for this toy draw.
    pub process_norms: Vec<(String, String, f64)>,
}

impl ToyPrediction {
    /// Serialize as JSON.
    pub fn to_json(&self) -> Value {
        let mut norms = Map::new();
        for (ch, proc_name, val) in &self.process_norms {
            norms.insert(format!("{ch}/{proc_name}"), json!(val));
        }
        json!({
            "toy": self.toy,
            "bin_totals": self.bin_totals,
            "process_norms": norms,
        })
    }
}

/// Per-toy prediction traces across prefit, background-only, and (optional) signal-plus-background fits.
#[derive(Debug, Clone, PartialEq)]
pub struct ToyPredictions {
    /// Per-toy traces around pre-fit parameters.
    pub prefit: Vec<ToyPrediction>,
    /// Per-toy traces around the B-only best fit.
    pub fit_b: Vec<ToyPrediction>,
    /// Per-toy traces around the S+B best fit (when S+B was not skipped).
    pub fit_s: Option<Vec<ToyPrediction>>,
}

impl ToyPredictions {
    /// Serialize as JSON.
    pub fn to_json(&self) -> Value {
        let mut out = Map::new();
        out.insert(
            "prefit".into(),
            Value::Array(self.prefit.iter().map(ToyPrediction::to_json).collect()),
        );
        out.insert(
            "fit_b".into(),
            Value::Array(self.fit_b.iter().map(ToyPrediction::to_json).collect()),
        );
        if let Some(fs) = &self.fit_s {
            out.insert(
                "fit_s".into(),
                Value::Array(fs.iter().map(ToyPrediction::to_json).collect()),
            );
        }
        Value::Object(out)
    }
}

/// Prior/constraint distribution kind for a nuisance parameter in [`NuisancesPrefitRes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NuisancePriorKind {
    /// Symmetric Gaussian constraint (e.g. `lnN`, `shape`, symmetric `param`, Barlow-Beeston-lite `prop_bin*`).
    Gaussian,
    /// Bifurcated / asymmetric Gaussian constraint (`param mean -lo/+hi`).
    AsymmetricGaussian,
    /// Poisson / Gamma constraint (`gmN`, per-process MC-stat Poisson).
    Poisson,
    /// Flat / uniform nuisance (`lnU`, `shapeU`): bounded with uniform standard deviation `(hi - lo) / sqrt(12)`.
    Flat,
    /// Unconstrained free parameter (`rateParam` / `extArg` without a constraint).
    Unconstrained,
}

impl NuisancePriorKind {
    /// Stable string label for JSON serialization.
    pub fn as_str(self) -> &'static str {
        match self {
            NuisancePriorKind::Gaussian => "Gaussian",
            NuisancePriorKind::AsymmetricGaussian => "AsymmetricGaussian",
            NuisancePriorKind::Poisson => "Poisson",
            NuisancePriorKind::Flat => "Flat",
            NuisancePriorKind::Unconstrained => "Unconstrained",
        }
    }
}

/// One parameter entry in [`NuisancesPrefitRes`].
#[derive(Debug, Clone, PartialEq)]
pub struct PrefitNuisance {
    /// Parameter name.
    pub name: String,
    /// Prior distribution kind.
    pub kind: NuisancePriorKind,
    /// Pre-fit central value / prior mean.
    pub mean: f64,
    /// Pre-fit symmetric uncertainty (prior standard deviation; never zeroed by flat nuisances).
    pub error: f64,
    /// Lower 1-sigma width.
    pub sigma_down: f64,
    /// Upper 1-sigma width.
    pub sigma_up: f64,
    /// Parameter bounds `(lo, hi)` (infinite where unbounded).
    pub bounds: (f64, f64),
    /// Whether the parameter carries a likelihood constraint term (`false` for `Flat` and `Unconstrained`).
    pub constrained: bool,
}

impl PrefitNuisance {
    /// Serialize as JSON (infinite bounds are represented as `null`).
    pub fn to_json(&self) -> Value {
        let bound = |v: f64| if v.is_finite() { json!(v) } else { Value::Null };
        json!({
            "name": self.name,
            "kind": self.kind.as_str(),
            "mean": self.mean,
            "error": self.error,
            "sigma_down": self.sigma_down,
            "sigma_up": self.sigma_up,
            "bounds": [bound(self.bounds.0), bound(self.bounds.1)],
            "constrained": self.constrained,
        })
    }
}

/// Structured pre-fit nuisance summary (`nuisances_prefit_res` in Combine's `FitDiagnostics`).
///
/// Built analytically from the model's prior constraints so flat `lnU`/`shapeU` nuisances retain
/// their uniform prior width `(hi - lo) / sqrt(12)` and never corrupt or zero constrained
/// nuisances' uncertainties (matching Combine `main` commit `1b40285`).
#[derive(Debug, Clone, PartialEq)]
pub struct NuisancesPrefitRes {
    /// Pre-fit nuisance parameters (non-constant, non-POI model parameters plus merged BB-lite parameters).
    pub params: Vec<PrefitNuisance>,
    /// Pre-fit prior covariance matrix (`params.len() x params.len()`, diagonal).
    pub covariance: Vec<Vec<f64>>,
}

impl NuisancesPrefitRes {
    /// Look up one pre-fit nuisance entry by name.
    pub fn get(&self, name: &str) -> Option<&PrefitNuisance> {
        self.params.iter().find(|p| p.name == name)
    }

    /// Names of all nuisances in order.
    pub fn names(&self) -> Vec<&str> {
        self.params.iter().map(|p| p.name.as_str()).collect()
    }

    /// Serialize as JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "names": self.names(),
            "params": self.params.iter().map(PrefitNuisance::to_json).collect::<Vec<_>>(),
            "covariance": self.covariance,
        })
    }
}

/// The pre-fit diagonal prior covariance matrix over all model parameters (`Model::names`).
///
/// Gaussian constraints carry `((sigma_down + sigma_up) / 2)^2`, Poisson constraints carry
/// `initial.max(1)`, flat nuisances (`lnU`/`shapeU`) carry `(hi - lo)^2 / 12`, and constant,
/// unconstrained, and POI parameters carry `0`.
pub fn prior_covariance(model: &Model) -> DMatrix<f64> {
    let n = model.names.len();
    let mut prior = DMatrix::zeros(n, n);
    for c in &model.constraints {
        if !model.constant.contains(&c.index) {
            prior[(c.index, c.index)] = (0.5 * (c.sigma_down + c.sigma_up)).powi(2);
        }
    }
    // a Poisson constraint's prior width: the square root of its mean
    for &k in &model.poisson {
        if !model.constant.contains(&k) {
            prior[(k, k)] = model.initial[k].max(1.0);
        }
    }
    // a flat nuisance (lnU, shapeU) is uniform over its range: a twelfth of the range squared
    for k in (0..n).filter(|&k| model.is_flat(k) && !model.constant.contains(&k)) {
        let (lo, hi) = model.bounds[k];
        if lo.is_finite() && hi.is_finite() {
            prior[(k, k)] = (hi - lo).powi(2) / 12.0;
        }
    }
    // exotic constraints (`gmM`, `trG`, `unif`, `dFD`, `dFD2`): exact theoretical prior variance
    for ex in &model.exotic_constraints {
        let k = ex.param_idx();
        if !model.constant.contains(&k) && !model.is_constraint_ignored(k) {
            let var = ex.theoretical_variance();
            if var.is_finite() && var >= 0.0 {
                prior[(k, k)] = var;
            }
        }
    }
    prior
}

/// Build the structured pre-fit nuisance summary (`nuisances_prefit_res`) for `model`.
///
/// Includes every non-constant, non-POI parameter in `model.names` plus every merged
/// Barlow-Beeston-lite `prop_bin<ch>_bin<idx>` parameter. Flat nuisances (`lnU`/`shapeU`)
/// retain their exact uniform width `(hi - lo) / sqrt(12)` without zeroing any constrained
/// nuisance's uncertainty.
pub fn prefit_nuisance_summary(model: &Model) -> NuisancesPrefitRes {
    let poi_idx = model.names.iter().position(|n| n == &model.poi);
    let mut params = Vec::new();
    for (k, name) in model.names.iter().enumerate() {
        if model.pois.contains(&k) || poi_idx == Some(k) || model.constant.contains(&k) {
            continue;
        }
        let bounds = model.bounds[k];
        let entry = if let Some(c) = model.constraints.iter().find(|c| c.index == k) {
            let error = 0.5 * (c.sigma_down + c.sigma_up);
            let kind = if (c.sigma_down - c.sigma_up).abs() < 1e-12 {
                NuisancePriorKind::Gaussian
            } else {
                NuisancePriorKind::AsymmetricGaussian
            };
            PrefitNuisance {
                name: name.clone(),
                kind,
                mean: model.gobs[k],
                error,
                sigma_down: c.sigma_down,
                sigma_up: c.sigma_up,
                bounds,
                constrained: true,
            }
        } else if model.poisson.contains(&k) {
            let error = model.initial[k].max(1.0).sqrt();
            PrefitNuisance {
                name: name.clone(),
                kind: NuisancePriorKind::Poisson,
                mean: model.initial[k],
                error,
                sigma_down: error,
                sigma_up: error,
                bounds,
                constrained: true,
            }
        } else if let Some(ex) = model
            .exotic_constraints
            .iter()
            .find(|ex| ex.param_idx() == k && !model.is_constraint_ignored(k))
        {
            let var = ex.theoretical_variance();
            let error = if var.is_finite() && var >= 0.0 {
                var.sqrt()
            } else {
                0.0
            };
            let (kind, constrained) = match ex {
                crate::exotic_pdfs::ExoticConstraint::Uniform { .. } => {
                    (NuisancePriorKind::Flat, false)
                }
                crate::exotic_pdfs::ExoticConstraint::GammaMult { .. } => {
                    (NuisancePriorKind::Poisson, true)
                }
                _ => (NuisancePriorKind::Gaussian, true),
            };
            PrefitNuisance {
                name: name.clone(),
                kind,
                mean: ex.theoretical_mean(),
                error,
                sigma_down: error,
                sigma_up: error,
                bounds,
                constrained,
            }
        } else if model.is_flat(k) {
            let error = if bounds.0.is_finite() && bounds.1.is_finite() {
                (bounds.1 - bounds.0) / 12.0_f64.sqrt()
            } else {
                0.0
            };
            PrefitNuisance {
                name: name.clone(),
                kind: NuisancePriorKind::Flat,
                mean: model.initial[k],
                error,
                sigma_down: error,
                sigma_up: error,
                bounds,
                constrained: false,
            }
        } else {
            PrefitNuisance {
                name: name.clone(),
                kind: NuisancePriorKind::Unconstrained,
                mean: model.initial[k],
                error: 0.0,
                sigma_down: 0.0,
                sigma_up: 0.0,
                bounds,
                constrained: false,
            }
        };
        params.push(entry);
    }
    // Include merged Barlow-Beeston-lite parameters (`prop_bin<ch>_bin<idx>`), matching Combine.
    let mut bin_in_ch: HashMap<&str, usize> = HashMap::new();
    for (b, ch) in model.channel_of.iter().enumerate() {
        let local_idx = bin_in_ch.entry(ch.as_str()).or_insert(0);
        let idx = *local_idx;
        *local_idx += 1;
        if model.bb[b] {
            let bounds = model
                .bb_range
                .map_or((f64::NEG_INFINITY, f64::INFINITY), |top| (-top, top));
            let kind = match model.mc_stat_model {
                crate::model::McStatModel::GaussianBbLite => NuisancePriorKind::Gaussian,
                crate::model::McStatModel::GammaBbLite => NuisancePriorKind::Poisson,
            };
            params.push(PrefitNuisance {
                name: format!("prop_bin{ch}_bin{idx}"),
                kind,
                mean: model.bb_gobs[b],
                error: 1.0,
                sigma_down: 1.0,
                sigma_up: 1.0,
                bounds,
                constrained: true,
            });
        }
    }
    let m = params.len();
    let mut covariance = vec![vec![0.0; m]; m];
    for (i, p) in params.iter().enumerate() {
        covariance[i][i] = p.error * p.error;
    }
    NuisancesPrefitRes { params, covariance }
}

/// Detailed yield output shared between `diagnostics` and `postfit_shapes`.
#[derive(Debug, Clone)]
pub(crate) struct DetailedYields {
    pub yields: Yields,
    pub norms: Vec<NormEntry>,
    pub process_covariances: Vec<ChannelProcessCovariance>,
    pub toy_predictions: Vec<ToyPrediction>,
    pub cov_valid: bool,
    pub cov_warning: Option<String>,
}

/// What extra summaries [`yields_detailed`] should compute alongside `Yields`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct YieldExtras {
    pub norms: bool,
    pub process_covariances: bool,
    pub toy_predictions: bool,
    /// When `true` and `toys == 0`, a non-finite or non-PSD covariance propagates `f64::NAN`
    /// uncertainties (with `cov_valid = false` and `cov_warning = Some(...)`) instead of
    /// returning `Err` immediately, allowing callers like `FitDiagnostics` to surface
    /// `converged = false`, explicit warnings, and `NaN` errors without blocking stationary
    /// flat-valley profile intervals while never turning `NaN` into `0.0` (`INF-01`).
    pub allow_nan_covariance: bool,
    /// When `true` (internal linearity-check fast path in toy mode), skip per-cell, per-process,
    /// background/signal split, and `total_covariance` accumulation and populate only
    /// `BinYields::total` (bit-for-bit identical to full toy propagation while avoiding
    /// `O(n_bins^2)` covariance memory and per-cell work).
    pub bin_totals_only: bool,
}

/// Per cell and per bin (background, signal, total) yields with uncertainties at `params`, from `cov` (the full
/// parameter covariance, zero rows for fixed parameters). `toys` > 0: errors from that many parameter draws (seeded
/// with `seed`) instead of linear propagation. `prefit`: the MC-stat parameters at 0 with width 1, and with `toys`
/// each Poisson-constrained parameter drawn from the gamma density its constraint gives and each flat nuisance
/// uniformly over its range (`cov` holds their variances for linear propagation only). The draws are Combine's
/// (`FitDiagnostics`): post-fit one normal draw of all the fit's parameters, a bin's MC-stat parameter among them,
/// and in every draw the bin's MC error and each process's share of its shift taken from that draw's yields.
pub fn yields(
    model: &Model,
    params: &[f64],
    cov: &DMatrix<f64>,
    toys: usize,
    seed: u64,
    prefit: bool,
) -> Result<Yields, String> {
    yields_scaled(model, params, cov, toys, seed, prefit, 1.0)
}

/// `yields`, post-fit with the variance of each bin's MC-stat parameter times `scale`, as `cov` is taken to be the
/// fit's covariance times it (`fit_diagnostics_scaled`).
fn yields_scaled(
    model: &Model,
    params: &[f64],
    cov: &DMatrix<f64>,
    toys: usize,
    seed: u64,
    prefit: bool,
    scale: f64,
) -> Result<Yields, String> {
    Ok(yields_detailed(
        model,
        params,
        cov,
        toys,
        seed,
        prefit,
        scale,
        YieldExtras::default(),
    )?
    .yields)
}

/// Validate that a parameter covariance matrix is square, finite, and has no negative diagonal
/// variance beyond floating-point roundoff (`INF-01` / `ARCH-05`).
pub(crate) fn validate_covariance(cov: &DMatrix<f64>, scale: f64) -> Result<(), String> {
    if !scale.is_finite() || scale < 0.0 {
        return Err(format!(
            "cannot propagate yield uncertainties: invalid covariance scale {scale}"
        ));
    }
    if cov.nrows() != cov.ncols() {
        return Err(format!(
            "cannot propagate yield uncertainties: parameter covariance must be square, got {}x{}",
            cov.nrows(),
            cov.ncols()
        ));
    }
    if cov.iter().any(|v| !v.is_finite()) {
        return Err(
            "cannot propagate yield uncertainties: parameter covariance contains non-finite entries (Hessian not positive definite); try --robust-hesse or fix degenerate parameters"
                .into(),
        );
    }
    let max_diag = (0..cov.nrows())
        .map(|k| cov[(k, k)].abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let tol = 1e-12 * max_diag * scale.max(1.0);
    for k in 0..cov.nrows() {
        if cov[(k, k)] < -tol {
            return Err(format!(
                "cannot propagate yield uncertainties: parameter covariance has negative variance cov[({k},{k})] = {:.3e} (Hessian not positive definite)",
                cov[(k, k)]
            ));
        }
    }
    Ok(())
}

/// Square root of a propagated variance that rejects non-finite values and negative variances
/// beyond floating-point roundoff (`-1e-11 * ref_scale.max(1.0)`), never silently turning `NaN`
/// or genuinely negative variance into `0.0` (`INF-01` / `ARCH-05`).
fn checked_variance_sqrt(var: f64, ref_scale: f64) -> Result<f64, String> {
    if !var.is_finite() {
        return Err(
            "cannot propagate yield uncertainties: non-finite propagated variance (Hessian not positive definite)"
                .into(),
        );
    }
    let tol = 1e-11 * ref_scale.abs().max(1.0);
    if var < -tol {
        return Err(format!(
            "cannot propagate yield uncertainties: negative propagated variance {var:.3e} (parameter covariance is not positive semi-definite)"
        ));
    }
    if var <= 0.0 {
        Ok(0.0)
    } else {
        Ok(var.sqrt())
    }
}

/// Conditional variance $s_{x,b}^2 = \mathrm{Var}(x_b \mid \theta)$ of bin `b`'s merged
/// Barlow–Beeston-lite parameter $x_b$ (scaled by `scale` post-fit), routed through [`Model`]'s
/// shared Barlow–Beeston-lite kernel for both [`crate::model::McStatModel::GaussianBbLite`]
/// and [`crate::model::McStatModel::GammaBbLite`] (`ARCH-02`, `INF-08`).
pub(crate) fn bb_conditional_variance(
    model: &Model,
    b: usize,
    nu_b: f64,
    _x_b: f64,
    t_b: f64,
    prefit: bool,
    scale: f64,
) -> f64 {
    let base = model.bb_bin_sensitivity(b, nu_b, t_b, prefit).cond_var;
    if prefit {
        base
    } else {
        scale * base
    }
}

/// Compute `Yields` together with optional correlated per-(channel, process) normalizations,
/// per-channel process-by-process covariance/correlation matrices, and per-toy predictions from
/// the exact same Jacobian or single shared toy resampling loop.
#[allow(clippy::too_many_arguments)]
pub(crate) fn yields_detailed(
    model: &Model,
    params: &[f64],
    cov: &DMatrix<f64>,
    toys: usize,
    seed: u64,
    prefit: bool,
    scale: f64,
    extras: YieldExtras,
) -> Result<DetailedYields, String> {
    let cov_validation = validate_covariance(cov, scale);
    if cov.nrows() != model.names.len() || cov.ncols() != model.names.len() {
        return Err(format!(
            "cannot propagate yield uncertainties: expected {}x{} covariance for model, got {}x{}",
            model.names.len(),
            model.names.len(),
            cov.nrows(),
            cov.ncols()
        ));
    }
    if params.iter().any(|v| !v.is_finite()) {
        return Err(
            "cannot propagate yield uncertainties: parameter vector contains non-finite entries"
                .into(),
        );
    }
    let (cov_valid, cov_warning) = match cov_validation {
        Ok(()) => (true, None),
        Err(reason) => {
            if toys == 0 && extras.allow_nan_covariance {
                (false, Some(reason))
            } else {
                return Err(reason);
            }
        }
    };
    let nb = model.bins.len();
    let nu = model.cell_yields(params);
    let nu_b = model.sum_by_bin(nu.iter().copied());
    let (x, t) = if prefit {
        let x0: Vec<f64> = (0..nb)
            .map(|b| {
                if model.bb[b] {
                    model.bb_frozen[b].unwrap_or(0.0)
                } else {
                    0.0
                }
            })
            .collect();
        (x0, model.mc_error(&model.cell_coeffs(params)))
    } else {
        model.bb_profile(&model.cell_coeffs(params), &nu_b)
    };
    let shift: Vec<f64> = (0..nb).map(|b| t[b] * x[b]).collect();
    // each cell's share of its bin's MC-stat shift, as CMSHistFuncWrapper shares it: proportional to its squared error
    let coeffs = model.cell_coeffs(params);
    let share: Vec<f64> = (0..nu.len())
        .map(|i| {
            let b = model.cell_bin[i];
            if model.bb[b] && t[b] > 0.0 {
                (model.rel_err[i] * coeffs[i] / t[b]).powi(2)
            } else {
                0.0
            }
        })
        .collect();
    let share_of = |which: Sum| -> Vec<f64> {
        let mut out = vec![0.0; nb];
        for i in 0..nu.len() {
            if which.includes(model.is_signal[i]) {
                out[model.cell_bin[i]] += share[i];
            }
        }
        out
    };
    let shares: Vec<Vec<f64>> = Sum::ALL.iter().map(|&w| share_of(w)).collect();
    // the bins of each bin's channel, in order
    let mut channel_order: Vec<String> = Vec::new();
    let mut of_channel: HashMap<&str, Vec<usize>> = HashMap::new();
    for (k, c) in model.channel_of.iter().enumerate() {
        let entry = of_channel.entry(c.as_str()).or_insert_with(|| {
            channel_order.push(c.clone());
            Vec::new()
        });
        entry.push(k);
    }
    let channel_bins: Vec<Vec<usize>> = model
        .channel_of
        .iter()
        .map(|c| of_channel[c.as_str()].clone())
        .collect();
    // channel -> (channel, process) layout for integrated normalizations and process-by-process covariance
    let need_norms = extras.norms || extras.process_covariances || extras.toy_predictions;
    let mut norm_keys: Vec<(String, String, bool)> = Vec::new();
    let mut norm_lookup: HashMap<(String, String), usize> = HashMap::new();
    let mut cell_norm_idx: Vec<usize> = Vec::with_capacity(nu.len());
    let mut channel_norm_indices: Vec<Vec<usize>> = vec![Vec::new(); channel_order.len()];
    let ch_to_idx: HashMap<&str, usize> = channel_order
        .iter()
        .enumerate()
        .map(|(idx, c)| (c.as_str(), idx))
        .collect();
    if need_norms {
        for (i, (_, proc_name)) in model.cells.iter().enumerate() {
            let ch = &model.channel_of[model.cell_bin[i]];
            let key = (ch.clone(), proc_name.clone());
            let idx = *norm_lookup.entry(key).or_insert_with(|| {
                let next = norm_keys.len();
                norm_keys.push((ch.clone(), proc_name.clone(), model.is_signal[i]));
                channel_norm_indices[ch_to_idx[ch.as_str()]].push(next);
                next
            });
            cell_norm_idx.push(idx);
        }
    }
    let n_norms = norm_keys.len();
    let mut norm_central = vec![0.0; n_norms];
    if need_norms {
        for i in 0..nu.len() {
            let b = model.cell_bin[i];
            norm_central[cell_norm_idx[i]] += nu[i] + share[i] * shift[b];
        }
    }
    // the width of each bin's MC-stat parameter (handles both GaussianBbLite and GammaBbLite)
    let s_x: Vec<f64> = (0..nb)
        .map(|b| bb_conditional_variance(model, b, nu_b[b], x[b], t[b], prefit, scale).sqrt())
        .collect();
    // per-bin sums of per-cell values
    let sum = |which: Sum, per_cell: &dyn Fn(usize) -> f64| -> Vec<f64> {
        let mut out = vec![0.0; nb];
        for i in 0..model.cells.len() {
            if which.includes(model.is_signal[i]) {
                out[model.cell_bin[i]] += per_cell(i);
            }
        }
        out
    };
    let has_bb = model.bb.iter().any(|&b| b);
    let bin_totals_only = extras.bin_totals_only && toys > 0 && !need_norms;
    let central_sums: [Vec<f64>; 3] = [
        sum(Sum::Background, &|i| nu[i]),
        sum(Sum::Signal, &|i| nu[i]),
        sum(Sum::Total, &|i| nu[i]),
    ];

    let mut norm_err = vec![0.0; n_norms];
    let mut proc_cov_mats: Vec<Vec<Vec<f64>>> = if extras.process_covariances {
        channel_norm_indices
            .iter()
            .map(|idxs| vec![vec![0.0; idxs.len()]; idxs.len()])
            .collect()
    } else {
        Vec::new()
    };
    let mut toy_predictions: Vec<ToyPrediction> = Vec::new();

    let (cell_err, bin_err, total_covariance): (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>) =
        if !cov_valid {
            // Non-PD / non-finite covariance in linear FitDiagnostics path: propagate NaN everywhere
            // (never turn NaN into 0.0 via `.max(0.0).sqrt()`).
            if need_norms {
                norm_err = vec![f64::NAN; n_norms];
            }
            if extras.process_covariances {
                proc_cov_mats = channel_norm_indices
                    .iter()
                    .map(|idxs| vec![vec![f64::NAN; idxs.len()]; idxs.len()])
                    .collect();
            }
            (
                vec![f64::NAN; nu.len()],
                vec![vec![f64::NAN; nb]; 3],
                channel_bins
                    .iter()
                    .map(|c| vec![f64::NAN; c.len()])
                    .collect(),
            )
        } else if toys > 0 {
            let free: Vec<usize> = (0..cov.nrows()).filter(|&k| cov[(k, k)] > 0.0).collect();
            let (l, is_lower) = if free.is_empty() {
                (DMatrix::zeros(0, 0), true)
            } else {
                let sub = DMatrix::from_fn(free.len(), free.len(), |r, c| {
                    cov[(free[r], free[c])] + if r == c { 1e-12 } else { 0.0 }
                });
                if let Some(chol) = sub.clone().cholesky() {
                    (chol.l(), true)
                } else {
                    // PSD eigendecomposition fallback for rank-deficient (e.g. Schur-conditioned) covariances.
                    let sym = (&sub + sub.transpose()) * 0.5;
                    let eig = sym.symmetric_eigen();
                    let max_ev = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
                    let min_ev = eig
                        .eigenvalues
                        .iter()
                        .copied()
                        .fold(f64::INFINITY, f64::min);
                    if eig.eigenvalues.iter().any(|v| !v.is_finite())
                        || min_ev < -1e-6 * max_ev.max(1.0)
                    {
                        return Err("toys: the covariance is not positive definite".into());
                    }
                    let m = free.len();
                    let mut factor = DMatrix::zeros(m, m);
                    for c in 0..m {
                        let ev = eig.eigenvalues[c];
                        let s = if ev > 0.0 { ev.sqrt() } else { 0.0 };
                        for r in 0..m {
                            factor[(r, c)] = eig.eigenvectors[(r, c)] * s;
                        }
                    }
                    (factor, false)
                }
            };
            // Every draw has its own stream, and the draws are added up in a fixed order: in runs of `RUN` draws, each
            // run summed in order (the runs in parallel in bounded batches), then the runs one after the other. So the
            // result depends neither on the number of threads nor on how the work happens to be split among them, while
            // keeping peak memory independent of `toys`.
            use rayon::prelude::*;
            const RUN: usize = 64;
            const BATCH_RUNS: usize = 32;
            // squared deviations per cell and per bin sum, bin-total covariance products,
            // optional per-norm squared deviations, process-by-process covariance products, and toy predictions
            type Squares = (
                Vec<f64>,
                Vec<Vec<f64>>,
                Vec<Vec<f64>>,
                Vec<f64>,
                Vec<Vec<Vec<f64>>>,
                Vec<ToyPrediction>,
            );
            let zero = || -> Squares {
                (
                    if bin_totals_only {
                        Vec::new()
                    } else {
                        vec![0.0; nu.len()]
                    },
                    if bin_totals_only {
                        vec![Vec::new(), Vec::new(), vec![0.0; nb]]
                    } else {
                        vec![vec![0.0; nb]; 3]
                    },
                    if bin_totals_only {
                        Vec::new()
                    } else {
                        channel_bins.iter().map(|c| vec![0.0; c.len()]).collect()
                    },
                    if need_norms {
                        vec![0.0; n_norms]
                    } else {
                        Vec::new()
                    },
                    if extras.process_covariances {
                        channel_norm_indices
                            .iter()
                            .map(|idxs| vec![vec![0.0; idxs.len()]; idxs.len()])
                            .collect()
                    } else {
                        Vec::new()
                    },
                    Vec::new(),
                )
            };
            let add = |a: &mut Squares, b: &Squares| {
                a.0.iter_mut().zip(&b.0).for_each(|(x, y)| *x += y);
                for s in 0..3 {
                    a.1[s].iter_mut().zip(&b.1[s]).for_each(|(x, y)| *x += y);
                }
                for (x, y) in a.2.iter_mut().zip(&b.2) {
                    x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
                }
                a.3.iter_mut().zip(&b.3).for_each(|(x, y)| *x += y);
                for (cm_a, cm_b) in a.4.iter_mut().zip(&b.4) {
                    for (row_a, row_b) in cm_a.iter_mut().zip(cm_b) {
                        row_a.iter_mut().zip(row_b).for_each(|(x, y)| *x += y);
                    }
                }
                a.5.extend(b.5.iter().cloned());
            };
            // Pre-fit, Combine draws each parameter from its constraint taken as a density of the parameter
            // (`FitDiagnostics::ToySampler`, the nuisance pdf's `generate`). For a Gaussian constraint that is the normal
            // draw below. For a Poisson constraint with `gobs` events (a gmN line, a per-process MC-statistics
            // parameter) it is a gamma density of shape `gobs + 1`: mean and variance `gobs + 1`, not a normal one
            // around `gobs`. A flat nuisance (lnU, shapeU) has a uniform density over its range. Post-fit, Combine draws
            // from the fit's covariance, as below.
            let gamma_drawn: Vec<usize> = if prefit {
                free.iter()
                    .copied()
                    .filter(|k| model.poisson.contains(k))
                    .collect()
            } else {
                Vec::new()
            };
            // Post-fit, Combine's MC-statistics parameters are parameters of its fit like the others, and one normal draw
            // from the fit's covariance gives them all. Here each bin's parameter is at its best value for the other
            // parameters, so the same draw is: its best value at the fit, plus its exact analytic slope in every free
            // parameter times that parameter's deviation, plus a normal deviation of its own width `s_x` (ARCH-02 / INF-15).
            // Stored per bin (`slopes_by_bin[b][r]`) for contiguous cache access in exact `0..free.len()` order.
            let slopes_by_bin: Vec<Vec<f64>> = if prefit || !has_bb || free.is_empty() {
                Vec::new()
            } else {
                let jac = model.sparse_yield_jacobian(params);
                let bb_sens: Vec<BbBinSens> = (0..nb)
                    .map(|b| model.bb_bin_sensitivity(b, jac.nu_b[b], jac.t_b[b], false))
                    .collect();
                let mut free_pos = vec![None; model.names.len()];
                for (r, &k) in free.iter().enumerate() {
                    free_pos[k] = Some(r);
                }
                let mut out = vec![Vec::new(); nb];
                for (b, row_slot) in out.iter_mut().enumerate() {
                    let bs = bb_sens[b];
                    if !model.bb[b] || model.channel_mask[b] || model.bb_frozen[b].is_some() {
                        continue;
                    }
                    let mut row = vec![0.0; free.len()];
                    if bs.dx_dv != 0.0 {
                        for &(k, dv) in &jac.bin_dv[b] {
                            if let Some(r) = free_pos[k] {
                                row[r] += bs.dx_dv * dv;
                            }
                        }
                    }
                    if bs.dx_dt != 0.0 {
                        for &(k, dt) in &jac.bin_dt[b] {
                            if let Some(r) = free_pos[k] {
                                row[r] += bs.dx_dt * dt;
                            }
                        }
                    }
                    if row.iter().any(|&v| v != 0.0) {
                        *row_slot = row;
                    }
                }
                out
            };
            let flat_drawn: Vec<usize> = if prefit {
                free.iter().copied().filter(|&k| model.is_flat(k)).collect()
            } else {
                Vec::new()
            };
            // What a draw is made around: the fit's point, and pre-fit, for a Gaussian constraint, its observable,
            // which is where the parameter starts unless it was set by hand
            let mut centre = params.to_vec();
            if prefit {
                for c in &model.constraints {
                    centre[c.index] = model.gobs[c.index];
                }
            }
            let n_runs = toys.div_ceil(RUN);
            let mut sum = zero();
            for batch_start in (0..n_runs).step_by(BATCH_RUNS) {
                let batch_end = (batch_start + BATCH_RUNS).min(n_runs);
                let batch: Vec<Squares> = (batch_start..batch_end)
                    .into_par_iter()
                    .map(|run| {
                        let mut acc = zero();
                        let mut z = vec![0.0; free.len()];
                        let mut p = params.to_vec();
                        let mut deviation = vec![0.0; free.len()];
                        let mut shift_t = if has_bb { vec![0.0; nb] } else { Vec::new() };
                        let mut toy_sum = vec![0.0; nb];
                        let mut toy_share = if has_bb { vec![0.0; nb] } else { Vec::new() };
                        let mut total_dev = if bin_totals_only {
                            Vec::new()
                        } else {
                            vec![0.0; nb]
                        };
                        let mut toy_norm = if need_norms {
                            vec![0.0; n_norms]
                        } else {
                            Vec::new()
                        };
                        let mut norm_dev = if need_norms {
                            vec![0.0; n_norms]
                        } else {
                            Vec::new()
                        };

                        for toy in run * RUN..((run + 1) * RUN).min(toys) {
                            let stream = seed.wrapping_mul(1_000_003).wrapping_add(toy as u64 + 1);
                            let mut rng = Rng::new(stream);
                            for z_slot in &mut z {
                                *z_slot = rng.normal(0.0, 1.0);
                            }
                            p.copy_from_slice(params);
                            for (r, &k) in free.iter().enumerate() {
                                deviation[r] = if is_lower {
                                    (0..=r).map(|c| l[(r, c)] * z[c]).sum::<f64>()
                                } else {
                                    (0..free.len()).map(|c| l[(r, c)] * z[c]).sum::<f64>()
                                };
                                let (lo, hi) = model.bounds[k];
                                p[k] = (centre[k] + deviation[r]).clamp(lo, hi);
                            }
                            if !gamma_drawn.is_empty() {
                                // a stream of their own, so that the other parameters' draws are the same with or without them
                                let mut rng = Rng::new(stream ^ 0x5851_F42D_4C95_7F2D);
                                for &k in &gamma_drawn {
                                    let (lo, hi) = model.bounds[k];
                                    p[k] = rng.gamma(model.gobs[k] + 1.0).clamp(lo, hi);
                                }
                            }
                            if !flat_drawn.is_empty() {
                                let mut rng = Rng::new(stream ^ 0x2545_F491_4F6C_DD1D);
                                for &k in &flat_drawn {
                                    let (lo, hi) = model.bounds[k];
                                    p[k] = lo + (hi - lo) * rng.uniform();
                                }
                            }
                            let coeff_t = model.cell_coeffs(&p);
                            let nt_owned = model.cell_yields_from_coeffs(&p, &coeff_t);
                            let nt: &[f64] = nt_owned.as_deref().unwrap_or(&coeff_t);
                            // the MC-stat parameters: at their constraint's centre pre-fit, post-fit following the other parameters
                            // along their slopes; a normal deviation around that, without a range (Combine makes them in -7 to 7 and
                            // takes the range away for the fit and its draws, as it does for every Gaussian-constrained nuisance:
                            // FitterAlgoBase::optimizeBounds; a fit can end beyond 7). The bin's error is the one of this draw's
                            // yields, and so is each process's share of the shift (CMSHistErrorPropagator computes both from the
                            // processes' current normalisations).
                            let t_t = if has_bb {
                                let tt = model.mc_error(&coeff_t);
                                for b in 0..nb {
                                    let zb = rng.normal(0.0, 1.0) * s_x[b];
                                    let best = if prefit {
                                        x[b]
                                    } else {
                                        let slope_dot = if slopes_by_bin.is_empty()
                                            || slopes_by_bin[b].is_empty()
                                        {
                                            0.0
                                        } else {
                                            slopes_by_bin[b]
                                                .iter()
                                                .zip(&deviation)
                                                .map(|(&s, &d)| s * d)
                                                .sum::<f64>()
                                        };
                                        x[b] + slope_dot
                                    };
                                    shift_t[b] = tt[b] * (best + zb);
                                }
                                Some(tt)
                            } else {
                                None
                            };
                            let share_t = |i: usize| -> f64 {
                                if let Some(ref tt) = t_t {
                                    let b = model.cell_bin[i];
                                    if model.bb[b] && tt[b] > 0.0 {
                                        (model.rel_err[i] * coeff_t[i] / tt[b]).powi(2)
                                    } else {
                                        0.0
                                    }
                                } else {
                                    0.0
                                }
                            };
                            if bin_totals_only {
                                toy_sum.fill(0.0);
                                if has_bb {
                                    toy_share.fill(0.0);
                                }
                                for (i, &nti) in nt.iter().enumerate() {
                                    let b = model.cell_bin[i];
                                    toy_sum[b] += nti;
                                    if has_bb {
                                        toy_share[b] += share_t(i);
                                    }
                                }
                                for b in 0..nb {
                                    let dev = if has_bb {
                                        let toy_val = toy_sum[b] + toy_share[b] * shift_t[b];
                                        toy_val - central_sums[2][b] - shares[2][b] * shift[b]
                                    } else {
                                        toy_sum[b] - central_sums[2][b]
                                    };
                                    acc.1[2][b] += dev.powi(2);
                                }
                                continue;
                            }
                            for i in 0..nu.len() {
                                let dev = if has_bb {
                                    let b = model.cell_bin[i];
                                    nt[i] + share_t(i) * shift_t[b] - nu[i] - share[i] * shift[b]
                                } else {
                                    nt[i] - nu[i]
                                };
                                acc.0[i] += dev.powi(2);
                            }
                            let mut total_toy_vals = if extras.toy_predictions {
                                vec![0.0; nb]
                            } else {
                                Vec::new()
                            };
                            for (s, which) in Sum::ALL.iter().enumerate() {
                                toy_sum.fill(0.0);
                                if has_bb {
                                    toy_share.fill(0.0);
                                }
                                for (i, &nti) in nt.iter().enumerate() {
                                    if which.includes(model.is_signal[i]) {
                                        let b = model.cell_bin[i];
                                        toy_sum[b] += nti;
                                        if has_bb {
                                            toy_share[b] += share_t(i);
                                        }
                                    }
                                }
                                for b in 0..nb {
                                    let (toy_val, dev) = if has_bb {
                                        let tv = toy_sum[b] + toy_share[b] * shift_t[b];
                                        (tv, tv - central_sums[s][b] - shares[s][b] * shift[b])
                                    } else {
                                        (toy_sum[b], toy_sum[b] - central_sums[s][b])
                                    };
                                    acc.1[s][b] += dev.powi(2);
                                    if *which == Sum::Total {
                                        total_dev[b] = dev;
                                        if extras.toy_predictions {
                                            total_toy_vals[b] = toy_val;
                                        }
                                    }
                                }
                            }
                            // as Combine's total_covar: products of the deviations from the central values (so the diagonal is the
                            // square summed for the total's error, bit for bit)
                            for b in 0..nb {
                                for (k, &c) in channel_bins[b].iter().enumerate() {
                                    acc.2[b][k] += total_dev[b] * total_dev[c];
                                }
                            }
                            if need_norms {
                                toy_norm.fill(0.0);
                                for i in 0..nu.len() {
                                    let val = if has_bb {
                                        let b = model.cell_bin[i];
                                        nt[i] + share_t(i) * shift_t[b]
                                    } else {
                                        nt[i]
                                    };
                                    toy_norm[cell_norm_idx[i]] += val;
                                }
                                for m in 0..n_norms {
                                    let d = toy_norm[m] - norm_central[m];
                                    norm_dev[m] = d;
                                    acc.3[m] += d.powi(2);
                                }
                                if extras.process_covariances {
                                    for (ci, idxs) in channel_norm_indices.iter().enumerate() {
                                        for (a, &m1) in idxs.iter().enumerate() {
                                            for (b, &m2) in idxs.iter().enumerate() {
                                                acc.4[ci][a][b] += norm_dev[m1] * norm_dev[m2];
                                            }
                                        }
                                    }
                                }
                                if extras.toy_predictions {
                                    let process_norms = norm_keys
                                        .iter()
                                        .zip(&toy_norm)
                                        .map(|((ch, proc_name, _), &val)| {
                                            (ch.clone(), proc_name.clone(), val)
                                        })
                                        .collect();
                                    acc.5.push(ToyPrediction {
                                        toy,
                                        bin_totals: total_toy_vals,
                                        process_norms,
                                    });
                                }
                            }
                        }
                        acc
                    })
                    .collect();
                for r in &batch {
                    add(&mut sum, r);
                }
            }
            let (dev_cell, dev, products, dev_norm, dev_proc_cov, preds) = sum;
            let n = toys as f64;
            if need_norms {
                norm_err = dev_norm.iter().map(|d| (d / n).sqrt()).collect();
            }
            if extras.process_covariances {
                proc_cov_mats = dev_proc_cov
                    .iter()
                    .map(|cm| {
                        cm.iter()
                            .map(|row| row.iter().map(|d| d / n).collect())
                            .collect()
                    })
                    .collect();
            }
            if extras.toy_predictions {
                toy_predictions = preds;
            }
            (
                dev_cell.iter().map(|d| (d / n).sqrt()).collect(),
                dev.iter()
                    .map(|d| d.iter().map(|d| (d / n).sqrt()).collect())
                    .collect(),
                products
                    .iter()
                    .map(|row| row.iter().map(|d| d / n).collect())
                    .collect(),
            )
        } else {
            let j = effective_jacobian(model, params, cov, prefit);
            if j.iter().any(|v| !v.is_finite()) {
                return Err(
                    "cannot propagate yield uncertainties: non-finite yield Jacobian".into(),
                );
            }
            let jc = &j * cov;
            let mut cell_err = Vec::with_capacity(nu.len());
            for i in 0..nu.len() {
                let b = model.cell_bin[i];
                let mc_var = (share[i] * t[b] * s_x[b]).powi(2);
                let var = jc.row(i).dot(&j.row(i)) + mc_var;
                let ref_scale = (0..j.ncols())
                    .map(|k| j[(i, k)].powi(2) * cov[(k, k)].abs())
                    .sum::<f64>()
                    + mc_var;
                cell_err.push(checked_variance_sqrt(var, ref_scale)?);
            }
            let mut total_covariance = Vec::new();
            let mut bin_err = Vec::with_capacity(Sum::ALL.len());
            for (s, &which) in Sum::ALL.iter().enumerate() {
                // the Jacobian of each bin's sum, and its variance
                let mut jb = DMatrix::zeros(nb, model.names.len());
                for i in 0..nu.len() {
                    if which.includes(model.is_signal[i]) {
                        let mut row = jb.row_mut(model.cell_bin[i]);
                        row += j.row(i);
                    }
                }
                let jbc = &jb * cov;
                // the MC-statistical term, independent between bins
                let mc = |b: usize| (shares[s][b] * t[b] * s_x[b]).powi(2);
                if which == Sum::Total {
                    total_covariance = (0..nb)
                        .map(|b| {
                            channel_bins[b]
                                .iter()
                                .map(|&c| {
                                    jbc.row(b).dot(&jb.row(c)) + if c == b { mc(b) } else { 0.0 }
                                })
                                .collect()
                        })
                        .collect();
                }
                let mut errs = Vec::with_capacity(nb);
                for b in 0..nb {
                    let mc_var = mc(b);
                    let var = jbc.row(b).dot(&jb.row(b)) + mc_var;
                    let ref_scale = (0..jb.ncols())
                        .map(|k| jb[(b, k)].powi(2) * cov[(k, k)].abs())
                        .sum::<f64>()
                        + mc_var;
                    errs.push(checked_variance_sqrt(var, ref_scale)?);
                }
                bin_err.push(errs);
            }
            if need_norms {
                // Jacobian of each integrated (channel, process) yield across all bins of its channel
                let mut jn = DMatrix::zeros(n_norms, model.names.len());
                let mut bin_shares: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nb];
                for i in 0..nu.len() {
                    let m = cell_norm_idx[i];
                    let mut row = jn.row_mut(m);
                    row += j.row(i);
                    let b = model.cell_bin[i];
                    if model.bb[b] && share[i] > 0.0 && t[b] > 0.0 && s_x[b] > 0.0 {
                        bin_shares[b].push((m, share[i]));
                    }
                }
                let jnc = &jn * cov;
                if extras.process_covariances {
                    for (ci, idxs) in channel_norm_indices.iter().enumerate() {
                        let k = idxs.len();
                        let mut mat = vec![vec![0.0; k]; k];
                        let mut mc_diag = vec![0.0; k];
                        let mut pos_in_ch: HashMap<usize, usize> = HashMap::with_capacity(k);
                        for (a, &m1) in idxs.iter().enumerate() {
                            pos_in_ch.insert(m1, a);
                            for (b, &m2) in idxs.iter().enumerate() {
                                mat[a][b] = jnc.row(m1).dot(&jn.row(m2));
                            }
                        }
                        // Shared per-bin BB-lite MC-stat variance across processes in the same bin
                        for &bin in &of_channel[channel_order[ci].as_str()] {
                            if model.bb[bin] && t[bin] > 0.0 && s_x[bin] > 0.0 {
                                let mc_var = (t[bin] * s_x[bin]).powi(2);
                                for &(m1, s1) in &bin_shares[bin] {
                                    let a = pos_in_ch[&m1];
                                    mc_diag[a] += s1 * s1 * mc_var;
                                    for &(m2, s2) in &bin_shares[bin] {
                                        let b = pos_in_ch[&m2];
                                        mat[a][b] += s1 * s2 * mc_var;
                                    }
                                }
                            }
                        }
                        for (a, &m1) in idxs.iter().enumerate() {
                            let ref_scale = (0..jn.ncols())
                                .map(|col| jn[(m1, col)].powi(2) * cov[(col, col)].abs())
                                .sum::<f64>()
                                + mc_diag[a];
                            norm_err[m1] = checked_variance_sqrt(mat[a][a], ref_scale)?;
                        }
                        proc_cov_mats[ci] = mat;
                    }
                } else {
                    let mut mc_var_norm = vec![0.0; n_norms];
                    for b in 0..nb {
                        if model.bb[b] && t[b] > 0.0 && s_x[b] > 0.0 {
                            let mc_var = (t[b] * s_x[b]).powi(2);
                            for &(m, s_share) in &bin_shares[b] {
                                mc_var_norm[m] += s_share * s_share * mc_var;
                            }
                        }
                    }
                    for m in 0..n_norms {
                        let var = jnc.row(m).dot(&jn.row(m)) + mc_var_norm[m];
                        let ref_scale = (0..jn.ncols())
                            .map(|col| jn[(m, col)].powi(2) * cov[(col, col)].abs())
                            .sum::<f64>()
                            + mc_var_norm[m];
                        norm_err[m] = checked_variance_sqrt(var, ref_scale)?;
                    }
                }
            }
            (cell_err, bin_err, total_covariance)
        };

    let values: Vec<Vec<f64>> = (0..3)
        .map(|s| {
            (0..nb)
                .map(|b| central_sums[s][b] + shares[s][b] * shift[b])
                .collect()
        })
        .collect();
    let bins = if bin_totals_only {
        (0..nb)
            .map(|b| BinYields {
                processes: Vec::new(),
                total_background: [values[0][b], 0.0],
                total_signal: [values[1][b], 0.0],
                total: [values[2][b], bin_err[2][b]],
            })
            .collect()
    } else {
        (0..nb)
            .map(|b| BinYields {
                processes: (0..nu.len())
                    .filter(|&i| model.cell_bin[i] == b)
                    .map(|i| {
                        (
                            model.cells[i].1.clone(),
                            [nu[i] + share[i] * shift[b], cell_err[i]],
                        )
                    })
                    .collect(),
                total_background: [values[0][b], bin_err[0][b]],
                total_signal: [values[1][b], bin_err[1][b]],
                total: [values[2][b], bin_err[2][b]],
            })
            .collect()
    };
    let norms = if extras.norms || extras.process_covariances {
        norm_keys
            .iter()
            .enumerate()
            .map(|(m, (ch, proc_name, is_signal))| NormEntry {
                channel: ch.clone(),
                process: proc_name.clone(),
                is_signal: *is_signal,
                value: norm_central[m],
                error: norm_err[m],
            })
            .collect()
    } else {
        Vec::new()
    };
    let process_covariances = if extras.process_covariances {
        channel_order
            .iter()
            .enumerate()
            .map(|(ci, ch)| {
                let idxs = &channel_norm_indices[ci];
                let processes: Vec<String> = idxs.iter().map(|&m| norm_keys[m].1.clone()).collect();
                let covariance = proc_cov_mats[ci].clone();
                let k = processes.len();
                let mut correlation = vec![vec![if cov_valid { 0.0 } else { f64::NAN }; k]; k];
                if cov_valid {
                    for a in 0..k {
                        for b in 0..k {
                            let va = covariance[a][a];
                            let vb = covariance[b][b];
                            if va > 0.0 && vb > 0.0 {
                                correlation[a][b] =
                                    (covariance[a][b] / (va * vb).sqrt()).clamp(-1.0, 1.0);
                            }
                        }
                    }
                }
                ChannelProcessCovariance {
                    channel: ch.clone(),
                    processes,
                    covariance,
                    correlation,
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok(DetailedYields {
        yields: Yields {
            cells: if bin_totals_only {
                Vec::new()
            } else {
                nu.iter().zip(&cell_err).map(|(v, e)| [*v, *e]).collect()
            },
            bins,
            total_covariance,
        },
        norms,
        process_covariances,
        toy_predictions,
        cov_valid,
        cov_warning,
    })
}

/// The covariance of all the model's parameters from a fit's, as the uncertainties of the yields take it: zero for the
/// fixed parameters and for those the fit ends on a bound, and for the others their covariance with those held where
/// they are. That is the covariance Minuit gives Combine, whose post-fit draws come from it: a parameter at a limit
/// has no variance in it and no correlation (`MnUserTransformation::Int2extCovariance`: the derivative of its
/// transformation is 0 there), and the others have the inverse of the Hessian over themselves alone. That inverse is
/// taken from the fit's covariance, or, where the whole Hessian has no inverse (a signal only in bins without events
/// and without a systematic of its own leaves r no curvature at 0), from the Hessian itself.
pub fn full_covariance(model: &Model, res: &FitResult) -> DMatrix<f64> {
    let n = model.names.len();
    let idx: Vec<usize> = match res
        .names
        .iter()
        .map(|name| model.index(name))
        .collect::<Option<Vec<usize>>>()
    {
        Some(v) => v,
        None => return DMatrix::zeros(n, n),
    };
    let held: Vec<usize> = (0..res.names.len())
        .filter(|&a| res.at_bound.contains(&res.names[a]))
        .collect();
    let already_zeroed = !held.is_empty()
        && held.iter().all(|&i| res.covariance[(i, i)] == 0.0)
        && res.covariance.iter().all(|v| v.is_finite());
    let cov = if held.is_empty() || already_zeroed {
        None
    } else {
        given(&res.covariance, &held).or_else(|| without(res, &held))
    };
    let cov = cov.as_ref().unwrap_or(&res.covariance);
    let mut c = DMatrix::zeros(n, n);
    for (a, &i) in idx.iter().enumerate() {
        for (b, &k) in idx.iter().enumerate() {
            c[(i, k)] = cov[(a, b)];
        }
    }
    c
}

/// `cov` given the variables `held`: their rows and columns zero, and for the others (A) their covariance with
/// those (B) fixed, `C_AA - C_AB C_BB^-1 C_BA`, which is the inverse of the Hessian over A when `cov` is the inverse
/// of the whole Hessian. `None` when `C_BB` cannot be inverted.
fn given(cov: &DMatrix<f64>, held: &[usize]) -> Option<DMatrix<f64>> {
    let n = cov.nrows();
    let rest: Vec<usize> = (0..n).filter(|i| !held.contains(i)).collect();
    let bb =
        DMatrix::from_fn(held.len(), held.len(), |r, c| cov[(held[r], held[c])]).try_inverse()?;
    let ab = DMatrix::from_fn(rest.len(), held.len(), |r, c| cov[(rest[r], held[c])]);
    let reduced = &ab * bb * ab.transpose();
    let mut out = DMatrix::zeros(n, n);
    for (r, &i) in rest.iter().enumerate() {
        for (c, &k) in rest.iter().enumerate() {
            out[(i, k)] = cov[(i, k)] - reduced[(r, c)];
        }
    }
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// The inverse of the fit's Hessian over the parameters that are not `held`, their rows and columns zero: the
/// Hessian is put together again from its eigenvalues and eigenvectors, which the fit keeps. `None` when that part
/// of the Hessian is not strictly positive definite.
fn without(res: &FitResult, held: &[usize]) -> Option<DMatrix<f64>> {
    if res.message.contains("Hessian not positive definite") {
        return None;
    }
    let n = res.names.len();
    if res.eigenvalues.len() != n || res.eigenvectors.shape() != (n, n) {
        return None;
    }
    let hessian = &res.eigenvectors
        * DMatrix::from_diagonal(&nalgebra::DVector::from_column_slice(&res.eigenvalues))
        * res.eigenvectors.transpose();
    let rest: Vec<usize> = (0..n).filter(|i| !held.contains(i)).collect();
    if rest.is_empty() {
        return Some(DMatrix::zeros(n, n));
    }
    let sub_h = DMatrix::from_fn(rest.len(), rest.len(), |r, c| hessian[(rest[r], rest[c])]);
    let chol = sub_h.cholesky()?;
    let inverse = chol.inverse();
    let mut out = DMatrix::zeros(n, n);
    for (r, &i) in rest.iter().enumerate() {
        for (c, &k) in rest.iter().enumerate() {
            out[(i, k)] = inverse[(r, c)];
        }
    }
    (out.iter().all(|v| v.is_finite()) && rest.iter().all(|&i| out[(i, i)] > 0.0)).then_some(out)
}

impl Yields {
    /// Whether all propagated yield uncertainties are finite (`false` when linear propagation
    /// received a non-finite / non-PD parameter covariance).
    pub fn uncertainties_finite(&self) -> bool {
        self.cells.iter().all(|c| c[1].is_finite())
            && self.bins.iter().all(|b| {
                b.total_background[1].is_finite()
                    && b.total_signal[1].is_finite()
                    && b.total[1].is_finite()
            })
    }
}

/// One fit of the diagnostics, with its post-fit yields.
#[derive(Debug, Clone)]
pub struct FitEntry {
    /// The fit.
    pub result: FitResult,
    /// The yields at its minimum.
    pub yields: Yields,
}

impl FitEntry {
    /// Whether this fit's yield uncertainties are finite (backed by a valid covariance matrix).
    pub fn covariance_valid(&self) -> bool {
        self.yields.uncertainties_finite()
    }
}

/// Parameter draws of the linear-propagation check ([`LinearityCheck`]): each bin's draw-based error is then
/// known to 1 / sqrt(2 N) = 2.2%.
pub const LINEARITY_CHECK_DRAWS: usize = 1000;
/// The check fails when one bin's draw-based error is further than this (relative) from its linear error: 5.4
/// standard deviations of the check's own noise.
pub const LINEARITY_BIN_TOLERANCE: f64 = 0.12;
/// The check fails when the median over bins of that relative difference is beyond this (the check's own noise
/// gives 1.5%).
pub const LINEARITY_MEDIAN_TOLERANCE: f64 = 0.04;

/// Linear mode: how far the linear (J C J^T) uncertainty of each bin's total is from the one
/// [`LINEARITY_CHECK_DRAWS`] parameter draws of the same covariance give, which is how Combine's
/// `--saveWithUncertainties` and `--toys` compute it. `rel = sigma_draws / sigma_linear - 1`, over the bins with a
/// positive total and a positive, finite linear error.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearityCheck {
    /// Number of parameter draws.
    pub draws: usize,
    /// Bins compared.
    pub n_bins: usize,
    /// Median of `rel` (positive: the linear error is the smaller one).
    pub median_rel_diff: f64,
    /// Median of `|rel|`.
    pub median_abs_rel_diff: f64,
    /// `rel` of the bin where it is largest in size.
    pub worst_rel_diff: f64,
    /// That bin.
    pub worst_bin: String,
    /// Bins with `|rel|` above [`LINEARITY_BIN_TOLERANCE`].
    pub n_bins_over: usize,
    /// Neither tolerance exceeded: the linear errors are what draws would give, to the precision of the check.
    pub adequate: bool,
}

/// Minimum bin yield and relative linear uncertainty (`lin / value`) considered comparable by
/// [`LinearityCheck::compare`], preventing `0 / 0` explosions on pinned-zero `autoMCStats` bins
/// (`data = 0`) or floating-point cancellation noise around zero.
const LINEARITY_MIN_VALUE: f64 = 1e-12;
const LINEARITY_MIN_REL_ERR: f64 = 1e-12;

fn is_comparable_bin(value: f64, lin: f64) -> bool {
    value.is_finite()
        && value > LINEARITY_MIN_VALUE
        && lin.is_finite()
        && lin > LINEARITY_MIN_REL_ERR * value
}

impl LinearityCheck {
    /// Compare the per-bin total errors of a linear propagation with those of `draws` parameter draws.
    /// `None` when no bin yields a finite relative comparison.
    pub fn compare(bins: &[String], linear: &Yields, drawn: &Yields, draws: usize) -> Option<Self> {
        let mut rel: Vec<(f64, &String)> = Vec::new();
        let mut non_finite_bins = 0usize;
        for ((name, l), d) in bins.iter().zip(&linear.bins).zip(&drawn.bins) {
            let (value, lin, toy) = (l.total[0], l.total[1], d.total[1]);
            if is_comparable_bin(value, lin) {
                if toy.is_finite() {
                    rel.push((toy / lin - 1.0, name));
                } else {
                    non_finite_bins += 1;
                }
            }
        }
        if rel.is_empty() {
            return None;
        }
        let median = |mut v: Vec<f64>| -> f64 {
            v.sort_by(f64::total_cmp);
            let m = v.len() / 2;
            if v.len() % 2 == 1 {
                v[m]
            } else {
                0.5 * (v[m - 1] + v[m])
            }
        };
        let median_rel_diff = median(rel.iter().map(|r| r.0).collect());
        let median_abs_rel_diff = median(rel.iter().map(|r| r.0.abs()).collect());
        let (worst_rel_diff, worst_bin) =
            rel.iter()
                .fold((rel[0].0, rel[0].1.as_str()), |acc, (r, n)| {
                    if r.abs() > acc.0.abs() {
                        (*r, n.as_str())
                    } else {
                        acc
                    }
                });
        let n_bins_over = rel
            .iter()
            .filter(|r| r.0.abs() > LINEARITY_BIN_TOLERANCE)
            .count()
            + non_finite_bins;
        Some(Self {
            draws,
            n_bins: rel.len() + non_finite_bins,
            median_rel_diff,
            median_abs_rel_diff,
            worst_rel_diff,
            worst_bin: worst_bin.to_string(),
            n_bins_over,
            adequate: n_bins_over == 0 && median_abs_rel_diff <= LINEARITY_MEDIAN_TOLERANCE,
        })
    }

    /// One line with the numbers of the check.
    pub fn summary(&self) -> String {
        format!(
            "{} draws over {} bin(s): the draw-based error is {:+.1}% from the linear one in the median bin (|.| {:.1}%), {:+.1}% in '{}'; {} bin(s) beyond {:.0}%",
            self.draws,
            self.n_bins,
            100.0 * self.median_rel_diff,
            100.0 * self.median_abs_rel_diff,
            100.0 * self.worst_rel_diff,
            self.worst_bin,
            self.n_bins_over,
            100.0 * LINEARITY_BIN_TOLERANCE,
        )
    }

    /// The warning of a failed check.
    pub fn warning(&self) -> String {
        format!(
            "yield uncertainties are linear (J C J^T) and not what parameter draws give ({}). Combine's --saveWithUncertainties is draw-based: rerun with --toys 2000 before comparing these uncertainties, or Z-scores made from them, with Combine",
            self.summary()
        )
    }

    fn to_json(&self) -> Value {
        json!({
            "draws": self.draws,
            "n_bins": self.n_bins,
            "median_rel_diff": self.median_rel_diff,
            "median_abs_rel_diff": self.median_abs_rel_diff,
            "worst_rel_diff": self.worst_rel_diff,
            "worst_bin": self.worst_bin,
            "n_bins_over": self.n_bins_over,
            "bin_tolerance": LINEARITY_BIN_TOLERANCE,
            "median_tolerance": LINEARITY_MEDIAN_TOLERANCE,
            "adequate": self.adequate,
        })
    }
}

/// Configuration for [`fit_diagnostics_options`].
#[derive(Debug, Clone)]
pub struct FitDiagnosticsOptions {
    /// Number of parameter draws for yield uncertainties (`0` = deterministic linear propagation).
    pub toys: usize,
    /// RNG seed for toy draws.
    pub seed: u64,
    /// Skip the signal-plus-background fit (`--skipSBFit`).
    pub skip_sb: bool,
    /// Apply RobustHesse covariance repair (`--robustHesse`).
    pub robust_hesse: bool,
    /// Scale factor applied to post-fit covariances (default `1.0`).
    pub cov_scale: f64,
    /// Compute 68% and 95% CL profile-likelihood intervals on the POI (`--do95`).
    pub do95: bool,
    /// Compute per-(channel, process) `norm_prefit`, `norm_fit_b`, `norm_fit_s` tables (`--saveNormalizations`).
    pub save_normalizations: bool,
    /// Record per-toy predicted bin totals and process normalizations (`--savePredictionsPerToy`).
    pub save_predictions_per_toy: bool,
    /// Initialize the S+B fit from the B-only best-fit nuisance parameters (`--initFromBonly`).
    pub init_from_bonly: bool,
}

impl Default for FitDiagnosticsOptions {
    fn default() -> Self {
        Self {
            toys: 0,
            seed: 1,
            skip_sb: false,
            robust_hesse: false,
            cov_scale: 1.0,
            do95: false,
            save_normalizations: false,
            save_predictions_per_toy: false,
            init_from_bonly: false,
        }
    }
}

/// Post-fit summary for one constrained nuisance parameter carrying its exact asymmetric 68% CL
/// profile-likelihood interval (`[lo, hi]`, `profile_err_lo = value - lo`,
/// `profile_err_hi = hi - value`) alongside its Hesse standard error (`INF-12`).
#[derive(Debug, Clone, PartialEq)]
pub struct NuisanceSummary {
    /// Parameter name.
    pub name: String,
    /// Best-fit value $\hat\theta$.
    pub value: f64,
    /// Symmetric Hesse standard error.
    pub hesse_err: f64,
    /// Lower profile-likelihood crossing $\theta_{\mathrm{lo}}$ ($\Delta\mathrm{NLL} = \text{rise}$).
    pub lo: f64,
    /// Upper profile-likelihood crossing $\theta_{\mathrm{hi}}$ ($\Delta\mathrm{NLL} = \text{rise}$).
    pub hi: f64,
    /// Non-negative lower profile error $\hat\theta - \theta_{\mathrm{lo}}$.
    pub profile_err_lo: f64,
    /// Non-negative upper profile error $\theta_{\mathrm{hi}} - \hat\theta$.
    pub profile_err_hi: f64,
}

impl NuisanceSummary {
    /// Serialize as JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "name": self.name,
            "value": self.value,
            "hesse_err": self.hesse_err,
            "lo": self.lo,
            "hi": self.hi,
            "profile_err_lo": self.profile_err_lo,
            "profile_err_hi": self.profile_err_hi,
        })
    }
}

/// Extended diagnostics configuration layering exact constrained-nuisance profile intervals
/// (`profile_nuisances`, defaulting `false` for speed) and explicit asymmetric POI profiling
/// (`profile_poi`, `INF-12`) onto [`FitDiagnosticsOptions`].
#[derive(Debug, Clone)]
pub struct ProfileDiagnosticsOptions {
    /// Standard `FitDiagnostics` options.
    pub base: FitDiagnosticsOptions,
    /// Compute exact asymmetric 68% CL profile-likelihood intervals `[lo, hi]` for every floating
    /// constrained nuisance parameter in `fit_b` and `fit_s` (default `false` for speed).
    pub profile_nuisances: bool,
    /// Explicit override for 68% CL asymmetric POI profile-likelihood interval (`None` preserves
    /// the default: enabled whenever `fit_s` converges and `robust_hesse` is `false`; `Some(true)`
    /// computes the exact asymmetric profile interval even alongside `robust_hesse`).
    pub profile_poi: Option<bool>,
    /// Profile NLL rise used for nuisance intervals (default [`DELTA_NLL_68`] = `0.5`).
    pub delta_nll: f64,
    /// Linear mode (`base.toys == 0`): check each post-fit fit's linear yield uncertainties against
    /// [`LINEARITY_CHECK_DRAWS`] parameter draws and warn when they differ (default `true`).
    pub linearity_check: bool,
}

impl Default for ProfileDiagnosticsOptions {
    fn default() -> Self {
        Self {
            base: FitDiagnosticsOptions::default(),
            profile_nuisances: false,
            profile_poi: None,
            delta_nll: DELTA_NLL_68,
            linearity_check: true,
        }
    }
}

/// Pre-fit, background-only and signal-plus-background results.
#[derive(Debug, Clone)]
pub struct Diagnostics {
    /// The bins, in the card's order.
    pub bins: Vec<String>,
    /// Observed count of each bin.
    pub data: Vec<f64>,
    /// The model's parameter names (the fits' fixed parameters are those not in their `names`).
    pub names: Vec<String>,
    /// Pre-fit yields (nuisances at their global observables, r = 1, the constraints' widths).
    pub prefit: Yields,
    /// The background-only fit (r = 0).
    pub fit_b: FitEntry,
    /// The signal-plus-background fit (r free, >= 0), unless skipped.
    pub fit_s: Option<FitEntry>,
    /// 68% CL profile-likelihood lower error on the POI (`r_hat - r_lo_68`), computed by default
    /// whenever `fit_s` converges and `robust_hesse` is false.
    pub r_err_68_lo: Option<f64>,
    /// 68% CL profile-likelihood upper error on the POI (`r_hi_68 - r_hat`), computed by default
    /// whenever `fit_s` converges and `robust_hesse` is false.
    pub r_err_68_hi: Option<f64>,
    /// 95% CL profile-likelihood lower error on the POI (`r_hat - r_lo_95`), when `do95` is enabled.
    pub r_err_95_lo: Option<f64>,
    /// 95% CL profile-likelihood upper error on the POI (`r_hi_95 - r_hat`), when `do95` is enabled.
    pub r_err_95_hi: Option<f64>,
    /// Pre-fit per-(channel, process) integrated normalizations (`--saveNormalizations`).
    pub norm_prefit: Option<Vec<NormEntry>>,
    /// B-only post-fit per-(channel, process) integrated normalizations (`--saveNormalizations`).
    pub norm_fit_b: Option<Vec<NormEntry>>,
    /// S+B post-fit per-(channel, process) integrated normalizations (`--saveNormalizations`).
    pub norm_fit_s: Option<Vec<NormEntry>>,
    /// Per-toy predicted yields and normalizations (`--savePredictionsPerToy`).
    pub predictions_per_toy: Option<ToyPredictions>,
    /// Structured pre-fit nuisance means, uncertainties, and prior covariance (`nuisances_prefit_res`).
    pub nuisances_prefit_res: Option<NuisancesPrefitRes>,
    /// Whether the S+B fit was initialized from the B-only best-fit nuisance parameters (`--initFromBonly`).
    pub initialized_from_bonly: bool,
    /// Names of signal processes in the model (process index <= 0), used by stack plots to separate signal from background.
    pub signal_processes: Vec<String>,
    /// Per-bin mask flags (`true` = masked channel excluded from the fit and saturated chi2).
    pub masked_bins: Vec<bool>,
    /// Gaussian-constrained nuisance parameters as `(name, prior_mean, prior_sigma)` for pull plots.
    pub gaussian_nuisances: Vec<(String, f64, f64)>,
    /// Exact asymmetric 68% CL profile-likelihood intervals for floating constrained nuisances
    /// in the B-only fit (`fit_b`), populated when `ProfileDiagnosticsOptions::profile_nuisances` is enabled.
    pub nuisance_profiles_b: Option<Vec<NuisanceSummary>>,
    /// Exact asymmetric 68% CL profile-likelihood intervals for floating constrained nuisances
    /// in the S+B fit (`fit_s`), populated when `ProfileDiagnosticsOptions::profile_nuisances` is enabled.
    pub nuisance_profiles_s: Option<Vec<NuisanceSummary>>,
    /// Parameter draws behind every yield uncertainty (`0`: linear propagation, J C J^T).
    pub uncertainty_toys: usize,
    /// Seed of those draws.
    pub uncertainty_seed: u64,
    /// Linear mode: the check of `fit_b`'s yield uncertainties against parameter draws.
    pub linearity_b: Option<LinearityCheck>,
    /// Linear mode: the same check of `fit_s`.
    pub linearity_s: Option<LinearityCheck>,
}

impl Diagnostics {
    /// Look up one B-only profiled nuisance summary by parameter name.
    pub fn nuisance_profile_b(&self, name: &str) -> Option<&NuisanceSummary> {
        self.nuisance_profiles_b
            .as_ref()
            .and_then(|v| v.iter().find(|n| n.name == name))
    }

    /// Look up one S+B profiled nuisance summary by parameter name.
    pub fn nuisance_profile_s(&self, name: &str) -> Option<&NuisanceSummary> {
        self.nuisance_profiles_s
            .as_ref()
            .and_then(|v| v.iter().find(|n| n.name == name))
    }

    /// The yields of `which`: "prefit", "fit_b" or "fit_s".
    pub fn yields_of(&self, which: &str) -> Option<&Yields> {
        match which {
            "prefit" => Some(&self.prefit),
            "fit_b" => Some(&self.fit_b.yields),
            "fit_s" => self.fit_s.as_ref().map(|f| &f.yields),
            _ => None,
        }
    }

    /// The whole result as JSON, laid out as the Python reference writes `diagnostics.json`.
    pub fn to_json(&self) -> Value {
        let mut data = Map::new();
        for (b, n) in self.bins.iter().zip(&self.data) {
            data.insert(b.clone(), json!(n));
        }
        let mut out = Map::new();
        out.insert("bins".into(), json!(self.bins));
        out.insert("data".into(), Value::Object(data));
        let mut linearity = Map::new();
        for (which, check) in [("fit_b", &self.linearity_b), ("fit_s", &self.linearity_s)] {
            if let Some(c) = check {
                linearity.insert(which.into(), c.to_json());
            }
        }
        out.insert(
            "yield_uncertainty".into(),
            json!({
                "method": if self.uncertainty_toys > 0 { "toys" } else { "linear" },
                "toys": self.uncertainty_toys,
                "seed": self.uncertainty_seed,
                "linearity_check": linearity,
            }),
        );
        out.insert(
            "prefit".into(),
            json!({"bins": self.bins_json(&self.prefit)}),
        );
        out.insert("fit_b".into(), self.entry_json(&self.fit_b));
        if let Some(fs) = &self.fit_s {
            out.insert("fit_s".into(), self.entry_json(fs));
        }
        if let (Some(lo68), Some(hi68)) = (self.r_err_68_lo, self.r_err_68_hi) {
            out.insert("r_err_68_lo".into(), json!(lo68));
            out.insert("r_err_68_hi".into(), json!(hi68));
        }
        if let (Some(lo95), Some(hi95)) = (self.r_err_95_lo, self.r_err_95_hi) {
            out.insert("r_err_95_lo".into(), json!(lo95));
            out.insert("r_err_95_hi".into(), json!(hi95));
        }
        if let Some(norms) = &self.norm_prefit {
            out.insert("norm_prefit".into(), norms_json(norms));
        }
        if let Some(norms) = &self.norm_fit_b {
            out.insert("norm_fit_b".into(), norms_json(norms));
        }
        if let Some(norms) = &self.norm_fit_s {
            out.insert("norm_fit_s".into(), norms_json(norms));
        }
        if let Some(preds) = &self.predictions_per_toy {
            out.insert("predictions_per_toy".into(), preds.to_json());
        }
        if let Some(prefit_res) = &self.nuisances_prefit_res {
            out.insert("nuisances_prefit_res".into(), prefit_res.to_json());
        }
        if self.initialized_from_bonly {
            out.insert("initialized_from_bonly".into(), json!(true));
        }
        if let Some(pb) = &self.nuisance_profiles_b {
            out.insert(
                "nuisance_profiles_b".into(),
                Value::Array(pb.iter().map(NuisanceSummary::to_json).collect()),
            );
        }
        if let Some(ps) = &self.nuisance_profiles_s {
            out.insert(
                "nuisance_profiles_s".into(),
                Value::Array(ps.iter().map(NuisanceSummary::to_json).collect()),
            );
        }
        Value::Object(out)
    }

    fn bins_json(&self, y: &Yields) -> Value {
        let mut bins = Map::new();
        for (name, b) in self.bins.iter().zip(&y.bins) {
            let mut processes = Map::new();
            for (p, v) in &b.processes {
                processes.insert(p.clone(), json!(v));
            }
            bins.insert(
                name.clone(),
                json!({
                    "processes": processes,
                    "total_background": b.total_background,
                    "total_signal": b.total_signal,
                    "total": b.total,
                }),
            );
        }
        Value::Object(bins)
    }

    fn entry_json(&self, entry: &FitEntry) -> Value {
        let res = &entry.result;
        let mut parameters = Map::new();
        for (i, n) in res.names.iter().enumerate() {
            parameters.insert(
                n.clone(),
                json!({"value": res.values[i], "error": res.errors[i]}),
            );
        }
        let mut fixed = Map::new();
        for (i, n) in self.names.iter().enumerate() {
            if !res.names.contains(n) {
                fixed.insert(n.clone(), json!(res.point[i]));
            }
        }
        let mut warnings = res.warnings.clone();
        if !entry.covariance_valid() {
            warnings.push(
                "yield uncertainties are undefined (NaN): parameter covariance is non-finite (Hessian not positive definite); try --robust-hesse or fix degenerate parameters"
                    .to_string(),
            );
        }
        json!({
            "nll": res.nll, "edm": res.edm, "converged": res.converged, "message": res.message,
            "warnings": warnings,
            "parameters": parameters,
            "fixed": fixed,
            "bins": self.bins_json(&entry.yields),
            "correlation": correlation(res),
        })
    }
}

fn norms_json(norms: &[NormEntry]) -> Value {
    let mut map = Map::new();
    for entry in norms {
        map.insert(
            format!("{}/{}", entry.channel, entry.process),
            entry.to_json(),
        );
    }
    Value::Object(map)
}

/// The fit's correlation matrix, rounded to 6 decimals: `{"names": [..], "matrix": [[..], ..]}`.
fn correlation(res: &FitResult) -> Value {
    let n = res.names.len();
    let d: Vec<f64> = (0..n)
        .map(|i| {
            let v = res.covariance[(i, i)];
            if v.is_finite() {
                v.max(1e-300).sqrt()
            } else {
                f64::NAN
            }
        })
        .collect();
    let matrix: Vec<Vec<f64>> = (0..n)
        .map(|r| {
            (0..n)
                .map(|c| {
                    let v = res.covariance[(r, c)] / (d[r] * d[c]);
                    (v * 1e6).round_ties_even() / 1e6 // NumPy's round(6)
                })
                .collect()
        })
        .collect();
    json!({"names": res.names, "matrix": matrix})
}

/// Profile-likelihood crossing search in the POI (`Model::poi`) at a given `rise` in NLL
/// (`DELTA_NLL_68 = 0.5` for 68% CL, `delta_nll_95() ≈ 1.92072941` for 95% CL).
///
/// Returns `(err_lo, err_hi)` — both non-negative magnitudes (`r_hat - r_lo`, `r_hi - r_hat`) —
/// clamped to `model.bounds[poi]` if a bound is reached before the profile NLL rises by `rise`.
pub fn profile_poi_interval(
    model: &Model,
    best: &FitResult,
    rise: f64,
) -> Result<(f64, f64), String> {
    let metric = Metric::from_model(model, &best.point, &[]);
    profile_poi_interval_with_metric(model, best, rise, metric.as_ref())
}

fn profile_poi_interval_with_metric(
    model: &Model,
    best: &FitResult,
    rise: f64,
    metric: Option<&Metric>,
) -> Result<(f64, f64), String> {
    if !(rise.is_finite() && rise > 0.0) {
        return Err(format!(
            "profile_poi_interval: rise must be finite and positive, got {rise}"
        ));
    }
    let Some(mut scan) = PoiProfile::new(model, best, metric)? else {
        return Ok((0.0, 0.0));
    };
    scan.interval(rise)
}

struct PoiProfile<'a> {
    model: &'a Model,
    name: String,
    k: usize,
    best: &'a FitResult,
    metric: Option<&'a Metric>,
    solutions: Vec<(f64, f64, Vec<f64>)>,
}

impl<'a> PoiProfile<'a> {
    fn new(
        model: &'a Model,
        best: &'a FitResult,
        metric: Option<&'a Metric>,
    ) -> Result<Option<Self>, String> {
        let poi = model.poi.clone();
        if !best.names.iter().any(|n| n == &poi) {
            return Ok(None);
        }
        let k = model
            .names
            .iter()
            .position(|n| n == &poi)
            .ok_or_else(|| format!("profile_poi_interval: POI '{poi}' not found in model"))?;
        if best.point.len() != model.names.len() {
            return Err(format!(
                "profile_poi_interval: FitResult point length {} does not match model parameter count {}",
                best.point.len(),
                model.names.len()
            ));
        }
        let x0 = best.point[k];
        if !x0.is_finite() || !best.nll.is_finite() {
            return Err("profile_poi_interval: best-fit POI value or NLL is non-finite".into());
        }
        Ok(Some(Self {
            model,
            name: poi,
            k,
            best,
            metric,
            solutions: vec![(x0, best.nll, best.point.clone())],
        }))
    }

    fn interval(&mut self, rise: f64) -> Result<(f64, f64), String> {
        if !(rise.is_finite() && rise > 0.0) {
            return Err(format!(
                "profile_poi_interval: rise must be finite and positive, got {rise}"
            ));
        }
        let x0 = self.best.point[self.k];
        let (lo_bound, hi_bound) = self.model.bounds[self.k];
        let r_lo = self.crossing(-1.0, rise, lo_bound, hi_bound)?;
        let r_hi = self.crossing(1.0, rise, lo_bound, hi_bound)?;
        if !r_lo.is_finite() || !r_hi.is_finite() {
            return Err(format!(
                "profile_poi_interval: non-finite crossing bounds ({r_lo}, {r_hi})"
            ));
        }
        Ok(((x0 - r_lo).max(0.0), (r_hi - x0).max(0.0)))
    }

    /// Evaluate the profiled NLL at `self.name = value` using Hessian-preconditioned covariance-free
    /// [`minimize`] with the warm [`Metric`], retrying from `best.point` only when needed for
    /// multi-basin safety and falling back to full [`fit`] only if `!res.converged || !res.nll.is_finite()`
    /// (`PROP-06`).
    fn at(&mut self, value: f64) -> Result<f64, String> {
        if let Some(&(_, nll, _)) = self.solutions.iter().find(|(x, _, _)| *x == value) {
            return Ok(nll);
        }
        let mut near = 0;
        for (i, (x, _, _)) in self.solutions.iter().enumerate() {
            if (x - value).abs() < (self.solutions[near].0 - value).abs() {
                near = i;
            }
        }
        let fixed = [(self.name.clone(), value)];
        let mut res = minimize(
            self.model,
            &fixed,
            Some(&self.solutions[near].2),
            self.metric,
        )?;
        if self.solutions[near].0 != self.best.point[self.k] {
            let cached: Vec<(f64, f64)> = self.solutions.iter().map(|&(x, f, _)| (x, f)).collect();
            if should_retry_from_best(
                value,
                Some(res.nll),
                res.converged,
                self.best.point[self.k],
                self.best.nll,
                &cached,
            ) {
                let alt = minimize(self.model, &fixed, Some(&self.best.point), self.metric)?;
                if alt.nll.is_finite() && (!res.nll.is_finite() || alt.nll < res.nll) {
                    res = alt;
                }
            }
        }
        if !res.converged || !res.nll.is_finite() {
            let start_pt = if res.nll.is_finite() {
                &res.point
            } else {
                &self.best.point
            };
            if let Ok(fb) = fit(self.model, &fixed, Some(start_pt), &crate::quiet) {
                if fb.nll.is_finite() && (!res.nll.is_finite() || fb.nll <= res.nll) {
                    res.point = fb.point;
                    res.nll = fb.nll;
                    res.converged = fb.converged;
                }
            }
        }
        if res.nll.is_finite() {
            match self.solutions.iter_mut().find(|(x, _, _)| *x == value) {
                Some(entry) => {
                    entry.1 = res.nll;
                    entry.2 = res.point.clone();
                }
                None => self.solutions.push((value, res.nll, res.point.clone())),
            }
        }
        Ok(res.nll)
    }

    fn crossing(&mut self, direction: f64, rise: f64, lo: f64, hi: f64) -> Result<f64, String> {
        let x0 = self.best.point[self.k];
        if direction < 0.0 && x0 <= lo + 1e-12 {
            return Ok(lo);
        }
        if direction > 0.0 && x0 >= hi - 1e-12 {
            return Ok(hi);
        }
        let min_nll = self.best.nll;
        let sigma = self
            .best
            .names
            .iter()
            .position(|n| n == &self.name)
            .map(|i| self.best.errors[i])
            .filter(|e| e.is_finite() && *e > 1e-6)
            .unwrap_or(0.5);
        let mut step = sigma * (2.0 * rise).sqrt().max(0.25);
        let mut a = x0;
        for _ in 0..50 {
            let b = (x0 + direction * step).clamp(lo, hi);
            let nll_b = self.at(b)?;
            if !nll_b.is_finite() {
                // Stepped outside the finite-NLL domain: bisect back to a finite bracket.
                let (mut fin, mut inf_pt) = (a, b);
                let mut hi_fin = None;
                for _ in 0..40 {
                    let mid = 0.5 * (fin + inf_pt);
                    let nm = self.at(mid)?;
                    if !nm.is_finite() {
                        inf_pt = mid;
                    } else if nm - min_nll - rise > 0.0 {
                        hi_fin = Some(mid);
                        break;
                    } else {
                        fin = mid;
                    }
                    if (inf_pt - fin).abs() <= 1e-7 * (1.0 + fin.abs()) {
                        return Ok(fin);
                    }
                }
                if let Some(end) = hi_fin {
                    let mut fit_err: Option<String> = None;
                    let mut f = |v: f64| {
                        if fit_err.is_some() {
                            return f64::NAN;
                        }
                        match self.at(v) {
                            Ok(nll) => {
                                if nll.is_finite() {
                                    nll - min_nll - rise
                                } else {
                                    1e30
                                }
                            }
                            Err(e) => {
                                fit_err = Some(e);
                                f64::NAN
                            }
                        }
                    };
                    let root = brentq(&mut f, fin.min(end), fin.max(end), 1e-6, 1e-6, 100);
                    if let Some(e) = fit_err {
                        return Err(e);
                    }
                    return root;
                }
                return Ok(fin);
            }
            if nll_b - min_nll - rise > 0.0 {
                let mut fit_err: Option<String> = None;
                let mut f = |v: f64| {
                    if fit_err.is_some() {
                        return f64::NAN;
                    }
                    match self.at(v) {
                        Ok(nll) => {
                            if nll.is_finite() {
                                nll - min_nll - rise
                            } else {
                                1e30
                            }
                        }
                        Err(e) => {
                            fit_err = Some(e);
                            f64::NAN
                        }
                    }
                };
                let root = brentq(&mut f, a.min(b), a.max(b), 1e-6, 1e-6, 100);
                if let Some(e) = fit_err {
                    return Err(e);
                }
                return root;
            }
            if (direction < 0.0 && b <= lo) || (direction > 0.0 && b >= hi) {
                return Ok(b);
            }
            a = b;
            step *= 2.0;
        }
        Ok(a)
    }
}

/// Fixed parameter specification for the background-only (`fit_b`) fit.
///
/// Fixes all model POIs (`model.pois`, falling back to `model.poi` if `pois` is empty) to `0.0`
/// so every signal component is zeroed in the background-only hypothesis (preserving the
/// `REV-PHYS-08.3` multi-POI contract). Shared between [`fit_diagnostics_options`] and
/// [`crate::postfit_shapes::compute_postfit_shapes`] so both engines produce identical `fit_b`
/// shapes on multi-POI models (`INF-09`). Note: CMS Combine's `FitDiagnostics.cc` fixes only the
/// primary POI; when multiple POIs are present, callers log a note documenting that all POIs are
/// fixed to `0`.
pub fn background_only_fixed(model: &Model) -> Vec<(String, f64)> {
    if model.pois.is_empty() {
        vec![(model.poi.clone(), 0.0)]
    } else {
        model
            .pois
            .iter()
            .map(|&idx| (model.names[idx].clone(), 0.0))
            .collect()
    }
}

#[allow(clippy::too_many_arguments)]
fn fit_entry_detailed(
    model: &Model,
    label: &str,
    mut result: FitResult,
    toys: usize,
    seed: u64,
    scale: f64,
    mut extras: YieldExtras,
    check_linearity: bool,
    log: &dyn Fn(&str),
) -> Result<(FitEntry, DetailedYields, Option<LinearityCheck>), String> {
    let cov = full_covariance(model, &result) * scale;
    extras.allow_nan_covariance = toys == 0;
    let detail = yields_detailed(model, &result.point, &cov, toys, seed, false, scale, extras)
        .map_err(|e| {
            if !result.converged {
                let msg = format!(
                    "{label}: fit did not converge ({}; EDM = {}); {e}",
                    result.message,
                    g(result.edm, 4)
                );
                log(&format!("  WARNING: {msg}"));
                msg
            } else {
                format!("{label}: {e}")
            }
        })?;
    if !detail.cov_valid {
        result.converged = false;
        let reason = detail
            .cov_warning
            .as_deref()
            .unwrap_or("parameter covariance is non-finite (Hessian not positive definite)");
        let warn_msg = format!("{label}: yield uncertainties are undefined (NaN): {reason}");
        log(&format!("  WARNING: {warn_msg}"));
    }
    // Linear mode: the same covariance, propagated by draws as Combine does; say so when the two differ.
    let mut linearity = None;
    let has_comparable = detail
        .yields
        .bins
        .iter()
        .any(|b| is_comparable_bin(b.total[0], b.total[1]));
    if check_linearity && toys == 0 && detail.cov_valid && has_comparable {
        let check_extras = YieldExtras {
            bin_totals_only: true,
            ..YieldExtras::default()
        };
        match yields_detailed(
            model,
            &result.point,
            &cov,
            LINEARITY_CHECK_DRAWS,
            seed,
            false,
            scale,
            check_extras,
        ) {
            Ok(drawn) => {
                linearity = LinearityCheck::compare(
                    &model.bins,
                    &detail.yields,
                    &drawn.yields,
                    LINEARITY_CHECK_DRAWS,
                );
                if let Some(check) = &linearity {
                    if check.adequate {
                        log(&format!(
                            "  linear yield uncertainties checked ({})",
                            check.summary()
                        ));
                    } else {
                        let msg = check.warning();
                        log(&format!("  WARNING: {label}: {msg}"));
                        result.warnings.push(msg);
                    }
                } else {
                    let n_non_finite = detail
                        .yields
                        .bins
                        .iter()
                        .zip(&drawn.yields.bins)
                        .filter(|(l, d)| {
                            is_comparable_bin(l.total[0], l.total[1]) && !d.total[1].is_finite()
                        })
                        .count();
                    if n_non_finite > 0 {
                        let msg = format!(
                            "yield uncertainties are linear (J C J^T) and not what parameter draws give ({LINEARITY_CHECK_DRAWS} draws produced non-finite draw-based errors in {n_non_finite} bin(s)). Combine's --saveWithUncertainties is draw-based: rerun with --toys 2000 before comparing these uncertainties, or Z-scores made from them, with Combine"
                        );
                        log(&format!("  WARNING: {label}: {msg}"));
                        result.warnings.push(msg);
                    }
                }
            }
            Err(e) => log(&format!(
                "  note: {label}: linear yield uncertainties not checked against draws ({e})"
            )),
        }
    }
    let entry = FitEntry {
        result,
        yields: detail.yields.clone(),
    };
    Ok((entry, detail, linearity))
}

/// Pre-fit, background-only and (unless `skip_sb`) signal-plus-background results. `toys` > 0: yield errors from
/// that many draws, seeded with `seed`. The fits report their steps through `log`.
pub fn fit_diagnostics(
    model: &Model,
    toys: usize,
    seed: u64,
    skip_sb: bool,
    log: &dyn Fn(&str),
) -> Result<Diagnostics, String> {
    fit_diagnostics_with(model, toys, seed, skip_sb, false, log)
}

/// `fit_diagnostics`; `robust`: covariances as Combine's `--robustHesse` makes them.
pub fn fit_diagnostics_with(
    model: &Model,
    toys: usize,
    seed: u64,
    skip_sb: bool,
    robust: bool,
    log: &dyn Fn(&str),
) -> Result<Diagnostics, String> {
    fit_diagnostics_scaled(model, toys, seed, skip_sb, robust, 1.0, log)
}

/// Fast covariance-free 1D profile scan for an arbitrary parameter `name` while holding any
/// additional `fixed` parameters (e.g. all POIs fixed to `0` during `fit_b`) constant.
struct ParamProfileScan<'a> {
    model: &'a Model,
    name: String,
    k: usize,
    best: &'a FitResult,
    base_fixed: &'a [(String, f64)],
    metric: Option<&'a Metric>,
    solutions: Vec<(f64, f64, Vec<f64>)>,
}

impl<'a> ParamProfileScan<'a> {
    fn new(
        model: &'a Model,
        name: &str,
        best: &'a FitResult,
        base_fixed: &'a [(String, f64)],
        metric: Option<&'a Metric>,
    ) -> Result<Self, String> {
        let k = model
            .names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| format!("profile_parameter_interval: unknown parameter '{name}'"))?;
        Ok(Self {
            model,
            name: name.to_string(),
            k,
            best,
            base_fixed,
            metric,
            solutions: vec![(best.point[k], best.nll, best.point.clone())],
        })
    }

    fn at(&mut self, value: f64) -> Result<MinimizeResult, String> {
        if let Some(&(_, nll, ref pt)) = self.solutions.iter().find(|(x, _, _)| *x == value) {
            return Ok(MinimizeResult {
                point: pt.clone(),
                nll,
                evaluations: 0,
                converged: true,
                at_bound: Vec::new(),
                warnings: Vec::new(),
            });
        }
        let mut near = 0;
        for (i, (x, _, _)) in self.solutions.iter().enumerate() {
            if (x - value).abs() < (self.solutions[near].0 - value).abs() {
                near = i;
            }
        }
        let mut fixed = Vec::with_capacity(self.base_fixed.len() + 1);
        fixed.extend_from_slice(self.base_fixed);
        fixed.push((self.name.clone(), value));
        let mut res = minimize(
            self.model,
            &fixed,
            Some(&self.solutions[near].2),
            self.metric,
        )?;
        if self.solutions[near].0 != self.best.point[self.k] {
            let cached: Vec<(f64, f64)> = self.solutions.iter().map(|&(x, f, _)| (x, f)).collect();
            if should_retry_from_best(
                value,
                Some(res.nll),
                res.converged,
                self.best.point[self.k],
                self.best.nll,
                &cached,
            ) {
                let alt = minimize(self.model, &fixed, Some(&self.best.point), self.metric)?;
                if alt.nll.is_finite() && (!res.nll.is_finite() || alt.nll < res.nll) {
                    res = alt;
                }
            }
        }
        if res.nll.is_finite() {
            match self.solutions.iter_mut().find(|(x, _, _)| *x == value) {
                Some(entry) => {
                    entry.1 = res.nll;
                    entry.2 = res.point.clone();
                }
                None => self.solutions.push((value, res.nll, res.point.clone())),
            }
        }
        Ok(res)
    }

    fn crossing(
        &mut self,
        direction: f64,
        step: f64,
        lo: f64,
        hi: f64,
        level: f64,
    ) -> Result<f64, String> {
        let x0 = self.best.point[self.k];
        if direction < 0.0 && x0 <= lo + 1e-12 {
            return Ok(lo);
        }
        if direction > 0.0 && x0 >= hi - 1e-12 {
            return Ok(hi);
        }
        let min_nll = self.best.nll;
        let (mut a, mut b) = (x0, x0 + direction * step);
        for _ in 0..45 {
            b = b.max(lo).min(hi);
            let nll_b = self.at(b)?.nll;
            let dnll_b = nll_b - min_nll;
            if dnll_b - level > 0.0 || !nll_b.is_finite() {
                let mut f_b = b;
                if !nll_b.is_finite() {
                    let (mut finite_end, mut inf_end) = (a, b);
                    for _ in 0..40 {
                        let mid = 0.5 * (finite_end + inf_end);
                        let nm = self.at(mid)?.nll;
                        if nm.is_finite() {
                            if nm - min_nll - level > 0.0 {
                                f_b = mid;
                                break;
                            }
                            finite_end = mid;
                        } else {
                            inf_end = mid;
                        }
                        f_b = finite_end;
                    }
                    if self.at(f_b)?.nll - min_nll - level <= 0.0 {
                        return Ok(f_b);
                    }
                    a = finite_end;
                } else if a == x0 && dnll_b > level {
                    let frac = ((level / dnll_b).sqrt() * 0.97).clamp(0.1, 0.99);
                    let inner = (x0 + (b - x0) * frac).clamp(lo, hi);
                    if (inner - a).abs() > 1e-9 && (b - inner).abs() > 1e-9 {
                        let nll_in = self.at(inner)?.nll;
                        if nll_in.is_finite() {
                            let f_in = nll_in - min_nll - level;
                            if f_in < 0.0 {
                                a = inner;
                            } else if f_in > 0.0 {
                                f_b = inner;
                            } else {
                                return Ok(inner);
                            }
                        }
                    }
                }
                let mut fit_err: Option<String> = None;
                let mut f = |v: f64| match self.at(v) {
                    Ok(res) => res.nll - min_nll - level,
                    Err(e) => {
                        if fit_err.is_none() {
                            fit_err = Some(e);
                        }
                        f64::NAN
                    }
                };
                let root = brentq(&mut f, a.min(f_b), a.max(f_b), 1e-6, 1e-6, 100);
                if let Some(e) = fit_err {
                    return Err(e);
                }
                return root;
            }
            if b == lo || b == hi {
                return Ok(b);
            }
            let factor = if dnll_b > 0.05 * level {
                ((level / dnll_b).sqrt() * 1.03).clamp(1.03, 2.0)
            } else {
                2.0
            };
            (a, b) = (b, x0 + factor * (b - x0));
        }
        Ok(b)
    }
}

fn profile_parameter_with_metric(
    model: &Model,
    name: &str,
    best: &FitResult,
    fixed: &[(String, f64)],
    metric: Option<&Metric>,
    rise: f64,
) -> Result<[f64; 3], String> {
    if !(rise.is_finite() && rise > 0.0) {
        return Err(format!(
            "profile_parameter_interval: rise must be finite and > 0, got {rise}"
        ));
    }
    if best.point.len() != model.names.len() {
        return Err(format!(
            "profile_parameter_interval: FitResult point length {} does not match model parameter count {}",
            best.point.len(),
            model.names.len()
        ));
    }
    let k = model
        .names
        .iter()
        .position(|n| n == name)
        .ok_or_else(|| format!("profile_parameter_interval: unknown parameter '{name}'"))?;
    let x0 = best.point[k];
    if !x0.is_finite() || !best.nll.is_finite() {
        return Err(format!(
            "profile_parameter_interval: non-finite best fit for '{name}'"
        ));
    }
    let (lo_b, hi_b) = model.bounds[k];
    let sigma = best
        .names
        .iter()
        .position(|n| n == name)
        .map(|i| best.errors[i])
        .filter(|e| e.is_finite() && *e > 1e-6)
        .unwrap_or_else(|| {
            if lo_b.is_finite() && hi_b.is_finite() && hi_b > lo_b {
                0.1 * (hi_b - lo_b)
            } else {
                x0.abs().max(1.0) * 0.5
            }
        });
    let step = sigma * (2.0 * rise).sqrt().max(0.25);
    let mut scan = ParamProfileScan::new(model, name, best, fixed, metric)?;
    let lo = scan.crossing(-1.0, step, lo_b, hi_b, rise)?;
    let hi = scan.crossing(1.0, step, lo_b, hi_b, rise)?;
    Ok([lo, x0, hi])
}

/// Compute the exact 1D profile-likelihood interval `[lo, best_val, hi]` for parameter `name`
/// at NLL rise `rise` (e.g. `DELTA_NLL_68 = 0.5`), holding any `fixed` parameters constant
/// (e.g. [`background_only_fixed`] when profiling nuisances in `fit_b`).
pub fn profile_parameter_interval(
    model: &Model,
    name: &str,
    best: &FitResult,
    fixed: &[(String, f64)],
    rise: f64,
) -> Result<[f64; 3], String> {
    let metric = Metric::from_model(model, &best.point, fixed);
    profile_parameter_with_metric(model, name, best, fixed, metric.as_ref(), rise)
}

/// Compute exact asymmetric profile-likelihood intervals (`[lo, hi]`, `profile_err_lo`,
/// `profile_err_hi`) in parallel for every floating constrained non-POI nuisance parameter in
/// `best`, holding `fixed` parameters constant (`INF-12`).
pub fn profile_constrained_nuisances(
    model: &Model,
    best: &FitResult,
    fixed: &[(String, f64)],
    delta_nll: f64,
) -> Result<Vec<NuisanceSummary>, String> {
    profile_constrained_nuisances_with_metric(model, best, fixed, None, delta_nll)
}

fn profile_constrained_nuisances_with_metric(
    model: &Model,
    best: &FitResult,
    fixed: &[(String, f64)],
    existing_metric: Option<&Metric>,
    delta_nll: f64,
) -> Result<Vec<NuisanceSummary>, String> {
    use rayon::prelude::*;

    if !(delta_nll.is_finite() && delta_nll > 0.0) {
        return Err(format!(
            "profile_constrained_nuisances: delta_nll must be finite and > 0, got {delta_nll}"
        ));
    }
    let poi_idx = model.names.iter().position(|n| n == &model.poi);
    let targets: Vec<(usize, String)> = best
        .names
        .iter()
        .enumerate()
        .filter_map(|(fit_i, name)| {
            let model_k = model.names.iter().position(|n| n == name)?;
            if model.pois.contains(&model_k) || poi_idx == Some(model_k) {
                return None;
            }
            if !model.is_constrained(model_k) {
                return None;
            }
            Some((fit_i, name.clone()))
        })
        .collect();
    if targets.is_empty() {
        return Ok(Vec::new());
    }
    let owned_metric = if existing_metric.is_none() {
        Metric::from_model(model, &best.point, fixed)
    } else {
        None
    };
    let metric = existing_metric.or(owned_metric.as_ref());
    targets
        .par_iter()
        .map(|(fit_i, name)| {
            let [lo, value, hi] =
                profile_parameter_with_metric(model, name, best, fixed, metric, delta_nll)?;
            Ok(NuisanceSummary {
                name: name.clone(),
                value,
                hesse_err: best.errors[*fit_i],
                lo,
                hi,
                profile_err_lo: (value - lo).max(0.0),
                profile_err_hi: (hi - value).max(0.0),
            })
        })
        .collect()
}

/// Full-featured `FitDiagnostics` supporting `--do95`, `--saveNormalizations`,
/// `--savePredictionsPerToy`, `--initFromBonly`, `--robustHesse`, and structured
/// `nuisances_prefit_res`.
pub fn fit_diagnostics_options(
    model: &Model,
    options: &FitDiagnosticsOptions,
    log: &dyn Fn(&str),
) -> Result<Diagnostics, String> {
    fit_diagnostics_profiled(
        model,
        &ProfileDiagnosticsOptions {
            base: options.clone(),
            ..ProfileDiagnosticsOptions::default()
        },
        log,
    )
}

/// Full-featured `FitDiagnostics` with optional exact asymmetric 68% CL profile-likelihood
/// intervals on constrained nuisances (`options.profile_nuisances`, defaulting `false`) and
/// configurable POI profile interval computation (`options.profile_poi`, `INF-12`).
pub fn fit_diagnostics_profiled(
    model: &Model,
    profile_opts: &ProfileDiagnosticsOptions,
    log: &dyn Fn(&str),
) -> Result<Diagnostics, String> {
    let options = &profile_opts.base;
    if profile_opts.profile_nuisances
        && !(profile_opts.delta_nll.is_finite() && profile_opts.delta_nll > 0.0)
    {
        return Err(format!(
            "fit_diagnostics_profiled: delta_nll must be finite and > 0, got {}",
            profile_opts.delta_nll
        ));
    }
    for (i, &n) in model.n_obs.iter().enumerate() {
        try_garwood(n).map_err(|e| {
            format!(
                "fit_diagnostics: invalid observation in bin '{}': {e}",
                model.bins[i]
            )
        })?;
    }
    let poi = model.poi.clone();
    let prior = prior_covariance(model);
    let nuisances_prefit_res = Some(prefit_nuisance_summary(model));
    let extras = YieldExtras {
        norms: options.save_normalizations,
        process_covariances: false,
        toy_predictions: options.save_predictions_per_toy,
        allow_nan_covariance: false,
        bin_totals_only: false,
    };
    // pre-fit: the parameters where the model starts, r = 1 (Combine's `preFitValue`)
    let prefit_detail = yields_detailed(
        model,
        &model.with_value(&model.initial, &poi, 1.0)?,
        &prior,
        options.toys,
        options.seed,
        true,
        1.0,
        extras,
    )?;
    let b_only_fixed = background_only_fixed(model);
    if b_only_fixed.len() > 1 {
        let names: Vec<&str> = b_only_fixed.iter().map(|(n, _)| n.as_str()).collect();
        log(&format!(
            "note: background-only fit fixes all POIs [{}] = 0 (note: CMS Combine FitDiagnostics fixes only primary POI '{}')",
            names.join(", "),
            poi
        ));
        log(&format!(
            "background-only fit (all POIs [{}] = 0):",
            names.join(", ")
        ));
    } else {
        log(&format!("background-only fit ({poi} = 0):"));
    }
    let mut fb = fit(model, &b_only_fixed, None, log)?;
    if options.robust_hesse {
        crate::robust_hesse::apply(model, &mut fb, log);
    }
    let fb_point = fb.point.clone();
    let (fit_b, fit_b_detail, linearity_b) = fit_entry_detailed(
        model,
        "FitDiagnostics (fit_b)",
        fb,
        options.toys,
        options.seed,
        options.cov_scale,
        extras,
        profile_opts.linearity_check,
        log,
    )?;
    let mut linearity_s = None;
    let (fit_s, fit_s_detail) = if options.skip_sb {
        (None, None)
    } else {
        let mut fs = if options.init_from_bonly {
            log("signal-plus-background fit (r free, >= 0, initialized from B-only):");
            let mut start = fb_point.clone();
            if model.pois.is_empty() {
                let poi_idx =
                    model.names.iter().position(|n| n == &poi).ok_or_else(|| {
                        format!("fit_diagnostics: POI '{poi}' not found in model")
                    })?;
                let (lo, hi) = model.bounds[poi_idx];
                start[poi_idx] = model.initial[poi_idx].clamp(lo, hi);
            } else {
                for &poi_idx in &model.pois {
                    let (lo, hi) = model.bounds[poi_idx];
                    start[poi_idx] = model.initial[poi_idx].clamp(lo, hi);
                }
            }
            let first = fit(model, &[], Some(&start), log)?;
            let alt = fit(model, &[], Some(&fb_point), &crate::quiet)?;
            if alt.nll < first.nll {
                alt
            } else {
                first
            }
        } else {
            log("signal-plus-background fit (r free, >= 0):");
            let fs = fit(model, &[], None, log)?;
            let alt = fit(model, &[], Some(&fb_point), &crate::quiet)?;
            if alt.nll < fs.nll {
                alt
            } else {
                fs
            }
        };
        if options.robust_hesse {
            crate::robust_hesse::apply(model, &mut fs, log);
        }
        let (entry, detail, check) = fit_entry_detailed(
            model,
            "FitDiagnostics (fit_s)",
            fs,
            options.toys,
            options.seed,
            options.cov_scale,
            extras,
            profile_opts.linearity_check,
            log,
        )?;
        linearity_s = check;
        (Some(entry), Some(detail))
    };

    let want_poi_profile = profile_opts.profile_poi.unwrap_or(!options.robust_hesse);
    let mut fit_s_metric: Option<Metric> = None;
    let (r_err_68_lo, r_err_68_hi, r_err_95_lo, r_err_95_hi) = if let Some(fs) = &fit_s {
        let can_profile = if profile_opts.profile_poi == Some(true) {
            fs.result.nll.is_finite()
        } else {
            fs.result.converged
        };
        if want_poi_profile && can_profile {
            // Build ONE warm curvature `Metric` at `fit_s` and share it across 68% and (optional)
            // 95% POI profile intervals (keeping independent solution caches so 95% matches a
            // standalone `profile_poi_interval` call identically, `PROP-06`).
            fit_s_metric = Metric::from_model(model, &fs.result.point, &[]);
            let (lo68, hi68) = profile_poi_interval_with_metric(
                model,
                &fs.result,
                DELTA_NLL_68,
                fit_s_metric.as_ref(),
            )?;
            if options.do95 {
                let (lo95, hi95) = profile_poi_interval_with_metric(
                    model,
                    &fs.result,
                    delta_nll_95(),
                    fit_s_metric.as_ref(),
                )?;
                (Some(lo68), Some(hi68), Some(lo95), Some(hi95))
            } else {
                (Some(lo68), Some(hi68), None, None)
            }
        } else {
            (None, None, None, None)
        }
    } else {
        (None, None, None, None)
    };

    let (nuisance_profiles_b, nuisance_profiles_s) = if profile_opts.profile_nuisances {
        let pb = if fit_b.result.nll.is_finite() {
            Some(profile_constrained_nuisances(
                model,
                &fit_b.result,
                &b_only_fixed,
                profile_opts.delta_nll,
            )?)
        } else {
            None
        };
        let ps = if let Some(fs) = &fit_s {
            if fs.result.nll.is_finite() {
                Some(profile_constrained_nuisances_with_metric(
                    model,
                    &fs.result,
                    &[],
                    fit_s_metric.as_ref(),
                    profile_opts.delta_nll,
                )?)
            } else {
                None
            }
        } else {
            None
        };
        (pb, ps)
    } else {
        (None, None)
    };

    let (norm_prefit, norm_fit_b, norm_fit_s) = if options.save_normalizations {
        (
            Some(prefit_detail.norms),
            Some(fit_b_detail.norms),
            fit_s_detail.as_ref().map(|d| d.norms.clone()),
        )
    } else {
        (None, None, None)
    };

    let predictions_per_toy = if options.save_predictions_per_toy {
        Some(ToyPredictions {
            prefit: prefit_detail.toy_predictions,
            fit_b: fit_b_detail.toy_predictions,
            fit_s: fit_s_detail.map(|d| d.toy_predictions),
        })
    } else {
        None
    };

    let mut signal_processes: Vec<String> = Vec::new();
    for (i, (_, proc_name)) in model.cells.iter().enumerate() {
        if model.is_signal[i] && !signal_processes.iter().any(|s| s == proc_name) {
            signal_processes.push(proc_name.clone());
        }
    }
    let gaussian_nuisances: Vec<(String, f64, f64)> = model
        .constraints
        .iter()
        .map(|c| {
            (
                model.names[c.index].clone(),
                c.mean,
                0.5 * (c.sigma_down + c.sigma_up),
            )
        })
        .collect();

    Ok(Diagnostics {
        bins: model.bins.clone(),
        data: model.n_obs.clone(),
        names: model.names.clone(),
        prefit: prefit_detail.yields,
        fit_b,
        fit_s,
        r_err_68_lo,
        r_err_68_hi,
        r_err_95_lo,
        r_err_95_hi,
        norm_prefit,
        norm_fit_b,
        norm_fit_s,
        predictions_per_toy,
        nuisances_prefit_res,
        initialized_from_bonly: options.init_from_bonly,
        signal_processes,
        masked_bins: model.channel_mask.clone(),
        gaussian_nuisances,
        nuisance_profiles_b,
        nuisance_profiles_s,
        uncertainty_toys: options.toys,
        uncertainty_seed: options.seed,
        linearity_b,
        linearity_s,
    })
}

/// `fit_diagnostics_with`, the uncertainties of the post-fit yields from each fit's covariance times `scale`. The
/// covariance Combine draws from is Minuit's, the inverse of the Hessian times twice Minuit's error level: that
/// level is 0.5 for a likelihood, and another where Combine's fit keeps the one `FitterAlgoBase` asks for
/// (`--X-rtd MINIMIZER_no_analytic`). The fits' results are not scaled.
pub(crate) fn fit_diagnostics_scaled(
    model: &Model,
    toys: usize,
    seed: u64,
    skip_sb: bool,
    robust: bool,
    scale: f64,
    log: &dyn Fn(&str),
) -> Result<Diagnostics, String> {
    fit_diagnostics_options(
        model,
        &FitDiagnosticsOptions {
            toys,
            seed,
            skip_sb,
            robust_hesse: robust,
            cov_scale: scale,
            ..FitDiagnosticsOptions::default()
        },
        log,
    )
}

/// The pre/post-fit CSV files from the `which` fit (usually "fit_b"): `path`, and
/// `<path without .csv>_zscore.txt`, whose path is returned. Numbers are written as C's `%g`.
pub fn prepost_csv(diag: &Diagnostics, path: &Path, which: &str) -> Result<PathBuf, String> {
    let post = diag
        .yields_of(which)
        .ok_or_else(|| format!("no {which} in these diagnostics"))?;
    let mut rows = vec![
        "RegionName BinNumber bprefit bprefit_err bpostfit bpostfit_err data data_err".to_string(),
    ];
    let mut z = Vec::new();
    for (i, b) in diag.bins.iter().enumerate() {
        let pre = diag.prefit.bins[i].total_background;
        let post = post.bins[i].total_background;
        if !pre[0].is_finite() || !pre[1].is_finite() {
            return Err(format!(
                "prepost_csv: non-finite pre-fit yield or uncertainty in bin '{b}' ({}, {})",
                pre[0], pre[1]
            ));
        }
        if !post[0].is_finite() || !post[1].is_finite() {
            return Err(format!(
                "prepost_csv: non-finite post-fit yield or uncertainty in bin '{b}' for '{which}' (Hessian not positive definite); refusing to write invalid uncertainty CSV (try --robust-hesse)"
            ));
        }
        let n = diag.data[i];
        let d_err = try_data_error(n)
            .map_err(|e| format!("prepost_csv: invalid observation in bin '{b}': {e}"))?;
        rows.push(format!(
            "{b} 1 {} {} {} {} {} {}",
            g(pre[0], 6),
            g(pre[1], 6),
            g(post[0], 6),
            g(post[1], 6),
            g(n, 6),
            g(d_err, 6)
        ));
        z.push(format!(
            "{} {b} {} {} {}",
            i + 1,
            g(post[0], 6),
            g(post[1], 6),
            g(n, 6)
        ));
    }
    std::fs::write(path, rows.join("\n") + "\n").map_err(|e| format!("{}: {e}", path.display()))?;
    let text = path.to_string_lossy();
    let zpath = PathBuf::from(match text.strip_suffix(".csv") {
        Some(stem) => format!("{stem}_zscore.txt"),
        None => format!("{text}_zscore.txt"),
    });
    std::fs::write(&zpath, z.join("\n") + "\n").map_err(|e| format!("{}: {e}", zpath.display()))?;
    Ok(zpath)
}
