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

mod linearity;
mod prefit;
mod profiles;
mod yields;

use std::path::{Path, PathBuf};

use nalgebra::{DMatrix, DVector};
use serde_json::{json, Map, Value};
use statrs::distribution::{ChiSquared, ContinuousCDF};

use crate::fit::{fit, FitResult, Metric};
use crate::model::Model;
use crate::pyfmt::g;

pub use linearity::{
    LinearityCheck, LINEARITY_BIN_TOLERANCE, LINEARITY_CHECK_DRAWS, LINEARITY_MEDIAN_TOLERANCE,
};
pub use prefit::{
    prefit_nuisance_summary, prior_covariance, NuisancePriorKind, NuisancesPrefitRes,
    PrefitNuisance,
};
pub use profiles::{
    delta_nll_95, profile_constrained_nuisances, profile_parameter_interval, profile_poi_interval,
    NuisanceSummary, DELTA_NLL_68,
};
use profiles::{nuisance_intervals, poi_interval};
pub(crate) use yields::{
    bb_conditional_variance, validate_covariance, yields_detailed, DetailedYields, YieldExtras,
};
pub use yields::{
    effective_jacobian, jacobian, yields, BinYields, ChannelProcessCovariance, NormEntry,
    ToyPrediction, ToyPredictions, Yield, Yields,
};

pub(crate) fn check_count(n: f64) -> Result<(), String> {
    if n.is_finite() && n >= 0.0 {
        Ok(())
    } else {
        Err(format!(
            "garwood: observed count must be finite and non-negative, got {n}"
        ))
    }
}

/// Above this count the interval is taken from its limit for large counts, sqrt(n) and sqrt(n) + 1, which is good to
/// 1e-5 there. The time of the exact one grows with sqrt(n).
pub(crate) const LARGE_COUNT: f64 = 1e10;

/// Checked 68% Poisson (Garwood) interval of a count: `(lower_error, upper_error)`.
///
/// Returns an error when `n` is negative or non-finite (`INF-02`).
pub fn try_garwood(n: f64) -> Result<(f64, f64), String> {
    check_count(n)?;
    if n > LARGE_COUNT {
        return Ok((n.sqrt(), n.sqrt() + 1.0));
    }
    let quantile = |dof: f64, side: &str, p: f64| {
        let chi2 = ChiSquared::new(dof)
            .map_err(|e| format!("garwood: invalid {side} chi-squared dof {dof}: {e}"))?;
        Ok::<f64, String>(chi2.inverse_cdf(p) / 2.0)
    };
    let lo = if n > 0.0 {
        n - quantile(2.0 * n, "lower", 0.158655)?
    } else {
        0.0
    };
    let hi = quantile(2.0 * n + 2.0, "upper", 0.841345)? - n;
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

/// The covariance of all the model's parameters from a fit's, as the uncertainties of the yields take it: zero for the
/// fixed parameters and for those the fit ends on a bound, and for the others their covariance with those held where
/// they are. That is the covariance Minuit gives Combine, whose post-fit draws come from it: a parameter at a limit
/// has no variance in it and no correlation (`MnUserTransformation::Int2extCovariance`: the derivative of its
/// transformation is 0 there), and the others have the inverse of the Hessian over themselves alone. That inverse is
/// taken from the fit's covariance, or, where the whole Hessian has no inverse (a signal only in bins without events
/// and without a systematic of its own leaves r no curvature at 0), from the Hessian itself.
pub fn full_covariance(model: &Model, res: &FitResult) -> DMatrix<f64> {
    let n = model.names.len();
    let index: Option<Vec<usize>> = res.names.iter().map(|name| model.index(name)).collect();
    let Some(index) = index else {
        return DMatrix::zeros(n, n);
    };
    let (held, free): (Vec<usize>, Vec<usize>) =
        (0..index.len()).partition(|&a| res.at_bound.contains(&res.names[a]));
    let already_zero = held.iter().all(|&i| res.covariance[(i, i)] == 0.0)
        && res.covariance.iter().all(|v| v.is_finite());
    let conditional = if held.is_empty() || already_zero {
        None
    } else {
        given(&res.covariance, &held, &free).or_else(|| without(res, &free))
    };
    embedded(n, &index, conditional.as_ref().unwrap_or(&res.covariance))
}

fn selected(matrix: &DMatrix<f64>, rows: &[usize], columns: &[usize]) -> DMatrix<f64> {
    DMatrix::from_fn(rows.len(), columns.len(), |r, c| {
        matrix[(rows[r], columns[c])]
    })
}

/// The `n` x `n` matrix with `part` in the rows and columns `at`, zero elsewhere.
fn embedded(n: usize, at: &[usize], part: &DMatrix<f64>) -> DMatrix<f64> {
    let mut whole = DMatrix::zeros(n, n);
    for (r, &i) in at.iter().enumerate() {
        for (c, &k) in at.iter().enumerate() {
            whole[(i, k)] = part[(r, c)];
        }
    }
    whole
}

/// `cov` given the variables `held` (B): their rows and columns zero, and for the others `free` (A) their covariance
/// with those fixed, `C_AA - C_AB C_BB^-1 C_BA`, which is the inverse of the Hessian over A when `cov` is the inverse
/// of the whole Hessian. `None` when `C_BB` cannot be inverted.
fn given(cov: &DMatrix<f64>, held: &[usize], free: &[usize]) -> Option<DMatrix<f64>> {
    let inverse = selected(cov, held, held).try_inverse()?;
    let mixed = selected(cov, free, held);
    let conditional = selected(cov, free, free) - &mixed * inverse * mixed.transpose();
    let is_finite = conditional.iter().all(|v| v.is_finite());
    is_finite.then(|| embedded(cov.nrows(), free, &conditional))
}

/// The inverse of the fit's Hessian over the parameters `free`, the rows and columns of the others zero: the
/// Hessian is put together again from its eigenvalues and eigenvectors, which the fit keeps. `None` when that part
/// of the Hessian is not strictly positive definite.
fn without(res: &FitResult, free: &[usize]) -> Option<DMatrix<f64>> {
    let n = res.names.len();
    if res.message.contains("Hessian not positive definite")
        || res.eigenvalues.len() != n
        || res.eigenvectors.shape() != (n, n)
    {
        return None;
    }
    let eigenvalues = DMatrix::from_diagonal(&DVector::from_column_slice(&res.eigenvalues));
    let hessian = &res.eigenvectors * eigenvalues * res.eigenvectors.transpose();
    let inverse = selected(&hessian, free, free).cholesky()?.inverse();
    let is_valid =
        inverse.iter().all(|v| v.is_finite()) && inverse.diagonal().iter().all(|v| *v > 0.0);
    is_valid.then(|| embedded(n, free, &inverse))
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

impl FitDiagnosticsOptions {
    /// `allow_nan`: undefined uncertainties are NaN, not an error.
    fn yield_extras(&self, allow_nan: bool) -> YieldExtras {
        YieldExtras {
            norms: self.save_normalizations,
            toy_predictions: self.save_predictions_per_toy,
            allow_nan_covariance: allow_nan,
            ..YieldExtras::default()
        }
    }
}

/// The yields where the parameters of `model` start, at r = 1 (Combine's `preFitValue`).
pub(crate) fn prefit_yields(
    model: &Model,
    options: &FitDiagnosticsOptions,
) -> Result<DetailedYields, String> {
    let point = model.with_value(&model.initial, &model.poi, 1.0)?;
    let (toys, seed, extras) = (options.toys, options.seed, options.yield_extras(false));
    let covariance = prior_covariance(model);
    yields_detailed(model, &point, &covariance, toys, seed, true, 1.0, extras)
}

/// The yields at the minimum `point` of a fit. Uncertainties that are not defined are NaN, with a warning, or with
/// `toys` an error.
pub(crate) fn postfit_yields(
    model: &Model,
    point: &[f64],
    covariance: &DMatrix<f64>,
    options: &FitDiagnosticsOptions,
) -> Result<DetailedYields, String> {
    let (toys, seed, scale) = (options.toys, options.seed, options.cov_scale);
    let extras = options.yield_extras(toys == 0);
    yields_detailed(model, point, covariance, toys, seed, false, scale, extras)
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
        let profiles = self.nuisance_profiles_b.as_ref()?;
        profiles.iter().find(|n| n.name == name)
    }

    /// Look up one S+B profiled nuisance summary by parameter name.
    pub fn nuisance_profile_s(&self, name: &str) -> Option<&NuisanceSummary> {
        let profiles = self.nuisance_profiles_s.as_ref()?;
        profiles.iter().find(|n| n.name == name)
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
        for (fit, check) in [("fit_b", &self.linearity_b), ("fit_s", &self.linearity_s)] {
            if let Some(check) = check {
                linearity.insert(fit.into(), check.to_json());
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
        let profiles = |profiles: &Option<Vec<NuisanceSummary>>| {
            let profiles = profiles.as_ref()?;
            Some(profiles.iter().map(NuisanceSummary::to_json).collect())
        };
        let norms = |norms: &Option<Vec<NormEntry>>| norms.as_deref().map(norms_json);
        let number = |value: Option<f64>| value.map(|v| json!(v));
        let prefit_nuisances = self.nuisances_prefit_res.as_ref();
        let optional = [
            ("fit_s", self.fit_s.as_ref().map(|fit| self.entry_json(fit))),
            ("r_err_68_lo", number(self.r_err_68_lo)),
            ("r_err_68_hi", number(self.r_err_68_hi)),
            ("r_err_95_lo", number(self.r_err_95_lo)),
            ("r_err_95_hi", number(self.r_err_95_hi)),
            ("norm_prefit", norms(&self.norm_prefit)),
            ("norm_fit_b", norms(&self.norm_fit_b)),
            ("norm_fit_s", norms(&self.norm_fit_s)),
            (
                "predictions_per_toy",
                self.predictions_per_toy
                    .as_ref()
                    .map(ToyPredictions::to_json),
            ),
            (
                "nuisances_prefit_res",
                prefit_nuisances.map(NuisancesPrefitRes::to_json),
            ),
            (
                "initialized_from_bonly",
                self.initialized_from_bonly.then(|| json!(true)),
            ),
            ("nuisance_profiles_b", profiles(&self.nuisance_profiles_b)),
            ("nuisance_profiles_s", profiles(&self.nuisance_profiles_s)),
        ];
        for (name, value) in optional {
            if let Some(value) = value {
                out.insert(name.into(), value);
            }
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

/// A fit of the diagnostics with everything made from it.
struct FitStage {
    entry: FitEntry,
    norms: Vec<NormEntry>,
    toys: Vec<ToyPrediction>,
    linearity: Option<LinearityCheck>,
}

impl FitStage {
    /// The yields at the minimum `result` of a fit, which messages call `label`.
    fn new(
        model: &Model,
        label: &str,
        mut result: FitResult,
        options: &ProfileDiagnosticsOptions,
        log: &dyn Fn(&str),
    ) -> Result<Self, String> {
        let FitDiagnosticsOptions {
            toys,
            seed,
            cov_scale: scale,
            ..
        } = options.base;
        let cov = full_covariance(model, &result) * scale;
        let detail = postfit_yields(model, &result.point, &cov, &options.base).map_err(|e| {
            if result.converged {
                return format!("{label}: {e}");
            }
            let msg = format!(
                "{label}: fit did not converge ({}; EDM = {}); {e}",
                result.message,
                g(result.edm, 4)
            );
            log(&format!("  WARNING: {msg}"));
            msg
        })?;
        let mut linearity = None;
        if let Some(reason) = &detail.cov_warning {
            result.converged = false;
            log(&format!(
                "  WARNING: {label}: yield uncertainties are undefined (NaN): {reason}"
            ));
        } else if options.linearity_check && toys == 0 {
            // the same covariance, propagated by draws as Combine does; say so when the two differ
            match linearity::check(model, &result.point, &cov, seed, scale, &detail.yields) {
                Ok((check, Some(warning))) => {
                    log(&format!("  WARNING: {label}: {warning}"));
                    result.warnings.push(warning);
                    linearity = check;
                }
                Ok((check, None)) => {
                    if let Some(check) = &check {
                        log(&format!(
                            "  linear yield uncertainties checked ({})",
                            check.summary()
                        ));
                    }
                    linearity = check;
                }
                Err(e) => log(&format!(
                    "  note: {label}: linear yield uncertainties not checked against draws ({e})"
                )),
            }
        }
        Ok(FitStage {
            entry: FitEntry {
                result,
                yields: detail.yields,
            },
            norms: detail.norms,
            toys: detail.toy_predictions,
            linearity,
        })
    }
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
    let options = FitDiagnosticsOptions {
        toys,
        seed,
        skip_sb,
        robust_hesse: robust,
        ..FitDiagnosticsOptions::default()
    };
    fit_diagnostics_options(model, &options, log)
}

/// Full-featured `FitDiagnostics` supporting `--do95`, `--saveNormalizations`,
/// `--savePredictionsPerToy`, `--initFromBonly`, `--robustHesse`, and structured
/// `nuisances_prefit_res`.
pub fn fit_diagnostics_options(
    model: &Model,
    options: &FitDiagnosticsOptions,
    log: &dyn Fn(&str),
) -> Result<Diagnostics, String> {
    let options = ProfileDiagnosticsOptions {
        base: options.clone(),
        ..ProfileDiagnosticsOptions::default()
    };
    fit_diagnostics_profiled(model, &options, log)
}

/// Full-featured `FitDiagnostics` with optional exact asymmetric 68% CL profile-likelihood
/// intervals on constrained nuisances (`options.profile_nuisances`, defaulting `false`) and
/// configurable POI profile interval computation (`options.profile_poi`, `INF-12`).
pub fn fit_diagnostics_profiled(
    model: &Model,
    options: &ProfileDiagnosticsOptions,
    log: &dyn Fn(&str),
) -> Result<Diagnostics, String> {
    let base = &options.base;
    let rise = options.delta_nll;
    if options.profile_nuisances && !(rise.is_finite() && rise > 0.0) {
        return Err(format!(
            "fit_diagnostics_profiled: delta_nll must be finite and > 0, got {rise}"
        ));
    }
    for (bin, &n) in model.bins.iter().zip(&model.n_obs) {
        check_count(n)
            .map_err(|e| format!("fit_diagnostics: invalid observation in bin '{bin}': {e}"))?;
    }
    let prefit = prefit_yields(model, base)?;

    let background_only = background_only_fixed(model);
    let mut result_b = background_only_fit(model, &background_only, "background-only fit", log)?;
    if base.robust_hesse {
        crate::robust_hesse::apply(model, &mut result_b, log);
    }
    let point_b = result_b.point.clone();
    let stage_b = FitStage::new(model, "FitDiagnostics (fit_b)", result_b, options, log)?;
    let stage_s = if base.skip_sb {
        None
    } else {
        log(if base.init_from_bonly {
            "signal-plus-background fit (r free, >= 0, initialized from B-only):"
        } else {
            "signal-plus-background fit (r free, >= 0):"
        });
        let mut result = signal_fit(model, &point_b, base.init_from_bonly, log)?;
        if base.robust_hesse {
            crate::robust_hesse::apply(model, &mut result, log);
        }
        Some(FitStage::new(
            model,
            "FitDiagnostics (fit_s)",
            result,
            options,
            log,
        )?)
    };

    let mut poi_errors = [None; 2];
    let mut nuisance_profiles_b = None;
    let mut nuisance_profiles_s = None;
    let fit_b = &stage_b.entry.result;
    if options.profile_nuisances && fit_b.nll.is_finite() {
        nuisance_profiles_b = Some(profile_constrained_nuisances(
            model,
            fit_b,
            &background_only,
            rise,
        )?);
    }
    if let Some(FitStage { entry, .. }) = &stage_s {
        let fit_s = &entry.result;
        let profile_poi = match options.profile_poi {
            Some(wanted) => wanted && fit_s.nll.is_finite(),
            None => !base.robust_hesse && fit_s.converged,
        };
        let profile_nuisances = options.profile_nuisances && fit_s.nll.is_finite();
        if profile_poi || profile_nuisances {
            // one curvature for all the profiles (`PROP-06`)
            let metric = Metric::from_model(model, &fit_s.point, &[]);
            if profile_poi {
                let interval = |rise: f64| poi_interval(model, fit_s, rise, metric.as_ref());
                poi_errors[0] = Some(interval(DELTA_NLL_68)?);
                if base.do95 {
                    poi_errors[1] = Some(interval(delta_nll_95())?);
                }
            }
            if profile_nuisances {
                nuisance_profiles_s = Some(nuisance_intervals(
                    model,
                    fit_s,
                    &[],
                    metric.as_ref(),
                    rise,
                )?);
            }
        }
    }

    let mut signal_processes: Vec<String> = Vec::new();
    for ((_, process), &is_signal) in model.cells.iter().zip(&model.is_signal) {
        if is_signal && !signal_processes.contains(process) {
            signal_processes.push(process.clone());
        }
    }
    let gaussian = |c: &crate::model::Constraint| {
        let sigma = 0.5 * (c.sigma_down + c.sigma_up);
        (model.names[c.index].clone(), c.mean, sigma)
    };
    let [errors_68, errors_95] = poi_errors;
    let (stage_s, linearity_s) = match stage_s {
        Some(stage) => (
            Some((stage.entry, stage.norms, stage.toys)),
            stage.linearity,
        ),
        None => (None, None),
    };
    let (fit_s, (norms_s, toys_s)) = match stage_s {
        Some((entry, norms, toys)) => (Some(entry), (Some(norms), Some(toys))),
        None => (None, (None, None)),
    };
    let saves_norms = base.save_normalizations;
    Ok(Diagnostics {
        bins: model.bins.clone(),
        data: model.n_obs.clone(),
        names: model.names.clone(),
        prefit: prefit.yields,
        fit_b: stage_b.entry,
        fit_s,
        r_err_68_lo: errors_68.map(|(lo, _)| lo),
        r_err_68_hi: errors_68.map(|(_, hi)| hi),
        r_err_95_lo: errors_95.map(|(lo, _)| lo),
        r_err_95_hi: errors_95.map(|(_, hi)| hi),
        norm_prefit: saves_norms.then_some(prefit.norms),
        norm_fit_b: saves_norms.then_some(stage_b.norms),
        norm_fit_s: norms_s.filter(|_| saves_norms),
        predictions_per_toy: base.save_predictions_per_toy.then_some(ToyPredictions {
            prefit: prefit.toy_predictions,
            fit_b: stage_b.toys,
            fit_s: toys_s,
        }),
        nuisances_prefit_res: Some(prefit_nuisance_summary(model)),
        initialized_from_bonly: base.init_from_bonly,
        signal_processes,
        masked_bins: model.channel_mask.clone(),
        gaussian_nuisances: model.constraints.iter().map(gaussian).collect(),
        nuisance_profiles_b,
        nuisance_profiles_s,
        uncertainty_toys: base.toys,
        uncertainty_seed: base.seed,
        linearity_b: stage_b.linearity,
        linearity_s,
    })
}

/// The fit with every POI held at 0, announced as `title`.
pub(crate) fn background_only_fit(
    model: &Model,
    fixed: &[(String, f64)],
    title: &str,
    log: &dyn Fn(&str),
) -> Result<FitResult, String> {
    let poi = &model.poi;
    if fixed.len() > 1 {
        let names: Vec<&str> = fixed.iter().map(|(name, _)| name.as_str()).collect();
        let names = names.join(", ");
        log(&format!(
            "note: {} fixes all POIs [{names}] = 0 (note: CMS Combine FitDiagnostics fixes only primary POI '{poi}')",
            title.replace(':', "")
        ));
        log(&format!("{title} (all POIs [{names}] = 0):"));
    } else {
        log(&format!("{title} ({poi} = 0):"));
    }
    Ok(fit(model, fixed, None, log)?)
}

/// The fit with the POIs free, from the usual start (with `init_from_bonly`, from the background-only fit `point_b`
/// with the POIs at their initial values) and from `point_b` itself: the lower of the two.
pub(crate) fn signal_fit(
    model: &Model,
    point_b: &[f64],
    init_from_bonly: bool,
    log: &dyn Fn(&str),
) -> Result<FitResult, String> {
    let mut start = None;
    if init_from_bonly {
        let mut point = point_b.to_vec();
        for (poi, _) in background_only_fixed(model) {
            if let Some(k) = model.index(&poi) {
                let (lo, hi) = model.bounds[k];
                point[k] = model.initial[k].clamp(lo, hi);
            }
        }
        start = Some(point);
    }
    let first = fit(model, &[], start.as_deref(), log)?;
    let from_b = fit(model, &[], Some(point_b), &crate::quiet)?;
    Ok(if from_b.nll < first.nll {
        from_b
    } else {
        first
    })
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
