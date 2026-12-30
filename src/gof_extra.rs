//! Non-saturated Goodness-of-Fit (`KS` and `AD`) with exact discrete-bin CDFs and parallel
//! `rayon` toy calibration (`G4.02`).
//!
//! Fixes CMS Combine `v11.1.0`'s documented `GoodnessOfFit.cc` bugs:
//! - Empty channels ($N_c = 0$) are flagged as `empty = true` with `statistic = 0.0` rather than
//!   injecting `-1.0` directly into the combined multi-channel total.
//! - Zero-count observed bins ($n_b = 0$) and boundary bins ($F_{\mathrm{exp}} \in \{0, 1\}$)
//!   never trigger `0 / 0 = NaN` division errors in Anderson–Darling.
//! - Channels are grouped explicitly by `Model::channel_of` in deterministic card order rather
//!   than relying on `RooAbsData::split()` index ordering.
//! - Reports BOTH the combined multi-channel sum (Combine parity) AND `max_channel` alongside
//!   exact per-channel breakdowns and per-channel toy-calibrated $p$-values.

use rayon::prelude::*;
use serde_json::{json, Value};

use crate::backend::{Backend, EnsembleMonitor};
#[cfg(feature = "gpu")]
use crate::ensemble::{
    certify::{Certificate, Minimum},
    statistics::CONTESTED,
    Engine, Verdict,
};
use crate::fit::fit;
#[cfg(feature = "gpu")]
use crate::model::DataOverlay;
use crate::model::Model;
use crate::toys::{derive_toy_seed, OtherPoisPolicy, ToyDataset, ToyGeneratorState, ToyMode};
use crate::zscore::{GofQuantiles, GofSummary};

/// Non-saturated Goodness-of-Fit test statistic (`G4.02`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GofAlgorithm {
    /// Kolmogorov–Smirnov supremum empirical-vs-expected CDF distance (`--algorithm KS`).
    KolmogorovSmirnov,
    /// Discrete-bin Anderson–Darling weighted CDF distance (Demortier, CDF/ANAL/JET/CDFR/3419;
    /// `--algorithm AD`).
    AndersonDarling,
}

impl GofAlgorithm {
    /// Canonical Combine algorithm name (`"KS"` or `"AD"`).
    pub fn as_str(self) -> &'static str {
        match self {
            GofAlgorithm::KolmogorovSmirnov => "KS",
            GofAlgorithm::AndersonDarling => "AD",
        }
    }

    /// Parse a case-insensitive algorithm identifier (`"ks"`, `"kolmogorov-smirnov"`, `"ad"`,
    /// `"anderson-darling"`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ks" | "kolmogorov" | "kolmogorov-smirnov" | "kolmogorov_smirnov" => {
                Ok(GofAlgorithm::KolmogorovSmirnov)
            }
            "ad" | "anderson" | "anderson-darling" | "anderson_darling" => {
                Ok(GofAlgorithm::AndersonDarling)
            }
            other => Err(format!(
                "unknown GoF algorithm '{other}': expected 'KS' or 'AD'"
            )),
        }
    }
}

/// Per-channel `KS` or `AD` Goodness-of-Fit evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelGof {
    /// Channel name (from `Model::channel_of`).
    pub channel: String,
    /// Number of unmasked bins in this channel.
    pub n_bins: usize,
    /// Total observed counts $N_c = \sum_b n_b$ in this channel.
    pub n_obs_total: f64,
    /// Total expected counts $E_c = \sum_b e_b$ in this channel.
    pub n_exp_total: f64,
    /// Channel test statistic ($D_c$ for `KS`, $A_c^2$ for `AD`; `0.0` when `empty`).
    pub statistic: f64,
    /// `true` when the channel has no unmasked bins or zero total observed events ($N_c = 0$).
    pub empty: bool,
    /// 0-based index within the channel of the bin with the largest contribution (`None` if empty).
    pub peak_bin: Option<usize>,
}

impl ChannelGof {
    /// Serialize this channel breakdown to JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "channel": self.channel,
            "n_bins": self.n_bins,
            "n_obs_total": self.n_obs_total,
            "n_exp_total": self.n_exp_total,
            "statistic": self.statistic,
            "empty": self.empty,
            "peak_bin": self.peak_bin,
        })
    }
}

/// Combined and per-channel `KS` or `AD` Goodness-of-Fit breakdown.
#[derive(Debug, Clone, PartialEq)]
pub struct GofChannelBreakdown {
    /// Algorithm evaluated (`KS` or `AD`).
    pub algorithm: GofAlgorithm,
    /// Per-channel results in deterministic card order.
    pub channels: Vec<ChannelGof>,
    /// Combined multi-channel test statistic: sum of non-empty channel statistics
    /// ($\sum_c D_c$ for `KS`, $\sum_c A_c^2$ for `AD`), matching Combine without `-1` poisoning.
    pub combined: f64,
    /// Maximum single-channel test statistic across non-empty channels ($\max_c D_c$ or $\max_c A_c^2$).
    pub max_channel: f64,
}

impl GofChannelBreakdown {
    /// Serialize this breakdown to JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "algorithm": self.algorithm.as_str(),
            "combined": self.combined,
            "max_channel": self.max_channel,
            "channels": self.channels.iter().map(ChannelGof::to_json).collect::<Vec<_>>(),
        })
    }
}

/// Configuration for parallel toy-calibrated `KS`/`AD` Goodness-of-Fit ([`run_gof_extra`]).
#[derive(Debug, Clone, PartialEq)]
pub struct GofExtraOptions {
    /// Number of Monte Carlo toys to generate and evaluate (default: `500`).
    pub n_toys: usize,
    /// Base RNG seed for deterministic parallel toy generation (default: `12345`).
    pub seed: u64,
    /// Toy generation mode: `Frequentist` (recommended, Combine `--toysFrequentist`),
    /// `PriorPredictive`, or `NoSystematics` (default: `ToyMode::Frequentist`).
    pub toy_mode: ToyMode,
    /// Optional fixed primary signal strength `r` held constant during data and toy fits
    /// (matching Combine `--fixedSignalStrength`). When `None`, `r` floats freely.
    pub fixed_r: Option<f64>,
    /// If `true` (default), refit each toy to its MLE before evaluating `KS`/`AD` (matching
    /// Combine); if `false`, evaluate every toy directly at the observed-data conditional MLE.
    pub fit_toys: bool,
    /// Mass hypothesis recorded in `gof.json` output (default: `120.0`).
    pub mass: f64,
    /// Where the fits of the toys run (`--backend`, default [`Backend::Cpu`]).
    pub backend: Backend,
    /// Collects what a device did with the toys.
    pub monitor: EnsembleMonitor,
}

impl Default for GofExtraOptions {
    fn default() -> Self {
        Self {
            n_toys: 500,
            seed: 12345,
            toy_mode: ToyMode::Frequentist,
            fixed_r: None,
            fit_toys: true,
            mass: 120.0,
            backend: Backend::Cpu,
            monitor: EnsembleMonitor::default(),
        }
    }
}

impl GofExtraOptions {
    /// Select where the fits of the toys run (`--backend cpu|gpu|metal|cuda|reference`).
    pub fn with_backend(mut self, backend: Backend) -> Self {
        self.backend = backend;
        self
    }

    /// Collect in `monitor` what a device does with the toys.
    pub fn with_monitor(mut self, monitor: &EnsembleMonitor) -> Self {
        self.monitor = monitor.clone();
        self
    }
}

/// Result of a toy-calibrated `KS` or `AD` Goodness-of-Fit run ([`run_gof_extra`]).
#[derive(Debug, Clone, PartialEq)]
pub struct GofExtraResult {
    /// Algorithm executed (`KS` or `AD`).
    pub algorithm: GofAlgorithm,
    /// Observed-data combined and per-channel breakdown.
    pub observed: GofChannelBreakdown,
    /// Valid combined toy test-statistic values.
    pub toy_values: Vec<f64>,
    /// Number of toys requested (`opts.n_toys`).
    pub n_toys_requested: usize,
    /// Number of toys dropped due to failed fits or non-finite test statistics.
    pub n_dropped: usize,
    /// Empirical toy-calibrated $p$-value $P(t_{\mathrm{toy}} \ge t_{\mathrm{obs}})$.
    pub p_value: Option<f64>,
    /// Binomial standard error $\sqrt{p(1 - p) / N_{\mathrm{valid}}}$.
    pub p_value_err: Option<f64>,
    /// Empirical quantiles (`2.5%`, `16%`, `50%`, `84%`, `97.5%`) of `toy_values`.
    pub quantiles: Option<GofQuantiles>,
    /// Per-channel toy-calibrated $p$-values `(channel_name, p_value)`.
    pub channel_p_values: Vec<(String, Option<f64>)>,
    /// Best-fit NLL on the observed dataset.
    pub observed_fit_nll: f64,
    /// Mass hypothesis (`opts.mass`).
    pub mass: f64,
}

impl GofExtraResult {
    /// Convert the combined result into a Combine-compatible [`GofSummary`].
    pub fn to_gof_summary(&self) -> GofSummary {
        GofSummary::new(
            self.mass,
            self.algorithm.as_str(),
            self.observed.combined,
            &self.toy_values,
        )
    }

    /// Serialize to JSON (compatible with Combine's `gof.json` fields plus full per-channel details).
    pub fn to_json(&self) -> Value {
        let channel_p_values = self.channel_p_values.iter();
        let mut json = json!({
            "algo": self.algorithm.as_str(),
            "mass": self.mass,
            "obs": [self.observed.combined],
            "obs_max_channel": self.observed.max_channel,
            "toy": self.toy_values,
            "n_toys": self.toy_values.len(),
            "n_toys_requested": self.n_toys_requested,
            "n_dropped": self.n_dropped,
            "p": self.p_value,
            "p_err": self.p_value_err,
        });
        if let Some(quantiles) = &self.quantiles {
            json["quantiles"] = quantiles.to_json();
        }
        json["observed_fit_nll"] = json!(self.observed_fit_nll);
        json["observed_breakdown"] = self.observed.to_json();
        json["channel_p_values"] = channel_p_values
            .map(|(channel, p)| (channel.clone(), json!(p)))
            .collect();
        json
    }
}

/// The statistic of one channel, from the observed and the expected counts of its bins.
fn channel_statistic(
    channel: &str,
    observed: &[f64],
    expected: &[f64],
    algorithm: GofAlgorithm,
) -> ChannelGof {
    let total = |counts: &[f64]| -> f64 { counts.iter().map(|n| n.max(0.0)).sum() };
    let (n_obs_total, n_exp_total) = (total(observed), total(expected));
    let empty = observed.is_empty() || n_obs_total <= 0.0;
    let (statistic, peak_bin) = if empty {
        (0.0, None)
    } else if n_exp_total <= 0.0 {
        match algorithm {
            GofAlgorithm::KolmogorovSmirnov => (1.0, Some(0)),
            GofAlgorithm::AndersonDarling => (f64::INFINITY, Some(0)),
        }
    } else {
        distance(observed, expected, n_obs_total, n_exp_total, algorithm)
    };
    ChannelGof {
        channel: channel.to_string(),
        n_bins: observed.len(),
        n_obs_total,
        n_exp_total,
        statistic,
        empty,
        peak_bin,
    }
}

/// The distance between the observed and the expected cumulative distribution, and the bin that contributes most.
fn distance(
    observed: &[f64],
    expected: &[f64],
    n_obs_total: f64,
    n_exp_total: f64,
    algorithm: GofAlgorithm,
) -> (f64, Option<usize>) {
    let (mut n_obs, mut n_exp) = (0.0, 0.0);
    let mut below = 0.0;
    let mut sum = 0.0;
    // (a distance of zero everywhere has no peak, a sum of zeros has it in the first bin)
    let mut largest = match algorithm {
        GofAlgorithm::KolmogorovSmirnov => 0.0,
        GofAlgorithm::AndersonDarling => -1.0,
    };
    let mut peak_bin = None;
    for (bin, (o, e)) in observed.iter().zip(expected).enumerate() {
        n_obs += o.max(0.0);
        n_exp += e.max(0.0);
        let f_obs = (n_obs / n_obs_total).clamp(0.0, 1.0);
        let f_exp = (n_exp / n_exp_total).clamp(0.0, 1.0);
        let difference = f_obs - f_exp;
        let step = f_exp - below;
        below = f_exp;
        let contribution = match algorithm {
            GofAlgorithm::KolmogorovSmirnov => difference.abs(),
            // Like Combine's `EvaluateADDistance`, without the bins at the ends of the distribution, where the weight
            // is infinite: an infinite sum would drop the most extreme toys (TOY-15).
            GofAlgorithm::AndersonDarling
                if f_exp <= 1e-15 || f_exp >= 1.0 - 1e-15 || step <= 0.0 =>
            {
                0.0
            }
            GofAlgorithm::AndersonDarling => {
                n_obs_total * difference * difference / (f_exp * (1.0 - f_exp)) * step
            }
        };
        sum += contribution;
        if contribution > largest {
            largest = contribution;
            peak_bin = Some(bin);
        }
    }
    match algorithm {
        GofAlgorithm::KolmogorovSmirnov => (largest, peak_bin),
        GofAlgorithm::AndersonDarling => (sum, peak_bin),
    }
}

/// Evaluate exact discrete-bin Kolmogorov–Smirnov (`KS`) or Anderson–Darling (`AD`) statistics
/// across all unmasked channels of `model` at parameter vector `params`.
pub fn evaluate_gof_statistic(
    model: &Model,
    algo: GofAlgorithm,
    params: &[f64],
) -> Result<GofChannelBreakdown, String> {
    if params.len() != model.names.len() {
        return Err(format!(
            "gof_extra: expected {} parameters, got {}",
            model.names.len(),
            params.len()
        ));
    }
    if params.iter().any(|v| !v.is_finite()) {
        return Err("gof_extra: parameter vector contains non-finite values".into());
    }
    let (expected, _) = model.expected(params);
    if expected.iter().any(|v| v.is_nan()) {
        return Err("gof_extra: model expected yields contain NaN".into());
    }
    let counts = |counts: &[f64], bins: &[usize]| -> Vec<f64> {
        bins.iter().map(|&bin| counts[bin]).collect()
    };
    let channels: Vec<ChannelGof> = model
        .bins_by_channel()
        .into_iter()
        .map(|(channel, bins)| {
            let (observed, expected) = (counts(&model.n_obs, &bins), counts(&expected, &bins));
            channel_statistic(channel, &observed, &expected, algo)
        })
        .collect();

    let mut combined = 0.0;
    let mut max_channel = 0.0_f64;
    for channel in channels.iter().filter(|channel| !channel.empty) {
        combined += channel.statistic;
        max_channel = max_channel.max(channel.statistic);
    }
    Ok(GofChannelBreakdown {
        algorithm: algo,
        channels,
        combined,
        max_channel,
    })
}

/// Compute exact discrete-bin Kolmogorov–Smirnov (`KS`) statistics per channel and combined
/// at parameter vector `params`.
pub fn ks_statistic(model: &Model, params: &[f64]) -> Result<GofChannelBreakdown, String> {
    evaluate_gof_statistic(model, GofAlgorithm::KolmogorovSmirnov, params)
}

/// Compute exact discrete-bin Anderson–Darling (`AD`) statistics per channel and combined
/// at parameter vector `params`.
pub fn ad_statistic(model: &Model, params: &[f64]) -> Result<GofChannelBreakdown, String> {
    evaluate_gof_statistic(model, GofAlgorithm::AndersonDarling, params)
}

/// Run a complete toy-calibrated `KS` or `AD` Goodness-of-Fit test in parallel with `rayon`.
///
/// 1. Fits the observed dataset (fixing the primary POI to `r0` if `opts.fixed_r == Some(r0)`).
/// 2. Evaluates the exact observed combined and per-channel `KS`/`AD` statistics.
/// 3. Generates `opts.n_toys` deterministic parallel toys via the unified `ToyGeneratorState`
///    engine (`Frequentist`, `PriorPredictive`, or `NoSystematics`; `TOY-21`), optionally refits
///    each toy (`opts.fit_toys`), and evaluates `KS`/`AD`.
/// 4. Computes exact toy-calibrated combined and per-channel $p$-values, binomial standard error,
///    and empirical quantiles.
///
/// To specify an explicit toy-generation signal strength (matching Combine's `--expectSignal`),
/// call [`run_gof_extra_with_expect_signal`] or [`run_gof_extra_at_gen_pois`] (`TOY-05`).
pub fn run_gof_extra(
    model: &Model,
    algo: GofAlgorithm,
    opts: &GofExtraOptions,
    log: &dyn Fn(&str),
) -> Result<GofExtraResult, String> {
    run_gof_extra_with_expect_signal(model, algo, opts, None, log)
}

/// Run a toy-calibrated `KS` or `AD` Goodness-of-Fit test, generating toys at `expect_signal`
/// (matching CMS Combine's `--expectSignal`, with all other model POIs held fixed per `TOY-05`
/// and `TOY-12`).
///
/// When `expect_signal` is `None`, toys are generated at `opts.fixed_r` if set, or at the
/// observed-data fit point otherwise.
pub fn run_gof_extra_with_expect_signal(
    model: &Model,
    algo: GofAlgorithm,
    opts: &GofExtraOptions,
    expect_signal: Option<f64>,
    log: &dyn Fn(&str),
) -> Result<GofExtraResult, String> {
    if let Some(r_exp) = expect_signal {
        if !r_exp.is_finite() {
            return Err(format!(
                "run_gof_extra_with_expect_signal: expect_signal must be finite, got {r_exp}"
            ));
        }
        let poi_name = model.names[model.primary_poi()].clone();
        return run_gof_extra_at_gen_pois(model, algo, opts, Some(&[(poi_name, r_exp)]), log);
    }
    run_gof_extra_at_gen_pois(model, algo, opts, None, log)
}

/// Run a toy-calibrated `KS` or `AD` Goodness-of-Fit test with explicit multi-POI toy-generation
/// coordinates `gen_pois` (using [`OtherPoisPolicy::FixAllPois`] via the unified
/// `ToyGeneratorState` sampler, `TOY-05`, `TOY-12`, `TOY-21`).
pub fn run_gof_extra_at_gen_pois(
    model: &Model,
    algo: GofAlgorithm,
    opts: &GofExtraOptions,
    gen_pois: Option<&[(String, f64)]>,
    log: &dyn Fn(&str),
) -> Result<GofExtraResult, String> {
    if !opts.mass.is_finite() {
        return Err(format!(
            "run_gof_extra: mass must be finite, got {}",
            opts.mass
        ));
    }
    if let Some(r0) = opts.fixed_r {
        if !r0.is_finite() {
            return Err(format!("run_gof_extra: fixed_r must be finite, got {r0}"));
        }
    }

    opts.backend.check_available()?;

    let poi_idx = model.primary_poi();
    let fixed: Vec<(String, f64)> = opts
        .fixed_r
        .map(|r0| (model.names[poi_idx].clone(), r0))
        .into_iter()
        .collect();

    let obs_fit = fit(model, &fixed, None, log)?;
    if !obs_fit.nll.is_finite() {
        return Err("run_gof_extra: observed-data fit produced non-finite NLL".into());
    }
    let observed = evaluate_gof_statistic(model, algo, &obs_fit.point)?;

    log(&format!(
        "GoodnessOfFit ({}): observed combined = {:.6}, max_channel = {:.6} across {} channel(s)",
        algo.as_str(),
        observed.combined,
        observed.max_channel,
        observed.channels.len()
    ));

    // Toys at the given POIs, else at the fixed signal strength, else at the fitted point; always with all POIs held
    // (TOY-05, TOY-12, TOY-21).
    let generated_at = gen_pois.or(opts.fixed_r.is_some().then_some(fixed.as_slice()));
    let toy_state = match generated_at {
        Some(pois) => ToyGeneratorState::prepare_with_policy(
            model,
            pois,
            opts.toy_mode,
            OtherPoisPolicy::FixAllPois,
        )?,
        None => ToyGeneratorState::from_fitted_point(
            model,
            opts.toy_mode,
            obs_fit.point.clone(),
            model.pois.clone(),
            obs_fit.point[poi_idx],
        ),
    };
    let generated_from = toy_state.base_params();

    let stream_tag: u64 = match algo {
        GofAlgorithm::KolmogorovSmirnov => 0x4B53_0001_0000_0001,
        GofAlgorithm::AndersonDarling => 0x4144_0002_0000_0002,
    };
    let draw = |i: usize| {
        let seed = derive_toy_seed(opts.seed, stream_tag, i);
        toy_state.sample_one(model, i, seed)
    };
    let refit = Refit {
        model,
        algorithm: algo,
        fixed: &fixed,
        start: generated_from,
    };
    let evaluate_toy = |i: usize| -> Option<GofChannelBreakdown> {
        let toy = draw(i).to_model(model);
        if opts.fit_toys {
            return refit.statistic(&toy);
        }
        defined(evaluate_gof_statistic(&toy, algo, generated_from))
    };
    let toys: Vec<GofChannelBreakdown> = if opts.fit_toys && !opts.backend.is_cpu() {
        let drawn: Vec<ToyDataset> = (0..opts.n_toys).into_par_iter().map(draw).collect();
        let evaluated = refit.statistics_of(&drawn, &observed, opts.backend, &opts.monitor)?;
        evaluated.into_iter().flatten().collect()
    } else {
        (0..opts.n_toys)
            .into_par_iter()
            .filter_map(evaluate_toy)
            .collect()
    };
    let toy_values: Vec<f64> = toys.iter().map(|toy| toy.combined).collect();
    let n_dropped = opts.n_toys - toys.len();

    let p_value = fraction_at_least(observed.combined, &toy_values);
    let p_value_err = p_value.map(|p| (p * (1.0 - p) / toy_values.len() as f64).sqrt());
    let channel_p_value = |(c, channel): (usize, &ChannelGof)| {
        let toys = toys.iter().map(|toy| toy.channels[c].statistic);
        let toys: Vec<f64> = toys.filter(|t| !t.is_nan()).collect();
        let p = if channel.empty {
            None
        } else {
            fraction_at_least(channel.statistic, &toys)
        };
        (channel.channel.clone(), p)
    };
    let channel_p_values = observed.channels.iter().enumerate();
    let channel_p_values = channel_p_values.map(channel_p_value).collect();

    if let (Some(p), Some(error)) = (p_value, p_value_err) {
        log(&format!(
            "GoodnessOfFit ({}): p-value = {p:.4} +/- {error:.4} ({} valid toys, {n_dropped} dropped)",
            algo.as_str(),
            toy_values.len(),
        ));
    }

    Ok(GofExtraResult {
        algorithm: algo,
        observed,
        quantiles: GofQuantiles::from_samples(&toy_values),
        toy_values,
        n_toys_requested: opts.n_toys,
        n_dropped,
        p_value,
        p_value_err,
        channel_p_values,
        observed_fit_nll: obs_fit.nll,
        mass: opts.mass,
    })
}

/// A statistic that is a number. A NaN is a failure, an infinite one is not (TOY-15).
fn defined(statistic: Result<GofChannelBreakdown, String>) -> Option<GofChannelBreakdown> {
    statistic.ok().filter(|toy| !toy.combined.is_nan())
}

/// The statistics of toys that are fitted first.
pub(crate) struct Refit<'a> {
    pub(crate) model: &'a Model,
    pub(crate) algorithm: GofAlgorithm,
    /// The parameters that are held in the fits.
    pub(crate) fixed: &'a [(String, f64)],
    /// Where the fits start.
    pub(crate) start: &'a [f64],
}

impl Refit<'_> {
    /// The statistic of the toy that `toy` has as its data, or `None` if there is none.
    pub(crate) fn statistic(&self, toy: &Model) -> Option<GofChannelBreakdown> {
        let fitted = fit(toy, self.fixed, Some(self.start), &crate::quiet).ok()?;
        if !fitted.nll.is_finite() {
            return None;
        }
        defined(evaluate_gof_statistic(toy, self.algorithm, &fitted.point))
    }

    /// [`Self::statistic`] of all `toys`, which will be compared with `observed`, from fits on `backend`.
    pub(crate) fn statistics_of(
        &self,
        toys: &[ToyDataset],
        observed: &GofChannelBreakdown,
        backend: Backend,
        monitor: &EnsembleMonitor,
    ) -> Result<Vec<Option<GofChannelBreakdown>>, String> {
        backend.check_available()?;
        #[cfg(feature = "gpu")]
        if let Some(engine) = Engine::unless_cpu(self.model, backend, monitor)? {
            let toys: Vec<DataOverlay> =
                toys.iter().map(|toy| toy.clone().into_overlay()).collect();
            return self.statistics_on_device(&engine, observed, &toys);
        }
        #[cfg(not(feature = "gpu"))]
        let _ = (observed, monitor);
        let toys = toys.par_iter();
        Ok(toys
            .map(|toy| self.statistic(&toy.to_model(self.model)))
            .collect())
    }

    /// The toys are compared with `observed` in total and channel by channel, so the CPU fits those that are close to
    /// it in any of these numbers.
    #[cfg(feature = "gpu")]
    fn statistics_on_device(
        &self,
        engine: &Engine,
        observed: &GofChannelBreakdown,
        toys: &[DataOverlay],
    ) -> Result<Vec<Option<GofChannelBreakdown>>, String> {
        let toy_model = |i: usize| self.model.with_data_overlay(toys[i].clone());
        // Keep an absolute floor of 1e-5 (well above the ~5e-7 point uncertainty of `OF_THE_POINT`) for small
        // KS/AD values while scaling proportionally for large AD statistics. A NaN is close to everything.
        let is_close = |toy_val: f64, obs_val: f64| {
            let margin = (CONTESTED * obs_val.abs()).max(1e-5);
            toy_val.is_nan() || obs_val.is_nan() || (toy_val - obs_val).abs() <= margin
        };
        let statistic = |i: usize, best: &Minimum| {
            let toy_breakdown =
                match evaluate_gof_statistic(&toy_model(i), self.algorithm, &best.point) {
                    Ok(breakdown) => breakdown,
                    Err(_) => return Verdict::Contested,
                };
            // a channel of one bin has no shape: its statistic is the same for every fit
            let mut with_shape = toy_breakdown
                .channels
                .iter()
                .zip(&observed.channels)
                .filter(|(_, obs_ch)| obs_ch.n_bins > 1)
                .peekable();
            let is_contested = with_shape.peek().is_some()
                && (is_close(toy_breakdown.combined, observed.combined)
                    || with_shape.any(|(toy_ch, obs_ch)| {
                        !obs_ch.empty && is_close(toy_ch.statistic, obs_ch.statistic)
                    }));
            if is_contested {
                Verdict::Contested
            } else {
                Verdict::Value((!toy_breakdown.combined.is_nan()).then_some(toy_breakdown))
            }
        };
        let on_cpu = |i: usize| Ok(self.statistic(&toy_model(i)));
        let values = engine.best_fits(
            self.fixed,
            Certificate::OF_THE_POINT,
            self.start,
            toys,
            statistic,
            on_cpu,
        )?;
        values.into_iter().collect()
    }
}

/// The fraction of the toys with at least the observed statistic, if there are toys and it is a number.
fn fraction_at_least(observed: f64, toys: &[f64]) -> Option<f64> {
    if toys.is_empty() || observed.is_nan() {
        return None;
    }
    let count = toys.iter().filter(|&&t| t >= observed - 1e-15).count();
    Some(count as f64 / toys.len() as f64)
}
