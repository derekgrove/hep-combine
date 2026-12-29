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

use std::collections::HashMap;

use rayon::prelude::*;
use serde_json::{json, Map, Value};

use crate::fit::fit;
use crate::model::Model;
use crate::toys::{derive_toy_seed, OtherPoisPolicy, ToyGeneratorState, ToyMode};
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
            "statistic": json_num(self.statistic),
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
            "combined": json_num(self.combined),
            "max_channel": json_num(self.max_channel),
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
        }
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
        let mut ch_p = Map::new();
        for (name, p) in &self.channel_p_values {
            ch_p.insert(name.clone(), p.map(json_num).unwrap_or(Value::Null));
        }
        let mut root = Map::new();
        root.insert("algo".into(), json!(self.algorithm.as_str()));
        root.insert("mass".into(), json_num(self.mass));
        root.insert("obs".into(), json!([json_num(self.observed.combined)]));
        root.insert(
            "obs_max_channel".into(),
            json_num(self.observed.max_channel),
        );
        root.insert(
            "toy".into(),
            Value::Array(self.toy_values.iter().copied().map(json_num).collect()),
        );
        root.insert("n_toys".into(), json!(self.toy_values.len()));
        root.insert("n_toys_requested".into(), json!(self.n_toys_requested));
        root.insert("n_dropped".into(), json!(self.n_dropped));
        root.insert(
            "p".into(),
            self.p_value.map(json_num).unwrap_or(Value::Null),
        );
        root.insert(
            "p_err".into(),
            self.p_value_err.map(json_num).unwrap_or(Value::Null),
        );
        if let Some(q) = &self.quantiles {
            root.insert("quantiles".into(), q.to_json());
        }
        root.insert("observed_fit_nll".into(), json_num(self.observed_fit_nll));
        root.insert("observed_breakdown".into(), self.observed.to_json());
        root.insert("channel_p_values".into(), Value::Object(ch_p));
        Value::Object(root)
    }
}

fn json_num(x: f64) -> Value {
    if x.is_finite() {
        json!(x)
    } else {
        Value::Null
    }
}

/// Group unmasked bin indices of `model` by `model.channel_of[j]`, preserving card appearance order.
fn group_bins_by_channel(model: &Model) -> Vec<(String, Vec<usize>)> {
    let mut order: Vec<String> = Vec::new();
    let mut by_ch: HashMap<String, Vec<usize>> = HashMap::new();
    for j in 0..model.bins.len() {
        if model.channel_mask[j] {
            continue;
        }
        let ch = model
            .channel_of
            .get(j)
            .cloned()
            .unwrap_or_else(|| model.bins[j].clone());
        let entry = by_ch.entry(ch.clone()).or_insert_with(|| {
            order.push(ch);
            Vec::new()
        });
        entry.push(j);
    }
    order
        .into_iter()
        .map(|ch| {
            let bins = by_ch.remove(&ch).unwrap_or_default();
            (ch, bins)
        })
        .collect()
}

/// Compute exact discrete-bin `KS` or `AD` for a single channel's observed and expected counts.
fn eval_channel_stat(
    channel: String,
    n_obs: &[f64],
    n_exp: &[f64],
    algo: GofAlgorithm,
) -> ChannelGof {
    let n_bins = n_obs.len();
    let obs_tot: f64 = n_obs.iter().map(|&v| v.max(0.0)).sum();
    let exp_tot: f64 = n_exp.iter().map(|&v| v.max(0.0)).sum();

    if n_bins == 0 || obs_tot <= 0.0 {
        return ChannelGof {
            channel,
            n_bins,
            n_obs_total: obs_tot,
            n_exp_total: exp_tot,
            statistic: 0.0,
            empty: true,
            peak_bin: None,
        };
    }

    if exp_tot <= 0.0 {
        let stat = match algo {
            GofAlgorithm::KolmogorovSmirnov => 1.0,
            GofAlgorithm::AndersonDarling => f64::INFINITY,
        };
        return ChannelGof {
            channel,
            n_bins,
            n_obs_total: obs_tot,
            n_exp_total: exp_tot,
            statistic: stat,
            empty: false,
            peak_bin: Some(0),
        };
    }

    let mut cum_obs = 0.0;
    let mut cum_exp = 0.0;
    let mut prev_f_exp = 0.0;
    let mut stat = 0.0;
    let mut peak_bin: Option<usize> = None;
    let mut peak_contrib = -1.0;

    for i in 0..n_bins {
        let oi = n_obs[i].max(0.0);
        let ei = n_exp[i].max(0.0);
        cum_obs += oi;
        cum_exp += ei;
        let f_obs = (cum_obs / obs_tot).clamp(0.0, 1.0);
        let f_exp = (cum_exp / exp_tot).clamp(0.0, 1.0);
        let df_exp = (f_exp - prev_f_exp).max(0.0);
        prev_f_exp = f_exp;

        match algo {
            GofAlgorithm::KolmogorovSmirnov => {
                let d = (f_obs - f_exp).abs();
                if d > stat {
                    stat = d;
                    peak_bin = Some(i);
                }
            }
            GofAlgorithm::AndersonDarling => {
                let diff = f_obs - f_exp;
                // TOY-15: match CMS Combine's `EvaluateADDistance` by skipping singular boundary
                // bins (`f_exp == 0` or `f_exp == 1`) instead of returning +INFINITY and dropping
                // extreme toys.
                let term = if f_exp <= 1e-15 || f_exp >= 1.0 - 1e-15 || df_exp <= 0.0 {
                    0.0
                } else {
                    obs_tot * diff * diff / (f_exp * (1.0 - f_exp)) * df_exp
                };
                stat += term;
                if term > peak_contrib {
                    peak_contrib = term;
                    peak_bin = Some(i);
                }
            }
        }
    }

    ChannelGof {
        channel,
        n_bins,
        n_obs_total: obs_tot,
        n_exp_total: exp_tot,
        statistic: stat,
        empty: false,
        peak_bin,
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
    let grouped = group_bins_by_channel(model);
    let mut channels = Vec::with_capacity(grouped.len());
    let mut combined = 0.0;
    let mut max_channel = 0.0_f64;

    for (ch_name, bin_indices) in grouped {
        let obs_vec: Vec<f64> = bin_indices.iter().map(|&j| model.n_obs[j]).collect();
        let exp_vec: Vec<f64> = bin_indices.iter().map(|&j| expected[j]).collect();
        let ch_res = eval_channel_stat(ch_name, &obs_vec, &exp_vec, algo);
        if !ch_res.empty {
            combined += ch_res.statistic;
            if ch_res.statistic > max_channel || ch_res.statistic.is_infinite() {
                max_channel = ch_res.statistic;
            }
        }
        channels.push(ch_res);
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

    let poi_idx = model.primary_poi();
    let poi_name = model.names[poi_idx].clone();
    let fixed: Vec<(String, f64)> = match opts.fixed_r {
        Some(r0) => vec![(poi_name.clone(), r0)],
        None => Vec::new(),
    };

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

    // Build unified ToyGeneratorState (TOY-05, TOY-12, TOY-21):
    // - explicit `gen_pois` (e.g. `--expectSignal`): prepare with FixAllPois (identical to saturated GoF)
    // - `opts.fixed_r`: prepare at `[(poi, fixed_r)]` with FixAllPois
    // - otherwise: generate from `obs_fit.point` fixing all model POIs
    let toy_state = if let Some(pois) = gen_pois {
        ToyGeneratorState::prepare_with_policy(
            model,
            pois,
            opts.toy_mode,
            OtherPoisPolicy::FixAllPois,
        )?
    } else if let Some(r0) = opts.fixed_r {
        ToyGeneratorState::prepare_with_policy(
            model,
            &[(poi_name.clone(), r0)],
            opts.toy_mode,
            OtherPoisPolicy::FixAllPois,
        )?
    } else {
        ToyGeneratorState::from_fitted_point(
            model,
            opts.toy_mode,
            obs_fit.point.clone(),
            model.pois.clone(),
            obs_fit.point[poi_idx],
        )
    };
    let gen_base_point = toy_state.base_params().to_vec();

    let stream_tag: u64 = match algo {
        GofAlgorithm::KolmogorovSmirnov => 0x4B53_0001_0000_0001,
        GofAlgorithm::AndersonDarling => 0x4144_0002_0000_0002,
    };

    let toy_outcomes: Vec<Option<GofChannelBreakdown>> = (0..opts.n_toys)
        .into_par_iter()
        .map(|i| {
            let toy_seed = derive_toy_seed(opts.seed, stream_tag, i);
            let toy_model = toy_state.sample_one(model, i, toy_seed).to_model(model);
            let eval_point = if opts.fit_toys {
                match fit(&toy_model, &fixed, Some(&gen_base_point), &crate::quiet) {
                    Ok(res) if res.nll.is_finite() => res.point,
                    _ => return None,
                }
            } else {
                gen_base_point.clone()
            };
            // TOY-15: only drop NaN (failed evaluation), never drop extreme +INFINITY toys.
            match evaluate_gof_statistic(&toy_model, algo, &eval_point) {
                Ok(bd) if !bd.combined.is_nan() => Some(bd),
                _ => None,
            }
        })
        .collect();

    let mut toy_values = Vec::with_capacity(opts.n_toys);
    let n_ch = observed.channels.len();
    let mut per_ch_toys: Vec<Vec<f64>> = vec![Vec::with_capacity(opts.n_toys); n_ch];
    let mut n_dropped = 0usize;

    for outcome in toy_outcomes {
        match outcome {
            Some(bd) => {
                toy_values.push(bd.combined);
                for (c, ch) in bd.channels.iter().enumerate() {
                    if c < n_ch && !ch.statistic.is_nan() {
                        per_ch_toys[c].push(ch.statistic);
                    }
                }
            }
            None => n_dropped += 1,
        }
    }

    let (p_value, p_value_err) = if toy_values.is_empty() || observed.combined.is_nan() {
        (None, None)
    } else {
        let n = toy_values.len() as f64;
        let ge = toy_values
            .iter()
            .filter(|&&t| {
                if observed.combined.is_infinite() {
                    t.is_infinite() && t.is_sign_positive()
                } else {
                    t >= observed.combined - 1e-15
                }
            })
            .count() as f64;
        let p = ge / n;
        let err = (p * (1.0 - p) / n).max(0.0).sqrt();
        (Some(p), Some(err))
    };

    let finite_toys: Vec<f64> = toy_values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let quantiles = GofQuantiles::from_samples(&finite_toys);

    let channel_p_values: Vec<(String, Option<f64>)> = observed
        .channels
        .iter()
        .enumerate()
        .map(|(c, ch)| {
            if ch.empty || ch.statistic.is_nan() || per_ch_toys[c].is_empty() {
                (ch.channel.clone(), None)
            } else {
                let n = per_ch_toys[c].len() as f64;
                let ge = per_ch_toys[c]
                    .iter()
                    .filter(|&&t| {
                        if ch.statistic.is_infinite() {
                            t.is_infinite() && t.is_sign_positive()
                        } else {
                            t >= ch.statistic - 1e-15
                        }
                    })
                    .count() as f64;
                (ch.channel.clone(), Some(ge / n))
            }
        })
        .collect();

    if let Some(p) = p_value {
        log(&format!(
            "GoodnessOfFit ({}): p-value = {:.4} +/- {:.4} ({} valid toys, {} dropped)",
            algo.as_str(),
            p,
            p_value_err.unwrap_or(0.0),
            toy_values.len(),
            n_dropped
        ));
    }

    Ok(GofExtraResult {
        algorithm: algo,
        observed,
        toy_values,
        n_toys_requested: opts.n_toys,
        n_dropped,
        p_value,
        p_value_err,
        quantiles,
        channel_p_values,
        observed_fit_nll: obs_fit.nll,
        mass: opts.mass,
    })
}
