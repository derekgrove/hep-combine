//! Massively parallel `HybridNew` frequentist / hybrid-Bayesian engine (`G2.07`, `G2.09`).
//!
//! Features:
//! - Parallel `rayon` evaluation of S+B and B-only toys with deterministic per-toy SplitMix64 seeds
//!   (bit-reproducible across any thread count).
//! - Combine `main` (`684754e`) **AND-convergence** defaults (`r_abs_acc = 0.0`, `r_rel_acc = 0.05`),
//!   eliminating Combine `v11.1.0`'s broken OR-stopping when $r \ll 1$.
//! - Exact `CLs` and `Pmu` exclusion rules (explicitly rejecting Combine's broken doc flag
//!   `"CLsplusb"`, per `IR-06`).
//! - Race-free JSON grid persistence (`save_grid` / `load_grid`), exact toy-pool merging
//!   (`merge_grids`), and `--expectedFromGrid` quantile extraction (fixing `HybridNew.cc:1235`'s
//!   out-of-bounds index bug).
//! - Discovery significance via `HybridNew` (`hybrid_new_significance`, `--LHCmode LHC-significance`).
//! - Production HTCondor & Slurm batch campaign generator (`generate_batch_script`, `G2.09`).

use std::path::Path;

use rayon::prelude::*;
use serde_json::{json, Value};
use statrs::distribution::{Beta, ContinuousCDF};

use crate::model::Model;
use crate::pyfmt::g;
use crate::stats::{self, norm_isf};

use super::test_stats::{evaluate_test_stat, TailDirection, TestStatKind};
use super::{derive_toy_seed, parse_f64_vec, ToyGeneratorState, ToyMode};

/// Schema identifier stored in saved HybridNew grid JSON files.
pub const GRID_FORMAT: &str = "combine_fit_hybrid_grid_v1";

/// Discrete-model tie-breaking tolerance (matching Combine's `HybridNew::EPS` concept without
/// distorting continuous distributions: toys with `q_toy == q_obs` within floating-point rounding
/// are included in the tail).
const TAIL_EPS: f64 = 1e-9;

/// Exclusion rule used by `HybridNew` (`--rule CLs` or `--rule Pmu`; per Combine `IR-06`,
/// `--rule CLsplusb` is rejected by Combine and must not be silently accepted).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HybridRule {
    /// Modified frequentist $\mathrm{CL}_s = p_\mu / (1 - p_b)$ (recommended LHC default).
    Cls,
    /// Pure frequentist S+B $p$-value $p_\mu \equiv \mathrm{CL}_{s+b}$ (`--rule Pmu`).
    Pmu,
}

impl HybridRule {
    /// Canonical Combine string (`"CLs"` or `"Pmu"`).
    pub fn as_str(self) -> &'static str {
        match self {
            HybridRule::Cls => "CLs",
            HybridRule::Pmu => "Pmu",
        }
    }

    /// Parse a `--rule` value, matching Combine's exact validation (`IR-06`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cls" => Ok(HybridRule::Cls),
            "pmu" => Ok(HybridRule::Pmu),
            "clsplusb" => Err(
                "HybridNew: rule 'CLsplusb' is invalid in Combine (IR-06); use 'Pmu' instead"
                    .into(),
            ),
            _ => Err(format!(
                "HybridNew: unknown rule '{s}' (must be 'CLs' or 'Pmu')"
            )),
        }
    }
}

/// Configuration for [`eval_hypo_test`], [`hybrid_new_limit`], and [`hybrid_new_significance`].
#[derive(Debug, Clone)]
pub struct HybridNewOptions {
    /// Test statistic (`LHC`, `LHCFC`, `Profile`, `LEP`, `TEV`, `MLZ`).
    pub test_stat: TestStatKind,
    /// Toy generation prescription (`Frequentist`, `PriorPredictive`, `NoSystematics`).
    pub toy_mode: ToyMode,
    /// Exclusion rule (`Cls` or `Pmu`).
    pub rule: HybridRule,
    /// Confidence level (default `0.95`, corresponding to $\alpha = 1 - \mathrm{CL} = 0.05$).
    pub cl: f64,
    /// Number of S+B toys thrown per hypothesis-test point (default `500`).
    pub toys_per_point: usize,
    /// Master RNG seed (default `123456`).
    pub seed: u64,
    /// Absolute accuracy requirement on `r` (`0.0` disables; Combine `main` `684754e` default `0.0`).
    pub r_abs_acc: f64,
    /// Relative accuracy requirement on `r` (`0.0` disables; Combine `main` `684754e` default `0.05`).
    pub r_rel_acc: f64,
    /// Target statistical error on `CLs`/`Pmu` near the crossing (`0.0` disables adaptive toy
    /// refinement; default `0.005`).
    pub cls_acc: f64,
    /// If `true`, throw as many B-only toys as S+B toys at every point; if `false`, throw
    /// `max(1, toys_per_point / 4)` B-only toys (upgraded automatically to `toys_per_point` when
    /// `expected_quantiles` is non-empty).
    pub full_b_toys: bool,
    /// Optional background-only expected limit quantiles to compute from the grid
    /// (e.g. `vec![0.025, 0.16, 0.5, 0.84, 0.975]`).
    pub expected_quantiles: Vec<f64>,
    /// Lower bound of POI search domain (default `0.0`).
    pub r_min: f64,
    /// Upper bound of POI search domain (default `20.0`).
    pub r_max: f64,
    /// Maximum adaptive root-finding iterations (default `30`).
    pub max_iters: usize,
}

impl Default for HybridNewOptions {
    fn default() -> Self {
        HybridNewOptions {
            test_stat: TestStatKind::Lhc,
            toy_mode: ToyMode::Frequentist,
            rule: HybridRule::Cls,
            cl: 0.95,
            toys_per_point: 500,
            seed: 123456,
            r_abs_acc: 0.0,
            r_rel_acc: 0.05,
            cls_acc: 0.005,
            full_b_toys: false,
            expected_quantiles: Vec::new(),
            r_min: 0.0,
            r_max: 20.0,
            max_iters: 30,
        }
    }
}

/// Hypothesis test evaluation at a single signal-strength point `r`.
#[derive(Debug, Clone, PartialEq)]
pub struct HypoTestPoint {
    /// Tested signal strength `r`.
    pub r: f64,
    /// Observed test statistic $q_{\mathrm{obs}}$ on data ($2\Delta\mathrm{NLL}$ scale).
    pub q_obs: f64,
    /// Toy test-statistic distribution under the S+B hypothesis ($\mu = r$).
    pub q_sb: Vec<f64>,
    /// Toy test-statistic distribution under the B-only hypothesis ($\mu = 0$).
    pub q_b: Vec<f64>,
    /// $\mathrm{CL}_{s+b} = p_\mu$.
    pub clsb: f64,
    /// Binomial standard error on $\mathrm{CL}_{s+b}$.
    pub clsb_err: f64,
    /// $\mathrm{CL}_b = 1 - p_b$.
    pub clb: f64,
    /// Binomial standard error on $\mathrm{CL}_b$.
    pub clb_err: f64,
    /// $\mathrm{CL}_s = \mathrm{CL}_{s+b} / \mathrm{CL}_b$ (`0.0` if $\mathrm{CL}_b = 0$).
    pub cls: f64,
    /// Propagated error on $\mathrm{CL}_s$ (exact RooStats `HypoTestResult::CLsError` formula).
    pub cls_err: f64,
}

impl HypoTestPoint {
    /// Build a [`HypoTestPoint`] from observed `q_obs` and toy samples `(q_sb, q_b)` under `tail`.
    pub fn from_samples(
        r: f64,
        q_obs: f64,
        q_sb: Vec<f64>,
        q_b: Vec<f64>,
        tail: TailDirection,
    ) -> Self {
        let (clsb, clsb_err, clb, clb_err, cls, cls_err) =
            compute_cls_stats(q_obs, &q_sb, &q_b, tail);
        HypoTestPoint {
            r,
            q_obs,
            q_sb,
            q_b,
            clsb,
            clsb_err,
            clb,
            clb_err,
            cls,
            cls_err,
        }
    }

    /// Recompute `(clsb, clsb_err, clb, clb_err, cls, cls_err)` at an arbitrary threshold `q_val`.
    pub fn recompute_at_q(
        &self,
        q_val: f64,
        tail: TailDirection,
    ) -> (f64, f64, f64, f64, f64, f64) {
        compute_cls_stats(q_val, &self.q_sb, &self.q_b, tail)
    }

    /// Value and uncertainty of the exclusion metric (`CLs` or `Pmu`) at the observed `q_obs`.
    pub fn metric(&self, rule: HybridRule) -> (f64, f64) {
        match rule {
            HybridRule::Cls => (self.cls, self.cls_err),
            HybridRule::Pmu => (self.clsb, self.clsb_err),
        }
    }

    /// Expected `(metric, metric_err)` at background-only quantile `quantile` $\in [0, 1]$
    /// (Combine's `applyClsQuantile` algorithm, with OOB-safe clamping).
    pub fn expected_metric(
        &self,
        quantile: f64,
        rule: HybridRule,
        tail: TailDirection,
    ) -> Result<(f64, f64), String> {
        if !(0.0..=1.0).contains(&quantile) || !quantile.is_finite() {
            return Err(format!(
                "expected_metric: quantile must be in [0, 1], got {quantile}"
            ));
        }
        if self.q_b.is_empty() || self.q_sb.is_empty() {
            return Err(format!(
                "expected_metric at r={}: empty toy distribution (n_sb={}, n_b={})",
                g(self.r, 5),
                self.q_sb.len(),
                self.q_b.len()
            ));
        }

        let mut sb_sorted = self.q_sb.clone();
        let mut b_sorted = self.q_b.clone();
        sb_sorted.sort_by(f64::total_cmp);
        b_sorted.sort_by(f64::total_cmp);

        let n_sb = sb_sorted.len() as f64;
        let n_b = b_sorted.len() as f64;

        // Evaluate (metric, q_thresh) at every B-only toy in O((N_sb + N_b) log N_sb).
        let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(b_sorted.len());
        for &qb in &b_sorted {
            let (k_sb, k_b) = match tail {
                TailDirection::Right => {
                    let cut = qb - TAIL_EPS;
                    let idx_sb = sb_sorted.partition_point(|&v| v < cut);
                    let idx_b = b_sorted.partition_point(|&v| v < cut);
                    (sb_sorted.len() - idx_sb, b_sorted.len() - idx_b)
                }
                TailDirection::Left => {
                    let cut = qb + TAIL_EPS;
                    let idx_sb = sb_sorted.partition_point(|&v| v <= cut);
                    let idx_b = b_sorted.partition_point(|&v| v <= cut);
                    (idx_sb, idx_b)
                }
            };
            let p_sb = k_sb as f64 / n_sb;
            let p_b = k_b as f64 / n_b;
            let val = match rule {
                HybridRule::Cls => {
                    if p_b > 0.0 {
                        p_sb / p_b
                    } else {
                        0.0
                    }
                }
                HybridRule::Pmu => p_sb,
            };
            pairs.push((val, qb));
        }

        // Sort ascending by CLs/Pmu: low quantile (e.g. 0.025 = -2 sigma) has small CLs -> lower r limit,
        // high quantile (e.g. 0.975 = +2 sigma) has large CLs -> higher r limit.
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

        // OOB-safe quantile index (fixes Combine HybridNew.cc:1235 `btoys.size()` OOB bug).
        let idx = ((quantile * (pairs.len() as f64)).floor() as usize).min(pairs.len() - 1);
        let q_at_quantile = pairs[idx].1;
        let (clsb, clsb_err, _clb, _clb_err, cls, cls_err) =
            compute_cls_stats(q_at_quantile, &self.q_sb, &self.q_b, tail);
        Ok(match rule {
            HybridRule::Cls => (cls, cls_err),
            HybridRule::Pmu => (clsb, clsb_err),
        })
    }

    /// Serialize this point to JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "r": self.r,
            "q_obs": self.q_obs,
            "q_sb": self.q_sb,
            "q_b": self.q_b,
            "clsb": self.clsb,
            "clsb_err": self.clsb_err,
            "clb": self.clb,
            "clb_err": self.clb_err,
            "cls": self.cls,
            "cls_err": self.cls_err,
        })
    }

    /// Deserialize a point from JSON (recomputing summary statistics if omitted).
    pub fn from_json(value: &Value, tail: TailDirection) -> Result<Self, String> {
        let obj = value
            .as_object()
            .ok_or_else(|| "HypoTestPoint: expected JSON object".to_string())?;
        let r = obj
            .get("r")
            .and_then(Value::as_f64)
            .ok_or_else(|| "HypoTestPoint: missing or invalid 'r'".to_string())?;
        let q_obs = obj
            .get("q_obs")
            .and_then(Value::as_f64)
            .ok_or_else(|| "HypoTestPoint: missing or invalid 'q_obs'".to_string())?;
        let q_sb = parse_f64_vec(obj, "q_sb", "HypoTestPoint")?;
        let q_b = parse_f64_vec(obj, "q_b", "HypoTestPoint")?;
        Ok(HypoTestPoint::from_samples(r, q_obs, q_sb, q_b, tail))
    }
}

/// Exact 1-sigma (68.27% CL) Clopper–Pearson binomial confidence interval `(p_lo, p_hi, err)`
/// for `k` surviving toys out of `n` total toys (`REV-STAT-05`).
///
/// - `k == 0`: one-sided 68.27% upper bound `p_hi = 1 - alpha^(1/n)` (`alpha = 2 * Phi(-1) ≈ 0.3173105`),
///   `p_lo = 0.0`, `err = p_hi > 0` (never collapses to `0`).
/// - `k == n`: symmetric lower bound `p_lo = alpha^(1/n)`, `p_hi = 1.0`, `err = 1.0 - p_lo > 0`.
/// - `0 < k < n`: exact Beta-quantile two-sided 68.27% interval with `err = 0.5 * (p_hi - p_lo)`.
pub(crate) fn clopper_pearson_1sigma(k: usize, n: usize) -> (f64, f64, f64) {
    if n == 0 {
        return (0.0, 1.0, 0.0);
    }
    const ALPHA_1SIGMA: f64 = 0.317_310_507_862_914_15; // 1 - erf(1 / sqrt(2))
    let nf = n as f64;
    if k == 0 {
        let p_hi = 1.0 - ALPHA_1SIGMA.powf(1.0 / nf);
        return (0.0, p_hi, p_hi);
    }
    if k >= n {
        let p_lo = ALPHA_1SIGMA.powf(1.0 / nf);
        return (p_lo, 1.0, 1.0 - p_lo);
    }
    let kf = k as f64;
    let p_lo = Beta::new(kf, nf - kf + 1.0)
        .map(|b| b.inverse_cdf(0.5 * ALPHA_1SIGMA))
        .unwrap_or(0.0);
    let p_hi = Beta::new(kf + 1.0, nf - kf)
        .map(|b| b.inverse_cdf(1.0 - 0.5 * ALPHA_1SIGMA))
        .unwrap_or(1.0);
    let err = 0.5 * (p_hi - p_lo);
    (p_lo, p_hi, err)
}

/// Compute exact `(clsb, clsb_err, clb, clb_err, cls, cls_err)` at threshold `q_obs`, using exact
/// Clopper–Pearson 1-sigma binomial uncertainties so `k == 0` or `k == n` never collapses to zero error.
pub(crate) fn compute_cls_stats(
    q_obs: f64,
    q_sb: &[f64],
    q_b: &[f64],
    tail: TailDirection,
) -> (f64, f64, f64, f64, f64, f64) {
    let tail_frac = |samples: &[f64]| -> (f64, f64) {
        if samples.is_empty() {
            return (0.0, 0.0);
        }
        let n = samples.len();
        let k = match tail {
            TailDirection::Right => samples.iter().filter(|&&q| q >= q_obs - TAIL_EPS).count(),
            TailDirection::Left => samples.iter().filter(|&&q| q <= q_obs + TAIL_EPS).count(),
        };
        let p = k as f64 / n as f64;
        let (_, _, err) = clopper_pearson_1sigma(k, n);
        (p, err)
    };

    let (clsb, clsb_err) = tail_frac(q_sb);
    let (clb, clb_err) = tail_frac(q_b);
    let (cls, cls_err) = if clb > 0.0 {
        let cls = clsb / clb;
        let err = (clsb_err * clsb_err + (cls * clb_err).powi(2)).sqrt() / clb;
        (cls, err)
    } else {
        (0.0, clsb_err.max(clb_err))
    };
    (clsb, clsb_err, clb, clb_err, cls, cls_err)
}

/// Combine `main` (`684754e`) AND-logic target accuracy `dr_max` for signal strength `r`.
///
/// - Rejects negative `r_abs_acc`/`r_rel_acc` or both zero.
/// - When both are `> 0`: returns `min(r_abs_acc, r_rel_acc * |r|)` (**AND-logic**).
/// - When `r_abs_acc == 0` (the `main` default): returns `r_rel_acc * |r|`.
/// - When `r_rel_acc == 0`: returns `r_abs_acc`.
pub fn limit_accuracy(r: f64, r_abs_acc: f64, r_rel_acc: f64) -> Result<f64, String> {
    if !r_abs_acc.is_finite() || !r_rel_acc.is_finite() || r_abs_acc < 0.0 || r_rel_acc < 0.0 {
        return Err(format!(
            "HybridNew: r_abs_acc ({r_abs_acc}) and r_rel_acc ({r_rel_acc}) must be finite and >= 0"
        ));
    }
    if r_abs_acc == 0.0 && r_rel_acc == 0.0 {
        return Err("HybridNew: at least one of r_abs_acc or r_rel_acc must be > 0".into());
    }
    let abs_req = if r_abs_acc > 0.0 {
        r_abs_acc
    } else {
        f64::INFINITY
    };
    let rel_req = if r_rel_acc > 0.0 {
        r_rel_acc * r.abs().max(1e-12)
    } else {
        f64::INFINITY
    };
    Ok(abs_req.min(rel_req))
}

/// Evaluate Combine `main` (`684754e`) AND-convergence:
/// - `dr <= r_abs_acc` (when `r_abs_acc > 0`), **AND**
/// - `dr / |r| <= r_rel_acc` (when `r_rel_acc > 0`), **AND**
/// - `cls_err <= cls_acc` (when `cls_acc > 0`).
pub fn is_converged(
    r: f64,
    dr: f64,
    cls_err: f64,
    opts: &HybridNewOptions,
) -> Result<bool, String> {
    let dr_req = limit_accuracy(r, opts.r_abs_acc, opts.r_rel_acc)?;
    let r_ok = dr <= dr_req;
    let cls_ok = opts.cls_acc <= 0.0 || cls_err <= opts.cls_acc;
    Ok(r_ok && cls_ok)
}

/// Evaluate a single hypothesis-test point at signal strength `r` by generating and evaluating
/// S+B and B-only toys in parallel with `rayon`.
pub fn eval_hypo_test(
    model: &Model,
    r: f64,
    opts: &HybridNewOptions,
) -> Result<HypoTestPoint, String> {
    validate_eval_opts(r, opts)?;
    let q_obs = evaluate_test_stat(model, opts.test_stat, r)?;
    let n_sb = opts.toys_per_point;
    let n_b = n_b_toys_for_point(opts);
    let poi_name = model.names[model.primary_poi()].clone();

    let state_sb = ToyGeneratorState::prepare(model, &[(poi_name.clone(), r)], opts.toy_mode)?;
    let state_b = ToyGeneratorState::prepare(model, &[(poi_name, 0.0)], opts.toy_mode)?;

    let (q_sb, q_b) = eval_toy_batch(model, r, &state_sb, &state_b, n_sb, n_b, opts, 0)?;
    Ok(HypoTestPoint::from_samples(
        r,
        q_obs,
        q_sb,
        q_b,
        opts.test_stat.tail_direction(),
    ))
}

fn n_b_toys_for_point(opts: &HybridNewOptions) -> usize {
    if opts.full_b_toys || !opts.expected_quantiles.is_empty() {
        opts.toys_per_point
    } else {
        match opts.rule {
            HybridRule::Cls => (opts.toys_per_point / 4).max(1),
            HybridRule::Pmu => (opts.toys_per_point / 10).max(1),
        }
    }
}

fn validate_eval_opts(r: f64, opts: &HybridNewOptions) -> Result<(), String> {
    if !r.is_finite() {
        return Err(format!("eval_hypo_test: r must be finite, got {r}"));
    }
    if opts.toys_per_point == 0 {
        return Err("eval_hypo_test: toys_per_point must be >= 1".into());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_toy_batch(
    model: &Model,
    r: f64,
    state_sb: &ToyGeneratorState,
    state_b: &ToyGeneratorState,
    n_sb: usize,
    n_b: usize,
    opts: &HybridNewOptions,
    batch_idx: u64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let r_bits = if r == 0.0 { 0u64 } else { r.to_bits() };
    let stream_sb = r_bits ^ (batch_idx.wrapping_mul(0xD1B5_4A32_D192_ED03)) ^ 0x5B5B_5B5B_5B5B_5B5B;
    let stream_b = r_bits ^ (batch_idx.wrapping_mul(0x94D0_49BB_1331_11EB)) ^ 0xB0B0_B0B0_B0B0_B0B0;

    let q_sb: Vec<f64> = (0..n_sb)
        .into_par_iter()
        .map(|i| {
            let toy_seed = derive_toy_seed(opts.seed, stream_sb, i);
            let toy = state_sb.sample_one(model, i, toy_seed);
            let toy_model = toy.to_model(model);
            evaluate_test_stat(&toy_model, opts.test_stat, r)
        })
        .collect::<Result<Vec<f64>, String>>()?;

    let q_b: Vec<f64> = (0..n_b)
        .into_par_iter()
        .map(|i| {
            let toy_seed = derive_toy_seed(opts.seed, stream_b, i);
            let toy = state_b.sample_one(model, i, toy_seed);
            let toy_model = toy.to_model(model);
            evaluate_test_stat(&toy_model, opts.test_stat, r)
        })
        .collect::<Result<Vec<f64>, String>>()?;

    Ok((q_sb, q_b))
}

/// Evaluate a point, and if near `alpha` (`|val - alpha| < 3 * err`) with `err > opts.cls_acc`,
/// adaptively append parallel toy batches (up to `max_extra_batches`) until `err <= opts.cls_acc`.
fn eval_point_adaptive(
    model: &Model,
    r: f64,
    alpha: f64,
    opts: &HybridNewOptions,
) -> Result<HypoTestPoint, String> {
    validate_eval_opts(r, opts)?;
    let q_obs = evaluate_test_stat(model, opts.test_stat, r)?;
    let n_sb = opts.toys_per_point;
    let n_b = n_b_toys_for_point(opts);
    let poi_name = model.names[model.primary_poi()].clone();
    let state_sb = ToyGeneratorState::prepare(model, &[(poi_name.clone(), r)], opts.toy_mode)?;
    let state_b = ToyGeneratorState::prepare(model, &[(poi_name, 0.0)], opts.toy_mode)?;
    let tail = opts.test_stat.tail_direction();

    let (mut q_sb, mut q_b) = eval_toy_batch(model, r, &state_sb, &state_b, n_sb, n_b, opts, 0)?;
    let mut pt = HypoTestPoint::from_samples(r, q_obs, q_sb.clone(), q_b.clone(), tail);

    // Guard adaptive bisection against locking onto Monte Carlo noise:
    // - when cls_acc > 0, refine near alpha until err <= cls_acc or |val - alpha| >= 3 * err;
    // - even when cls_acc == 0, refine ambiguous sign flips (|val - alpha| < 1.5 * err and err > 0.1 * alpha)
    //   up to 4 extra batches so a 1-sigma MC fluctuation cannot permanently lock the bracket on the wrong side.
    let (max_extra_batches, target_err, z_sep) = if opts.cls_acc > 0.0 {
        (8u64, opts.cls_acc, 3.0)
    } else {
        (4u64, 0.1 * alpha, 1.5)
    };
    for batch in 1..=max_extra_batches {
        let (val, err) = pt.metric(opts.rule);
        if err <= target_err || (val - alpha).abs() >= z_sep * err.max(target_err) {
            break;
        }
        let (more_sb, more_b) =
            eval_toy_batch(model, r, &state_sb, &state_b, n_sb, n_b, opts, batch)?;
        q_sb.extend(more_sb);
        q_b.extend(more_b);
        pt = HypoTestPoint::from_samples(r, q_obs, q_sb.clone(), q_b.clone(), tail);
    }

    Ok(pt)
}

/// Collection of [`HypoTestPoint`]s across a grid of signal-strength hypotheses, supporting
/// JSON persistence, race-free multi-job merging, and observed / `--expectedFromGrid` limits.
#[derive(Debug, Clone, PartialEq)]
pub struct HybridNewGrid {
    /// Test statistic used to construct all points in this grid.
    pub test_stat: TestStatKind,
    /// Toy generation mode used to construct all points in this grid.
    pub toy_mode: ToyMode,
    /// Hypothesis-test points, kept sorted ascending by `r`.
    pub points: Vec<HypoTestPoint>,
}

impl HybridNewGrid {
    /// Create a new empty grid.
    pub fn new(test_stat: TestStatKind, toy_mode: ToyMode) -> Self {
        HybridNewGrid {
            test_stat,
            toy_mode,
            points: Vec::new(),
        }
    }

    /// Insert or merge a point into this grid (merging toy pools if an existing point has matching `r`).
    pub fn insert(&mut self, point: HypoTestPoint) {
        let tol = 1e-9 * point.r.abs().max(1.0);
        let tail = self.test_stat.tail_direction();
        if let Some(existing) = self
            .points
            .iter_mut()
            .find(|p| (p.r - point.r).abs() <= tol)
        {
            existing.q_sb.extend(point.q_sb);
            existing.q_b.extend(point.q_b);
            let (clsb, clsb_err, clb, clb_err, cls, cls_err) =
                compute_cls_stats(existing.q_obs, &existing.q_sb, &existing.q_b, tail);
            existing.clsb = clsb;
            existing.clsb_err = clsb_err;
            existing.clb = clb;
            existing.clb_err = clb_err;
            existing.cls = cls;
            existing.cls_err = cls_err;
        } else {
            self.points.push(point);
            self.points.sort_by(|a, b| a.r.total_cmp(&b.r));
        }
    }

    /// Total number of S+B and B-only toys stored across all grid points.
    pub fn total_toys(&self) -> usize {
        self.points
            .iter()
            .map(|p| p.q_sb.len() + p.q_b.len())
            .sum()
    }

    /// Serialize to a JSON value (`combine_fit_hybrid_grid_v1`).
    pub fn to_json(&self) -> Value {
        json!({
            "format": GRID_FORMAT,
            "test_stat": self.test_stat.as_str(),
            "toy_mode": self.toy_mode.as_str(),
            "points": self.points.iter().map(HypoTestPoint::to_json).collect::<Vec<Value>>(),
        })
    }

    /// Deserialize from a JSON value.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let obj = value
            .as_object()
            .ok_or_else(|| "HybridNewGrid: expected JSON object".to_string())?;
        if let Some(fmt) = obj.get("format").and_then(Value::as_str) {
            if fmt != GRID_FORMAT {
                return Err(format!(
                    "HybridNewGrid: unsupported format '{fmt}' (expected '{GRID_FORMAT}')"
                ));
            }
        }
        let test_stat = obj
            .get("test_stat")
            .and_then(Value::as_str)
            .ok_or_else(|| "HybridNewGrid: missing 'test_stat'".to_string())
            .and_then(TestStatKind::parse)?;
        let toy_mode = obj
            .get("toy_mode")
            .and_then(Value::as_str)
            .ok_or_else(|| "HybridNewGrid: missing 'toy_mode'".to_string())
            .and_then(ToyMode::parse)?;
        let arr = obj
            .get("points")
            .and_then(Value::as_array)
            .ok_or_else(|| "HybridNewGrid: missing 'points' array".to_string())?;
        let tail = test_stat.tail_direction();
        let mut points: Vec<HypoTestPoint> = arr
            .iter()
            .map(|v| HypoTestPoint::from_json(v, tail))
            .collect::<Result<Vec<_>, String>>()?;
        points.sort_by(|a, b| a.r.total_cmp(&b.r));
        Ok(HybridNewGrid {
            test_stat,
            toy_mode,
            points,
        })
    }
}

/// Save a [`HybridNewGrid`] to `path` as JSON.
pub fn save_grid(grid: &HybridNewGrid, path: &Path) -> Result<(), String> {
    let text = serde_json::to_string_pretty(&grid.to_json())
        .map_err(|e| format!("save_grid: JSON serialization failed: {e}"))?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("save_grid: cannot create {}: {e}", parent.display()))?;
        }
    }
    std::fs::write(path, text)
        .map_err(|e| format!("save_grid: cannot write {}: {e}", path.display()))
}

/// Load a [`HybridNewGrid`] from a JSON file written by [`save_grid`].
pub fn load_grid(path: &Path) -> Result<HybridNewGrid, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("load_grid: cannot read {}: {e}", path.display()))?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|e| format!("load_grid: invalid JSON in {}: {e}", path.display()))?;
    HybridNewGrid::from_json(&value)
}

/// Race-free deterministic merging of multiple [`HybridNewGrid`]s (e.g. from parallel HTCondor /
/// Slurm array jobs).
///
/// Points with matching `r` (within relative tolerance `1e-9`) have their S+B and B-only toy pools
/// concatenated and their `CLs`, `CLs+b`, `CLb`, and binomial errors recomputed from the combined
/// ensemble.
pub fn merge_grids(grids: &[HybridNewGrid]) -> HybridNewGrid {
    let Some(first) = grids.first() else {
        return HybridNewGrid::new(TestStatKind::Lhc, ToyMode::Frequentist);
    };
    let mut merged = HybridNewGrid::new(first.test_stat, first.toy_mode);
    for grid in grids {
        for pt in &grid.points {
            merged.insert(pt.clone());
        }
    }
    merged
}

/// Extract the observed (`quantile = None`) or expected (`quantile = Some(q)`, e.g. `0.025`, `0.16`,
/// `0.5`, `0.84`, `0.975`) upper limit and its estimated uncertainty `(limit, limit_err)` from a
/// [`HybridNewGrid`].
pub fn limit_from_grid(
    grid: &HybridNewGrid,
    cl: f64,
    rule: HybridRule,
    quantile: Option<f64>,
) -> Result<(f64, f64), String> {
    if !(cl > 0.0 && cl < 1.0) {
        return Err(format!("limit_from_grid: cl must be in (0, 1), got {cl}"));
    }
    if grid.points.is_empty() {
        return Err("limit_from_grid: grid contains no points".into());
    }
    let alpha = 1.0 - cl;
    let tail = grid.test_stat.tail_direction();

    let mut curve: Vec<(f64, f64, f64)> = Vec::with_capacity(grid.points.len());
    for pt in &grid.points {
        let (val, err) = match quantile {
            None => pt.metric(rule),
            Some(q) => pt.expected_metric(q, rule, tail)?,
        };
        if val.is_finite() {
            curve.push((pt.r, val, err));
        }
    }
    curve.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Anchor r = 0 at CLs = 1.0 if CLs rule and grid starts above 0 with val < alpha.
    if rule == HybridRule::Cls
        && curve.first().is_some_and(|p| p.0 > 0.0 && p.1 < alpha)
    {
        curve.insert(0, (0.0, 1.0, 0.0));
    }

    if curve.len() < 2 {
        return Err("limit_from_grid: need at least 2 grid points to interpolate a limit".into());
    }

    // Locate bracket straddling alpha (val_lo >= alpha >= val_hi).
    let mut bracket: Option<usize> = None;
    for i in 0..curve.len() - 1 {
        if curve[i].1 >= alpha && curve[i + 1].1 <= alpha {
            bracket = Some(i);
            break;
        }
    }
    let Some(i) = bracket else {
        let first = curve.first().unwrap();
        let last = curve.last().unwrap();
        return Err(format!(
            "limit_from_grid: grid [{}, {}] does not bracket target {} = {} (values {} .. {})",
            g(first.0, 5),
            g(last.0, 5),
            rule.as_str(),
            g(alpha, 4),
            g(first.1, 4),
            g(last.1, 4)
        ));
    };

    let (r0, v0, e0) = curve[i];
    let (r1, v1, e1) = curve[i + 1];
    Ok(interpolate_crossing(r0, v0, e0, r1, v1, e1, alpha))
}

fn interpolate_crossing(
    r0: f64,
    v0: f64,
    e0: f64,
    r1: f64,
    v1: f64,
    e1: f64,
    alpha: f64,
) -> (f64, f64) {
    if (v0 - alpha).abs() <= 1e-12 {
        return (r0, 0.5 * (r1 - r0));
    }
    if (v1 - alpha).abs() <= 1e-12 {
        return (r1, 0.5 * (r1 - r0));
    }
    let dr = r1 - r0;
    if v0 > 0.0 && v1 > 0.0 && v0 > v1 {
        let log0 = v0.ln();
        let log1 = v1.ln();
        let log_t = alpha.ln();
        let dlog = log1 - log0;
        let frac = ((log_t - log0) / dlog).clamp(0.0, 1.0);
        let r_est = r0 + dr * frac;
        let err = if e0 > 0.0 || e1 > 0.0 {
            let t0 = ((log_t - log1) * (e0 / v0)).abs();
            let t1 = ((log_t - log0) * (e1 / v1)).abs();
            let prop = t0.hypot(t1) * dr / (dlog * dlog);
            prop.max(0.1 * dr).min(0.5 * dr)
        } else {
            0.5 * dr
        };
        (r_est, err)
    } else {
        // Linear fallback when v1 == 0.0 (zero toys survived in the upper tail).
        let dv = v1 - v0;
        let frac = if dv.abs() > 1e-15 {
            ((alpha - v0) / dv).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let r_est = r0 + dr * frac;
        let err = if dv.abs() > 1e-15 && (e0 > 0.0 || e1 > 0.0) {
            let prop = ((1.0 - frac) * e0).hypot(frac * e1) * dr / dv.abs();
            prop.max(0.1 * dr).min(0.5 * dr)
        } else {
            0.5 * dr
        };
        (r_est, err)
    }
}

/// Complete output of [`hybrid_new_limit`].
#[derive(Debug, Clone, PartialEq)]
pub struct HybridNewResult {
    /// Observed upper limit on the primary POI (`r`).
    pub observed: f64,
    /// Estimated uncertainty on `observed`.
    pub observed_err: f64,
    /// Expected limits `(quantile, limit, limit_err)` for each requested quantile in
    /// `opts.expected_quantiles`.
    pub expected: Vec<(f64, f64, f64)>,
    /// All evaluated hypothesis-test points, ready for persistence or merging.
    pub grid: HybridNewGrid,
    /// Number of adaptive root-finding iterations performed.
    pub iterations: usize,
    /// Whether Combine `main` (`684754e`) AND-convergence was reached within `max_iters`.
    pub converged: bool,
    /// Total number of S+B + B-only toys evaluated.
    pub total_toys: usize,
}

/// Compute exact toy-based upper limit (and optional expected bands) via `HybridNew`:
/// asymptotic hint $\to$ bracketing $\to$ safeguarded `logSecant` / bisection with Combine `main`
/// (`684754e`) AND-convergence.
pub fn hybrid_new_limit(
    model: &Model,
    opts: &HybridNewOptions,
    log: &dyn Fn(&str),
) -> Result<HybridNewResult, String> {
    if !(opts.cl > 0.0 && opts.cl < 1.0) {
        return Err(format!("HybridNew: cl must be in (0, 1), got {}", opts.cl));
    }
    if opts.toys_per_point == 0 {
        return Err("HybridNew: toys_per_point must be >= 1".into());
    }
    if !(opts.r_min.is_finite() && opts.r_max.is_finite() && opts.r_min < opts.r_max) {
        return Err(format!(
            "HybridNew: invalid search range [{}, {}]",
            opts.r_min, opts.r_max
        ));
    }
    if opts.max_iters == 0 {
        return Err("HybridNew: max_iters must be >= 1".into());
    }
    // Validate r_abs_acc / r_rel_acc upfront per Combine main 684754e.
    limit_accuracy(1.0, opts.r_abs_acc, opts.r_rel_acc)?;

    let alpha = 1.0 - opts.cl;
    let mut grid = HybridNewGrid::new(opts.test_stat, opts.toy_mode);

    // Step 1: asymptotic hint for fast bracketing (even when true r << 1 or r >> 1).
    let asym = stats::limits(model, opts.cl, false, true, &crate::quiet)
        .or_else(|_| stats::limits(model, opts.cl, true, true, &crate::quiet))
        .ok();
    let hint = asym
        .and_then(|l| l.observed.or(Some(l.expected[2])))
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0)
        .clamp(opts.r_min + 1e-9 * (opts.r_max - opts.r_min), opts.r_max);
    log(&format!(
        "HybridNew ({}, {}, {}): target = {}, asymptotic hint r = {}",
        opts.test_stat.as_str(),
        opts.toy_mode.as_str(),
        opts.rule.as_str(),
        g(alpha, 4),
        g(hint, 5)
    ));

    // Step 2: bracket [r_lo, r_hi] with val(r_lo) > alpha > val(r_hi).
    let mut r_lo = opts.r_min;
    let (mut val_lo, mut err_lo) = if opts.rule == HybridRule::Cls && opts.r_min == 0.0 {
        (1.0, 0.0)
    } else {
        let pt = eval_point_adaptive(model, opts.r_min, alpha, opts)?;
        let (v, e) = pt.metric(opts.rule);
        grid.insert(pt);
        (v, e)
    };
    if val_lo < alpha {
        return Err(format!(
            "HybridNew: {} = {} at r_min = {} is already below target {}",
            opts.rule.as_str(),
            g(val_lo, 4),
            g(opts.r_min, 5),
            g(alpha, 4)
        ));
    }

    let first_pt = eval_point_adaptive(model, hint, alpha, opts)?;
    let (v_hint, e_hint) = first_pt.metric(opts.rule);
    grid.insert(first_pt);
    log(&format!(
        "  r = {:>10}: {} = {:.4} +/- {:.4}",
        g(hint, 5),
        opts.rule.as_str(),
        v_hint,
        e_hint
    ));

    let (mut r_hi, mut val_hi, mut err_hi);
    if v_hint > alpha {
        r_lo = hint;
        val_lo = v_hint;
        err_lo = e_hint;
        let mut r_try = (hint * 1.5).min(opts.r_max);
        let mut found = None;
        for step in 0..20 {
            if r_try <= r_lo {
                break;
            }
            let pt = eval_point_adaptive(model, r_try, alpha, opts)?;
            let (v, e) = pt.metric(opts.rule);
            grid.insert(pt);
            log(&format!(
                "  bracket up #{}: r = {:>10}, {} = {:.4} +/- {:.4}",
                step + 1,
                g(r_try, 5),
                opts.rule.as_str(),
                v,
                e
            ));
            if v <= alpha {
                found = Some((r_try, v, e));
                break;
            }
            r_lo = r_try;
            val_lo = v;
            err_lo = e;
            if (r_try - opts.r_max).abs() <= 1e-12 * opts.r_max.abs().max(1.0) {
                break;
            }
            r_try = (r_try * 2.0).min(opts.r_max);
        }
        let Some((rh, vh, eh)) = found else {
            return Err(format!(
                "HybridNew: could not bracket upper limit below r_max = {} ({} = {})",
                g(opts.r_max, 5),
                opts.rule.as_str(),
                g(val_lo, 4)
            ));
        };
        r_hi = rh;
        val_hi = vh;
        err_hi = eh;
    } else {
        r_hi = hint;
        val_hi = v_hint;
        err_hi = e_hint;
        // Tighten lower end from hint downward if r_lo is still far away.
        let mut r_try = 0.5 * (r_lo + r_hi);
        for _ in 0..16 {
            if r_try <= r_lo + 1e-12 * r_hi.abs().max(1.0) {
                break;
            }
            let pt = eval_point_adaptive(model, r_try, alpha, opts)?;
            let (v, e) = pt.metric(opts.rule);
            grid.insert(pt);
            if v > alpha {
                r_lo = r_try;
                val_lo = v;
                err_lo = e;
                break;
            }
            r_hi = r_try;
            val_hi = v;
            err_hi = e;
            r_try = 0.5 * (r_lo + r_hi);
        }
    }

    // Step 3: safeguarded logSecant + bisection loop with Combine main 684754e AND-convergence.
    let mut iterations = 0usize;
    let mut converged = false;
    let mut last_cls_err = err_lo.max(err_hi);

    for iter in 1..=opts.max_iters {
        let (r_est, _) = interpolate_crossing(r_lo, val_lo, err_lo, r_hi, val_hi, err_hi, alpha);
        let half_bracket = 0.5 * (r_hi - r_lo);
        if is_converged(r_est, half_bracket, last_cls_err, opts)? {
            converged = true;
            break;
        }
        iterations = iter;

        // Safeguarded logSecant proposal inside [r_lo + 0.15*dr, r_hi - 0.15*dr] (guarantees contraction).
        let dr = r_hi - r_lo;
        let r_mid = if val_lo > 0.0 && val_hi > 0.0 && val_lo > val_hi {
            let log_lo = val_lo.ln();
            let log_hi = val_hi.ln();
            let frac = ((alpha.ln() - log_lo) / (log_hi - log_lo)).clamp(0.15, 0.85);
            r_lo + dr * frac
        } else {
            0.5 * (r_lo + r_hi)
        };

        let pt = eval_point_adaptive(model, r_mid, alpha, opts)?;
        let (v_mid, e_mid) = pt.metric(opts.rule);
        grid.insert(pt);
        last_cls_err = e_mid;
        log(&format!(
            "  iter {:2}: r = {:>10} [{}, {}]  {} = {:.4} +/- {:.4}",
            iter,
            g(r_mid, 5),
            g(r_lo, 5),
            g(r_hi, 5),
            opts.rule.as_str(),
            v_mid,
            e_mid
        ));

        if v_mid > alpha {
            r_lo = r_mid;
            val_lo = v_mid;
            err_lo = e_mid;
        } else {
            r_hi = r_mid;
            val_hi = v_mid;
            err_hi = e_mid;
        }

        let (r_est_after, _) =
            interpolate_crossing(r_lo, val_lo, err_lo, r_hi, val_hi, err_hi, alpha);
        let half_after = 0.5 * (r_hi - r_lo);
        if is_converged(r_est_after, half_after, e_mid, opts)? {
            converged = true;
            break;
        }
    }

    let (mut observed, mut observed_err) =
        interpolate_crossing(r_lo, val_lo, err_lo, r_hi, val_hi, err_hi, alpha);
    observed_err = observed_err.min(0.5 * (r_hi - r_lo)).max(1e-12);

    // Step 4: optional expected quantiles from the grid (extending grid coverage if needed).
    let mut expected = Vec::with_capacity(opts.expected_quantiles.len());
    if !opts.expected_quantiles.is_empty() {
        ensure_expected_grid_coverage(model, &mut grid, asym, observed, opts)?;
        for &q in &opts.expected_quantiles {
            if let Ok((lim, err)) = limit_from_grid(&grid, opts.cl, opts.rule, Some(q)) {
                expected.push((q, lim, err));
            }
        }
    }

    // Recompute observed from the final merged grid so merged toy pools at repeated r values
    // are reflected accurately and live search matches `--from-grid` reload bit-for-bit.
    if let Ok((grid_obs, grid_err)) = limit_from_grid(&grid, opts.cl, opts.rule, None) {
        observed = grid_obs;
        observed_err = grid_err.max(1e-12);
    }

    log(&format!(
        "  HybridNew observed limit: r < {} +/- {} @ {:.1}% CL ({})",
        g(observed, 5),
        g(observed_err, 4),
        100.0 * opts.cl,
        if converged { "converged" } else { "max_iters" }
    ));

    let total_toys = grid.total_toys();
    Ok(HybridNewResult {
        observed,
        observed_err,
        expected,
        grid,
        iterations,
        converged,
        total_toys,
    })
}

fn ensure_expected_grid_coverage(
    model: &Model,
    grid: &mut HybridNewGrid,
    asym: Option<stats::Limits>,
    observed: f64,
    opts: &HybridNewOptions,
) -> Result<(), String> {
    let (lo_target, hi_target) = if let Some(a) = asym {
        (
            (0.65 * a.expected[0]).max(opts.r_min + 1e-6),
            (1.35 * a.expected[4]).min(opts.r_max),
        )
    } else {
        (
            (0.35 * observed).max(opts.r_min + 1e-6),
            (2.5 * observed).min(opts.r_max),
        )
    };
    if hi_target <= lo_target {
        return Ok(());
    }
    let probes = 6usize;
    let step = (hi_target - lo_target) / (probes as f64);
    for k in 0..=probes {
        let r_probe = lo_target + step * k as f64;
        let already_close = grid
            .points
            .iter()
            .any(|p| (p.r - r_probe).abs() < 0.25 * step);
        if !already_close {
            let pt = eval_hypo_test(model, r_probe, opts)?;
            grid.insert(pt);
        }
    }
    Ok(())
}

/// Output of toy-based discovery significance (`--LHCmode LHC-significance` / `TestStatKind::Mlz`).
#[derive(Debug, Clone, PartialEq)]
pub struct HybridSignificanceResult {
    /// Observed discovery test statistic $q_0^{\mathrm{obs}}$.
    pub q0_obs: f64,
    /// Empirical null $p$-value $p_0 = P(q_0^{\mathrm{toy}} \ge q_0^{\mathrm{obs}} \mid \mu = 0)$.
    pub p_value: f64,
    /// Clopper–Pearson 68.27% uncertainty on `p_value` (or 68.27% upper bound `1 - 0.3173^(1/n)` when `k == 0`).
    pub p_value_err: f64,
    /// One-sided Gaussian significance $Z_0 = \Phi^{-1}(1 - p_0)$ (`0.0` if $p_0 \ge 0.5$; when `k == 0`
    /// surviving toys, finite 68.27% Clopper–Pearson lower bound $Z_{\mathrm{lo}} = \Phi^{-1}(1 - p_{\mathrm{up}})$,
    /// never `inf`).
    pub significance: f64,
    /// Non-zero uncertainty on `significance` derived from the Clopper–Pearson binomial interval.
    pub significance_err: f64,
    /// Background-only toy distribution of $q_0$.
    pub q0_toys: Vec<f64>,
}

impl HybridSignificanceResult {
    /// Whether zero background-only toys survived (`k == 0`), meaning `p_value_err` is a 68.27%
    /// Clopper–Pearson upper bound on `p` and `significance` is the corresponding lower bound on `Z`.
    pub fn is_lower_bound(&self) -> bool {
        self.p_value == 0.0 && !self.q0_toys.is_empty()
    }
}

/// Compute toy-based frequentist discovery significance (`HybridNew --LHCmode LHC-significance`).
pub fn hybrid_new_significance(
    model: &Model,
    opts: &HybridNewOptions,
) -> Result<HybridSignificanceResult, String> {
    if opts.toys_per_point == 0 {
        return Err("hybrid_new_significance: toys_per_point must be >= 1".into());
    }
    let q0_obs = evaluate_test_stat(model, TestStatKind::Mlz, 0.0)?;
    let poi_name = model.names[model.primary_poi()].clone();
    let state_b = ToyGeneratorState::prepare(model, &[(poi_name, 0.0)], opts.toy_mode)?;
    let stream_tag = 0x5160_5160_D15C_07E5u64;

    let q0_toys: Vec<f64> = (0..opts.toys_per_point)
        .into_par_iter()
        .map(|i| {
            let toy_seed = derive_toy_seed(opts.seed, stream_tag, i);
            let toy = state_b.sample_one(model, i, toy_seed);
            let toy_model = toy.to_model(model);
            evaluate_test_stat(&toy_model, TestStatKind::Mlz, 0.0)
        })
        .collect::<Result<Vec<f64>, String>>()?;

    let n_usize = q0_toys.len();
    let k_usize = q0_toys.iter().filter(|&&q| q >= q0_obs - TAIL_EPS).count();
    let n = n_usize as f64;
    let p_value = k_usize as f64 / n;
    let (p_lo, p_hi, p_value_err) = clopper_pearson_1sigma(k_usize, n_usize);

    let p_to_z = |p: f64| -> f64 {
        if p <= 0.0 {
            f64::INFINITY
        } else if p >= 0.5 {
            0.0
        } else {
            norm_isf(p)
        }
    };
    let (significance, significance_err) = if k_usize == 0 {
        // Zero surviving toys: report the exact finite 68.27% Clopper-Pearson lower bound Z_lo
        // (never `inf +/- 0`), with non-zero uncertainty spanning to the 95% bound / half-p_up.
        let z_lo = p_to_z(p_hi);
        let p_hi_95 = (1.0 - 0.05_f64.powf(1.0 / n)).min(1.0);
        let z_95 = p_to_z(p_hi_95);
        let z_half = p_to_z((0.5 * p_hi).max(1e-16));
        let z_err = (z_half - z_lo).abs().max((z_lo - z_95).abs());
        (z_lo, z_err)
    } else if k_usize >= n_usize {
        let z_hi = p_to_z(p_lo.max(1e-16));
        (0.0, z_hi)
    } else {
        let z = p_to_z(p_value);
        let z_hi = p_to_z(p_lo.max(1e-16));
        let z_lo = p_to_z(p_hi.min(1.0));
        let z_err = (z_hi - z).abs().max((z - z_lo).abs());
        (z, z_err)
    };

    Ok(HybridSignificanceResult {
        q0_obs,
        p_value,
        p_value_err,
        significance,
        significance_err,
        q0_toys,
    })
}

// ---- Cluster Batch Script Generator (G2.09) ----

/// Cluster batch scheduler backend for distributed multi-thousand-toy `HybridNew` campaigns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchBackend {
    /// HTCondor (e.g. CERN LXPLUS / CMS Tier-3).
    Condor,
    /// Slurm HPC array jobs.
    Slurm,
}

impl BatchBackend {
    /// Canonical lowercase name (`"condor"` or `"slurm"`).
    pub fn as_str(self) -> &'static str {
        match self {
            BatchBackend::Condor => "condor",
            BatchBackend::Slurm => "slurm",
        }
    }

    /// Parse a batch backend string.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "condor" | "htcondor" => Ok(BatchBackend::Condor),
            "slurm" | "sbatch" => Ok(BatchBackend::Slurm),
            _ => Err(format!(
                "unknown batch backend '{s}': expected 'condor' or 'slurm'"
            )),
        }
    }
}

/// Configuration for [`generate_batch_script`].
#[derive(Debug, Clone)]
pub struct BatchConfig {
    /// Path to datacard file passed to each worker job.
    pub datacard: String,
    /// Logical campaign / job name (used for filenames and scheduler job name).
    pub job_name: String,
    /// Directory where per-job grid JSON files and logs are written.
    pub output_dir: String,
    /// Grid of signal-strength values `r` to scan.
    pub r_values: Vec<f64>,
    /// Number of S+B toys per worker job.
    pub toys_per_job: usize,
    /// Independent jobs (with distinct seeds) per `r` grid point.
    pub jobs_per_point: usize,
    /// Starting RNG seed; task `k` receives `base_seed + k`.
    pub base_seed: u64,
    /// Test statistic (`LHC`, `LHCFC`, `Profile`, `LEP`, `TEV`, `MLZ`).
    pub test_stat: TestStatKind,
    /// Toy generation mode (`Frequentist`, `PriorPredictive`, `NoSystematics`).
    pub toy_mode: ToyMode,
    /// Exclusion rule (`Cls` or `Pmu`).
    pub rule: HybridRule,
    /// Confidence level (e.g. `0.95`).
    pub cl: f64,
    /// `RAYON_NUM_THREADS` / CPU cores requested per job.
    pub threads_per_job: usize,
    /// Executable name or path (defaults to `"combine-fit"`).
    pub binary: String,
    /// Optional HTCondor `+JobFlavour` (e.g. `"workday"`) or Slurm `--time` (e.g. `"02:00:00"`).
    pub walltime: Option<String>,
    /// Optional Slurm `--partition` (ignored by Condor).
    pub partition: Option<String>,
    /// Optional memory request in MB (defaults to `2000`).
    pub memory_mb: Option<usize>,
}

impl Default for BatchConfig {
    fn default() -> Self {
        BatchConfig {
            datacard: "datacard.txt".into(),
            job_name: "hybrid_grid".into(),
            output_dir: "hybrid_grids".into(),
            r_values: vec![0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0],
            toys_per_job: 1000,
            jobs_per_point: 5,
            base_seed: 100001,
            test_stat: TestStatKind::Lhc,
            toy_mode: ToyMode::Frequentist,
            rule: HybridRule::Cls,
            cl: 0.95,
            threads_per_job: 4,
            binary: "combine-fit".into(),
            walltime: None,
            partition: None,
            memory_mb: Some(2000),
        }
    }
}

/// Generated cluster submission bundle (scheduler submit file + worker script + task manifest +
/// race-free merge command).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchBundle {
    pub backend: BatchBackend,
    pub submit_filename: String,
    pub submit_script: String,
    pub worker_filename: String,
    pub worker_script: String,
    pub manifest_filename: String,
    pub manifest: String,
    pub merge_command: String,
    pub total_jobs: usize,
}

impl BatchBundle {
    /// Write submit file, worker script (executable `0o755` on Unix), task manifest, and the
    /// scheduler's `logs/` directory into `dir` so jobs can be submitted immediately (`REV-UX-01`).
    pub fn write_to_dir(&self, dir: &Path) -> Result<(), String> {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("BatchBundle::write_to_dir: cannot create {}: {e}", dir.display()))?;
        let submit_path = dir.join(&self.submit_filename);
        let worker_path = dir.join(&self.worker_filename);
        let manifest_path = dir.join(&self.manifest_filename);
        std::fs::write(&submit_path, &self.submit_script)
            .map_err(|e| format!("cannot write {}: {e}", self.submit_filename))?;
        std::fs::write(&worker_path, &self.worker_script)
            .map_err(|e| format!("cannot write {}: {e}", self.worker_filename))?;
        std::fs::write(&manifest_path, &self.manifest)
            .map_err(|e| format!("cannot write {}: {e}", self.manifest_filename))?;
        // Ensure logs/ exists before condor_submit / sbatch opens output/error log files.
        let mut created_logs = false;
        for line in self.submit_script.lines() {
            let trimmed = line.trim();
            let log_target = trimmed
                .strip_prefix("#SBATCH --output=")
                .or_else(|| trimmed.strip_prefix("output").and_then(|s| s.trim_start().strip_prefix('=')))
                .map(str::trim);
            if let Some(target) = log_target {
                if let Some(parent) = Path::new(target).parent() {
                    if !parent.as_os_str().is_empty() && parent.is_relative() {
                        std::fs::create_dir_all(dir.join(parent))
                            .map_err(|e| format!("cannot create log directory {}: {e}", parent.display()))?;
                        created_logs = true;
                    }
                }
            }
        }
        if !created_logs {
            std::fs::create_dir_all(dir.join("logs"))
                .map_err(|e| format!("cannot create logs directory: {e}"))?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&worker_path)
                .map_err(|e| format!("cannot stat {}: {e}", self.worker_filename))?
                .permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&worker_path, perms)
                .map_err(|e| format!("cannot chmod {}: {e}", self.worker_filename))?;
            if self.backend == BatchBackend::Slurm {
                let mut sperms = std::fs::metadata(&submit_path)
                    .map_err(|e| format!("cannot stat {}: {e}", self.submit_filename))?
                    .permissions();
                sperms.set_mode(0o755);
                std::fs::set_permissions(&submit_path, sperms)
                    .map_err(|e| format!("cannot chmod {}: {e}", self.submit_filename))?;
            }
        }
        Ok(())
    }
}

/// Generate a race-free HTCondor or Slurm batch campaign bundle (`G2.09`) for distributed
/// `HybridNew` toy-grid production.
pub fn generate_batch_script(
    backend: BatchBackend,
    cfg: &BatchConfig,
) -> Result<BatchBundle, String> {
    if cfg.r_values.is_empty() {
        return Err("generate_batch_script: r_values must not be empty".into());
    }
    if cfg.r_values.iter().any(|r| !r.is_finite()) {
        return Err("generate_batch_script: all r_values must be finite".into());
    }
    if cfg.toys_per_job == 0 {
        return Err("generate_batch_script: toys_per_job must be >= 1".into());
    }
    if cfg.jobs_per_point == 0 {
        return Err("generate_batch_script: jobs_per_point must be >= 1".into());
    }
    if cfg.threads_per_job == 0 {
        return Err("generate_batch_script: threads_per_job must be >= 1".into());
    }
    if !(cfg.cl > 0.0 && cfg.cl < 1.0) {
        return Err(format!(
            "generate_batch_script: cl must be in (0, 1), got {}",
            cfg.cl
        ));
    }

    let safe_name = sanitize_job_name(&cfg.job_name);
    let mem_mb = cfg.memory_mb.unwrap_or(2000);
    let mut manifest_lines = Vec::with_capacity(cfg.r_values.len() * cfg.jobs_per_point);
    let mut task_id = 0usize;
    for (ri, &r) in cfg.r_values.iter().enumerate() {
        for ji in 0..cfg.jobs_per_point {
            let seed = cfg.base_seed.wrapping_add(task_id as u64);
            let grid_out = format!(
                "{}/{}_r{:03}_j{:03}_s{}.json",
                cfg.output_dir.trim_end_matches('/'),
                safe_name,
                ri,
                ji,
                seed
            );
            manifest_lines.push(format!("{:.8} {} {}", r, seed, grid_out));
            task_id += 1;
        }
    }
    let total_jobs = manifest_lines.len();
    let manifest = manifest_lines.join("\n") + "\n";

    let worker_filename = format!("run_{safe_name}.sh");
    let manifest_filename = format!("{safe_name}_tasks.txt");
    let toy_flag = match cfg.toy_mode {
        ToyMode::Frequentist => "--toysFrequentist",
        ToyMode::PriorPredictive => "--toysPriorPredictive",
        ToyMode::NoSystematics => "--toysNoSystematics",
    };

    let worker_script = format!(
        "#!/usr/bin/env bash\n\
         set -euo pipefail\n\
         R_VAL=\"$1\"\n\
         SEED=\"$2\"\n\
         GRID_OUT=\"$3\"\n\
         mkdir -p \"$(dirname \"$GRID_OUT\")\"\n\
         export RAYON_NUM_THREADS={threads}\n\
         \"{bin}\" combine -M HybridNew \"{card}\" \\\n\
           --singlePoint \"$R_VAL\" \\\n\
           --testStat {ts} \\\n\
           --rule {rule} \\\n\
           --cl {cl} \\\n\
           -T {toys} \\\n\
           -s \"$SEED\" \\\n\
           {toy_flag} \\\n\
           --saveGrid \"$GRID_OUT\"\n",
        threads = cfg.threads_per_job,
        bin = cfg.binary,
        card = cfg.datacard,
        ts = cfg.test_stat.as_str(),
        rule = cfg.rule.as_str(),
        cl = cfg.cl,
        toys = cfg.toys_per_job,
        toy_flag = toy_flag,
    );

    let merge_command = format!(
        "\"{bin}\" hybrid-grid merge --inputs \"{out}/{name}_r*.json\" --output \"{out}/{name}_merged.json\" --cl {cl} --rule {rule}",
        bin = cfg.binary,
        out = cfg.output_dir.trim_end_matches('/'),
        name = safe_name,
        cl = cfg.cl,
        rule = cfg.rule.as_str(),
    );

    match backend {
        BatchBackend::Condor => {
            let flavour = cfg.walltime.as_deref().unwrap_or("workday");
            let submit_filename = format!("{safe_name}.sub");
            let submit_script = format!(
                "# Auto-generated HTCondor submission file for combine-fit HybridNew ({total_jobs} jobs)\n\
                 # Prerequisite (before condor_submit): mkdir -p \"{out}/logs\" && chmod +x \"{worker}\"\n\
                 universe                = vanilla\n\
                 executable              = {worker}\n\
                 arguments               = $(R_VAL) $(SEED) $(GRID_OUT)\n\
                 output                  = {out}/logs/{name}_$(ClusterId)_$(ProcId).out\n\
                 error                   = {out}/logs/{name}_$(ClusterId)_$(ProcId).err\n\
                 log                     = {out}/logs/{name}_$(ClusterId).log\n\
                 request_cpus            = {cpus}\n\
                 request_memory          = {mem}MB\n\
                 +JobFlavour             = \"{flavour}\"\n\
                 should_transfer_files   = YES\n\
                 when_to_transfer_output = ON_EXIT\n\
                 queue R_VAL,SEED,GRID_OUT from {manifest}\n",
                total_jobs = total_jobs,
                worker = worker_filename,
                out = cfg.output_dir.trim_end_matches('/'),
                name = safe_name,
                cpus = cfg.threads_per_job,
                mem = mem_mb,
                flavour = flavour,
                manifest = manifest_filename,
            );
            Ok(BatchBundle {
                backend,
                submit_filename,
                submit_script,
                worker_filename,
                worker_script,
                manifest_filename,
                manifest,
                merge_command,
                total_jobs,
            })
        }
        BatchBackend::Slurm => {
            let walltime = cfg.walltime.as_deref().unwrap_or("02:00:00");
            let partition_line = cfg
                .partition
                .as_deref()
                .map(|p| format!("#SBATCH --partition={p}\n"))
                .unwrap_or_default();
            let submit_filename = format!("{safe_name}.sbatch");
            let submit_script = format!(
                "#!/usr/bin/env bash\n\
                 #SBATCH --job-name={name}\n\
                 #SBATCH --array=0-{last}\n\
                 #SBATCH --cpus-per-task={cpus}\n\
                 #SBATCH --mem={mem}M\n\
                 #SBATCH --time={time}\n\
                 {partition}\
                 #SBATCH --output={out}/logs/{name}_%A_%a.out\n\
                 #SBATCH --error={out}/logs/{name}_%A_%a.err\n\
                 # Prerequisite (run BEFORE sbatch so Slurm can open log files): mkdir -p \"{out}/logs\" && chmod +x \"{worker}\"\n\
                 set -euo pipefail\n\
                 LINE=$(sed -n \"$((SLURM_ARRAY_TASK_ID + 1))p\" \"{manifest}\")\n\
                 read -r R_VAL SEED GRID_OUT <<< \"$LINE\"\n\
                 bash \"{worker}\" \"$R_VAL\" \"$SEED\" \"$GRID_OUT\"\n",
                name = safe_name,
                last = total_jobs - 1,
                cpus = cfg.threads_per_job,
                mem = mem_mb,
                time = walltime,
                partition = partition_line,
                out = cfg.output_dir.trim_end_matches('/'),
                manifest = manifest_filename,
                worker = worker_filename,
            );
            Ok(BatchBundle {
                backend,
                submit_filename,
                submit_script,
                worker_filename,
                worker_script,
                manifest_filename,
                manifest,
                merge_command,
                total_jobs,
            })
        }
    }
}

fn sanitize_job_name(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "hybrid_grid".into()
    } else {
        cleaned
    }
}
