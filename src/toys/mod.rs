//! Massively parallel frequentist & hybrid-Bayesian toy engine (`HybridNew`, `FeldmanCousins`,
//! `GenerateOnly`, Gross–Vitells Look-Elsewhere Effect, and all 6 Combine test statistics).
//!
//! # Architecture
//! - [`test_stats`]: Exact implementations of all 6 Combine test statistics (`LHC`, `LHCFC`,
//!   `Profile`, `LEP`, `TEV`, `MLZ`), with explicit $q = 2\Delta\mathrm{NLL}$ scale and consistent
//!   [`TailDirection`] conventions.
//! - [`hybrid_new`]: Massively parallel `rayon` `HybridNew` engine with Combine `main` (`684754e`)
//!   AND-convergence (`r_abs_acc = 0.0`, `r_rel_acc = 0.05`), `CLs` and `Pmu` rules, race-free JSON
//!   grid persistence/merging, `--expectedFromGrid` bands, discovery significance, and HTCondor /
//!   Slurm batch script generation.
//! - [`feldman_cousins`]: Parallel 1D & multi-D unified Feldman–Cousins confidence belts respecting
//!   physical boundaries ($\mu \ge 0$).
//! - [`lee`]: Exact Gross–Vitells (`arXiv:1005.1891`) Look-Elsewhere Effect global significance from
//!   upcrossings (auto-sorting by mass, no `999 GeV` cutoff).
//!
//! # Deterministic Parallel Reproducibility
//! Every toy `i` derives its own independent SplitMix64 seed from `(base_seed, stream_tag, i)` via
//! [`derive_toy_seed`]. Parallel generation and evaluation across `rayon` threads is therefore 100%
//! bit-for-bit identical for any thread count.

pub mod feldman_cousins;
pub mod hybrid_new;
pub mod lee;
pub mod test_stats;

use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

use hep_root::columns::Kind as RootKind;
use hep_root::file::{latest_cycles, Key as RootKey};
use hep_root::roofit::{
    DataColumn, DataHist, DataHistAxis, DataSetData, Variable as RoofitVariable,
};
use hep_root::{LocalFile, RootFile};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{json, Map, Value};
use statrs::function::gamma::{gamma_lr, gamma_ur, ln_gamma};

use crate::fit::Rng;
use crate::likelihood::{norm_cdf, norm_isf, norm_ppf, norm_sf};
use crate::model::Model;

pub use feldman_cousins::{
    compare_fc_crn_pair, feldman_cousins_1d, feldman_cousins_1d_crn,
    feldman_cousins_1d_crn_with_refine, feldman_cousins_1d_with_refine, feldman_cousins_2d,
    feldman_cousins_2d_crn, feldman_cousins_point, feldman_cousins_point_crn, FcPointResult,
    FeldmanCousinsOptions, FeldmanCousinsRefineOptions, FeldmanCousinsResult,
};
pub use hybrid_new::{
    compare_crn_pair, eval_hypo_test, eval_hypo_test_crn, eval_hypo_test_crn_with_sequence,
    eval_hypo_test_importance, eval_hypo_test_with_clb_refinement, generate_batch_script,
    hybrid_new_limit, hybrid_new_limit_crn, hybrid_new_limit_crn_detailed, hybrid_new_limit_typed,
    hybrid_new_significance, hybrid_new_significance_importance, is_converged, limit_accuracy,
    limit_from_grid, load_grid, load_grid_from_root, merge_grids, save_grid, summarize_crn_grid,
    BatchBackend, BatchBundle, BatchConfig, CrnHybridNewResult, CrnPairSummary, CrnSummary,
    HybridNewGrid, HybridNewOptions, HybridNewResult, HybridRule, HybridSignificanceResult,
    HypoTestPoint, ImportanceHypoTestPoint, ImportanceSampledSignificance,
    ImportanceSamplingConfig, StopReason,
};
pub use lee::{
    chi2_to_one_sided_upcrossings, count_upcrossings, count_upcrossings_in_range,
    global_significance, lee_from_observed_scan, lee_from_toy_scans, LeeInput, LeeResult,
};
pub use test_stats::{
    combine_half_scale, evaluate_best_fit_poi, evaluate_test_stat, evaluate_test_stat_multi_poi,
    evaluate_test_stat_with_nuisances, TailDirection, TestStatKind,
};

/// Schema identifier stored in saved toy JSON files.
pub const TOYS_FORMAT: &str = "hep_combine_toys_v1";
const LEGACY_TOYS_FORMAT: &str = "combine_fit_toys_v1";

/// Policy controlling how model POIs not explicitly listed in `poi_vals` are handled during
/// toy preparation (`TOY-12`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub enum OtherPoisPolicy {
    /// Fix ALL model POIs during the conditional fit / prior draw: explicit `poi_vals` at their
    /// specified values, and any remaining `model.pois` at their `model.initial` values.
    /// Matches CMS Combine's `GenerateOnly` and `GoodnessOfFit` `--toysFrequentist` rule.
    #[default]
    FixAllPois,
    /// Fix only the explicitly supplied `poi_vals`, profiling any other model POIs against data
    /// during the conditional fit. Matches CMS Combine's `HybridNew` / `FeldmanCousins` 1D scans
    /// on multi-POI models where secondary POIs act as profiled nuisances.
    FixExplicitOnly,
}

/// Nuisance-parameter treatment during Monte Carlo pseudo-experiment generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ToyMode {
    /// Fully frequentist parametric bootstrap (`--toysFrequentist` / `LHC-limits`):
    /// fit conditional MLE $\hat{\hat{\nu}}(\vec{\mu})$ to observed data at fixed POI(s), draw
    /// primary counts $n_b^{\mathrm{toy}} \sim \mathrm{Pois}(\nu_b(\vec{\mu}, \hat{\hat{\nu}}))$,
    /// and fluctuate global observables $y^{\mathrm{toy}} \sim p(\cdot \mid \hat{\hat{\nu}})$ via
    /// [`Model::sample_gobs_for_toy`].
    Frequentist,
    /// Hybrid-Bayesian / Cousins–Highland prior-predictive (`-t N` default / `LEP`):
    /// draw nuisance parameter values $\nu^{\mathrm{toy}} \sim \pi(\cdot \mid y_0)$ via
    /// [`Model::sample_prior_param`] (and active BB-lite shifts from $\mathcal{N}(g_b, 1)$),
    /// draw primary counts $n_b^{\mathrm{toy}} \sim \mathrm{Pois}(\nu_b(\vec{\mu}, \nu^{\mathrm{toy}}))$,
    /// and hold global observables fixed at their nominal values.
    PriorPredictive,
    /// Statistics-only toys (`--toysNoSystematics`):
    /// hold nuisances and global observables at nominal values and draw Poisson counts only.
    NoSystematics,
}

impl ToyMode {
    /// Canonical string identifier for serialization and CLI formatting.
    pub fn as_str(self) -> &'static str {
        match self {
            ToyMode::Frequentist => "frequentist",
            ToyMode::PriorPredictive => "prior_predictive",
            ToyMode::NoSystematics => "no_systematics",
        }
    }

    /// Parse a toy mode from case-insensitive CLI/JSON tokens.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "frequentist" | "freq" | "toysfrequentist" => Ok(ToyMode::Frequentist),
            "prior_predictive" | "priorpredictive" | "prior" | "hybrid" | "bayesian" => {
                Ok(ToyMode::PriorPredictive)
            }
            "no_systematics" | "nosystematics" | "stat_only" | "statonly" => {
                Ok(ToyMode::NoSystematics)
            }
            _ => Err(format!(
                "unknown toy mode '{s}': expected 'frequentist', 'prior_predictive', or 'no_systematics'"
            )),
        }
    }
}

/// One generated pseudo-experiment (observed bin counts + auxiliary global observables).
#[derive(Debug, Clone, PartialEq)]
pub struct ToyDataset {
    /// Deterministic RNG seed used to generate this toy.
    pub seed: u64,
    /// 0-based index of this toy in its ensemble.
    pub index: usize,
    /// Simulated observed count in each bin (order of `Model::bins`).
    pub n_obs: Vec<f64>,
    /// Simulated global observables for every model parameter (order of `Model::names`).
    pub gobs: Vec<f64>,
    /// Simulated global observables for merged Barlow–Beeston-lite bins (order of `Model::bins`).
    pub bb_gobs: Vec<f64>,
    /// Primary signal strength (`r`) hypothesis under which this toy was generated.
    pub signal_strength: f64,
}

impl ToyDataset {
    /// Construct a `Model` holding this toy's observed counts and global observables.
    pub fn to_model(&self, base: &Model) -> Model {
        base.with_data(
            Some(self.n_obs.clone()),
            Some(self.gobs.clone()),
            Some(self.bb_gobs.clone()),
        )
    }

    /// Serialize this toy dataset to a JSON value.
    pub fn to_json(&self) -> Value {
        json!({
            "seed": self.seed,
            "index": self.index,
            "n_obs": self.n_obs,
            "gobs": self.gobs,
            "bb_gobs": self.bb_gobs,
            "signal_strength": self.signal_strength,
        })
    }

    /// Deserialize a toy dataset from a JSON object.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let obj = value
            .as_object()
            .ok_or_else(|| "toy dataset: expected JSON object".to_string())?;
        let seed = obj
            .get("seed")
            .and_then(Value::as_u64)
            .ok_or_else(|| "toy dataset: missing or invalid 'seed'".to_string())?;
        let index = obj
            .get("index")
            .and_then(Value::as_u64)
            .ok_or_else(|| "toy dataset: missing or invalid 'index'".to_string())?
            as usize;
        let signal_strength = obj
            .get("signal_strength")
            .and_then(Value::as_f64)
            .ok_or_else(|| "toy dataset: missing or invalid 'signal_strength'".to_string())?;
        let n_obs = parse_f64_vec(obj, "n_obs", "toy dataset")?;
        let gobs = parse_f64_vec(obj, "gobs", "toy dataset")?;
        let bb_gobs = parse_f64_vec(obj, "bb_gobs", "toy dataset")?;
        Ok(ToyDataset {
            seed,
            index,
            n_obs,
            gobs,
            bb_gobs,
            signal_strength,
        })
    }
}

/// Deterministically derive a per-toy SplitMix64 seed from `(base_seed, stream_tag, index)`.
///
/// Guarantees bit-identical toys regardless of `rayon` thread count or task scheduling order.
pub fn derive_toy_seed(base_seed: u64, stream_tag: u64, index: usize) -> u64 {
    let mut x = base_seed
        .wrapping_add(stream_tag.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add((index as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ 0x94D0_49BB_1331_11EB;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Latent sequence family used by Common Random Numbers (CRN) coupled toy generation (`REV-NUM-15`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub enum CrnSequence {
    /// Digitally-shifted 32D Joe–Kuo Sobol randomized quasi-Monte Carlo sequence (falling back to
    /// deterministic SplitMix64 uniforms for active dimensions beyond 32), with 21-bit continuous
    /// sub-cell jitter. Every coordinate has an exact `Uniform(0, 1)` marginal and exact mutual
    /// independence for any fixed toy index, keyed only by `(seed, toy_index, dim)` (never by `r`).
    #[default]
    Sobol,
    /// Pure i.i.d. SplitMix64 continuous uniforms in `(0, 1)`, keyed only by
    /// `(seed, toy_index, dim)` (never by `r`), mapped through exact inverse CDFs.
    PseudoRandom,
}

/// Number of leading active stochastic dimensions stratified with the Joe–Kuo Sobol net.
const SOBOL_MAX_DIMS: usize = 32;
const SOBOL_SHIFT_TAG: u64 = 0x50B0_1C4E_2026_0001;
const SOBOL_JITTER_TAG: u64 = 0x50B0_1C4E_2026_0002;
const CRN_PRNG_TAG: u64 = 0xC4E0_1C4E_2026_0003;

/// Cached 32-dimension Joe–Kuo (2008/2010) 32-bit Sobol direction-number matrix.
fn sobol_direction_numbers() -> &'static [[u32; 32]; SOBOL_MAX_DIMS] {
    static TABLE: OnceLock<[[u32; 32]; SOBOL_MAX_DIMS]> = OnceLock::new();
    TABLE.get_or_init(|| {
        // Primitive polynomials (s = degree, a = interior coeff bits) and odd initial direction
        // numbers m_1..m_s from Joe & Kuo `new-joe-kuo-6.21201` for dimensions 2..32.
        const JOE_KUO: [(usize, u32, &[u32]); SOBOL_MAX_DIMS - 1] = [
            (1, 0, &[1]),
            (2, 1, &[1, 3]),
            (3, 1, &[1, 3, 1]),
            (3, 2, &[1, 1, 1]),
            (4, 1, &[1, 1, 3, 3]),
            (4, 4, &[1, 3, 5, 13]),
            (5, 2, &[1, 1, 5, 5, 17]),
            (5, 4, &[1, 1, 5, 5, 5]),
            (5, 7, &[1, 1, 7, 11, 19]),
            (5, 11, &[1, 1, 5, 1, 1]),
            (5, 13, &[1, 1, 1, 3, 11]),
            (5, 14, &[1, 3, 5, 5, 31]),
            (6, 1, &[1, 3, 3, 9, 7, 49]),
            (6, 13, &[1, 1, 1, 15, 21, 21]),
            (6, 16, &[1, 3, 1, 13, 27, 49]),
            (6, 19, &[1, 1, 1, 15, 7, 5]),
            (6, 22, &[1, 3, 1, 15, 13, 25]),
            (6, 25, &[1, 1, 5, 5, 19, 61]),
            (7, 1, &[1, 3, 7, 11, 23, 15, 103]),
            (7, 4, &[1, 3, 7, 13, 13, 15, 69]),
            (7, 7, &[1, 1, 3, 13, 7, 35, 63]),
            (7, 8, &[1, 3, 5, 9, 1, 25, 53]),
            (7, 14, &[1, 3, 1, 13, 9, 35, 107]),
            (7, 19, &[1, 3, 1, 5, 27, 61, 31]),
            (7, 21, &[1, 1, 5, 11, 19, 41, 61]),
            (7, 28, &[1, 3, 5, 3, 3, 13, 69]),
            (7, 31, &[1, 1, 7, 13, 1, 19, 1]),
            (7, 32, &[1, 3, 7, 5, 13, 41, 121]),
            (7, 37, &[1, 1, 5, 3, 27, 13, 55]),
            (7, 41, &[1, 3, 5, 13, 15, 19, 119]),
            (7, 42, &[1, 1, 3, 11, 25, 29, 35]),
        ];

        let mut table = [[0u32; 32]; SOBOL_MAX_DIMS];
        // Dimension 0: van der Corput base 2.
        for (k, slot) in table[0].iter_mut().enumerate() {
            *slot = 1u32 << (31 - k);
        }
        for (idx, &(s, a, init_m)) in JOE_KUO.iter().enumerate() {
            let dim = idx + 1;
            let mut m = [0u32; 32];
            m[..s].copy_from_slice(init_m);
            for k in s..32 {
                let mut val = m[k - s] ^ (m[k - s] << s);
                for i in 1..s {
                    if ((a >> (s - 1 - i)) & 1) != 0 {
                        val ^= m[k - i] << i;
                    }
                }
                m[k] = val;
            }
            for k in 0..32 {
                table[dim][k] = m[k] << (31 - k);
            }
        }
        table
    })
}

/// Evaluate the 32-bit Sobol integer coordinate for `toy_index` in dimension `dim < 32` in O(popcnt).
fn sobol_u32(toy_index: usize, dim: usize) -> u32 {
    let dir = &sobol_direction_numbers()[dim];
    let mut x = toy_index as u32;
    let mut acc = 0u32;
    while x != 0 {
        let bit = x.trailing_zeros() as usize;
        acc ^= dir[bit];
        x &= x - 1;
    }
    acc
}

/// Model-structure slot map assigning fixed CRN latent dimension indices to every stochastic degree
/// of freedom (unmasked bins, constrained/prior parameters, active BB-lite bins), independent of `r`.
#[derive(Debug, Clone)]
pub(crate) struct CrnSlotMap {
    bin_slot: Vec<Option<usize>>,
    param_slot: Vec<Option<usize>>,
    bb_slot: Vec<Option<usize>>,
    total_dims: usize,
}

impl CrnSlotMap {
    pub(crate) fn from_model(model: &Model) -> Self {
        let mut next_dim = 0usize;
        let mut bin_slot = vec![None; model.bins.len()];
        for (j, slot) in bin_slot.iter_mut().enumerate() {
            if !model.channel_mask[j] {
                *slot = Some(next_dim);
                next_dim += 1;
            }
        }

        let mut param_slot = vec![None; model.names.len()];
        for (k, slot) in param_slot.iter_mut().enumerate() {
            if model.constant.contains(&k) {
                continue;
            }
            let has_stoch = model.is_constrained(k) || model.has_uniform_prior(k);
            if has_stoch {
                *slot = Some(next_dim);
                next_dim += 1;
            }
        }

        let mut bb_slot = vec![None; model.bins.len()];
        for (j, slot) in bb_slot.iter_mut().enumerate() {
            if model.bb[j] && model.bb_frozen[j].is_none() {
                *slot = Some(next_dim);
                next_dim += 1;
            }
        }

        CrnSlotMap {
            bin_slot,
            param_slot,
            bb_slot,
            total_dims: next_dim,
        }
    }
}

/// Deterministic per-seed latent uniform generator keyed strictly by `(seed, toy_index, dim)` (never `r`).
#[derive(Debug, Clone)]
pub(crate) struct CrnShiftTable {
    seed: u64,
    sequence: CrnSequence,
    sobol_masks: Vec<u32>,
}

impl CrnShiftTable {
    pub(crate) fn new(seed: u64, total_dims: usize, sequence: CrnSequence) -> Self {
        let n_sobol = if sequence == CrnSequence::Sobol {
            total_dims.min(SOBOL_MAX_DIMS)
        } else {
            0
        };
        let sobol_masks: Vec<u32> = (0..n_sobol)
            .map(|d| (derive_toy_seed(seed, SOBOL_SHIFT_TAG, d) >> 32) as u32)
            .collect();
        CrnShiftTable {
            seed,
            sequence,
            sobol_masks,
        }
    }

    /// Generate a deterministic latent uniform strictly inside `(0, 1)` for `(toy_index, dim)`.
    pub(crate) fn uniform(&self, toy_index: usize, dim: usize) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        if self.sequence == CrnSequence::Sobol && dim < self.sobol_masks.len() {
            let hi = (sobol_u32(toy_index, dim) ^ self.sobol_masks[dim]) as u64;
            let jitter_tag = SOBOL_JITTER_TAG ^ (dim as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let lo = derive_toy_seed(self.seed, jitter_tag, toy_index) & ((1u64 << 21) - 1);
            let bits53 = (hi << 21) | lo;
            ((bits53 as f64) + 0.5) * SCALE
        } else {
            let tag = CRN_PRNG_TAG ^ (dim as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let bits53 = derive_toy_seed(self.seed, tag, toy_index) >> 11;
            ((bits53 as f64) + 0.5) * SCALE
        }
    }
}

/// Exact Poisson CDF $F_{\mathrm{Pois}(\lambda)}(k) = P(X \le k)$ for integer $k \ge 0$.
pub(crate) fn poisson_cdf(lambda: f64, k: u64) -> f64 {
    if lambda <= 0.0 || !lambda.is_finite() {
        return 1.0;
    }
    gamma_ur((k as f64) + 1.0, lambda).clamp(0.0, 1.0)
}

/// Exact Poisson inverse CDF $F^{-1}_{\mathrm{Pois}(\lambda)}(u)$ for $u \in (0, 1)$, guaranteed
/// monotonically non-decreasing in both $\lambda$ and $u$ (essential for CRN coupling).
pub(crate) fn poisson_icdf(lambda: f64, u: f64) -> f64 {
    if lambda <= 0.0 || !lambda.is_finite() || u <= 0.0 {
        return 0.0;
    }
    let u = u.clamp(1e-16, 1.0 - 1e-16);
    if lambda < 30.0 {
        let mut p = (-lambda).exp();
        let mut cdf = p;
        let mut k = 0u64;
        while cdf < u {
            k += 1;
            p *= lambda / (k as f64);
            if p == 0.0 {
                break;
            }
            cdf += p;
        }
        return k as f64;
    }

    // Cornish–Fisher initial estimate (accurate within ±1–2 integers for lambda >= 30).
    let z = norm_ppf(u);
    let s = lambda.sqrt();
    let est = (lambda + z * s + (z * z - 1.0) / 6.0 + (z * z * z - 7.0 * z) / (72.0 * s))
        .floor()
        .max(0.0);
    let k_guess = est.min((u64::MAX / 4) as f64) as u64;

    let (mut lo, mut hi) = if poisson_cdf(lambda, k_guess) < u {
        let mut l = k_guess;
        let mut step = 1u64;
        let mut h = l.saturating_add(step);
        while poisson_cdf(lambda, h) < u && step < (1u64 << 50) {
            l = h;
            step <<= 1;
            h = l.saturating_add(step);
        }
        (l, h)
    } else {
        if k_guess == 0 || poisson_cdf(lambda, k_guess - 1) < u {
            return k_guess as f64;
        }
        let mut h = k_guess;
        let mut step = 1u64;
        let mut l = h.saturating_sub(step);
        while l > 0 && poisson_cdf(lambda, l) >= u {
            h = l;
            step <<= 1;
            l = h.saturating_sub(step);
        }
        if l == 0 && poisson_cdf(lambda, 0) >= u {
            return 0.0;
        }
        (l, h)
    };

    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if poisson_cdf(lambda, mid) >= u {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi as f64
}

/// Exact inverse-CDF sampler for $\mathrm{Poisson}(\lambda)$ truncated to `[lo, hi]`.
pub(crate) fn poisson_icdf_truncated(lambda: f64, lo: f64, hi: f64, u: f64) -> f64 {
    if lo >= hi || lo.is_nan() || hi.is_nan() {
        return poisson_icdf(lambda, u).clamp(lo, hi);
    }
    if lo <= 0.0 && hi.is_infinite() {
        return poisson_icdf(lambda, u);
    }
    let k_min = lo.max(0.0).ceil() as u64;
    let p_lo = if k_min == 0 {
        0.0
    } else {
        poisson_cdf(lambda, k_min - 1)
    };
    let (k_max_opt, p_hi) = if hi.is_infinite() {
        (None, 1.0)
    } else if hi < 0.0 {
        return 0.0_f64.clamp(lo, hi);
    } else {
        let km = hi.floor() as u64;
        (Some(km), poisson_cdf(lambda, km))
    };
    if p_hi - p_lo <= 1e-15 {
        return lambda.round().clamp(lo, hi);
    }
    let p = (p_lo + u.clamp(1e-16, 1.0 - 1e-16) * (p_hi - p_lo)).clamp(1e-16, 1.0 - 1e-16);
    let mut k = poisson_icdf(lambda, p);
    if k < k_min as f64 {
        k = k_min as f64;
    }
    if let Some(km) = k_max_opt {
        if k > km as f64 {
            k = km as f64;
        }
    }
    k
}

/// Exact CDF of a bifurcated Gaussian (`RooBifurGauss`) with mode `mode`, left width `sigma_l`,
/// and right width `sigma_r`.
pub(crate) fn bifur_gauss_cdf(x: f64, mode: f64, sigma_l: f64, sigma_r: f64) -> f64 {
    if x == f64::NEG_INFINITY {
        return 0.0;
    }
    if x == f64::INFINITY {
        return 1.0;
    }
    if (sigma_l - sigma_r).abs() <= 1e-12 * sigma_l.max(sigma_r).max(1.0) {
        return norm_cdf((x - mode) / sigma_r);
    }
    let w_l = sigma_l / (sigma_l + sigma_r);
    let w_r = 1.0 - w_l;
    if x <= mode {
        (2.0 * w_l * norm_cdf((x - mode) / sigma_l)).clamp(0.0, 1.0)
    } else {
        (1.0 - 2.0 * w_r * norm_sf((x - mode) / sigma_r)).clamp(0.0, 1.0)
    }
}

/// Exact survival function $1 - F_{\mathrm{BifurGauss}}(x)$ computed without `1 - CDF`
/// catastrophic cancellation in the far right tail.
pub(crate) fn bifur_gauss_sf(x: f64, mode: f64, sigma_l: f64, sigma_r: f64) -> f64 {
    if x == f64::NEG_INFINITY {
        return 1.0;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if (sigma_l - sigma_r).abs() <= 1e-12 * sigma_l.max(sigma_r).max(1.0) {
        return norm_sf((x - mode) / sigma_r);
    }
    let w_l = sigma_l / (sigma_l + sigma_r);
    let w_r = 1.0 - w_l;
    if x >= mode {
        (2.0 * w_r * norm_sf((x - mode) / sigma_r)).clamp(0.0, 1.0)
    } else {
        (1.0 - 2.0 * w_l * norm_cdf((x - mode) / sigma_l)).clamp(0.0, 1.0)
    }
}

/// Tail-safe interval probability $P(X \in [\mathrm{lo}, \mathrm{hi}])$ for a bifurcated Gaussian,
/// avoiding catastrophic `1 - 1` cancellation when both bounds lie far into the right tail.
fn bifur_gauss_interval_prob(lo: f64, hi: f64, mode: f64, sigma_l: f64, sigma_r: f64) -> f64 {
    if hi <= lo {
        return 0.0;
    }
    if lo >= mode {
        (bifur_gauss_sf(lo, mode, sigma_l, sigma_r) - bifur_gauss_sf(hi, mode, sigma_l, sigma_r))
            .max(0.0)
    } else if hi <= mode {
        (bifur_gauss_cdf(hi, mode, sigma_l, sigma_r) - bifur_gauss_cdf(lo, mode, sigma_l, sigma_r))
            .max(0.0)
    } else {
        (1.0 - bifur_gauss_cdf(lo, mode, sigma_l, sigma_r)
            - bifur_gauss_sf(hi, mode, sigma_l, sigma_r))
        .max(0.0)
    }
}

/// Exact inverse CDF of a bifurcated Gaussian (`RooBifurGauss`).
pub(crate) fn bifur_gauss_icdf(p: f64, mode: f64, sigma_l: f64, sigma_r: f64) -> f64 {
    let p = p.clamp(1e-16, 1.0 - 1e-16);
    if (sigma_l - sigma_r).abs() <= 1e-12 * sigma_l.max(sigma_r).max(1.0) {
        return mode + sigma_r * norm_ppf(p);
    }
    let w_l = sigma_l / (sigma_l + sigma_r);
    let w_r = 1.0 - w_l;
    if p <= w_l {
        let q = (p / (2.0 * w_l)).clamp(1e-16, 0.5);
        mode + sigma_l * norm_ppf(q)
    } else {
        let q = ((1.0 - p) / (2.0 * w_r)).clamp(1e-16, 0.5);
        mode + sigma_r * norm_isf(q)
    }
}

/// Exact inverse-CDF sampler for a bifurcated Gaussian truncated to `[lo, hi]`.
pub(crate) fn bifur_gauss_icdf_truncated(
    mode: f64,
    sigma_l: f64,
    sigma_r: f64,
    lo: f64,
    hi: f64,
    u: f64,
) -> f64 {
    if lo >= hi || lo.is_nan() || hi.is_nan() {
        return mode.clamp(lo, hi);
    }
    if lo.is_infinite() && hi.is_infinite() {
        return bifur_gauss_icdf(u, mode, sigma_l, sigma_r);
    }
    let p_lo = bifur_gauss_cdf(lo, mode, sigma_l, sigma_r);
    let p_hi = bifur_gauss_cdf(hi, mode, sigma_l, sigma_r);
    if p_hi - p_lo <= 1e-15 {
        return mode.clamp(lo, hi);
    }
    let p = p_lo + u.clamp(1e-16, 1.0 - 1e-16) * (p_hi - p_lo);
    bifur_gauss_icdf(p, mode, sigma_l, sigma_r).clamp(lo, hi)
}

/// Exact inverse-CDF sampler for $\mathcal{N}(\mathrm{mean}, \sigma^2)$ truncated to `[lo, hi]`.
pub(crate) fn normal_icdf_truncated(mean: f64, sigma: f64, lo: f64, hi: f64, u: f64) -> f64 {
    bifur_gauss_icdf_truncated(mean, sigma, sigma, lo, hi, u)
}

/// Exact inverse CDF for $\mathrm{Gamma}(\mathrm{shape}, 1)$ via safeguarded Newton–Raphson on
/// `gamma_lr(shape, x) = u`.
pub(crate) fn gamma_icdf(shape: f64, u: f64) -> f64 {
    if shape <= 0.0 || !shape.is_finite() || u <= 0.0 {
        return 0.0;
    }
    let u = u.clamp(1e-16, 1.0 - 1e-16);
    let ln_g = ln_gamma(shape);
    let mut x = if shape >= 1.0 {
        let z = norm_ppf(u);
        let t = 1.0 - 1.0 / (9.0 * shape) + z / (3.0 * shape.sqrt());
        if t > 0.1 {
            shape * t * t * t
        } else {
            (u * (ln_g + shape.ln()).exp()).powf(1.0 / shape).max(1e-12)
        }
    } else {
        (u * (ln_g + shape.ln()).exp())
            .powf(1.0 / shape)
            .clamp(1e-12, 10.0)
    };

    let mut lo = 0.0;
    let mut hi = x.max(1e-6);
    if gamma_lr(shape, hi) < u {
        while gamma_lr(shape, hi) < u && hi < 1e12 {
            lo = hi;
            hi *= 2.0;
        }
        x = 0.5 * (lo + hi);
    } else {
        lo = 0.5 * hi;
        while lo > 1e-15 && gamma_lr(shape, lo) > u {
            hi = lo;
            lo *= 0.5;
        }
        if gamma_lr(shape, lo) > u {
            lo = 0.0;
        }
    }

    for _ in 0..64 {
        let f = gamma_lr(shape, x) - u;
        if f.abs() <= 1e-14 {
            break;
        }
        if f < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        if hi - lo <= 1e-13 * (1.0 + x) {
            break;
        }
        let pdf = if x > 0.0 {
            ((shape - 1.0) * x.ln() - x - ln_g).exp()
        } else {
            0.0
        };
        let next = if pdf > 1e-300 {
            let cand = x - f / pdf;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        x = next;
    }
    x.max(0.0)
}

/// Exact inverse-CDF sampler for $\mathrm{Gamma}(\mathrm{shape}, 1)$ truncated to `[lo, hi]`.
pub(crate) fn gamma_icdf_truncated(shape: f64, lo: f64, hi: f64, u: f64) -> f64 {
    if lo >= hi || lo.is_nan() || hi.is_nan() {
        return gamma_icdf(shape, u).clamp(lo, hi);
    }
    if lo <= 0.0 && hi.is_infinite() {
        return gamma_icdf(shape, u);
    }
    let p_lo = if lo <= 0.0 {
        0.0
    } else {
        gamma_lr(shape, lo).clamp(0.0, 1.0)
    };
    let p_hi = if hi.is_infinite() {
        1.0
    } else if hi <= 0.0 {
        return 0.0_f64.clamp(lo, hi);
    } else {
        gamma_lr(shape, hi).clamp(0.0, 1.0)
    };
    if p_hi - p_lo <= 1e-15 {
        return shape.clamp(lo, hi);
    }
    let p = p_lo + u.clamp(1e-16, 1.0 - 1e-16) * (p_hi - p_lo);
    gamma_icdf(shape, p).clamp(lo, hi)
}

/// Exact log-PMF ratio $\ln P_{\mathrm{Pois}(\mu_0)}(n) - \ln P_{\mathrm{Pois}(\mu_q)}(n)$
/// computed strictly in log-space (avoiding ratio underflow/overflow and right-tail truncation
/// cancellation across optional bounds `[lo, hi]`).
pub(crate) fn poisson_log_pmf_ratio(n: f64, mu_0: f64, mu_q: f64, lo: f64, hi: f64) -> f64 {
    let mu_0 = mu_0.max(0.0);
    let mu_q = mu_q.max(0.0);
    if (mu_0 - mu_q).abs() <= 1e-15 * mu_0.max(mu_q).max(1.0) {
        return 0.0;
    }
    let mut delta = if mu_0 <= 0.0 {
        let clamped0 = 0.0_f64.clamp(lo, hi);
        if (n - clamped0).abs() <= 1e-12 {
            if lo > 0.0 {
                // Point mass at `lo` vs truncated Poisson(mu_q) evaluated at `n`:
                // log P_0(n) = 0; subtract log P_q(n) below.
                let k = n.round().max(0.0);
                if mu_q <= 0.0 {
                    return 0.0;
                }
                let log_pq_untrunc = -mu_q + k * mu_q.ln() - ln_gamma(k + 1.0);
                let mut mass_q = poisson_interval_prob(mu_q, lo, hi);
                if mass_q < 1e-300 {
                    mass_q = 1e-300;
                }
                return -(log_pq_untrunc - mass_q.ln());
            }
            mu_q
        } else {
            return f64::NEG_INFINITY;
        }
    } else if mu_q <= 0.0 {
        let clamped0 = 0.0_f64.clamp(lo, hi);
        if (n - clamped0).abs() <= 1e-12 {
            if lo > 0.0 {
                let k = n.round().max(0.0);
                let log_p0_untrunc = -mu_0 + k * mu_0.ln() - ln_gamma(k + 1.0);
                let mut mass_0 = poisson_interval_prob(mu_0, lo, hi);
                if mass_0 < 1e-300 {
                    mass_0 = 1e-300;
                }
                return log_p0_untrunc - mass_0.ln();
            }
            -mu_0
        } else {
            return f64::INFINITY;
        }
    } else if n == 0.0 {
        mu_q - mu_0
    } else {
        (mu_q - mu_0) + n * (mu_0.ln() - mu_q.ln())
    };

    if lo > 0.0 || hi.is_finite() {
        let z0 = poisson_interval_prob(mu_0, lo, hi).max(1e-300);
        let zq = poisson_interval_prob(mu_q, lo, hi).max(1e-300);
        delta -= z0.ln() - zq.ln();
    }
    delta
}

/// Tail-safe interval probability $P(X \in [\mathrm{lo}, \mathrm{hi}])$ for $X \sim \mathrm{Pois}(\mu)$,
/// using the regularized lower gamma survival function $P(X \ge k) = P(k, \mu)$ in the right tail
/// to avoid `1 - 1` cancellation.
fn poisson_interval_prob(mu: f64, lo: f64, hi: f64) -> f64 {
    if hi < 0.0 || hi < lo {
        return 0.0;
    }
    let k_min = lo.max(0.0).ceil() as u64;
    let p_below = if k_min == 0 {
        0.0
    } else {
        poisson_cdf(mu, k_min - 1)
    };
    if p_below > 0.5 && mu > 0.0 && mu.is_finite() {
        let sf_lo = gamma_lr(k_min as f64, mu).clamp(0.0, 1.0);
        let sf_hi = if hi.is_infinite() {
            0.0
        } else {
            gamma_lr((hi.floor() as u64 + 1) as f64, mu).clamp(0.0, 1.0)
        };
        (sf_lo - sf_hi).max(0.0)
    } else {
        let p_upto = if hi.is_infinite() {
            1.0
        } else {
            poisson_cdf(mu, hi.floor() as u64)
        };
        (p_upto - p_below).max(0.0)
    }
}

/// Exact log-PDF ratio $\ln p_{\mathrm{BifurGauss}}(x \mid \mathrm{mode}_0) - \ln p_{\mathrm{BifurGauss}}(x \mid \mathrm{mode}_q)$
/// (accounting for optional truncation bounds `[lo, hi]` without right-tail cancellation).
pub(crate) fn bifur_gauss_log_pdf_ratio(
    x: f64,
    mode_0: f64,
    mode_q: f64,
    sigma_l: f64,
    sigma_r: f64,
    lo: f64,
    hi: f64,
) -> f64 {
    if (mode_0 - mode_q).abs() <= 1e-15 * sigma_l.max(sigma_r).max(1.0) {
        return 0.0;
    }
    let d0 = x - mode_0;
    let s0 = if d0 >= 0.0 { sigma_r } else { sigma_l };
    let dq = x - mode_q;
    let sq = if dq >= 0.0 { sigma_r } else { sigma_l };
    let mut delta = -0.5 * (d0 / s0).powi(2) + 0.5 * (dq / sq).powi(2);
    if !lo.is_infinite() || !hi.is_infinite() {
        let z0 = bifur_gauss_interval_prob(lo, hi, mode_0, sigma_l, sigma_r).max(1e-300);
        let zq = bifur_gauss_interval_prob(lo, hi, mode_q, sigma_l, sigma_r).max(1e-300);
        delta -= z0.ln() - zq.ln();
    }
    delta
}

/// Precomputed generating state for an ensemble of toys at fixed POI value(s).
#[derive(Debug)]
pub(crate) struct ToyGeneratorState {
    mode: ToyMode,
    /// Conditional MLE parameter vector (`Frequentist`) or nominal parameter vector (`PriorPredictive`/`NoSystematics`).
    base_params: Vec<f64>,
    /// Precomputed expected bin counts for `Frequentist` and `NoSystematics`.
    expected_counts: Vec<f64>,
    /// Precomputed profiled Barlow–Beeston-lite shifts `x_hat` at `base_params` (`Frequentist` mode).
    bb_x_hat: Vec<f64>,
    /// Parameter indices held fixed as POIs (never overwritten by prior sampling).
    fixed_poi_indices: Vec<usize>,
    /// Primary signal strength recorded in `ToyDataset::signal_strength`.
    signal_strength: f64,
    /// Lazily initialized Asimov curvature metric at `base_params` for Hessian-preconditioned toy fits (`PERF-02`, `TOY-14`).
    metric: OnceLock<Option<crate::fit::Metric>>,
}

impl Clone for ToyGeneratorState {
    fn clone(&self) -> Self {
        let metric = OnceLock::new();
        if let Some(cached) = self.metric.get() {
            let _ = metric.set(cached.clone());
        }
        Self {
            mode: self.mode,
            base_params: self.base_params.clone(),
            expected_counts: self.expected_counts.clone(),
            bb_x_hat: self.bb_x_hat.clone(),
            fixed_poi_indices: self.fixed_poi_indices.clone(),
            signal_strength: self.signal_strength,
            metric,
        }
    }
}

impl ToyGeneratorState {
    pub(crate) fn base_params(&self) -> &[f64] {
        &self.base_params
    }

    pub(crate) fn expected_counts(&self) -> &[f64] {
        &self.expected_counts
    }

    pub(crate) fn bb_x_hat(&self) -> &[f64] {
        &self.bb_x_hat
    }

    /// Build a custom-proposal [`ToyGeneratorState`] (e.g., exponentially tilted bin expectations
    /// and shifted global-observable centers for deficit-regime importance sampling) sharing the
    /// exact same [`Self::sample_one`] draw semantics as the target distribution.
    pub(crate) fn with_proposal(
        &self,
        base_params: Vec<f64>,
        expected_counts: Vec<f64>,
        bb_x_hat: Vec<f64>,
    ) -> Self {
        ToyGeneratorState {
            mode: self.mode,
            base_params,
            expected_counts,
            bb_x_hat,
            fixed_poi_indices: self.fixed_poi_indices.clone(),
            signal_strength: self.signal_strength,
            metric: OnceLock::new(),
        }
    }

    /// Lazily compute and cache the Asimov Fisher-information [`crate::fit::Metric`] at
    /// `self.base_params` for Hessian-preconditioned toy test-statistic minimisations (`PERF-02`, `TOY-14`).
    ///
    /// Computes `Metric::from_model` outside `OnceLock::get_or_init` so a nested rayon parallel
    /// iterator inside `Metric::from_model` can never deadlock on re-entrant `OnceLock`
    /// initialization if a worker steals another task calling `metric()` on the same state (`REV-03`).
    pub(crate) fn metric(&self, model: &Model) -> Option<&crate::fit::Metric> {
        if let Some(cached) = self.metric.get() {
            return cached.as_ref();
        }
        let (exp_counts, bb_x) = if self.expected_counts.len() == model.bins.len() {
            let bb = if self.bb_x_hat.len() == model.bins.len() {
                self.bb_x_hat.clone()
            } else {
                model.bb_gobs.clone()
            };
            (self.expected_counts.clone(), bb)
        } else {
            model.expected(&self.base_params)
        };
        let mut gobs = model.gobs.clone();
        for c in &model.constraints {
            if !model.constant.contains(&c.index) {
                gobs[c.index] = self.base_params[c.index];
            }
        }
        for &k in &model.poisson {
            if !model.constant.contains(&k) {
                gobs[k] = self.base_params[k].max(0.0);
            }
        }
        for ex in &model.exotic_constraints {
            let k = ex.param_idx();
            if !model.constant.contains(&k) && !model.is_constraint_ignored(k) {
                if let Some(g_val) =
                    ex.asimov_gobs_for_param(self.base_params[k], model.gobs_bounds[k])
                {
                    gobs[k] = g_val;
                }
            }
        }
        let asimov = model.with_data(Some(exp_counts), Some(gobs), Some(bb_x));
        let computed = crate::fit::Metric::from_model(&asimov, &self.base_params, &[]);
        let _ = self.metric.set(computed);
        self.metric.get().and_then(Option::as_ref)
    }

    /// Prepare the generating state once before throwing `n_toys` parallel pseudo-experiments
    /// (fixing only explicitly listed `poi_vals`, for `HybridNew` / `FeldmanCousins`).
    pub(crate) fn prepare(
        model: &Model,
        poi_vals: &[(String, f64)],
        mode: ToyMode,
    ) -> Result<Self, String> {
        Self::prepare_with_policy(model, poi_vals, mode, OtherPoisPolicy::FixExplicitOnly)
    }

    /// Prepare the generating state with an explicit [`OtherPoisPolicy`] (`TOY-12`).
    pub(crate) fn prepare_with_policy(
        model: &Model,
        poi_vals: &[(String, f64)],
        mode: ToyMode,
        other_pois: OtherPoisPolicy,
    ) -> Result<Self, String> {
        Self::prepare_with_start(model, poi_vals, mode, other_pois, None)
    }

    /// Prepare the generating state with an explicit [`OtherPoisPolicy`] and optional warm-start
    /// parameter vector `start_hint` (e.g. from the nearest previously evaluated `r` in `HybridNew`
    /// or `FeldmanCousins`, `TOY-14`).
    pub(crate) fn prepare_with_start(
        model: &Model,
        poi_vals: &[(String, f64)],
        mode: ToyMode,
        other_pois: OtherPoisPolicy,
        start_hint: Option<&[f64]>,
    ) -> Result<Self, String> {
        Self::prepare_with_options(model, poi_vals, mode, other_pois, start_hint, false)
    }

    /// Prepare the generating state with optional frequentist conditional-fit bypass
    /// (`--bypassFrequentistFit`).
    pub(crate) fn prepare_with_options(
        model: &Model,
        poi_vals: &[(String, f64)],
        mode: ToyMode,
        other_pois: OtherPoisPolicy,
        start_hint: Option<&[f64]>,
        bypass_frequentist_fit: bool,
    ) -> Result<Self, String> {
        let mut fixed_poi_indices = Vec::with_capacity(poi_vals.len().max(model.pois.len()));
        let mut effective_fixed: Vec<(String, f64)> =
            Vec::with_capacity(poi_vals.len().max(model.pois.len()));
        for (name, val) in poi_vals {
            if !val.is_finite() {
                return Err(format!(
                    "generate_toys: POI '{name}' value {val} is not finite"
                ));
            }
            let idx = model
                .names
                .iter()
                .position(|n| n == name)
                .ok_or_else(|| format!("generate_toys: unknown POI '{name}'"))?;
            fixed_poi_indices.push(idx);
            effective_fixed.push((name.clone(), *val));
        }

        if other_pois == OtherPoisPolicy::FixAllPois {
            for &k in &model.pois {
                if !fixed_poi_indices.contains(&k) {
                    fixed_poi_indices.push(k);
                    effective_fixed.push((model.names[k].clone(), model.initial[k]));
                }
            }
        }

        let primary_poi = model.primary_poi();
        let signal_strength = effective_fixed
            .iter()
            .find(|(n, _)| n == &model.names[primary_poi])
            .or_else(|| effective_fixed.first())
            .map(|(_, v)| *v)
            .unwrap_or(model.initial[primary_poi]);

        match mode {
            ToyMode::Frequentist => {
                if bypass_frequentist_fit {
                    let mut base_params = model.initial.clone();
                    for (&idx, (_, val)) in fixed_poi_indices.iter().zip(&effective_fixed) {
                        base_params[idx] = *val;
                    }
                    return Ok(Self::from_fitted_point(
                        model,
                        mode,
                        base_params,
                        fixed_poi_indices,
                        signal_strength,
                    ));
                }
                let mut start = match start_hint {
                    Some(hint) if hint.len() == model.names.len() => hint.to_vec(),
                    _ => model.nominal(signal_strength),
                };
                for (&idx, (_, val)) in fixed_poi_indices.iter().zip(&effective_fixed) {
                    start[idx] = *val;
                }
                let (_, cond_point) =
                    test_stats::fast_minimize_best(model, &effective_fixed, Some(&start))?;
                Ok(Self::from_fitted_point(
                    model,
                    mode,
                    cond_point,
                    fixed_poi_indices,
                    signal_strength,
                ))
            }
            ToyMode::PriorPredictive => {
                let mut base_params = model.nominal(signal_strength);
                for (&idx, (_, val)) in fixed_poi_indices.iter().zip(&effective_fixed) {
                    base_params[idx] = *val;
                }
                Ok(ToyGeneratorState {
                    mode,
                    base_params,
                    expected_counts: Vec::new(),
                    bb_x_hat: Vec::new(),
                    fixed_poi_indices,
                    signal_strength,
                    metric: OnceLock::new(),
                })
            }
            ToyMode::NoSystematics => {
                let mut base_params = model.nominal(signal_strength);
                for (&idx, (_, val)) in fixed_poi_indices.iter().zip(&effective_fixed) {
                    base_params[idx] = *val;
                }
                Ok(Self::from_fitted_point(
                    model,
                    mode,
                    base_params,
                    fixed_poi_indices,
                    signal_strength,
                ))
            }
        }
    }

    /// Construct a [`ToyGeneratorState`] directly from an already-computed parameter vector
    /// `base_params` (avoiding redundant minimization when a caller already solved the conditional fit).
    pub(crate) fn from_fitted_point(
        model: &Model,
        mode: ToyMode,
        base_params: Vec<f64>,
        fixed_poi_indices: Vec<usize>,
        signal_strength: f64,
    ) -> Self {
        match mode {
            ToyMode::Frequentist => {
                let (expected_counts, bb_x_hat) = model.expected(&base_params);
                ToyGeneratorState {
                    mode,
                    base_params,
                    expected_counts,
                    bb_x_hat,
                    fixed_poi_indices,
                    signal_strength,
                    metric: OnceLock::new(),
                }
            }
            ToyMode::PriorPredictive => ToyGeneratorState {
                mode,
                base_params,
                expected_counts: Vec::new(),
                bb_x_hat: Vec::new(),
                fixed_poi_indices,
                signal_strength,
                metric: OnceLock::new(),
            },
            ToyMode::NoSystematics => {
                let nu_b = model.bin_yields(&base_params, true);
                let t = model.mc_error(&model.cell_coeffs(&base_params));
                let expected_counts: Vec<f64> = (0..model.bins.len())
                    .map(|j| {
                        let shift = if model.bb[j] {
                            t[j] * model.bb_frozen[j].unwrap_or(model.bb_gobs[j])
                        } else {
                            0.0
                        };
                        (nu_b[j] + shift).max(0.0)
                    })
                    .collect();
                ToyGeneratorState {
                    mode,
                    base_params,
                    expected_counts,
                    bb_x_hat: Vec::new(),
                    fixed_poi_indices,
                    signal_strength,
                    metric: OnceLock::new(),
                }
            }
        }
    }

    /// Sample frequentist toy `(gobs, bb_gobs)` using the precomputed `self.bb_x_hat` centers
    /// hoisted in [`Self::from_fitted_point`] instead of recomputing `bb_profile` per toy (`TOY-14`).
    /// Preserves bit-identical RNG stream and sampling distributions with [`Model::sample_gobs_for_toy`].
    fn sample_gobs_from_hoisted(&self, model: &Model, rng: &mut Rng) -> (Vec<f64>, Vec<f64>) {
        let mut gobs = model.gobs.clone();
        for c in &model.constraints {
            if model.is_constraint_ignored(c.index) || model.constant.contains(&c.index) {
                continue;
            }
            let (lo, hi) = model.gobs_bounds[c.index];
            gobs[c.index] = crate::model::sample_within(lo, hi, || {
                c.sample_gobs(self.base_params[c.index], rng)
            });
        }
        for &k in &model.poisson {
            if model.is_constraint_ignored(k) || model.constant.contains(&k) {
                continue;
            }
            let (lo, hi) = model.gobs_bounds[k];
            let mu = self.base_params[k].max(0.0);
            gobs[k] = if mu <= 0.0 {
                0.0_f64.clamp(lo, hi)
            } else {
                crate::model::sample_within(lo, hi, || rng.poisson(mu))
            };
        }
        for ex in &model.exotic_constraints {
            let k = ex.param_idx();
            if model.is_constraint_ignored(k) || model.constant.contains(&k) {
                continue;
            }
            if let Some(drawn) = ex.sample_gobs(self.base_params[k], model.gobs_bounds[k], rng) {
                gobs[k] = drawn;
            }
        }
        let mut bb_gobs = model.bb_gobs.clone();
        for (j, slot) in bb_gobs.iter_mut().enumerate().take(model.bins.len()) {
            if model.bb[j] && model.bb_frozen[j].is_none() {
                let (lo, hi) = model.bb_effective_bounds(j);
                let center = self.bb_x_hat[j];
                *slot = crate::model::sample_within(lo, hi, || rng.normal(center, 1.0));
            }
        }
        (gobs, bb_gobs)
    }

    /// Generate a single deterministic toy at `index` using Common Random Numbers (CRN) latent
    /// draws keyed strictly by `(seed, index)` (independent of `r`), mapped via exact inverse CDFs.
    pub(crate) fn sample_one_crn(
        &self,
        model: &Model,
        index: usize,
        shifts: &CrnShiftTable,
        slots: &CrnSlotMap,
    ) -> ToyDataset {
        let toy_seed = derive_toy_seed(shifts.seed, CRN_PRNG_TAG, index);
        match self.mode {
            ToyMode::Frequentist => {
                let n_obs: Vec<f64> = (0..model.bins.len())
                    .map(|j| {
                        if model.channel_mask[j] {
                            model.n_obs[j]
                        } else if let Some(dim) = slots.bin_slot[j] {
                            let u = shifts.uniform(index, dim);
                            poisson_icdf(self.expected_counts[j].max(0.0), u)
                        } else {
                            model.n_obs[j]
                        }
                    })
                    .collect();
                let mut gobs = model.gobs.clone();
                for c in &model.constraints {
                    if model.is_constraint_ignored(c.index) || model.constant.contains(&c.index) {
                        continue;
                    }
                    let Some(dim) = slots.param_slot[c.index] else {
                        continue;
                    };
                    let u = shifts.uniform(index, dim);
                    let (lo, hi) = model.gobs_bounds[c.index];
                    // Matches Combine's RooBifurGauss sigma_down / sigma_up swap when drawing gobs.
                    gobs[c.index] = bifur_gauss_icdf_truncated(
                        self.base_params[c.index],
                        c.sigma_up,
                        c.sigma_down,
                        lo,
                        hi,
                        u,
                    );
                }
                for &k in &model.poisson {
                    if model.is_constraint_ignored(k) || model.constant.contains(&k) {
                        continue;
                    }
                    let Some(dim) = slots.param_slot[k] else {
                        continue;
                    };
                    let u = shifts.uniform(index, dim);
                    let (lo, hi) = model.gobs_bounds[k];
                    let mu = self.base_params[k].max(0.0);
                    gobs[k] = if mu <= 0.0 {
                        0.0_f64.clamp(lo, hi)
                    } else {
                        poisson_icdf_truncated(mu, lo, hi, u)
                    };
                }
                for ex in &model.exotic_constraints {
                    let k = ex.param_idx();
                    if model.is_constraint_ignored(k) || model.constant.contains(&k) {
                        continue;
                    }
                    let mut ex_rng = Rng::new(derive_toy_seed(toy_seed, 0xE071_C60B, k));
                    if let Some(drawn) =
                        ex.sample_gobs(self.base_params[k], model.gobs_bounds[k], &mut ex_rng)
                    {
                        gobs[k] = drawn;
                    }
                }
                let mut bb_gobs = model.bb_gobs.clone();
                for (j, slot) in bb_gobs.iter_mut().enumerate().take(model.bins.len()) {
                    if model.bb[j] && model.bb_frozen[j].is_none() {
                        let Some(dim) = slots.bb_slot[j] else {
                            continue;
                        };
                        let u = shifts.uniform(index, dim);
                        let (lo, hi) = model.bb_effective_bounds(j);
                        *slot = normal_icdf_truncated(self.bb_x_hat[j], 1.0, lo, hi, u);
                    }
                }
                ToyDataset {
                    seed: toy_seed,
                    index,
                    n_obs,
                    gobs,
                    bb_gobs,
                    signal_strength: self.signal_strength,
                }
            }
            ToyMode::PriorPredictive => {
                let mut params = self.base_params.clone();
                for (k, val) in params.iter_mut().enumerate().take(model.names.len()) {
                    if self.fixed_poi_indices.contains(&k) || model.constant.contains(&k) {
                        continue;
                    }
                    let Some(dim) = slots.param_slot[k] else {
                        continue;
                    };
                    let u = shifts.uniform(index, dim);
                    let (lo, hi) = model.bounds[k];
                    if !model.is_constraint_ignored(k) {
                        if let Some(c) = model.constraints.iter().find(|c| c.index == k) {
                            *val = bifur_gauss_icdf_truncated(
                                model.gobs[k],
                                c.sigma_down,
                                c.sigma_up,
                                lo,
                                hi,
                                u,
                            );
                            continue;
                        }
                        if model.poisson.contains(&k) {
                            *val = gamma_icdf_truncated(model.gobs[k] + 1.0, lo, hi, u);
                            continue;
                        }
                        if let Some(ex) = model
                            .exotic_constraints
                            .iter()
                            .find(|ex| ex.param_idx() == k)
                        {
                            let mut ex_rng = Rng::new(derive_toy_seed(toy_seed, 0xE071_C9A7, k));
                            *val = crate::model::sample_within(lo, hi, || {
                                ex.sample_with_gobs(model.gobs[k], &mut ex_rng)
                            });
                            continue;
                        }
                    }
                    if model.has_uniform_prior(k) {
                        *val = lo + (hi - lo) * u;
                    }
                }
                let nu_b = model.bin_yields(&params, true);
                let t = model.mc_error(&model.cell_coeffs(&params));
                let n_obs: Vec<f64> = (0..model.bins.len())
                    .map(|j| {
                        if model.channel_mask[j] {
                            model.n_obs[j]
                        } else {
                            let shift = if model.bb[j] {
                                let x_j = match model.bb_frozen[j] {
                                    Some(v) => v,
                                    None => {
                                        if let Some(dim) = slots.bb_slot[j] {
                                            let u = shifts.uniform(index, dim);
                                            let (lo, hi) = model.bb_effective_bounds(j);
                                            normal_icdf_truncated(model.bb_gobs[j], 1.0, lo, hi, u)
                                        } else {
                                            model.bb_gobs[j]
                                        }
                                    }
                                };
                                t[j] * x_j
                            } else {
                                0.0
                            };
                            if let Some(dim) = slots.bin_slot[j] {
                                let u = shifts.uniform(index, dim);
                                poisson_icdf((nu_b[j] + shift).max(0.0), u)
                            } else {
                                model.n_obs[j]
                            }
                        }
                    })
                    .collect();
                ToyDataset {
                    seed: toy_seed,
                    index,
                    n_obs,
                    gobs: model.gobs.clone(),
                    bb_gobs: model.bb_gobs.clone(),
                    signal_strength: self.signal_strength,
                }
            }
            ToyMode::NoSystematics => {
                let n_obs: Vec<f64> = (0..model.bins.len())
                    .map(|j| {
                        if model.channel_mask[j] {
                            model.n_obs[j]
                        } else if let Some(dim) = slots.bin_slot[j] {
                            let u = shifts.uniform(index, dim);
                            poisson_icdf(self.expected_counts[j].max(0.0), u)
                        } else {
                            model.n_obs[j]
                        }
                    })
                    .collect();
                ToyDataset {
                    seed: toy_seed,
                    index,
                    n_obs,
                    gobs: model.gobs.clone(),
                    bb_gobs: model.bb_gobs.clone(),
                    signal_strength: self.signal_strength,
                }
            }
        }
    }

    /// Generate a single deterministic toy at `index` with derived seed `toy_seed`.
    pub(crate) fn sample_one(&self, model: &Model, index: usize, toy_seed: u64) -> ToyDataset {
        let mut rng = Rng::new(toy_seed);
        match self.mode {
            ToyMode::Frequentist => {
                let n_obs: Vec<f64> = (0..model.bins.len())
                    .map(|j| {
                        if model.channel_mask[j] {
                            model.n_obs[j]
                        } else {
                            rng.poisson(self.expected_counts[j].max(0.0))
                        }
                    })
                    .collect();
                let (gobs, bb_gobs) = self.sample_gobs_from_hoisted(model, &mut rng);
                ToyDataset {
                    seed: toy_seed,
                    index,
                    n_obs,
                    gobs,
                    bb_gobs,
                    signal_strength: self.signal_strength,
                }
            }
            ToyMode::PriorPredictive => {
                let mut params = self.base_params.clone();
                for (k, val) in params.iter_mut().enumerate().take(model.names.len()) {
                    if self.fixed_poi_indices.contains(&k) {
                        continue;
                    }
                    if let Some(drawn) = model.sample_prior_param(k, &mut rng) {
                        *val = drawn;
                    }
                }
                let nu_b = model.bin_yields(&params, true);
                let t = model.mc_error(&model.cell_coeffs(&params));
                let n_obs: Vec<f64> = (0..model.bins.len())
                    .map(|j| {
                        if model.channel_mask[j] {
                            model.n_obs[j]
                        } else {
                            let shift = if model.bb[j] {
                                let x_j = match model.bb_frozen[j] {
                                    Some(v) => v,
                                    None => {
                                        let (lo, hi) = model.bb_effective_bounds(j);
                                        crate::model::sample_within(lo, hi, || {
                                            rng.normal(model.bb_gobs[j], 1.0)
                                        })
                                    }
                                };
                                t[j] * x_j
                            } else {
                                0.0
                            };
                            rng.poisson((nu_b[j] + shift).max(0.0))
                        }
                    })
                    .collect();
                ToyDataset {
                    seed: toy_seed,
                    index,
                    n_obs,
                    gobs: model.gobs.clone(),
                    bb_gobs: model.bb_gobs.clone(),
                    signal_strength: self.signal_strength,
                }
            }
            ToyMode::NoSystematics => {
                let n_obs: Vec<f64> = (0..model.bins.len())
                    .map(|j| {
                        if model.channel_mask[j] {
                            model.n_obs[j]
                        } else {
                            rng.poisson(self.expected_counts[j].max(0.0))
                        }
                    })
                    .collect();
                ToyDataset {
                    seed: toy_seed,
                    index,
                    n_obs,
                    gobs: model.gobs.clone(),
                    bb_gobs: model.bb_gobs.clone(),
                    signal_strength: self.signal_strength,
                }
            }
        }
    }
}

/// Generate `n_toys` pseudo-experiments at signal strength `r` under `mode` in parallel with `rayon`
/// (fixing all model POIs at their nominal/specified values per CMS Combine `GenerateOnly`, `TOY-12`).
///
/// Every toy `i` derives an independent deterministic seed from `(seed, r, i)`, making results 100%
/// bit-for-bit reproducible across any thread count.
pub fn generate_toys(
    model: &Model,
    n_toys: usize,
    r: f64,
    mode: ToyMode,
    seed: u64,
) -> Result<Vec<ToyDataset>, String> {
    let poi_name = model.names[model.primary_poi()].clone();
    generate_toys_at_pois_with_policy(
        model,
        n_toys,
        &[(poi_name, r)],
        mode,
        seed,
        OtherPoisPolicy::FixAllPois,
    )
}

/// Generate `n_toys` pseudo-experiments at arbitrary multi-POI coordinates `poi_vals` in parallel
/// (defaulting to [`OtherPoisPolicy::FixAllPois`], `TOY-12`).
pub fn generate_toys_at_pois(
    model: &Model,
    n_toys: usize,
    poi_vals: &[(String, f64)],
    mode: ToyMode,
    seed: u64,
) -> Result<Vec<ToyDataset>, String> {
    generate_toys_at_pois_with_policy(
        model,
        n_toys,
        poi_vals,
        mode,
        seed,
        OtherPoisPolicy::FixAllPois,
    )
}

/// Generate `n_toys` pseudo-experiments at `poi_vals` with an explicit [`OtherPoisPolicy`] (`TOY-12`).
pub fn generate_toys_at_pois_with_policy(
    model: &Model,
    n_toys: usize,
    poi_vals: &[(String, f64)],
    mode: ToyMode,
    seed: u64,
    other_pois: OtherPoisPolicy,
) -> Result<Vec<ToyDataset>, String> {
    generate_toys_at_pois_with_options(model, n_toys, poi_vals, mode, seed, other_pois, false)
}

/// Generate `n_toys` pseudo-experiments at `poi_vals` with explicit [`OtherPoisPolicy`] and
/// `--bypassFrequentistFit` support.
pub fn generate_toys_at_pois_with_options(
    model: &Model,
    n_toys: usize,
    poi_vals: &[(String, f64)],
    mode: ToyMode,
    seed: u64,
    other_pois: OtherPoisPolicy,
    bypass_frequentist_fit: bool,
) -> Result<Vec<ToyDataset>, String> {
    let state = ToyGeneratorState::prepare_with_options(
        model,
        poi_vals,
        mode,
        other_pois,
        None,
        bypass_frequentist_fit,
    )?;
    let stream_tag = hash_poi_stream(poi_vals, mode);
    let toys: Vec<ToyDataset> = (0..n_toys)
        .into_par_iter()
        .map(|i| {
            let toy_seed = derive_toy_seed(seed, stream_tag, i);
            state.sample_one(model, i, toy_seed)
        })
        .collect();
    Ok(toys)
}

/// Generate `n_toys` Common-Random-Number (CRN) pseudo-experiments at signal strength `r`
/// in parallel with `rayon` (`REV-NUM-15`, defaulting to [`OtherPoisPolicy::FixAllPois`]).
///
/// Each toy index `t in 0..n_toys` uses a deterministic latent uniform vector keyed **only**
/// by `(seed, t)` (independent of `r`), mapped through exact inverse CDFs so bin counts and
/// nuisance draws vary smoothly and monotonically with `r`.
pub fn generate_toys_crn(
    model: &Model,
    n_toys: usize,
    r: f64,
    mode: ToyMode,
    seed: u64,
    sequence: CrnSequence,
) -> Result<Vec<ToyDataset>, String> {
    let poi_name = model.names[model.primary_poi()].clone();
    generate_toys_at_pois_crn_with_policy(
        model,
        n_toys,
        &[(poi_name, r)],
        mode,
        seed,
        sequence,
        OtherPoisPolicy::FixAllPois,
    )
}

/// Generate `n_toys` CRN pseudo-experiments at multi-POI coordinates `poi_vals` in parallel.
pub fn generate_toys_at_pois_crn(
    model: &Model,
    n_toys: usize,
    poi_vals: &[(String, f64)],
    mode: ToyMode,
    seed: u64,
    sequence: CrnSequence,
) -> Result<Vec<ToyDataset>, String> {
    generate_toys_at_pois_crn_with_policy(
        model,
        n_toys,
        poi_vals,
        mode,
        seed,
        sequence,
        OtherPoisPolicy::FixAllPois,
    )
}

/// Generate `n_toys` CRN pseudo-experiments at `poi_vals` with an explicit [`OtherPoisPolicy`] (`TOY-12`).
pub fn generate_toys_at_pois_crn_with_policy(
    model: &Model,
    n_toys: usize,
    poi_vals: &[(String, f64)],
    mode: ToyMode,
    seed: u64,
    sequence: CrnSequence,
    other_pois: OtherPoisPolicy,
) -> Result<Vec<ToyDataset>, String> {
    let state = ToyGeneratorState::prepare_with_policy(model, poi_vals, mode, other_pois)?;
    let slots = CrnSlotMap::from_model(model);
    let shifts = CrnShiftTable::new(seed, slots.total_dims, sequence);
    let toys: Vec<ToyDataset> = (0..n_toys)
        .into_par_iter()
        .map(|i| state.sample_one_crn(model, i, &shifts, &slots))
        .collect();
    Ok(toys)
}

fn hash_poi_stream(poi_vals: &[(String, f64)], mode: ToyMode) -> u64 {
    let mut h: u64 = match mode {
        ToyMode::Frequentist => 0x1111_2222_3333_4444,
        ToyMode::PriorPredictive => 0x5555_6666_7777_8888,
        ToyMode::NoSystematics => 0x9999_AAAA_BBBB_CCCC,
    };
    for (name, val) in poi_vals {
        for &b in name.as_bytes() {
            h = h.wrapping_mul(0x1000_0000_01B3).wrapping_add(b as u64);
        }
        let bits = if *val == 0.0 { 0u64 } else { val.to_bits() };
        h = h.wrapping_mul(0x1000_0000_01B3) ^ bits;
    }
    h
}

/// Save a slice of toy datasets to `path` as pretty-printed JSON (`hep_combine_toys_v1`).
pub fn save_toys(toys: &[ToyDataset], path: &Path) -> Result<(), String> {
    let payload = json!({
        "format": TOYS_FORMAT,
        "n_toys": toys.len(),
        "toys": toys.iter().map(ToyDataset::to_json).collect::<Vec<Value>>(),
    });
    let text = serde_json::to_string_pretty(&payload)
        .map_err(|e| format!("save_toys: JSON serialization failed: {e}"))?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("save_toys: cannot create {}: {e}", parent.display()))?;
        }
    }
    std::fs::write(path, text)
        .map_err(|e| format!("save_toys: cannot write {}: {e}", path.display()))
}

/// Load toy datasets from a JSON file written by [`save_toys`] (or a bare JSON array of toys).
pub fn load_toys(path: &Path) -> Result<Vec<ToyDataset>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("load_toys: cannot read {}: {e}", path.display()))?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|e| format!("load_toys: invalid JSON in {}: {e}", path.display()))?;
    let arr = if let Some(arr) = value.as_array() {
        arr
    } else if let Some(obj) = value.as_object() {
        if let Some(fmt) = obj.get("format").and_then(Value::as_str) {
            if fmt != TOYS_FORMAT && fmt != LEGACY_TOYS_FORMAT {
                return Err(format!(
                    "load_toys: unsupported format '{fmt}' (expected '{TOYS_FORMAT}')"
                ));
            }
        }
        obj.get("toys")
            .and_then(Value::as_array)
            .ok_or_else(|| "load_toys: missing 'toys' array".to_string())?
    } else {
        return Err("load_toys: expected JSON object or array".into());
    };
    arr.iter().map(ToyDataset::from_json).collect()
}

/// Detect whether `path` begins with ROOT's 4-byte file header (`b"root"`).
pub(crate) fn is_root_file(path: &Path) -> bool {
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    use std::io::Read;
    f.read_exact(&mut magic).is_ok() && &magic == b"root"
}

fn read_root_f64_col(
    file: &RootFile<LocalFile>,
    tree: &hep_root::Tree,
    branch_name: &str,
) -> Result<Vec<f64>, String> {
    let branch = tree
        .branch(branch_name)
        .ok_or_else(|| format!("tree '{}' missing branch '{branch_name}'", tree.name))?;
    let vals = file
        .read_range(branch, 0, tree.entries)
        .map_err(|e| format!("reading branch '{branch_name}' in '{}': {e}", tree.name))?;
    match vals.kind {
        RootKind::F64 => Ok(vals
            .bytes
            .chunks_exact(8)
            .map(|c| {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(c);
                f64::from_le_bytes(arr)
            })
            .collect()),
        RootKind::F32 => Ok(vals
            .bytes
            .chunks_exact(4)
            .map(|c| {
                let mut arr = [0u8; 4];
                arr.copy_from_slice(c);
                f32::from_le_bytes(arr) as f64
            })
            .collect()),
        RootKind::I32 => Ok(vals
            .bytes
            .chunks_exact(4)
            .map(|c| {
                let mut arr = [0u8; 4];
                arr.copy_from_slice(c);
                i32::from_le_bytes(arr) as f64
            })
            .collect()),
        RootKind::I64 => Ok(vals
            .bytes
            .chunks_exact(8)
            .map(|c| {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(c);
                i64::from_le_bytes(arr) as f64
            })
            .collect()),
        other => Err(format!(
            "branch '{branch_name}' in '{}' has unsupported numeric kind {other:?}",
            tree.name
        )),
    }
}

fn read_root_i32_col(
    file: &RootFile<LocalFile>,
    tree: &hep_root::Tree,
    branch_name: &str,
) -> Result<Vec<i32>, String> {
    let branch = tree
        .branch(branch_name)
        .ok_or_else(|| format!("tree '{}' missing branch '{branch_name}'", tree.name))?;
    let vals = file
        .read_range(branch, 0, tree.entries)
        .map_err(|e| format!("reading branch '{branch_name}' in '{}': {e}", tree.name))?;
    match vals.kind {
        RootKind::I32 => Ok(vals
            .bytes
            .chunks_exact(4)
            .map(|c| {
                let mut arr = [0u8; 4];
                arr.copy_from_slice(c);
                i32::from_le_bytes(arr)
            })
            .collect()),
        RootKind::I64 => Ok(vals
            .bytes
            .chunks_exact(8)
            .map(|c| {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(c);
                i64::from_le_bytes(arr) as i32
            })
            .collect()),
        other => Err(format!(
            "branch '{branch_name}' in '{}' has unsupported integer kind {other:?}",
            tree.name
        )),
    }
}

fn read_root_u64_col(
    file: &RootFile<LocalFile>,
    tree: &hep_root::Tree,
    branch_name: &str,
) -> Result<Vec<u64>, String> {
    let branch = tree
        .branch(branch_name)
        .ok_or_else(|| format!("tree '{}' missing branch '{branch_name}'", tree.name))?;
    let vals = file
        .read_range(branch, 0, tree.entries)
        .map_err(|e| format!("reading branch '{branch_name}' in '{}': {e}", tree.name))?;
    match vals.kind {
        RootKind::U64 => Ok(vals
            .bytes
            .chunks_exact(8)
            .map(|c| {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(c);
                u64::from_le_bytes(arr)
            })
            .collect()),
        RootKind::I64 => Ok(vals
            .bytes
            .chunks_exact(8)
            .map(|c| {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(c);
                i64::from_le_bytes(arr) as u64
            })
            .collect()),
        RootKind::I32 => Ok(vals
            .bytes
            .chunks_exact(4)
            .map(|c| {
                let mut arr = [0u8; 4];
                arr.copy_from_slice(c);
                i32::from_le_bytes(arr) as u64
            })
            .collect()),
        other => Err(format!(
            "branch '{branch_name}' in '{}' has unsupported u64 kind {other:?}",
            tree.name
        )),
    }
}

fn build_channel_bin_map(model: &Model) -> (HashMap<&str, Vec<usize>>, HashMap<&str, usize>) {
    let mut channel_bins: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut bin_exact: HashMap<&str, usize> = HashMap::new();
    for (j, (ch, bin)) in model.channel_of.iter().zip(&model.bins).enumerate() {
        channel_bins.entry(ch.as_str()).or_default().push(j);
        bin_exact.insert(bin.as_str(), j);
    }
    (channel_bins, bin_exact)
}

fn apply_combine_snapshot_vars(
    vars: &[RoofitVariable],
    model: &Model,
    gobs: &mut [f64],
    bb_gobs: &mut [f64],
) {
    let mut bb_aliases: HashMap<String, usize> = HashMap::new();
    let mut per_ch_count: HashMap<&str, usize> = HashMap::new();
    for (j, ch) in model.channel_of.iter().enumerate() {
        let local = per_ch_count.entry(ch.as_str()).or_insert(0);
        bb_aliases.insert(format!("prop_bin{ch}_bin{local}"), j);
        *local += 1;
        if let Some(bb_name) = model.bb_names.get(j) {
            if !bb_name.is_empty() {
                bb_aliases.insert(bb_name.clone(), j);
            }
        }
    }
    for var in vars {
        let base = var.name.strip_suffix("_In").unwrap_or(&var.name);
        if let Some(k) = model.names.iter().position(|n| n == base) {
            if k < gobs.len() && var.value.is_finite() {
                gobs[k] = var.value;
            }
        } else if let Some(&j) = bb_aliases.get(base) {
            if j < bb_gobs.len() && var.value.is_finite() {
                bb_gobs[j] = var.value;
            }
        }
    }
}

fn extract_dataset_counts(ds: &DataSetData, model: &Model) -> Result<Vec<f64>, String> {
    let (channel_bins, bin_exact) = build_channel_bin_map(model);
    let mut n_obs = vec![0.0; model.bins.len()];

    // Case 1: Counting-card RooDataSet with `n_obs_bin<channel>` real columns.
    let mut found_counting = false;
    for col in &ds.columns {
        if let DataColumn::Real { name, values, .. } = col {
            if let Some(ch) = name.strip_prefix("n_obs_bin") {
                found_counting = true;
                let total: f64 = values.iter().copied().sum();
                if let Some(&j) = bin_exact.get(ch) {
                    n_obs[j] = total;
                } else if let Some(bins) = channel_bins.get(ch) {
                    if let Some(&j) = bins.first() {
                        n_obs[j] = total;
                    }
                }
            }
        }
    }
    if found_counting {
        return Ok(n_obs);
    }

    // Case 2: Binned/shape RooDataSet (`CMS_th1x` / `CMS_fakeObs` + optional `CMS_channel` + weights).
    let cat_col = ds.category_column("CMS_channel").or_else(|| {
        ds.columns.iter().find_map(|c| match c {
            DataColumn::Category {
                states, indices, ..
            } => Some((states.as_slice(), indices.as_slice())),
            _ => None,
        })
    });
    let real_col = ds
        .columns
        .iter()
        .find(|c| matches!(c, DataColumn::Real { name, .. } if name == "CMS_th1x"))
        .or_else(|| {
            ds.columns
                .iter()
                .find(|c| matches!(c, DataColumn::Real { name, .. } if name == "CMS_fakeObs"))
        })
        .or_else(|| {
            ds.columns
                .iter()
                .find(|c| matches!(c, DataColumn::Real { .. }))
        });
    let (real_name, real_vals) = match real_col {
        Some(DataColumn::Real { name, values, .. }) => {
            (Some(name.as_str()), Some(values.as_slice()))
        }
        _ => (None, None),
    };

    let mut state_map: HashMap<i32, &str> = HashMap::new();
    if let Some((states, _)) = cat_col {
        for (label, idx) in states {
            state_map.insert(*idx, label.as_str());
        }
    }
    let single_channel = (channel_bins.len() == 1)
        .then(|| channel_bins.keys().next().copied())
        .flatten();
    let n_entries = ds.entries as usize;
    let mut matched_any = n_entries == 0;
    for e in 0..n_entries {
        let w = ds
            .weights
            .as_ref()
            .and_then(|ws| ws.get(e).copied())
            .unwrap_or(1.0);
        let ch_name = if let Some((_, indices)) = cat_col {
            indices
                .get(e)
                .and_then(|code| state_map.get(code).copied())
                .or(single_channel)
        } else {
            single_channel
        };
        let Some(ch) = ch_name else {
            continue;
        };
        let Some(ch_bins) = channel_bins.get(ch) else {
            if let Some(&j) = bin_exact.get(ch) {
                n_obs[j] += w;
                matched_any = true;
            }
            continue;
        };
        if ch_bins.is_empty() {
            continue;
        }
        let local_idx = if ch_bins.len() == 1 || real_name == Some("CMS_fakeObs") {
            0
        } else if let Some(x) = real_vals.and_then(|vs| vs.get(e).copied()) {
            if x.is_finite() && x >= 0.0 {
                (x.floor() as usize).min(ch_bins.len() - 1)
            } else {
                0
            }
        } else {
            e.min(ch_bins.len() - 1)
        };
        n_obs[ch_bins[local_idx]] += w;
        matched_any = true;
    }
    if !matched_any {
        return Err(format!(
            "RooDataSet '{}' ({n_entries} entries) did not match any channels/bins of the model",
            ds.name
        ));
    }
    Ok(n_obs)
}

fn extract_datahist_counts(dh: &DataHist, model: &Model) -> Result<Vec<f64>, String> {
    let (channel_bins, bin_exact) = build_channel_bin_map(model);
    let mut n_obs = vec![0.0; model.bins.len()];
    if dh.weights.is_empty() {
        return Ok(n_obs);
    }
    let dims: Vec<usize> = dh.axes.iter().map(DataHistAxis::len).collect();
    if dims.is_empty() || dims.contains(&0) {
        return Err(format!(
            "RooDataHist '{}' has empty axis definitions",
            dh.name
        ));
    }
    let mut strides = vec![1usize; dims.len()];
    for a in (0..dims.len().saturating_sub(1)).rev() {
        strides[a] = strides[a + 1].saturating_mul(dims[a + 1]);
    }
    let cat_axis = dh
        .axes
        .iter()
        .position(|a| matches!(a, DataHistAxis::Category { .. }));
    let real_axis = dh
        .axes
        .iter()
        .position(|a| matches!(a, DataHistAxis::Real { .. }));
    let single_channel = (channel_bins.len() == 1)
        .then(|| channel_bins.keys().next().copied())
        .flatten();
    let mut matched_any = false;
    for (lin, &w) in dh.weights.iter().enumerate() {
        let ch_name = match cat_axis {
            Some(ax) => {
                let idx = (lin / strides[ax]) % dims[ax];
                match &dh.axes[ax] {
                    DataHistAxis::Category { states, .. } => {
                        states.get(idx).map(|(label, _)| label.as_str())
                    }
                    _ => None,
                }
            }
            None => single_channel,
        };
        let Some(ch) = ch_name else {
            continue;
        };
        let local_idx = match real_axis {
            Some(ax) => (lin / strides[ax]) % dims[ax],
            None => 0,
        };
        if let Some(ch_bins) = channel_bins.get(ch) {
            if let Some(&j) = ch_bins.get(local_idx) {
                n_obs[j] += w;
                matched_any = true;
            }
        } else if local_idx == 0 {
            if let Some(&j) = bin_exact.get(ch) {
                n_obs[j] += w;
                matched_any = true;
            }
        }
    }
    if !matched_any {
        return Err(format!(
            "RooDataHist '{}' ({} bins) did not match any channels/bins of the model",
            dh.name,
            dh.weights.len()
        ));
    }
    Ok(n_obs)
}

/// Load toy datasets directly from a ROOT file (`toys/toy_N` + optional `toys/toy_N_snapshot`),
/// supporting BOTH CMS Combine's `RooDataSet` / `RooDataHist` + `RooArgSet` layout and
/// `hep-combine`'s native ROOT `TTree` layout (`CLI-14`, `CLI-22`, `hep-root 0.8.0`).
pub fn load_toys_from_root(path: &Path, model: &Model) -> Result<Vec<ToyDataset>, String> {
    let local = LocalFile::open(path)
        .map_err(|e| format!("load_toys_from_root: cannot open {}: {e}", path.display()))?;
    let file = RootFile::open(local).map_err(|e| {
        format!(
            "load_toys_from_root: cannot read ROOT {}: {e}",
            path.display()
        )
    })?;

    let (dir_prefix, keys): (&str, Vec<RootKey>) = match file.directory_keys_at("toys") {
        Ok(k) if !k.is_empty() => ("toys/", latest_cycles(&k).into_iter().cloned().collect()),
        _ => (
            "",
            latest_cycles(file.keys()).into_iter().cloned().collect(),
        ),
    };

    let mut snap_keys: HashMap<String, String> = HashMap::new();
    for k in &keys {
        if k.name.ends_with("_snapshot") {
            snap_keys.insert(k.name.clone(), k.class_name.clone());
        }
    }

    let mut numbered: Vec<(usize, &RootKey)> = Vec::new();
    let mut asimov_key: Option<&RootKey> = None;
    for k in &keys {
        if !matches!(
            k.class_name.as_str(),
            "RooDataSet" | "RooDataHist" | "TTree"
        ) {
            continue;
        }
        if k.name == "toy_asimov" {
            asimov_key = Some(k);
            continue;
        }
        if let Some(rest) = k.name.strip_prefix("toy_") {
            if let Ok(num) = rest.parse::<usize>() {
                numbered.push((num, k));
            }
        }
    }
    numbered.sort_by_key(|(n, _)| *n);

    let targets: Vec<(usize, &RootKey)> = if !numbered.is_empty() {
        numbered
    } else if let Some(ak) = asimov_key {
        vec![(0, ak)]
    } else {
        return Err(format!(
            "load_toys_from_root: {} contains no toys/toy_N or toys/toy_asimov datasets",
            path.display()
        ));
    };

    let mut out = Vec::with_capacity(targets.len());
    for (ord, (num, key)) in targets.into_iter().enumerate() {
        let key_path = format!("{dir_prefix}{}", key.name);
        let mut gobs = model.gobs.clone();
        let mut bb_gobs = model.bb_gobs.clone();
        let mut seed = 0u64;
        let mut signal_strength = 0.0f64;

        let n_obs = match key.class_name.as_str() {
            "TTree" => {
                let tree = file.tree_at(&key_path).map_err(|e| {
                    format!("{}: cannot read tree '{key_path}': {e}", path.display())
                })?;
                let counts = read_root_f64_col(&file, &tree, "n_obs")?;
                let bin_names = tree
                    .branch("bin")
                    .and_then(|b| file.read_strings(b, 0, tree.entries).ok());
                let bin_indices = tree
                    .branch("bin_index")
                    .and_then(|_| read_root_i32_col(&file, &tree, "bin_index").ok());
                if let Ok(seeds) = read_root_u64_col(&file, &tree, "seed") {
                    if let Some(&s) = seeds.first() {
                        seed = s;
                    }
                }
                if let Ok(rs) = read_root_f64_col(&file, &tree, "signal_strength") {
                    if let Some(&r) = rs.first() {
                        signal_strength = r;
                    }
                }
                let mut mapped = vec![0.0; model.bins.len()];
                for (row, &val) in counts.iter().enumerate() {
                    if let Some(j) = bin_names
                        .as_ref()
                        .and_then(|bs| bs.get(row))
                        .and_then(|bn| model.bins.iter().position(|mb| mb == bn))
                    {
                        mapped[j] = val;
                    } else if let Some(idx) = bin_indices
                        .as_ref()
                        .and_then(|bi| bi.get(row).copied())
                        .and_then(|i| usize::try_from(i).ok())
                        .filter(|&i| i < mapped.len())
                    {
                        mapped[idx] = val;
                    } else if row < mapped.len() {
                        mapped[row] = val;
                    }
                }
                mapped
            }
            "RooDataSet" => {
                let ds = file.data_set_at(&key_path).map_err(|e| {
                    format!(
                        "{}: cannot read RooDataSet '{key_path}': {e}",
                        path.display()
                    )
                })?;
                extract_dataset_counts(&ds, model)?
            }
            "RooDataHist" => {
                let dh = file.data_hist_at(&key_path).map_err(|e| {
                    format!(
                        "{}: cannot read RooDataHist '{key_path}': {e}",
                        path.display()
                    )
                })?;
                extract_datahist_counts(&dh, model)?
            }
            other => {
                return Err(format!(
                    "{}: unsupported toy object class '{other}' at '{key_path}'",
                    path.display()
                ));
            }
        };

        // Load optional companion snapshot (`toys/toy_N_snapshot`) for frequentist global observables.
        let snap_name = format!("{}_snapshot", key.name);
        if let Some(snap_class) = snap_keys.get(&snap_name) {
            let snap_path = format!("{dir_prefix}{snap_name}");
            match snap_class.as_str() {
                "RooArgSet" | "RooArgList" => {
                    if let Ok(vars) = file.variables_at(&snap_path) {
                        apply_combine_snapshot_vars(&vars, model, &mut gobs, &mut bb_gobs);
                    }
                }
                "TTree" => {
                    if let Ok(stree) = file.tree_at(&snap_path) {
                        let names = stree
                            .branch("name")
                            .and_then(|b| file.read_strings(b, 0, stree.entries).ok())
                            .unwrap_or_default();
                        let vals = read_root_f64_col(&file, &stree, "value").unwrap_or_default();
                        let kinds = read_root_i32_col(&file, &stree, "kind").unwrap_or_default();
                        let indices = read_root_i32_col(&file, &stree, "index").unwrap_or_default();
                        for (row, &val) in vals.iter().enumerate() {
                            let kind = kinds.get(row).copied().unwrap_or(0);
                            if kind == 1 {
                                if let Some(j) = indices
                                    .get(row)
                                    .copied()
                                    .and_then(|i| usize::try_from(i).ok())
                                    .filter(|&j| j < bb_gobs.len())
                                {
                                    bb_gobs[j] = val;
                                }
                            } else if let Some(k) = names
                                .get(row)
                                .and_then(|nm| {
                                    let base = nm.strip_suffix("_In").unwrap_or(nm);
                                    model.names.iter().position(|mn| mn == base)
                                })
                                .or_else(|| {
                                    indices
                                        .get(row)
                                        .copied()
                                        .and_then(|i| usize::try_from(i).ok())
                                        .filter(|&k| k < gobs.len())
                                })
                            {
                                gobs[k] = val;
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        out.push(ToyDataset {
            seed,
            index: if num > 0 { num - 1 } else { ord },
            n_obs,
            gobs,
            bb_gobs,
            signal_strength,
        });
    }
    Ok(out)
}

/// Load toy datasets for `model` from EITHER a JSON `.toys.json` file OR a ROOT `.root` file
/// (reading Combine `toys/toy_N` / hep-combine ROOT `toys/toy_N` first, with automatic fallback
/// to a companion `<file>.toys.json` sidecar if the ROOT file's `toys/` directory is empty).
pub fn load_toys_for_model(path: &Path, model: &Model) -> Result<Vec<ToyDataset>, String> {
    let is_root = is_root_file(path)
        || path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("root"));
    if is_root {
        let companion = Path::new(&format!("{}.toys.json", path.display())).to_path_buf();
        if path.is_file() {
            match load_toys_from_root(path, model) {
                Ok(toys) if !toys.is_empty() => return Ok(toys),
                Ok(_) | Err(_) if companion.is_file() => return load_toys(&companion),
                Err(e) => return Err(e),
                Ok(_) => {
                    return Err(format!(
                        "load_toys_for_model: {} contains no toys",
                        path.display()
                    ));
                }
            }
        }
        if companion.is_file() {
            return load_toys(&companion);
        }
    }
    load_toys(path)
}

/// Safely select a toy by **0-based** `index` (`0..toys.len()`), returning a descriptive `Err`
/// on empty ensembles or out-of-bounds indices (never aborting with `assert(0)` like Combine `v10.5.0`).
pub fn pick_toy(toys: &[ToyDataset], index: usize) -> Result<&ToyDataset, String> {
    if toys.is_empty() {
        return Err(format!(
            "pick_toy: cannot select index {index} from an empty toy ensemble"
        ));
    }
    toys.get(index).ok_or_else(|| {
        format!(
            "pick_toy: toy index {index} out of bounds (ensemble has {} toys, valid 0-based indices 0..={})",
            toys.len(),
            toys.len() - 1
        )
    })
}

/// Safely select a toy by **1-based** Combine `toys/toy_<k>` index (`1..=toys.len()`),
/// returning a descriptive `Err` on `0` or out-of-bounds indices.
pub fn pick_toy_1based(toys: &[ToyDataset], one_based_index: usize) -> Result<&ToyDataset, String> {
    if one_based_index == 0 {
        return Err("pick_toy_1based: 1-based toy index must be >= 1 (got 0)".into());
    }
    if toys.is_empty() {
        return Err(format!(
            "pick_toy_1based: cannot select toy #{one_based_index} from an empty toy ensemble"
        ));
    }
    toys.get(one_based_index - 1).ok_or_else(|| {
        format!(
            "pick_toy_1based: toy #{one_based_index} out of bounds (ensemble has {} toys, valid 1-based indices 1..={})",
            toys.len(),
            toys.len()
        )
    })
}

pub(crate) fn parse_f64_vec(
    obj: &Map<String, Value>,
    key: &str,
    ctx: &str,
) -> Result<Vec<f64>, String> {
    let arr = obj
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{ctx}: missing or invalid array '{key}'"))?;
    arr.iter()
        .map(|v| {
            v.as_f64()
                .ok_or_else(|| format!("{ctx}: expected finite number in '{key}'"))
        })
        .collect()
}

#[cfg(test)]
mod rev03_reentrancy_tests {
    use super::*;
    use crate::datacard::parse;

    /// Regression test for `REV-03`: calling `ToyGeneratorState::metric(model)` directly inside a
    /// `par_iter` on a 2-thread rayon pool 10,000 times must NEVER deadlock via nested `OnceLock`
    /// re-entrancy when `Metric::from_model` runs its own parallel Hessian pass.
    #[test]
    fn toy_generator_state_metric_reentrant_par_iter_never_deadlocks() {
        let card = "\
imax 2
jmax 1
kmax 2
bin          sr     cr
observation  215    400
bin          sr     sr     cr     cr
process      sig    bkg    sig    bkg
process      0      1      0      1
rate         20.0   100.0  0.0    400.0
bnorm lnN    -      1.25   -      -
xtrap lnN    -      1.10   -      1.02
";
        let dc = parse("rev03_metric.txt", card).expect("valid card");
        let model = Model::new(&dc, None).expect("valid model");
        let base_state =
            ToyGeneratorState::prepare(&model, &[(model.poi.clone(), 0.0)], ToyMode::Frequentist)
                .expect("prepare");

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .expect("2-thread rayon pool");
        let (tx, rx) = std::sync::mpsc::channel::<usize>();
        let m_clone = model.clone();
        std::thread::spawn(move || {
            let count = pool.install(|| {
                // Exercise fresh uninitialized OnceLock states across 10,000 parallel waves
                // where multiple tasks race on `state.metric(&m_clone)` inside a 2-thread pool.
                let mut total = 0usize;
                for wave in 0..500usize {
                    let state = base_state.with_proposal(
                        base_state.base_params().to_vec(),
                        base_state.expected_counts().to_vec(),
                        base_state.bb_x_hat().to_vec(),
                    );
                    let hits: usize = (0..20usize)
                        .into_par_iter()
                        .map(|_| usize::from(state.metric(&m_clone).is_some()))
                        .sum();
                    assert_eq!(hits, 20, "wave {wave} metric init");
                    total += hits;
                }
                total
            });
            let _ = tx.send(count);
        });
        let total = rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("REV-03 deadlock: ToyGeneratorState::metric hung on 2-thread rayon pool");
        assert_eq!(total, 10_000);
    }
}
