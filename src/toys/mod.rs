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

mod crn;
mod distributions;
pub mod feldman_cousins;
mod generator;
pub mod hybrid_new;
pub mod lee;
mod root_file;
pub mod test_stats;

use std::path::Path;

use rayon::prelude::*;
use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::model::{DataOverlay, Model};

use crn::CommonNumbers;
use generator::Streams;

pub(crate) use crn::sobol_u32;
pub use crn::CrnSequence;
pub(crate) use distributions::bifur_gauss_cdf;
pub(crate) use generator::ToyGeneratorState;
use root_file::has_root_format;
pub use root_file::load_toys_from_root;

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
    chi2_to_one_sided_upcrossings, count_upcrossings, global_significance, lee_from_observed_scan,
    lee_from_toy_scans, LeeInput, LeeResult,
};
pub use test_stats::{
    combine_half_scale, evaluate_best_fit_poi, evaluate_test_stat, evaluate_test_stat_multi_poi,
    TailDirection, TestStatKind,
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

    /// The data of this toy, for the model they were drawn from.
    pub fn into_overlay(self) -> DataOverlay {
        DataOverlay {
            n_obs: self.n_obs,
            gobs: self.gobs,
            bb_gobs: self.bb_gobs,
        }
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
        let ctx = "toy dataset";
        Ok(ToyDataset {
            seed: json_field(obj, "seed", ctx, Value::as_u64)?,
            index: json_field(obj, "index", ctx, Value::as_u64)? as usize,
            signal_strength: json_field(obj, "signal_strength", ctx, Value::as_f64)?,
            n_obs: parse_f64_vec(obj, "n_obs", ctx)?,
            gobs: parse_f64_vec(obj, "gobs", ctx)?,
            bb_gobs: parse_f64_vec(obj, "bb_gobs", ctx)?,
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
    let at_r = [(model.names[model.primary_poi()].clone(), r)];
    generate_toys_at_pois_with_policy(
        model,
        n_toys,
        &at_r,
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
    let tag = hash_pois(poi_vals, mode_hash(mode));
    let streams = Streams::Independent { seed };
    Ok((0..n_toys)
        .into_par_iter()
        .map(|i| state.toy(model, &streams, tag, i))
        .collect())
}

/// Generate `n_toys` Common-Random-Number (CRN) pseudo-experiments at signal strength `r`
/// in parallel with `rayon` (`REV-NUM-15`, with [`OtherPoisPolicy::FixAllPois`]).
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
    let at_r = [(model.names[model.primary_poi()].clone(), r)];
    let other_pois = OtherPoisPolicy::FixAllPois;
    let state = ToyGeneratorState::prepare_with_policy(model, &at_r, mode, other_pois)?;
    let streams = Streams::Common(CommonNumbers::new(model, seed, sequence));
    Ok((0..n_toys)
        .into_par_iter()
        .map(|i| state.toy(model, &streams, 0, i))
        .collect())
}

/// The start of [`hash_pois`] for the toys of `generate_toys`.
fn mode_hash(mode: ToyMode) -> u64 {
    match mode {
        ToyMode::Frequentist => 0x1111_2222_3333_4444,
        ToyMode::PriorPredictive => 0x5555_6666_7777_8888,
        ToyMode::NoSystematics => 0x9999_AAAA_BBBB_CCCC,
    }
}

/// The stream of the toys at `poi_vals`: a hash of the names and values, from `start`.
fn hash_pois(poi_vals: &[(String, f64)], start: u64) -> u64 {
    const PRIME: u64 = 0x1000_0000_01B3;
    poi_vals.iter().fold(start, |hash, (name, val)| {
        let with_name = |hash: u64, byte: u8| hash.wrapping_mul(PRIME).wrapping_add(byte.into());
        let bits = if *val == 0.0 { 0 } else { val.to_bits() };
        name.bytes().fold(hash, with_name).wrapping_mul(PRIME) ^ bits
    })
}

/// Save a slice of toy datasets to `path` as pretty-printed JSON (`hep_combine_toys_v1`).
pub fn save_toys(toys: &[ToyDataset], path: &Path) -> Result<(), String> {
    let payload = json!({
        "format": TOYS_FORMAT,
        "n_toys": toys.len(),
        "toys": toys.iter().map(ToyDataset::to_json).collect::<Vec<Value>>(),
    });
    write_json(&payload, path, "save_toys")
}

/// Write `value` to `path`, and create its folder; `ctx` names the caller in errors.
fn write_json(value: &Value, path: &Path, ctx: &str) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|e| format!("{ctx}: JSON serialization failed: {e}"))?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("{ctx}: cannot create {}: {e}", parent.display()))?;
    }
    std::fs::write(path, text).map_err(|e| format!("{ctx}: cannot write {}: {e}", path.display()))
}

/// The JSON in file `path`; `ctx` names the caller in errors.
fn read_json(path: &Path, ctx: &str) -> Result<Value, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("{ctx}: cannot read {}: {e}", path.display()))?;
    serde_json::from_str(&text)
        .map_err(|e| format!("{ctx}: invalid JSON in {}: {e}", path.display()))
}

/// Load toy datasets from a JSON file written by [`save_toys`] (or a bare JSON array of toys).
pub fn load_toys(path: &Path) -> Result<Vec<ToyDataset>, String> {
    let value = read_json(path, "load_toys")?;
    let toys = match &value {
        Value::Array(toys) => toys,
        Value::Object(obj) => {
            if let Some(format) = obj.get("format").and_then(Value::as_str) {
                if format != TOYS_FORMAT && format != LEGACY_TOYS_FORMAT {
                    return Err(format!(
                        "load_toys: unsupported format '{format}' (expected '{TOYS_FORMAT}')"
                    ));
                }
            }
            obj.get("toys")
                .and_then(Value::as_array)
                .ok_or_else(|| "load_toys: missing 'toys' array".to_string())?
        }
        _ => return Err("load_toys: expected JSON object or array".into()),
    };
    toys.iter().map(ToyDataset::from_json).collect()
}

/// Load toy datasets for `model` from EITHER a JSON `.toys.json` file OR a ROOT `.root` file
/// (reading Combine `toys/toy_N` / hep-combine ROOT `toys/toy_N` first, with automatic fallback
/// to a companion `<file>.toys.json` sidecar if the ROOT file's `toys/` directory is empty).
pub fn load_toys_for_model(path: &Path, model: &Model) -> Result<Vec<ToyDataset>, String> {
    if !has_root_format(path) {
        return load_toys(path);
    }
    let companion = Path::new(&format!("{}.toys.json", path.display())).to_path_buf();
    let from_root = path.is_file().then(|| load_toys_from_root(path, model));
    match from_root {
        Some(Ok(toys)) if !toys.is_empty() => Ok(toys),
        _ if companion.is_file() => load_toys(&companion),
        Some(Err(e)) => Err(e),
        Some(Ok(_)) => Err(format!(
            "load_toys_for_model: {} contains no toys",
            path.display()
        )),
        None => load_toys(path),
    }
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

/// The results for all toys, or the error of the first one that has one. `collect` alone returns that of any toy,
/// depending on the threads.
fn in_order<T: Send>(
    results: impl ParallelIterator<Item = Result<T, String>>,
) -> Result<Vec<T>, String> {
    let results: Vec<Result<T, String>> = results.collect();
    results.into_iter().collect()
}

/// Field `key` of a JSON object as `read` understands it; `ctx` names the object in errors.
fn json_field<'a, T>(
    obj: &'a Map<String, Value>,
    key: &str,
    ctx: &str,
    read: impl FnOnce(&'a Value) -> Option<T>,
) -> Result<T, String> {
    obj.get(key)
        .and_then(read)
        .ok_or_else(|| format!("{ctx}: missing or invalid '{key}'"))
}

/// The numbers in field `key` of a JSON object.
fn parse_f64_vec(obj: &Map<String, Value>, key: &str, ctx: &str) -> Result<Vec<f64>, String> {
    let values = obj
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{ctx}: missing or invalid array '{key}'"))?;
    let numbers: Option<Vec<f64>> = values.iter().map(Value::as_f64).collect();
    numbers.ok_or_else(|| format!("{ctx}: expected finite number in '{key}'"))
}
