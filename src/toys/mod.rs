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

use std::path::Path;

use rayon::prelude::*;
use serde_json::{json, Map, Value};

use crate::fit::Rng;
use crate::model::Model;

pub use feldman_cousins::{
    feldman_cousins_1d, feldman_cousins_2d, feldman_cousins_point, FcPointResult,
    FeldmanCousinsOptions, FeldmanCousinsResult,
};
pub use hybrid_new::{
    eval_hypo_test, generate_batch_script, hybrid_new_limit, hybrid_new_significance,
    is_converged, limit_accuracy, limit_from_grid, load_grid, merge_grids, save_grid, BatchBackend,
    BatchBundle, BatchConfig, HybridNewGrid, HybridNewOptions, HybridNewResult, HybridRule,
    HybridSignificanceResult, HypoTestPoint,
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
pub const TOYS_FORMAT: &str = "combine_fit_toys_v1";

/// Nuisance-parameter treatment during Monte Carlo pseudo-experiment generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

/// Precomputed generating state for an ensemble of toys at fixed POI value(s).
#[derive(Debug, Clone)]
pub(crate) struct ToyGeneratorState {
    mode: ToyMode,
    /// Conditional MLE parameter vector (`Frequentist`) or nominal parameter vector (`PriorPredictive`/`NoSystematics`).
    base_params: Vec<f64>,
    /// Precomputed expected bin counts for `Frequentist` and `NoSystematics`.
    expected_counts: Vec<f64>,
    /// Parameter indices held fixed as POIs (never overwritten by prior sampling).
    fixed_poi_indices: Vec<usize>,
    /// Primary signal strength recorded in `ToyDataset::signal_strength`.
    signal_strength: f64,
}

impl ToyGeneratorState {
    /// Prepare the generating state once before throwing `n_toys` parallel pseudo-experiments.
    pub(crate) fn prepare(
        model: &Model,
        poi_vals: &[(String, f64)],
        mode: ToyMode,
    ) -> Result<Self, String> {
        let mut fixed_poi_indices = Vec::with_capacity(poi_vals.len());
        for (name, val) in poi_vals {
            if !val.is_finite() {
                return Err(format!("generate_toys: POI '{name}' value {val} is not finite"));
            }
            let idx = model
                .names
                .iter()
                .position(|n| n == name)
                .ok_or_else(|| format!("generate_toys: unknown POI '{name}'"))?;
            fixed_poi_indices.push(idx);
        }

        let primary_poi = model.primary_poi();
        let signal_strength = poi_vals
            .iter()
            .find(|(n, _)| n == &model.names[primary_poi])
            .or_else(|| poi_vals.first())
            .map(|(_, v)| *v)
            .unwrap_or(model.initial[primary_poi]);

        match mode {
            ToyMode::Frequentist => {
                let mut start = model.nominal(signal_strength);
                for (&idx, (_, val)) in fixed_poi_indices.iter().zip(poi_vals) {
                    start[idx] = *val;
                }
                let (_, cond_point) =
                    test_stats::fast_minimize_best(model, poi_vals, Some(&start))?;
                let (expected_counts, _) = model.expected(&cond_point);
                Ok(ToyGeneratorState {
                    mode,
                    base_params: cond_point,
                    expected_counts,
                    fixed_poi_indices,
                    signal_strength,
                })
            }
            ToyMode::PriorPredictive => {
                let mut base_params = model.nominal(signal_strength);
                for (&idx, (_, val)) in fixed_poi_indices.iter().zip(poi_vals) {
                    base_params[idx] = *val;
                }
                Ok(ToyGeneratorState {
                    mode,
                    base_params,
                    expected_counts: Vec::new(),
                    fixed_poi_indices,
                    signal_strength,
                })
            }
            ToyMode::NoSystematics => {
                let mut base_params = model.nominal(signal_strength);
                for (&idx, (_, val)) in fixed_poi_indices.iter().zip(poi_vals) {
                    base_params[idx] = *val;
                }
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
                Ok(ToyGeneratorState {
                    mode,
                    base_params,
                    expected_counts,
                    fixed_poi_indices,
                    signal_strength,
                })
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
                let (gobs, bb_gobs) = model.sample_gobs_for_toy(&self.base_params, &mut rng);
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

/// Generate `n_toys` pseudo-experiments at signal strength `r` under `mode` in parallel with `rayon`.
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
    generate_toys_at_pois(model, n_toys, &[(poi_name, r)], mode, seed)
}

/// Generate `n_toys` pseudo-experiments at arbitrary multi-POI coordinates `poi_vals` in parallel.
pub fn generate_toys_at_pois(
    model: &Model,
    n_toys: usize,
    poi_vals: &[(String, f64)],
    mode: ToyMode,
    seed: u64,
) -> Result<Vec<ToyDataset>, String> {
    let state = ToyGeneratorState::prepare(model, poi_vals, mode)?;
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

/// Save a slice of toy datasets to `path` as pretty-printed JSON (`combine_fit_toys_v1`).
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
            if fmt != TOYS_FORMAT {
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
