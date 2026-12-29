//! Channel masking helpers and `RooParametricHist`-grade per-bin transfer factors / ABCD (`G2.08`).
//!
//! Provides:
//! 1. **Channel masking (`--channel-masks` / `mask_<ch>`)**: [`apply_channel_masks`],
//!    [`parse_channel_masks`], [`masked_channels`], [`masked_bin_count`].
//! 2. **Per-bin CR $\to$ SR transfer factors**: [`TransferRegionSpec`] + [`apply_transfer_factors`],
//!    binding per-bin floating background yields `bin_k` in a base region to target region(s) via
//!    arbitrary differentiable transfer factors $N_{\text{target},k} = T_k(\vec\theta)\cdot N_{\text{base},k}$.
//! 3. **Per-bin 4-region ABCD**: [`AbcdSpec`] + [`apply_abcd`] / [`build_abcd_model`], binding
//!    3 control regions directly to a signal region via
//!    $N_{\text{SR},k} = (N_{\text{cr1},k} \cdot N_{\text{cr2},k} / N_{\text{cr\_denom},k}) \cdot \kappa_k(\vec\theta)$
//!    (supporting both $D = B C / A \cdot \kappa$ and $A = B C / D \cdot \kappa$ conventions!).
//!
//! Unlike Combine's `RooParametricHist`:
//! - Requires zero PyROOT/C++ workspace boilerplate (loadable from TOML/JSON or built directly in Rust)
//! - Uses exact reverse-mode analytic gradients via [`YieldScale::Expr`](crate::model::YieldScale::Expr)
//! - Enforces a strictly positive floor (`min_yield`, default `1e-6`) and unbounded upper tails by default,
//!   eliminating Combine's `0/0` NaN bugs and `2 * obs` tail-truncation bias
//! - Fully compatible with `lnN`, `param`, `shape`, and `autoMCStats` in the exact same channel (no segfaults!)

use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde_json::Value;

use crate::fit::{fit, FitResult};
use crate::model::{Constraint, Model, TemplateMode, YieldScale};
use crate::physics_model::{
    compile_named_expr, ensure_parameter, expr_to_yield_scale, parse_f64_or_inf, toml_to_json,
};

// ===========================================================================
// 1. Channel Masking Helpers
// ===========================================================================

/// Apply channel masks to `model`, returning the total number of expanded bins updated.
///
/// Each entry `(name, masked)` accepts:
/// - Exact datacard channel name (`"SR"`) or expanded bin name (`"SR__b1"`)
/// - Combine's `mask_<channel>` naming (`"mask_SR"`)
/// - Shell-style glob patterns (`"CR_*"`, `"mask_CR_*"`)
///
/// Masked bins skip their observed-data Poisson NLL/gradient terms while keeping auxiliary
/// nuisance constraints and expected yields active (`--channel-masks` semantics).
/// Returns an error if any requested channel mask matches zero bins in `model`.
pub fn apply_channel_masks(model: &mut Model, masks: &[(String, bool)]) -> Result<usize, String> {
    let mut touched_total = 0usize;
    for (raw_name, masked) in masks {
        let name = raw_name.trim();
        if name.is_empty() {
            return Err("channel mask name must not be empty".into());
        }
        // Try literal match first (in case a channel is literally named `mask_...`), then strip `mask_` prefix
        let mut matched_bins: Vec<usize> = match_channel_bins(model, name);
        if matched_bins.is_empty() {
            if let Some(stripped) = name.strip_prefix("mask_") {
                matched_bins = match_channel_bins(model, stripped);
            }
        }
        if matched_bins.is_empty() {
            return Err(format!(
                "channel mask '{raw_name}' matched no channel or bin in model (available channels: {})",
                unique_channels(model).join(", ")
            ));
        }
        for b in matched_bins {
            model.channel_mask[b] = *masked;
            touched_total += 1;
        }
    }
    Ok(touched_total)
}

fn match_channel_bins(model: &Model, pattern: &str) -> Vec<usize> {
    let is_glob = pattern.contains('*') || pattern.contains('?') || pattern.contains('[');
    let mut out = Vec::new();
    for j in 0..model.bins.len() {
        let hit = if is_glob {
            crate::datacard::matches(pattern, &model.channel_of[j])
                || crate::datacard::matches(pattern, &model.bins[j])
        } else {
            model.channel_of[j] == pattern || model.bins[j] == pattern
        };
        if hit {
            out.push(j);
        }
    }
    out
}

fn unique_channels(model: &Model) -> Vec<String> {
    let mut out = Vec::new();
    for ch in &model.channel_of {
        if !out.contains(ch) {
            out.push(ch.clone());
        }
    }
    out
}

/// Parse a comma-separated channel-mask specification string into `(channel, masked)` pairs.
///
/// Accepts both Combine `--setParameters` style (`"mask_SR=1,mask_CR=0"`) and shorthand
/// (`"SR,CR2"` which defaults to `masked = true`).
pub fn parse_channel_masks(spec: &str) -> Result<Vec<(String, bool)>, String> {
    let mut out = Vec::new();
    for token in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if let Some((lhs, rhs)) = token.split_once('=') {
            let name = lhs.trim();
            let val_s = rhs.trim().to_ascii_lowercase();
            let masked = match val_s.as_str() {
                "1" | "true" | "yes" | "on" => true,
                "0" | "false" | "no" | "off" => false,
                _ => {
                    let v: f64 = val_s.parse().map_err(|_| {
                        format!("channel mask '{token}': expected 0/1/true/false after '='")
                    })?;
                    v != 0.0
                }
            };
            out.push((name.to_string(), masked));
        } else {
            out.push((token.to_string(), true));
        }
    }
    Ok(out)
}

/// Return the unique datacard channel names that currently have all of their bins masked.
pub fn masked_channels(model: &Model) -> Vec<String> {
    let mut out = Vec::new();
    for ch in unique_channels(model) {
        if model.is_channel_masked(&ch) {
            out.push(ch);
        }
    }
    out
}

/// Return the number of expanded bins currently masked in `model`.
pub fn masked_bin_count(model: &Model) -> usize {
    model.channel_mask.iter().filter(|&&m| m).count()
}

// ===========================================================================
// 2. Shared Transfer-Factor Types & Spec Loaders
// ===========================================================================

/// Identifies the ordered bins of a region (either a single multi-bin channel or an explicit
/// ordered list of channel/bin names).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegionTarget {
    /// A single channel name (whose expanded bins `ch__b1, ch__b2, ...` or single bin `ch` are used in order).
    Channel(String),
    /// An explicit ordered list of 1-bin channel or expanded bin names.
    Bins(Vec<String>),
}

impl RegionTarget {
    /// Construct from a single channel name.
    pub fn channel(name: impl Into<String>) -> Self {
        RegionTarget::Channel(name.into())
    }

    /// Construct from an ordered list of bin/channel names.
    pub fn bins<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        RegionTarget::Bins(names.into_iter().map(Into::into).collect())
    }

    /// Resolve the ordered `(bin_index, cell_index)` pairs in `model` for `process`.
    ///
    /// When `RegionTarget::Bins` names a multi-bin channel, expands all bins of that channel in
    /// order (matching `RegionTarget::Channel`, `VAL-18`) and rejects duplicate bin resolutions
    /// (`VAL-08`).
    fn resolve_cells(&self, model: &Model, process: &str) -> Result<Vec<(usize, usize)>, String> {
        let bin_indices: Vec<usize> = match self {
            RegionTarget::Channel(ch) => (0..model.bins.len())
                .filter(|&j| model.channel_of[j] == *ch || model.bins[j] == *ch)
                .collect(),
            RegionTarget::Bins(list) => {
                let mut out = Vec::with_capacity(list.len());
                let mut seen_bins: HashSet<usize> = HashSet::new();
                for name in list {
                    let matched: Vec<usize> = (0..model.bins.len())
                        .filter(|&j| model.bins[j] == *name || model.channel_of[j] == *name)
                        .collect();
                    if matched.is_empty() {
                        return Err(format!(
                            "transfer/ABCD: region bin '{name}' not found in model"
                        ));
                    }
                    for pos in matched {
                        if !seen_bins.insert(pos) {
                            return Err(format!(
                                "transfer/ABCD: duplicate bin '{}' in region {:?} (entry '{name}')",
                                model.bins[pos], self
                            ));
                        }
                        out.push(pos);
                    }
                }
                out
            }
        };
        if bin_indices.is_empty() {
            return Err(format!(
                "transfer/ABCD: region {:?} matched zero bins in model",
                self
            ));
        }
        let mut cells = Vec::with_capacity(bin_indices.len());
        for b in bin_indices {
            let cell = (0..model.cells.len())
                .find(|&c| model.cell_bin[c] == b && model.cells[c].1 == process)
                .ok_or_else(|| {
                    format!(
                        "transfer/ABCD: process '{process}' not found in bin '{}'",
                        model.bins[b]
                    )
                })?;
            cells.push((b, cell));
        }
        Ok(cells)
    }
}

/// Optional extra parameter (constrained nuisance or unconstrained floating parameter)
/// referenced by transfer-factor or non-closure formulas.
#[derive(Debug, Clone, PartialEq)]
pub struct TransferParamSpec {
    pub name: String,
    pub initial: f64,
    pub bounds: (f64, f64),
    /// Optional Gaussian constraint `(mean, sigma_down, sigma_up)` (e.g. `Some((0.0, 1.0, 1.0))` for `param 0 1`).
    pub constraint: Option<(f64, f64, f64)>,
}

impl TransferParamSpec {
    /// Create an unconstrained floating transfer parameter.
    pub fn unconstrained(name: impl Into<String>, initial: f64, bounds: (f64, f64)) -> Self {
        Self {
            name: name.into(),
            initial,
            bounds,
            constraint: None,
        }
    }

    /// Create a symmetric Gaussian-constrained nuisance parameter (`param mean sigma`).
    pub fn gaussian(name: impl Into<String>, mean: f64, sigma: f64) -> Self {
        Self {
            name: name.into(),
            initial: mean,
            bounds: (f64::NEG_INFINITY, f64::INFINITY),
            constraint: Some((mean, sigma, sigma)),
        }
    }
}

/// Target region bound to a base region via per-bin multiplicative transfer factors:
/// $N_{\text{target}, k} = T_k(\vec\theta) \cdot N_{\text{base}, k}$.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransferTargetSpec {
    pub region: RegionTarget,
    /// Optional override for the background process name in this target region (defaults to `TransferRegionSpec::process`).
    pub process: Option<String>,
    /// Transfer-factor formula(s) $T_k(\vec\theta)$: either a single expression broadcast to all bins
    /// or one expression per bin (`len == n_bins`).
    pub transfer_exprs: Vec<String>,
}

/// Specification for a per-bin CR $\to$ SR (or SR $\to$ CR) `RooParametricHist`-grade transfer model.
#[derive(Debug, Clone, PartialEq)]
pub struct TransferRegionSpec {
    /// Background process name in the base region (and default process name in target regions).
    pub process: String,
    /// Base region whose per-bin background yields become freely floating parameters `bin_k`.
    pub base_region: RegionTarget,
    /// One or more target regions linked to `base_region` via $N_{\text{target},k} = T_k(\vec\theta) \cdot N_{\text{base},k}$.
    pub targets: Vec<TransferTargetSpec>,
    /// Prefix for created floating per-bin yield parameters (default `"tf"`).
    pub param_prefix: String,
    /// Optional extra transfer-factor parameters / Gaussian nuisances referenced by `transfer_exprs`.
    pub extra_params: Vec<TransferParamSpec>,
    /// Strictly positive lower floor for floating per-bin yields (default `1e-6`).
    pub min_yield: f64,
    /// Optional upper bound multiplier relative to observed/nominal count (`None` = unbounded above).
    pub max_yield_factor: Option<f64>,
}

impl TransferRegionSpec {
    /// Convenience constructor for a 2-region CR $\to$ SR transfer model with a single shared or
    /// per-bin transfer-factor expression list.
    pub fn simple(
        process: impl Into<String>,
        base_region: RegionTarget,
        target_region: RegionTarget,
        transfer_exprs: Vec<String>,
    ) -> Self {
        Self {
            process: process.into(),
            base_region,
            targets: vec![TransferTargetSpec {
                region: target_region,
                process: None,
                transfer_exprs,
            }],
            param_prefix: "tf".into(),
            extra_params: Vec::new(),
            min_yield: 1e-6,
            max_yield_factor: None,
        }
    }

    /// Parse a `TransferRegionSpec` from TOML text.
    pub fn from_toml(text: &str) -> Result<Self, String> {
        let tbl: toml::Table = text
            .parse()
            .map_err(|e| format!("failed to parse TransferRegionSpec TOML: {e}"))?;
        let json = toml_to_json(&toml::Value::Table(tbl))?;
        Self::from_json_value(&json)
    }

    /// Parse a `TransferRegionSpec` from JSON text.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let json: Value = serde_json::from_str(text)
            .map_err(|e| format!("failed to parse TransferRegionSpec JSON: {e}"))?;
        Self::from_json_value(&json)
    }

    /// Load a `TransferRegionSpec` from a `.toml` or `.json` file.
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
            || text.trim_start().starts_with('{')
        {
            Self::from_json(&text)
        } else {
            Self::from_toml(&text)
        }
    }

    fn from_json_value(root: &Value) -> Result<Self, String> {
        let obj = root
            .as_object()
            .ok_or_else(|| "TransferRegionSpec must be a TOML table / JSON object".to_string())?;
        let process = obj
            .get("process")
            .and_then(Value::as_str)
            .ok_or_else(|| "TransferRegionSpec: missing string 'process'".to_string())?
            .to_string();
        let base_region = parse_region_target(
            obj.get("base_region")
                .or_else(|| obj.get("cr"))
                .or_else(|| obj.get("control_region"))
                .ok_or_else(|| "TransferRegionSpec: missing 'base_region' / 'cr'".to_string())?,
            "base_region",
        )?;
        let param_prefix = obj
            .get("param_prefix")
            .and_then(Value::as_str)
            .unwrap_or("tf")
            .to_string();
        let min_yield = obj.get("min_yield").and_then(Value::as_f64).unwrap_or(1e-6);
        let max_yield_factor = obj.get("max_yield_factor").and_then(Value::as_f64);
        let extra_params = parse_extra_params(obj)?;

        let mut targets = Vec::new();
        if let Some(arr) = obj
            .get("target")
            .or_else(|| obj.get("targets"))
            .and_then(Value::as_array)
        {
            for (idx, tv) in arr.iter().enumerate() {
                let t = tv.as_object().ok_or_else(|| {
                    format!("TransferRegionSpec: target[{idx}] must be an object")
                })?;
                let region = parse_region_target(
                    t.get("region").or_else(|| t.get("sr")).ok_or_else(|| {
                        format!("TransferRegionSpec: target[{idx}] missing 'region'")
                    })?,
                    &format!("target[{idx}].region"),
                )?;
                let proc_override = t.get("process").and_then(Value::as_str).map(str::to_string);
                let transfer_exprs = parse_expr_vec(
                    t.get("transfer_exprs")
                        .or_else(|| t.get("transfer_expr"))
                        .or_else(|| t.get("tf"))
                        .ok_or_else(|| {
                            format!(
                                "TransferRegionSpec: target[{idx}] missing 'transfer_exprs' / 'tf'"
                            )
                        })?,
                    &format!("target[{idx}].transfer_exprs"),
                )?;
                targets.push(TransferTargetSpec {
                    region,
                    process: proc_override,
                    transfer_exprs,
                });
            }
        } else if let Some(sr_v) = obj.get("target_region").or_else(|| obj.get("sr")) {
            let region = parse_region_target(sr_v, "sr")?;
            let transfer_exprs = parse_expr_vec(
                obj.get("transfer_exprs")
                    .or_else(|| obj.get("transfer_expr"))
                    .or_else(|| obj.get("tf"))
                    .ok_or_else(|| {
                        "TransferRegionSpec: missing 'transfer_exprs' / 'tf'".to_string()
                    })?,
                "transfer_exprs",
            )?;
            targets.push(TransferTargetSpec {
                region,
                process: None,
                transfer_exprs,
            });
        } else {
            return Err(
                "TransferRegionSpec: requires 'targets' array or 'sr'/'target_region'".into(),
            );
        }

        Ok(Self {
            process,
            base_region,
            targets,
            param_prefix,
            extra_params,
            min_yield,
            max_yield_factor,
        })
    }
}

/// Specification for a 4-region per-bin ABCD data-driven background model:
/// $$N_{\text{SR}, k} = \frac{N_{\text{cr1}, k} \cdot N_{\text{cr2}, k}}{N_{\text{cr\_denom}, k}} \cdot \kappa_k(\vec\theta).$$
///
/// Supports both standard HEP naming conventions:
/// - `D = B * C / A * kappa`: `sr = "D"`, `cr_num1 = "B"`, `cr_num2 = "C"`, `cr_denom = "A"`
/// - `A = B * C / D * kappa` (Combine `RooParametricHist` tutorial): `sr = "A"`, `cr_num1 = "B"`, `cr_num2 = "C"`, `cr_denom = "D"`
#[derive(Debug, Clone, PartialEq)]
pub struct AbcdSpec {
    /// Background process name across all 4 regions.
    pub process: String,
    /// Predicted signal region (e.g. `D` or `A`).
    pub sr: RegionTarget,
    /// First numerator control region (e.g. `B`).
    pub cr_num1: RegionTarget,
    /// Second numerator control region (e.g. `C`).
    pub cr_num2: RegionTarget,
    /// Denominator control region (e.g. `A` or `D`).
    pub cr_denom: RegionTarget,
    /// Prefix for created floating per-bin yield parameters (default `"abcd"`).
    pub param_prefix: String,
    /// Optional non-closure / transfer-factor modifier expressions $\kappa_k(\vec\theta)$:
    /// empty (default `1.0`), length 1 (broadcast), or length `n_bins` (per bin).
    pub kappa_exprs: Vec<String>,
    /// Optional extra parameters / Gaussian nuisances referenced by `kappa_exprs`.
    pub extra_params: Vec<TransferParamSpec>,
    /// Strictly positive lower floor on floating CR yields (default `1e-6`, eliminating `0/0` NaNs!).
    pub min_yield: f64,
    /// Optional upper bound multiplier relative to observed/nominal counts (`None` = unbounded above).
    pub max_yield_factor: Option<f64>,
}

impl AbcdSpec {
    /// Classic `D = B * C / A` ABCD constructor (D is SR; A, B, C are CRs).
    pub fn d_from_abc(
        process: impl Into<String>,
        region_a: RegionTarget,
        region_b: RegionTarget,
        region_c: RegionTarget,
        region_d: RegionTarget,
    ) -> Self {
        Self {
            process: process.into(),
            sr: region_d,
            cr_num1: region_b,
            cr_num2: region_c,
            cr_denom: region_a,
            param_prefix: "abcd".into(),
            kappa_exprs: Vec::new(),
            extra_params: Vec::new(),
            min_yield: 1e-6,
            max_yield_factor: None,
        }
    }

    /// Combine tutorial `A = B * C / D` ABCD constructor (A is SR; B, C, D are CRs).
    pub fn a_from_bcd(
        process: impl Into<String>,
        region_a: RegionTarget,
        region_b: RegionTarget,
        region_c: RegionTarget,
        region_d: RegionTarget,
    ) -> Self {
        Self {
            process: process.into(),
            sr: region_a,
            cr_num1: region_b,
            cr_num2: region_c,
            cr_denom: region_d,
            param_prefix: "abcd".into(),
            kappa_exprs: Vec::new(),
            extra_params: Vec::new(),
            min_yield: 1e-6,
            max_yield_factor: None,
        }
    }

    /// Parse an `AbcdSpec` from TOML text.
    pub fn from_toml(text: &str) -> Result<Self, String> {
        let tbl: toml::Table = text
            .parse()
            .map_err(|e| format!("failed to parse AbcdSpec TOML: {e}"))?;
        let json = toml_to_json(&toml::Value::Table(tbl))?;
        Self::from_json_value(&json)
    }

    /// Parse an `AbcdSpec` from JSON text.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let json: Value = serde_json::from_str(text)
            .map_err(|e| format!("failed to parse AbcdSpec JSON: {e}"))?;
        Self::from_json_value(&json)
    }

    /// Load an `AbcdSpec` from a `.toml` or `.json` file.
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
            || text.trim_start().starts_with('{')
        {
            Self::from_json(&text)
        } else {
            Self::from_toml(&text)
        }
    }

    fn from_json_value(root: &Value) -> Result<Self, String> {
        let obj = root
            .as_object()
            .ok_or_else(|| "AbcdSpec must be a TOML table / JSON object".to_string())?;
        let process = obj
            .get("process")
            .and_then(Value::as_str)
            .ok_or_else(|| "AbcdSpec: missing string 'process'".to_string())?
            .to_string();

        let (sr, cr_num1, cr_num2, cr_denom) = if obj.contains_key("sr") {
            let sr = parse_region_target(obj.get("sr").unwrap(), "sr")?;
            let cr_num1 = parse_region_target(
                obj.get("cr_num1")
                    .or_else(|| obj.get("cr_b"))
                    .or_else(|| obj.get("region_b"))
                    .ok_or_else(|| "AbcdSpec: missing 'cr_num1' / 'region_b'".to_string())?,
                "cr_num1",
            )?;
            let cr_num2 = parse_region_target(
                obj.get("cr_num2")
                    .or_else(|| obj.get("cr_c"))
                    .or_else(|| obj.get("region_c"))
                    .ok_or_else(|| "AbcdSpec: missing 'cr_num2' / 'region_c'".to_string())?,
                "cr_num2",
            )?;
            let cr_denom = parse_region_target(
                obj.get("cr_denom")
                    .or_else(|| obj.get("cr_a"))
                    .or_else(|| obj.get("cr_d"))
                    .ok_or_else(|| "AbcdSpec: missing 'cr_denom'".to_string())?,
                "cr_denom",
            )?;
            (sr, cr_num1, cr_num2, cr_denom)
        } else {
            // Shorthand `{region_a, region_b, region_c, region_d, sr_region = "D"|"A"}`
            let a = parse_region_target(
                obj.get("region_a")
                    .or_else(|| obj.get("a"))
                    .ok_or_else(|| "AbcdSpec: missing 'sr' or 'region_a'".to_string())?,
                "region_a",
            )?;
            let b = parse_region_target(
                obj.get("region_b")
                    .or_else(|| obj.get("b"))
                    .ok_or_else(|| "AbcdSpec: missing 'region_b'".to_string())?,
                "region_b",
            )?;
            let c = parse_region_target(
                obj.get("region_c")
                    .or_else(|| obj.get("c"))
                    .ok_or_else(|| "AbcdSpec: missing 'region_c'".to_string())?,
                "region_c",
            )?;
            let d = parse_region_target(
                obj.get("region_d")
                    .or_else(|| obj.get("d"))
                    .ok_or_else(|| "AbcdSpec: missing 'region_d'".to_string())?,
                "region_d",
            )?;
            let sr_label = match obj.get("sr_region") {
                None => "D",
                Some(v) => v.as_str().ok_or_else(|| {
                    "AbcdSpec: 'sr_region' must be a string (\"A\" or \"D\")".to_string()
                })?,
            };
            if sr_label.eq_ignore_ascii_case("A") {
                (a, b, c, d)
            } else if sr_label.eq_ignore_ascii_case("D") {
                (d, b, c, a)
            } else {
                return Err(format!(
                    "AbcdSpec: unsupported sr_region '{sr_label}' (expected \"A\" or \"D\"; use explicit sr/cr_num1/cr_num2/cr_denom fields for other layouts)"
                ));
            }
        };

        let param_prefix = obj
            .get("param_prefix")
            .and_then(Value::as_str)
            .unwrap_or("abcd")
            .to_string();
        let kappa_exprs = match obj.get("kappa_exprs").or_else(|| obj.get("kappa")) {
            Some(v) => parse_expr_vec(v, "kappa_exprs")?,
            None => Vec::new(),
        };
        let extra_params = parse_extra_params(obj)?;
        let min_yield = obj.get("min_yield").and_then(Value::as_f64).unwrap_or(1e-6);
        let max_yield_factor = obj.get("max_yield_factor").and_then(Value::as_f64);

        Ok(Self {
            process,
            sr,
            cr_num1,
            cr_num2,
            cr_denom,
            param_prefix,
            kappa_exprs,
            extra_params,
            min_yield,
            max_yield_factor,
        })
    }
}

/// Summary of the per-bin transfer / ABCD wiring applied to a [`Model`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransferSummary {
    /// Number of bins coupled per region.
    pub n_bins: usize,
    /// Names of newly created per-bin floating background yield parameters.
    pub bin_params: Vec<String>,
    /// Names of extra transfer-factor / non-closure parameters registered.
    pub extra_params: Vec<String>,
    /// Number of target/SR cells bound to differentiable `YieldScale::Expr` formulas.
    pub linked_cells: usize,
    /// Pre-fit diagnostic warnings (e.g. control regions with observed counts at or below fixed backgrounds).
    pub warnings: Vec<String>,
}

/// Post-fit degeneracy and boundary diagnostics for an ABCD fit (`VAL-07`).
#[derive(Debug, Clone, PartialEq)]
pub struct AbcdFitDiagnostics {
    /// Denominator CR parameters (`<prefix>_crd_bin_k`) pinned at the `min_yield` floor.
    pub denom_at_floor: Vec<String>,
    /// Numerator CR parameters (`<prefix>_cr1_bin_k` / `<prefix>_cr2_bin_k`) pinned at the `min_yield` floor.
    pub numerator_at_floor: Vec<String>,
    /// True when any denominator CR parameter hit `min_yield` (genuinely degenerate `B*C/A` pole).
    pub degenerate_denominator: bool,
    /// True when one or more numerator CRs hit `min_yield` while all denominators stayed strictly interior.
    pub empty_numerator_cr: bool,
    /// True when the Hessian at the fit point is indefinite (smallest eigenvalue <= 0) or non-finite.
    pub indefinite_hessian: bool,
    /// Smallest Hessian eigenvalue reported by the fit (`None` if no free parameters).
    pub min_hessian_eigenvalue: Option<f64>,
    /// Actionable diagnostic warnings produced during pre-fit wiring and post-fit inspection.
    pub warnings: Vec<String>,
}

/// Combined result of wiring, fitting, and diagnosing a 4-region ABCD model ([`fit_abcd`]).
#[derive(Debug, Clone)]
pub struct AbcdFitResult {
    /// Wired ABCD [`Model`].
    pub model: Model,
    /// Wiring summary (including pre-fit low-count warnings).
    pub summary: TransferSummary,
    /// Fit result with `converged` updated to `false` on degenerate denominator / indefinite Hessian.
    pub fit: FitResult,
    /// Detailed post-fit degeneracy diagnostics (`VAL-07`).
    pub diagnostics: AbcdFitDiagnostics,
}

// ===========================================================================
// 3. Engine Implementation: CR -> SR Transfer & 4-Region ABCD
// ===========================================================================

/// Normalize a batch of background cells converted to free parametric yields so that at nominal
/// shape systematics (`theta = 0`), `rate[cell] * shape[cell] == 1.0` for EVERY cell with zero
/// multi-bin `TemplateMode::Density` normalization drift (`REV-PHYS-08.1`).
///
/// Also clears `rel_err[cell] = 0.0`, removes and freezes any stale per-process MC-stat
/// (`cell_stats`) entries on converted cells, and recomputes `bb[b]` for affected bins while
/// preserving `autoMCStats` on signal and other MC backgrounds in the same channel (`REV-PHYS-08.2`).
fn prepare_parametric_cells(model: &mut Model, cells: &[usize]) {
    let cell_set: HashSet<usize> = cells.iter().copied().collect();

    // Pass 1: apply ALL placeholder bin fixes across touched templates BEFORE computing any rates.
    let mut old_density_sums: Vec<Option<f64>> = Vec::with_capacity(model.templates.len());
    for t in &mut model.structure_mut().templates {
        let orig_sum = if t.mode == TemplateMode::Density {
            Some(t.h0.iter().sum::<f64>())
        } else {
            None
        };
        let denom_hint = match t.mode {
            TemplateMode::Density => t.h0.iter().sum::<f64>(),
            TemplateMode::Events | TemplateMode::Unnormalized => t.integral,
        };
        let mut modified = false;
        for (pos, &c) in t.cells.iter().enumerate() {
            if !cell_set.contains(&c) {
                continue;
            }
            if t.h0[pos] <= 0.0 {
                // Ensure zero placeholder bin doesn't kill the floating parametric yield
                t.h0[pos] = if denom_hint > 0.0 {
                    denom_hint / t.h0.len() as f64
                } else {
                    1.0
                };
                modified = true;
            }
            t.err[pos] = 0.0;
        }
        if modified && t.integral <= 0.0 {
            t.integral = t.h0.iter().sum();
        }
        old_density_sums.push(if modified { orig_sum } else { None });
    }

    // Preserve nominal yields of any sibling cells sharing a modified Density template that were
    // not themselves converted to parametric yields.
    for (ti, old_sum_opt) in old_density_sums.into_iter().enumerate() {
        if let Some(old_sum) = old_sum_opt {
            let st = model.structure_mut();
            let t = &st.templates[ti];
            let new_sum: f64 = t.h0.iter().sum();
            if old_sum > 0.0 && new_sum > 0.0 && (new_sum - old_sum).abs() > 0.0 {
                let scale = new_sum / old_sum;
                for &c in &t.cells {
                    if !cell_set.contains(&c) {
                        st.rate[c] *= scale;
                    }
                }
            }
        }
    }

    // Pass 2: compute every converted cell's rate from the FINAL template sum/integral.
    for &cell in cells {
        let mut shape_nominal = 1.0;
        for t in &model.templates {
            if let Some(pos) = t.cells.iter().position(|&c| c == cell) {
                let final_denom = match t.mode {
                    TemplateMode::Density => t.h0.iter().sum::<f64>(),
                    TemplateMode::Events | TemplateMode::Unnormalized => t.integral,
                };
                shape_nominal = if final_denom > 0.0 {
                    t.h0[pos] / final_denom
                } else {
                    1.0
                };
                break;
            }
        }
        let st = model.structure_mut();
        st.rate[cell] = if shape_nominal > 0.0 {
            1.0 / shape_nominal
        } else {
            1.0
        };
        st.rel_err[cell] = 0.0;
    }

    // Pass 3: drop and freeze stale per-process `cell_stats` attached to converted cells, and
    // recompute `bb[b]` on every touched bin.
    let mut dropped_stat_params: HashSet<usize> = HashSet::new();
    let dropped_stats: Vec<(usize, f64)> = model
        .cell_stats
        .iter()
        .filter(|s| cell_set.contains(&s.cell))
        .map(|s| (s.param, s.poisson.unwrap_or(0.0)))
        .collect();
    for (param, nom) in dropped_stats {
        dropped_stat_params.insert(param);
        model.initial[param] = nom;
        model.gobs[param] = nom;
        if !model.constant.contains(&param) {
            model.constant.push(param);
        }
    }
    if !dropped_stat_params.is_empty() {
        model
            .structure_mut()
            .cell_stats
            .retain(|s| !cell_set.contains(&s.cell));
        model
            .constraints
            .retain(|c| !dropped_stat_params.contains(&c.index));
        model.poisson.retain(|p| !dropped_stat_params.contains(p));
    }

    let touched_bins: HashSet<usize> = cells.iter().map(|&c| model.cell_bin[c]).collect();
    for b in touched_bins {
        if !model.bb[b] {
            continue;
        }
        let has_remaining_mc_err = (0..model.cells.len()).any(|c| {
            if model.cell_bin[c] != b {
                return false;
            }
            if model.rel_err[c] > 0.0 {
                return true;
            }
            model.templates.iter().any(|t| {
                t.cells
                    .iter()
                    .position(|&tc| tc == c)
                    .is_some_and(|pos| t.err.get(pos).copied().unwrap_or(0.0) > 0.0)
            })
        });
        if !has_remaining_mc_err {
            model.bb[b] = false;
        }
    }
}

/// Choose a safe initial value and bounds `[min_yield, hi]` for a floating CR background bin parameter.
fn initial_and_bounds_for_bin(
    obs: f64,
    nominal_yield: f64,
    min_yield: f64,
    max_yield_factor: Option<f64>,
) -> (f64, (f64, f64)) {
    let raw_init = if obs > 0.0 && (nominal_yield <= 0.0 || (nominal_yield - 1.0).abs() < 1e-12) {
        obs
    } else if nominal_yield > 0.0 {
        nominal_yield
    } else if obs > 0.0 {
        obs
    } else {
        1.0
    };
    let hi = match max_yield_factor {
        Some(f) => (obs.max(nominal_yield).max(1.0) * f).max(min_yield * 10.0),
        None => f64::INFINITY,
    };
    let init = raw_init.clamp(min_yield, hi);
    (init, (min_yield, hi))
}

fn register_extra_params(
    model: &mut Model,
    extra: &[TransferParamSpec],
) -> Result<Vec<String>, String> {
    let mut names = Vec::new();
    for ep in extra {
        let (idx, added) = ensure_parameter(model, &ep.name, ep.initial, ep.bounds, false, true)?;
        if added {
            names.push(ep.name.clone());
        }
        if let Some((mean, s_down, s_up)) = ep.constraint {
            if !(s_down > 0.0 && s_up > 0.0 && s_down.is_finite() && s_up.is_finite()) {
                return Err(format!(
                    "transfer/ABCD: invalid constraint sigmas ({s_down}, {s_up}) on '{}'",
                    ep.name
                ));
            }
            let c = Constraint {
                index: idx,
                mean,
                sigma_down: s_down,
                sigma_up: s_up,
            };
            match model.constraints.iter_mut().find(|ex| ex.index == idx) {
                Some(existing) => *existing = c,
                None => model.constraints.push(c),
            }
            model.gobs[idx] = mean;
            model.gobs_bounds[idx] = ep.bounds;
        }
    }
    Ok(names)
}

/// Apply a per-bin CR $\to$ SR (or multi-target) transfer-factor specification onto `model`.
///
/// Binds freely floating background yield parameters `<prefix>_bin_0`, ..., `<prefix>_bin_{N-1}`
/// onto `spec.base_region`, and links each target region bin $k$ via exact reverse-mode
/// `YieldScale::Expr` evaluating `(<transfer_expr_k>) * <prefix>_bin_k`.
pub fn apply_transfer_factors(
    model: &mut Model,
    spec: &TransferRegionSpec,
) -> Result<TransferSummary, String> {
    if !(spec.min_yield > 0.0 && spec.min_yield.is_finite()) {
        return Err(format!(
            "apply_transfer_factors: min_yield must be finite and > 0, got {}",
            spec.min_yield
        ));
    }
    if spec.targets.is_empty() {
        return Err("apply_transfer_factors: at least one target region is required".into());
    }

    let extra_names = register_extra_params(model, &spec.extra_params)?;
    let nom_yields = model.cell_yields(&model.initial);

    let base_cells = spec.base_region.resolve_cells(model, &spec.process)?;
    let n_bins = base_cells.len();

    let mut resolved_targets = Vec::with_capacity(spec.targets.len());
    for (t_idx, target) in spec.targets.iter().enumerate() {
        let proc_name = target.process.as_deref().unwrap_or(&spec.process);
        let target_cells = target.region.resolve_cells(model, proc_name)?;
        if target_cells.len() != n_bins {
            return Err(format!(
                "apply_transfer_factors: target[{t_idx}] has {} bins, expected {} (matching base_region)",
                target_cells.len(),
                n_bins
            ));
        }
        if target.transfer_exprs.len() != 1 && target.transfer_exprs.len() != n_bins {
            return Err(format!(
                "apply_transfer_factors: target[{t_idx}] transfer_exprs has length {}, expected 1 or {n_bins}",
                target.transfer_exprs.len()
            ));
        }
        resolved_targets.push(target_cells);
    }

    // `VAL-08`: enforce disjoint cell sets across base_region and all targets.
    let mut seen_cells: HashMap<usize, String> = HashMap::new();
    for &(b_idx, c_idx) in &base_cells {
        if let Some(prev) = seen_cells.insert(c_idx, "base_region".to_string()) {
            return Err(format!(
                "apply_transfer_factors: regions '{prev}' and 'base_region' overlap on bin '{}' (process '{}')",
                model.bins[b_idx], spec.process
            ));
        }
    }
    for (t_idx, tc) in resolved_targets.iter().enumerate() {
        let label = format!("target[{t_idx}]");
        let proc_name = spec.targets[t_idx]
            .process
            .as_deref()
            .unwrap_or(&spec.process);
        for &(b_idx, c_idx) in tc {
            if let Some(prev) = seen_cells.insert(c_idx, label.clone()) {
                return Err(format!(
                    "apply_transfer_factors: regions '{prev}' and '{label}' overlap on bin '{}' (process '{proc_name}'); base and target cells must be disjoint",
                    model.bins[b_idx]
                ));
            }
        }
    }

    let mut warnings = Vec::new();
    for (k, &(bin_idx, cell_idx)) in base_cells.iter().enumerate() {
        let fixed_bkg: f64 = (0..model.cells.len())
            .filter(|&c| model.cell_bin[c] == bin_idx && c != cell_idx && !model.is_signal[c])
            .map(|c| nom_yields[c])
            .sum();
        let net = model.n_obs[bin_idx] - fixed_bkg;
        if net <= 0.0 {
            warnings.push(format!(
                "transfer bin {k} (base '{}'): observed ({}) minus fixed backgrounds ({}) <= 0 ({}); floating yield may hit min_yield floor",
                model.bins[bin_idx],
                crate::pyfmt::g(model.n_obs[bin_idx], 5),
                crate::pyfmt::g(fixed_bkg, 5),
                crate::pyfmt::g(net, 5),
            ));
        }
    }

    let mut parametric_cells: Vec<usize> = base_cells.iter().map(|&(_, c)| c).collect();
    for tc in &resolved_targets {
        parametric_cells.extend(tc.iter().map(|&(_, c)| c));
    }

    let mut bin_params = Vec::with_capacity(n_bins);
    for (k, &(bin_idx, cell_idx)) in base_cells.iter().enumerate() {
        let pname = format!("{}_bin_{k}", spec.param_prefix);
        let (init, bounds) = initial_and_bounds_for_bin(
            model.n_obs[bin_idx],
            nom_yields[cell_idx],
            spec.min_yield,
            spec.max_yield_factor,
        );
        let (p_idx, _) = ensure_parameter(model, &pname, init, bounds, false, true)?;
        model.structure_mut().cell_yield_scale[cell_idx] = YieldScale::Param(p_idx);
        bin_params.push(pname);
    }

    let helpers = HashMap::new();
    let mut linked_cells = 0usize;
    for (t_idx, (target, target_cells)) in
        spec.targets.iter().zip(resolved_targets.iter()).enumerate()
    {
        for (k, &(_bin_idx, cell_idx)) in target_cells.iter().enumerate() {
            let tf_s = if target.transfer_exprs.len() == 1 {
                &target.transfer_exprs[0]
            } else {
                &target.transfer_exprs[k]
            };
            let bname = &bin_params[k];
            let full_formula = format!("({tf_s}) * {bname}");
            let (expr, args) = compile_named_expr(&full_formula, &helpers, model)?;
            let (scale, _) = expr_to_yield_scale(
                model,
                format!("{}_t{t_idx}_bin_{k}", spec.param_prefix),
                expr,
                args,
            )?;
            model.structure_mut().cell_yield_scale[cell_idx] = scale;
            linked_cells += 1;
        }
    }

    prepare_parametric_cells(model, &parametric_cells);

    Ok(TransferSummary {
        n_bins,
        bin_params,
        extra_params: extra_names,
        linked_cells,
        warnings,
    })
}

/// Apply a 4-region per-bin ABCD model in place onto `model`:
/// - Creates freely floating per-bin yield parameters in `cr_num1`, `cr_num2`, and `cr_denom`
///   with strictly positive lower floor `spec.min_yield` (default `1e-6`, zero `0/0` NaNs!)
/// - Links each signal-region bin $k$ via exact reverse-mode `YieldScale::Expr`:
///   `(<cr1_k> * <cr2_k> / <cr_denom_k>) * (<kappa_k>)`.
pub fn apply_abcd(model: &mut Model, spec: &AbcdSpec) -> Result<TransferSummary, String> {
    if !(spec.min_yield > 0.0 && spec.min_yield.is_finite()) {
        return Err(format!(
            "apply_abcd: min_yield must be finite and > 0, got {}",
            spec.min_yield
        ));
    }

    let extra_names = register_extra_params(model, &spec.extra_params)?;
    let nom_yields = model.cell_yields(&model.initial);

    let sr_cells = spec.sr.resolve_cells(model, &spec.process)?;
    let cr1_cells = spec.cr_num1.resolve_cells(model, &spec.process)?;
    let cr2_cells = spec.cr_num2.resolve_cells(model, &spec.process)?;
    let crd_cells = spec.cr_denom.resolve_cells(model, &spec.process)?;

    let n_bins = sr_cells.len();
    if cr1_cells.len() != n_bins || cr2_cells.len() != n_bins || crd_cells.len() != n_bins {
        return Err(format!(
            "apply_abcd: region bin counts must match (sr={n_bins}, cr_num1={}, cr_num2={}, cr_denom={})",
            cr1_cells.len(),
            cr2_cells.len(),
            crd_cells.len()
        ));
    }

    // `VAL-08`: enforce pairwise disjoint cell sets across all 4 ABCD regions.
    let mut seen_cells: HashMap<usize, &'static str> = HashMap::new();
    for (region_name, cells) in [
        ("sr", &sr_cells),
        ("cr_num1", &cr1_cells),
        ("cr_num2", &cr2_cells),
        ("cr_denom", &crd_cells),
    ] {
        for &(b_idx, c_idx) in cells {
            if let Some(prev) = seen_cells.insert(c_idx, region_name) {
                return Err(format!(
                    "apply_abcd: regions '{prev}' and '{region_name}' overlap on bin '{}' (process '{}'); all 4 ABCD regions must be disjoint",
                    model.bins[b_idx], spec.process
                ));
            }
        }
    }

    if !spec.kappa_exprs.is_empty()
        && spec.kappa_exprs.len() != 1
        && spec.kappa_exprs.len() != n_bins
    {
        return Err(format!(
            "apply_abcd: kappa_exprs length {} must be 0, 1, or {n_bins}",
            spec.kappa_exprs.len()
        ));
    }

    // `VAL-07`: pre-fit low-count diagnostics on control regions (data minus fixed non-ABCD backgrounds).
    let fixed_other_bkg = |b_idx: usize, abcd_cell: usize| -> f64 {
        (0..model.cells.len())
            .filter(|&c| model.cell_bin[c] == b_idx && c != abcd_cell && !model.is_signal[c])
            .map(|c| nom_yields[c])
            .sum()
    };
    let mut warnings = Vec::new();
    for k in 0..n_bins {
        for (role, &(b_idx, c_idx)) in [
            ("cr_denom", &crd_cells[k]),
            ("cr_num1", &cr1_cells[k]),
            ("cr_num2", &cr2_cells[k]),
        ] {
            let obs = model.n_obs[b_idx];
            let fixed_bkg = fixed_other_bkg(b_idx, c_idx);
            let net = obs - fixed_bkg;
            if net <= 0.0 {
                let extra = if role == "cr_denom" {
                    "denominator yield may hit min_yield floor (degenerate B*C/A)"
                } else {
                    "numerator CR is empty/depleted; expect boundary solution requiring one-sided errors"
                };
                warnings.push(format!(
                    "abcd bin {k} ({role} '{}'): observed ({}) minus fixed backgrounds ({}) <= 0 ({}); {extra}",
                    model.bins[b_idx],
                    crate::pyfmt::g(obs, 5),
                    crate::pyfmt::g(fixed_bkg, 5),
                    crate::pyfmt::g(net, 5),
                ));
            }
        }
    }

    let helpers = HashMap::new();
    let mut bin_params = Vec::with_capacity(3 * n_bins);
    let mut linked_cells = 0usize;
    let mut parametric_cells = Vec::with_capacity(4 * n_bins);

    for k in 0..n_bins {
        let p_cr1 = format!("{}_cr1_bin_{k}", spec.param_prefix);
        let p_cr2 = format!("{}_cr2_bin_{k}", spec.param_prefix);
        let p_crd = format!("{}_crd_bin_{k}", spec.param_prefix);

        for (pname, &(b_idx, c_idx)) in [
            (&p_cr1, &cr1_cells[k]),
            (&p_cr2, &cr2_cells[k]),
            (&p_crd, &crd_cells[k]),
        ] {
            let (init, bounds) = initial_and_bounds_for_bin(
                model.n_obs[b_idx],
                nom_yields[c_idx],
                spec.min_yield,
                spec.max_yield_factor,
            );
            let (p_idx, _) = ensure_parameter(model, pname, init, bounds, false, true)?;
            parametric_cells.push(c_idx);
            model.structure_mut().cell_yield_scale[c_idx] = YieldScale::Param(p_idx);
            bin_params.push(pname.clone());
        }

        let kappa_s = if spec.kappa_exprs.is_empty() {
            None
        } else if spec.kappa_exprs.len() == 1 {
            Some(spec.kappa_exprs[0].as_str())
        } else {
            Some(spec.kappa_exprs[k].as_str())
        };
        let sr_formula = match kappa_s {
            Some(kap) => format!("({p_cr1} * {p_cr2} / {p_crd}) * ({kap})"),
            None => format!("({p_cr1} * {p_cr2} / {p_crd})"),
        };
        let (expr, args) = compile_named_expr(&sr_formula, &helpers, model)?;
        let (scale, _) = expr_to_yield_scale(
            model,
            format!("{}_sr_bin_{k}", spec.param_prefix),
            expr,
            args,
        )?;
        let (_sr_b, sr_c) = sr_cells[k];
        parametric_cells.push(sr_c);
        model.structure_mut().cell_yield_scale[sr_c] = scale;
        linked_cells += 1;
    }

    prepare_parametric_cells(model, &parametric_cells);

    Ok(TransferSummary {
        n_bins,
        bin_params,
        extra_params: extra_names,
        linked_cells,
        warnings,
    })
}

/// Non-mutating helper returning a cloned [`Model`] wired with the 4-region ABCD model of `spec`.
pub fn build_abcd_model(
    model: &Model,
    spec: &AbcdSpec,
) -> Result<(Model, TransferSummary), String> {
    let mut out = model.clone();
    let summary = apply_abcd(&mut out, spec)?;
    Ok((out, summary))
}

/// Inspect an ABCD [`FitResult`] for low-count boundary degeneracy (`VAL-07`), updating
/// `fit_res.converged`, `fit_res.message`, and `fit_res.warnings` in place.
///
/// Specifically distinguishes:
/// - **Denominator floor degeneracy** (`<prefix>_crd_bin_k` pinned at `spec.min_yield`): the
///   `B * C / A` transfer formula sits on its artificial denominator floor, yielding an indefinite
///   Hessian and bogus `±0.0` errors -> marks `fit_res.converged = false`.
/// - **Empty/depleted numerator CR** (`<prefix>_cr1_bin_k` or `cr2` at `spec.min_yield` while all
///   denominators stay strictly interior): emits a clear warning recommending one-sided profile
///   bounds, and marks `fit_res.converged = false` if the Hessian is indefinite or non-finite.
pub fn diagnose_abcd_fit(
    spec: &AbcdSpec,
    summary: &TransferSummary,
    fit_res: &mut FitResult,
) -> AbcdFitDiagnostics {
    let floor_tol = spec.min_yield * (1.0 + 1e-3) + 1e-12;
    let mut denom_at_floor = Vec::new();
    let mut numerator_at_floor = Vec::new();

    for k in 0..summary.n_bins {
        let p_crd = format!("{}_crd_bin_{k}", spec.param_prefix);
        let p_cr1 = format!("{}_cr1_bin_{k}", spec.param_prefix);
        let p_cr2 = format!("{}_cr2_bin_{k}", spec.param_prefix);
        for (i, name) in fit_res.names.iter().enumerate() {
            let val = fit_res.values[i];
            if *name == p_crd && val <= floor_tol {
                denom_at_floor.push(name.clone());
            } else if (*name == p_cr1 || *name == p_cr2) && val <= floor_tol {
                numerator_at_floor.push(name.clone());
            }
        }
    }

    let min_hessian_eigenvalue = fit_res.eigenvalues.first().copied();
    let indefinite_hessian = min_hessian_eigenvalue.is_some_and(|e| !e.is_finite() || e <= 0.0)
        || fit_res.errors.iter().any(|e| !e.is_finite());

    let degenerate_denominator = !denom_at_floor.is_empty();
    let empty_numerator_cr = !degenerate_denominator && !numerator_at_floor.is_empty();
    let mut warnings = summary.warnings.clone();

    if degenerate_denominator {
        let eig_txt = min_hessian_eigenvalue
            .map(|e| format!(", smallest Hessian eigenvalue = {:.3e}", e))
            .unwrap_or_default();
        let msg = format!(
            "degenerate ABCD denominator at min_yield floor ({}; min_yield = {:.3e}{eig_txt}): B*C/A denominator is unconstrained/degenerate",
            denom_at_floor.join(", "),
            spec.min_yield,
        );
        fit_res.converged = false;
        fit_res.message = msg.clone();
        fit_res.warnings.push(msg.clone());
        warnings.push(msg);
    } else if empty_numerator_cr {
        let eig_txt = min_hessian_eigenvalue
            .map(|e| format!(" (smallest Hessian eigenvalue = {:.3e})", e))
            .unwrap_or_default();
        let msg = format!(
            "empty/depleted ABCD numerator CR at min_yield floor ({}){eig_txt}: symmetric Hesse errors are unreliable at the boundary; use profile-likelihood one-sided intervals",
            numerator_at_floor.join(", "),
        );
        if indefinite_hessian {
            fit_res.converged = false;
            fit_res.message = format!(
                "ABCD fit boundary with indefinite Hessian ({}): {msg}",
                fit_res.message
            );
        }
        fit_res.warnings.push(msg.clone());
        warnings.push(msg);
    } else if indefinite_hessian {
        let eig_txt = min_hessian_eigenvalue
            .map(|e| format!("{:.3e}", e))
            .unwrap_or_else(|| "NaN".into());
        let msg = format!(
            "ABCD fit Hessian is indefinite or non-finite (smallest eigenvalue = {eig_txt}); symmetric errors are unreliable"
        );
        fit_res.converged = false;
        fit_res.message = msg.clone();
        fit_res.warnings.push(msg.clone());
        warnings.push(msg);
    }

    AbcdFitDiagnostics {
        denom_at_floor,
        numerator_at_floor,
        degenerate_denominator,
        empty_numerator_cr,
        indefinite_hessian,
        min_hessian_eigenvalue,
        warnings,
    }
}

/// Wire a 4-region ABCD model, run the maximum-likelihood fit, and apply post-fit degeneracy
/// diagnostics ([`diagnose_abcd_fit`], `VAL-07`).
pub fn fit_abcd(
    model: &Model,
    spec: &AbcdSpec,
    log: &dyn Fn(&str),
) -> Result<AbcdFitResult, String> {
    let (wired, summary) = build_abcd_model(model, spec)?;
    for w in &summary.warnings {
        log(&format!("warning: {w}"));
    }
    let mut fit_res = fit(&wired, &[], None, log)?;
    let diagnostics = diagnose_abcd_fit(spec, &summary, &mut fit_res);
    Ok(AbcdFitResult {
        model: wired,
        summary,
        fit: fit_res,
        diagnostics,
    })
}

// ---------------------------------------------------------------------------
// JSON/TOML parsing helpers
// ---------------------------------------------------------------------------

fn parse_region_target(v: &Value, ctx: &str) -> Result<RegionTarget, String> {
    if let Some(s) = v.as_str() {
        return Ok(RegionTarget::Channel(s.to_string()));
    }
    if let Some(arr) = v.as_array() {
        let mut bins = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let s = item
                .as_str()
                .ok_or_else(|| format!("{ctx}[{i}]: expected bin/channel name string"))?;
            bins.push(s.to_string());
        }
        return Ok(RegionTarget::Bins(bins));
    }
    Err(format!(
        "{ctx}: expected channel string or array of bin strings"
    ))
}

fn parse_expr_vec(v: &Value, ctx: &str) -> Result<Vec<String>, String> {
    if let Some(s) = v.as_str() {
        return Ok(vec![s.to_string()]);
    }
    if let Some(x) = v.as_f64() {
        return Ok(vec![format!("{x:.15e}")]);
    }
    if let Some(arr) = v.as_array() {
        let mut out = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            if let Some(s) = item.as_str() {
                out.push(s.to_string());
            } else if let Some(x) = item.as_f64() {
                out.push(format!("{x:.15e}"));
            } else {
                return Err(format!("{ctx}[{i}]: expected formula string or number"));
            }
        }
        return Ok(out);
    }
    Err(format!("{ctx}: expected formula string, number, or array"))
}

fn parse_extra_params(
    obj: &serde_json::Map<String, Value>,
) -> Result<Vec<TransferParamSpec>, String> {
    let Some(arr) = obj
        .get("extra_param")
        .or_else(|| obj.get("extra_params"))
        .or_else(|| obj.get("param"))
        .or_else(|| obj.get("params"))
        .and_then(Value::as_array)
    else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, pv) in arr.iter().enumerate() {
        let p = pv
            .as_object()
            .ok_or_else(|| format!("extra_params[{idx}] must be an object"))?;
        let name = p
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("extra_params[{idx}] missing 'name'"))?
            .to_string();
        let initial = p.get("initial").and_then(Value::as_f64).unwrap_or(0.0);
        let bounds = if let Some(b) = p.get("bounds").and_then(Value::as_array) {
            if b.len() != 2 {
                return Err(format!("extra_params[{idx}].bounds must have 2 entries"));
            }
            let lo = b[0]
                .as_f64()
                .or_else(|| b[0].as_str().and_then(|s| parse_f64_or_inf(s).ok()))
                .ok_or_else(|| format!("extra_params[{idx}]: bad lower bound"))?;
            let hi = b[1]
                .as_f64()
                .or_else(|| b[1].as_str().and_then(|s| parse_f64_or_inf(s).ok()))
                .ok_or_else(|| format!("extra_params[{idx}]: bad upper bound"))?;
            (lo, hi)
        } else {
            (f64::NEG_INFINITY, f64::INFINITY)
        };
        let constraint = if let Some(s) = p.get("sigma").and_then(Value::as_f64) {
            let mean = p.get("mean").and_then(Value::as_f64).unwrap_or(initial);
            Some((mean, s, s))
        } else if let (Some(sd), Some(su)) = (
            p.get("sigma_down").and_then(Value::as_f64),
            p.get("sigma_up").and_then(Value::as_f64),
        ) {
            let mean = p.get("mean").and_then(Value::as_f64).unwrap_or(initial);
            Some((mean, sd, su))
        } else {
            None
        };
        out.push(TransferParamSpec {
            name,
            initial,
            bounds,
            constraint,
        });
    }
    Ok(out)
}
