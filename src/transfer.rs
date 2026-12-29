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
use crate::model::{Constraint, Model, Template, TemplateMode, YieldScale};
use crate::physics_model::spec_file::{self, first_of, number_of, number_or_inf, text_of, Table};
use crate::physics_model::{compile_named_expr, ensure_parameter, expr_to_yield_scale};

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
        let mut matched_bins = match_channel_bins(model, name);
        if let (true, Some(stripped)) = (matched_bins.is_empty(), name.strip_prefix("mask_")) {
            matched_bins = match_channel_bins(model, stripped);
        }
        if matched_bins.is_empty() {
            return Err(format!(
                "channel mask '{raw_name}' matched no channel or bin in model (available channels: {})",
                unique_channels(model).join(", ")
            ));
        }
        touched_total += matched_bins.len();
        for b in matched_bins {
            model.channel_mask[b] = *masked;
        }
    }
    Ok(touched_total)
}

fn match_channel_bins(model: &Model, pattern: &str) -> Vec<usize> {
    let is_glob = pattern.contains(['*', '?', '[']);
    let hit = |name: &str| {
        if is_glob {
            crate::datacard::matches(pattern, name)
        } else {
            name == pattern
        }
    };
    (0..model.bins.len())
        .filter(|&j| hit(&model.channel_of[j]) || hit(&model.bins[j]))
        .collect()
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
        let Some((name, value)) = token.split_once('=') else {
            out.push((token.to_string(), true));
            continue;
        };
        let masked = match value.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" => false,
            number => {
                let v: f64 = number.parse().map_err(|_| {
                    format!("channel mask '{token}': expected 0/1/true/false after '='")
                })?;
                v != 0.0
            }
        };
        out.push((name.trim().to_string(), masked));
    }
    Ok(out)
}

/// Return the unique datacard channel names that currently have all of their bins masked.
pub fn masked_channels(model: &Model) -> Vec<String> {
    let mut channels = unique_channels(model);
    channels.retain(|ch| model.is_channel_masked(ch));
    channels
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
    fn resolve_cells(&self, model: &Model, process: &str) -> Result<RegionCells, String> {
        let bins_named = |name: &str| -> Vec<usize> {
            (0..model.bins.len())
                .filter(|&j| model.channel_of[j] == name || model.bins[j] == name)
                .collect()
        };
        let mut bin_indices = Vec::new();
        match self {
            RegionTarget::Channel(ch) => bin_indices = bins_named(ch),
            RegionTarget::Bins(list) => {
                for name in list {
                    let matched = bins_named(name);
                    if matched.is_empty() {
                        return Err(format!(
                            "transfer/ABCD: region bin '{name}' not found in model"
                        ));
                    }
                    for pos in matched {
                        if bin_indices.contains(&pos) {
                            return Err(format!(
                                "transfer/ABCD: duplicate bin '{}' in region {self:?} (entry '{name}')",
                                model.bins[pos]
                            ));
                        }
                        bin_indices.push(pos);
                    }
                }
            }
        }
        if bin_indices.is_empty() {
            return Err(format!(
                "transfer/ABCD: region {self:?} matched zero bins in model"
            ));
        }
        bin_indices
            .into_iter()
            .map(|b| {
                let cell = (0..model.cells.len())
                    .find(|&c| model.cell_bin[c] == b && model.cells[c].1 == process);
                let missing = || {
                    format!(
                        "transfer/ABCD: process '{process}' not found in bin '{}'",
                        model.bins[b]
                    )
                };
                Ok((b, cell.ok_or_else(missing)?))
            })
            .collect()
    }
}

/// The `(bin_index, cell_index)` of one process in every bin of a region.
type RegionCells = Vec<(usize, usize)>;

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

impl TransferTargetSpec {
    fn process_or<'a>(&'a self, default: &'a str) -> &'a str {
        self.process.as_deref().unwrap_or(default)
    }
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
        Self::from_json_value(&spec_file::parse_toml(text, "TransferRegionSpec")?)
    }

    /// Parse a `TransferRegionSpec` from JSON text.
    pub fn from_json(text: &str) -> Result<Self, String> {
        Self::from_json_value(&spec_file::parse_json(text, "TransferRegionSpec")?)
    }

    /// Load a `TransferRegionSpec` from a `.toml` or `.json` file.
    pub fn load(path: &Path) -> Result<Self, String> {
        Self::from_json_value(&spec_file::load(path, "TransferRegionSpec")?)
    }

    fn from_json_value(root: &Value) -> Result<Self, String> {
        let (table, process) = spec_table(root, "TransferRegionSpec")?;
        let base_region = required_region(
            table,
            &["base_region", "cr", "control_region"],
            "base_region",
            || "TransferRegionSpec: missing 'base_region' / 'cr'".into(),
        )?;
        let extra_params = parse_extra_params(table)?;
        let target_array = first_of(table, &["target", "targets"]).and_then(Value::as_array);
        let targets = if let Some(targets) = target_array {
            let targets = targets.iter().enumerate();
            targets
                .map(|(idx, target)| {
                    let context = format!("TransferRegionSpec: target[{idx}]");
                    let target = target
                        .as_object()
                        .ok_or_else(|| format!("{context} must be an object"))?;
                    let label = format!("target[{idx}].region");
                    Ok(TransferTargetSpec {
                        region: required_region(target, &["region", "sr"], &label, || {
                            format!("{context} missing 'region'")
                        })?,
                        process: text_of(target, &["process"]),
                        transfer_exprs: parse_transfer_exprs(
                            target,
                            &format!("target[{idx}].transfer_exprs"),
                            &context,
                        )?,
                    })
                })
                .collect::<Result<_, String>>()?
        } else if let Some(sr) = first_of(table, &["target_region", "sr"]) {
            vec![TransferTargetSpec {
                region: parse_region_target(sr, "sr")?,
                process: None,
                transfer_exprs: parse_transfer_exprs(
                    table,
                    "transfer_exprs",
                    "TransferRegionSpec:",
                )?,
            }]
        } else {
            return Err(
                "TransferRegionSpec: requires 'targets' array or 'sr'/'target_region'".into(),
            );
        };

        Ok(Self {
            process,
            base_region,
            targets,
            param_prefix: text_of(table, &["param_prefix"]).unwrap_or_else(|| "tf".into()),
            extra_params,
            min_yield: number_of(table, &["min_yield"]).unwrap_or(1e-6),
            max_yield_factor: number_of(table, &["max_yield_factor"]),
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
        // the same formula with the roles of A and D exchanged
        Self::d_from_abc(process, region_d, region_b, region_c, region_a)
    }

    /// Parse an `AbcdSpec` from TOML text.
    pub fn from_toml(text: &str) -> Result<Self, String> {
        Self::from_json_value(&spec_file::parse_toml(text, "AbcdSpec")?)
    }

    /// Parse an `AbcdSpec` from JSON text.
    pub fn from_json(text: &str) -> Result<Self, String> {
        Self::from_json_value(&spec_file::parse_json(text, "AbcdSpec")?)
    }

    /// Load an `AbcdSpec` from a `.toml` or `.json` file.
    pub fn load(path: &Path) -> Result<Self, String> {
        Self::from_json_value(&spec_file::load(path, "AbcdSpec")?)
    }

    fn from_json_value(root: &Value) -> Result<Self, String> {
        let (table, process) = spec_table(root, "AbcdSpec")?;
        let region = |keys: &[&str], label: &str, missing: &str| {
            required_region(table, keys, label, || {
                format!("AbcdSpec: missing {missing}")
            })
        };
        let (sr, cr_num1, cr_num2, cr_denom) = if let Some(sr) = table.get("sr") {
            (
                parse_region_target(sr, "sr")?,
                region(
                    &["cr_num1", "cr_b", "region_b"],
                    "cr_num1",
                    "'cr_num1' / 'region_b'",
                )?,
                region(
                    &["cr_num2", "cr_c", "region_c"],
                    "cr_num2",
                    "'cr_num2' / 'region_c'",
                )?,
                region(&["cr_denom", "cr_a", "cr_d"], "cr_denom", "'cr_denom'")?,
            )
        } else {
            // Shorthand `{region_a, region_b, region_c, region_d, sr_region = "D"|"A"}`
            let a = region(&["region_a", "a"], "region_a", "'sr' or 'region_a'")?;
            let b = region(&["region_b", "b"], "region_b", "'region_b'")?;
            let c = region(&["region_c", "c"], "region_c", "'region_c'")?;
            let d = region(&["region_d", "d"], "region_d", "'region_d'")?;
            let sr_label = match table.get("sr_region") {
                None => "D",
                Some(v) => v
                    .as_str()
                    .ok_or("AbcdSpec: 'sr_region' must be a string (\"A\" or \"D\")")?,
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
        let kappa_exprs = match first_of(table, &["kappa_exprs", "kappa"]) {
            Some(v) => parse_expr_vec(v, "kappa_exprs")?,
            None => Vec::new(),
        };

        Ok(Self {
            process,
            sr,
            cr_num1,
            cr_num2,
            cr_denom,
            param_prefix: text_of(table, &["param_prefix"]).unwrap_or_else(|| "abcd".into()),
            kappa_exprs,
            extra_params: parse_extra_params(table)?,
            min_yield: number_of(table, &["min_yield"]).unwrap_or(1e-6),
            max_yield_factor: number_of(table, &["max_yield_factor"]),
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
    let normalization = |t: &Template| match t.mode {
        TemplateMode::Density => t.h0.iter().sum::<f64>(),
        TemplateMode::Events | TemplateMode::Unnormalized => t.integral,
    };

    // Pass 1: apply ALL placeholder bin fixes across touched templates BEFORE computing any rates.
    let st = model.structure_mut();
    for t in &mut st.templates {
        let old_sum = normalization(t);
        let mut modified = false;
        for (pos, c) in t.cells.iter().enumerate() {
            if !cell_set.contains(c) {
                continue;
            }
            if t.h0[pos] <= 0.0 {
                // Ensure zero placeholder bin doesn't kill the floating parametric yield
                t.h0[pos] = if old_sum > 0.0 {
                    old_sum / t.h0.len() as f64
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
        // Preserve nominal yields of any sibling cells sharing a modified Density template that were
        // not themselves converted to parametric yields.
        if modified && t.mode == TemplateMode::Density {
            let new_sum = normalization(t);
            if old_sum > 0.0 && new_sum > 0.0 && new_sum != old_sum {
                let scale = new_sum / old_sum;
                for c in t.cells.iter().filter(|c| !cell_set.contains(c)) {
                    st.rate[*c] *= scale;
                }
            }
        }
    }

    // Pass 2: compute every converted cell's rate from the FINAL template sum/integral.
    for &cell in cells {
        let template = st.templates.iter().find_map(|t| {
            let pos = t.cells.iter().position(|&c| c == cell)?;
            Some((t.h0[pos], normalization(t)))
        });
        let shape_nominal = match template {
            Some((content, sum)) if sum > 0.0 => content / sum,
            _ => 1.0,
        };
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
        let has_mc_err = |c: usize| {
            model.rel_err[c] > 0.0
                || model.templates.iter().any(|t| {
                    let pos = t.cells.iter().position(|&tc| tc == c);
                    pos.and_then(|pos| t.err.get(pos)).is_some_and(|&e| e > 0.0)
                })
        };
        if model.bb[b] {
            model.bb[b] = (0..model.cells.len()).any(|c| model.cell_bin[c] == b && has_mc_err(c));
        }
    }
}

/// The nominal yields a control region's floating parameters start from, and the limits of those.
struct FloatingYields {
    nominal: Vec<f64>,
    min_yield: f64,
    max_yield_factor: Option<f64>,
}

impl FloatingYields {
    fn new(model: &Model, min_yield: f64, max_yield_factor: Option<f64>) -> Self {
        Self {
            nominal: model.cell_yields(&model.initial),
            min_yield,
            max_yield_factor,
        }
    }

    /// Replace the yield of `cell` in `bin` by the free parameter `name`, with a safe initial value within
    /// `[min_yield, hi]`.
    fn float_cell(
        &self,
        model: &mut Model,
        name: &str,
        (bin, cell): (usize, usize),
    ) -> Result<(), String> {
        let (obs, nominal, min_yield) = (model.n_obs[bin], self.nominal[cell], self.min_yield);
        // A rate of 1 is what a card writes for a yield it leaves to the fit
        let is_estimate = nominal > 0.0 && (nominal - 1.0).abs() >= 1e-12;
        let start = if obs > 0.0 && !is_estimate {
            obs
        } else if nominal > 0.0 {
            nominal
        } else {
            1.0
        };
        let hi = match self.max_yield_factor {
            Some(f) => (obs.max(nominal).max(1.0) * f).max(min_yield * 10.0),
            None => f64::INFINITY,
        };
        let start = start.clamp(min_yield, hi);
        let (param, _) = ensure_parameter(model, name, start, (min_yield, hi), false, true)?;
        model.structure_mut().cell_yield_scale[cell] = YieldScale::Param(param);
        Ok(())
    }

    /// The warning about a control region bin whose data the fixed backgrounds explain already.
    fn depletion_warning(
        &self,
        model: &Model,
        region: &str,
        (bin, cell): (usize, usize),
        consequence: &str,
    ) -> Option<String> {
        let obs = model.n_obs[bin];
        let fixed_bkg: f64 = (0..model.cells.len())
            .filter(|&c| model.cell_bin[c] == bin && c != cell && !model.is_signal[c])
            .map(|c| self.nominal[c])
            .sum();
        let net = obs - fixed_bkg;
        let g = |v: f64| crate::pyfmt::g(v, 5);
        (net <= 0.0).then(|| {
            format!(
                "{region} '{}'): observed ({}) minus fixed backgrounds ({}) <= 0 ({}); {consequence}",
                model.bins[bin],
                g(obs),
                g(fixed_bkg),
                g(net),
            )
        })
    }
}

fn check_min_yield(min_yield: f64, caller: &str) -> Result<(), String> {
    if min_yield > 0.0 && min_yield.is_finite() {
        Ok(())
    } else {
        Err(format!(
            "{caller}: min_yield must be finite and > 0, got {min_yield}"
        ))
    }
}

/// The first two of the labelled regions that share a cell, and its bin (`VAL-08`).
fn find_overlap<'a>(regions: &[(&'a str, &RegionCells)]) -> Option<(&'a str, &'a str, usize)> {
    let mut region_of: HashMap<usize, &str> = HashMap::new();
    for &(label, cells) in regions {
        for &(bin, cell) in cells {
            if let Some(previous) = region_of.insert(cell, label) {
                return Some((previous, label, bin));
            }
        }
    }
    None
}

/// The formula of bin `k` in a list with one formula per bin or one for all.
fn formula_of_bin(formulas: &[String], k: usize) -> &str {
    match formulas {
        [shared] => shared,
        per_bin => &per_bin[k],
    }
}

/// Scale `cell` by `formula`, registered as `name`.
fn link_cell(model: &mut Model, cell: usize, name: String, formula: &str) -> Result<(), String> {
    let (expr, args) = compile_named_expr(formula, &HashMap::new(), model)?;
    let scale = expr_to_yield_scale(model, name, expr, args)?;
    model.structure_mut().cell_yield_scale[cell] = scale;
    Ok(())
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
    check_min_yield(spec.min_yield, "apply_transfer_factors")?;
    if spec.targets.is_empty() {
        return Err("apply_transfer_factors: at least one target region is required".into());
    }

    let extra_params = register_extra_params(model, &spec.extra_params)?;
    let yields = FloatingYields::new(model, spec.min_yield, spec.max_yield_factor);

    let base_cells = spec.base_region.resolve_cells(model, &spec.process)?;
    let n_bins = base_cells.len();

    let mut resolved_targets = Vec::with_capacity(spec.targets.len());
    for (t_idx, target) in spec.targets.iter().enumerate() {
        let target_cells = target
            .region
            .resolve_cells(model, target.process_or(&spec.process))?;
        if target_cells.len() != n_bins {
            return Err(format!(
                "apply_transfer_factors: target[{t_idx}] has {} bins, expected {n_bins} (matching base_region)",
                target_cells.len(),
            ));
        }
        if target.transfer_exprs.len() != 1 && target.transfer_exprs.len() != n_bins {
            return Err(format!(
                "apply_transfer_factors: target[{t_idx}] transfer_exprs has length {}, expected 1 or {n_bins}",
                target.transfer_exprs.len()
            ));
        }
        resolved_targets.push((format!("target[{t_idx}]"), target_cells));
    }

    let mut regions = vec![("base_region", &base_cells)];
    regions.extend(
        resolved_targets
            .iter()
            .map(|(label, tc)| (label.as_str(), tc)),
    );
    if let Some((previous, label, bin)) = find_overlap(&regions) {
        let position = regions.iter().position(|(other, _)| *other == label);
        let target = &spec.targets[position.unwrap_or(1) - 1];
        return Err(format!(
            "apply_transfer_factors: regions '{previous}' and '{label}' overlap on bin '{}' (process '{}'); base and target cells must be disjoint",
            model.bins[bin],
            target.process_or(&spec.process)
        ));
    }
    let parametric_cells: Vec<usize> = regions
        .iter()
        .flat_map(|(_, cells)| cells.iter().map(|&(_, c)| c))
        .collect();

    let mut warnings = Vec::new();
    let mut bin_params = Vec::with_capacity(n_bins);
    for (k, &base) in base_cells.iter().enumerate() {
        warnings.extend(yields.depletion_warning(
            model,
            &format!("transfer bin {k} (base"),
            base,
            "floating yield may hit min_yield floor",
        ));
        let name = format!("{}_bin_{k}", spec.param_prefix);
        yields.float_cell(model, &name, base)?;
        bin_params.push(name);
    }

    for (t_idx, (target, (_, cells))) in spec.targets.iter().zip(&resolved_targets).enumerate() {
        for (k, &(_, cell)) in cells.iter().enumerate() {
            let factor = formula_of_bin(&target.transfer_exprs, k);
            let formula = format!("({factor}) * {}", bin_params[k]);
            let name = format!("{}_t{t_idx}_bin_{k}", spec.param_prefix);
            link_cell(model, cell, name, &formula)?;
        }
    }

    prepare_parametric_cells(model, &parametric_cells);

    Ok(TransferSummary {
        n_bins,
        bin_params,
        extra_params,
        linked_cells: n_bins * spec.targets.len(),
        warnings,
    })
}

/// Apply a 4-region per-bin ABCD model in place onto `model`:
/// - Creates freely floating per-bin yield parameters in `cr_num1`, `cr_num2`, and `cr_denom`
///   with strictly positive lower floor `spec.min_yield` (default `1e-6`, zero `0/0` NaNs!)
/// - Links each signal-region bin $k$ via exact reverse-mode `YieldScale::Expr`:
///   `(<cr1_k> * <cr2_k> / <cr_denom_k>) * (<kappa_k>)`.
pub fn apply_abcd(model: &mut Model, spec: &AbcdSpec) -> Result<TransferSummary, String> {
    check_min_yield(spec.min_yield, "apply_abcd")?;

    let extra_params = register_extra_params(model, &spec.extra_params)?;
    let yields = FloatingYields::new(model, spec.min_yield, spec.max_yield_factor);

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

    let regions = [
        ("sr", &sr_cells),
        ("cr_num1", &cr1_cells),
        ("cr_num2", &cr2_cells),
        ("cr_denom", &crd_cells),
    ];
    if let Some((previous, label, bin)) = find_overlap(&regions) {
        return Err(format!(
            "apply_abcd: regions '{previous}' and '{label}' overlap on bin '{}' (process '{}'); all 4 ABCD regions must be disjoint",
            model.bins[bin], spec.process
        ));
    }

    if spec.kappa_exprs.len() > 1 && spec.kappa_exprs.len() != n_bins {
        return Err(format!(
            "apply_abcd: kappa_exprs length {} must be 0, 1, or {n_bins}",
            spec.kappa_exprs.len()
        ));
    }

    const EMPTY_DENOMINATOR: &str = "denominator yield may hit min_yield floor (degenerate B*C/A)";
    const EMPTY_NUMERATOR: &str =
        "numerator CR is empty/depleted; expect boundary solution requiring one-sided errors";
    let mut warnings = Vec::new();
    let mut bin_params = Vec::with_capacity(3 * n_bins);
    let mut parametric_cells = Vec::with_capacity(4 * n_bins);
    for k in 0..n_bins {
        // `VAL-07`: pre-fit low-count diagnostics on control regions (data minus fixed non-ABCD backgrounds).
        for (role, cell, consequence) in [
            ("cr_denom", crd_cells[k], EMPTY_DENOMINATOR),
            ("cr_num1", cr1_cells[k], EMPTY_NUMERATOR),
            ("cr_num2", cr2_cells[k], EMPTY_NUMERATOR),
        ] {
            let region = format!("abcd bin {k} ({role}");
            warnings.extend(yields.depletion_warning(model, &region, cell, consequence));
        }

        let [cr1, cr2, crd] =
            ["cr1", "cr2", "crd"].map(|region| format!("{}_{region}_bin_{k}", spec.param_prefix));
        let mut formula = format!("({cr1} * {cr2} / {crd})");
        if !spec.kappa_exprs.is_empty() {
            formula += &format!(" * ({})", formula_of_bin(&spec.kappa_exprs, k));
        }
        for (name, cell) in [
            (cr1, cr1_cells[k]),
            (cr2, cr2_cells[k]),
            (crd, crd_cells[k]),
        ] {
            yields.float_cell(model, &name, cell)?;
            parametric_cells.push(cell.1);
            bin_params.push(name);
        }
        let (_, sr_cell) = sr_cells[k];
        let name = format!("{}_sr_bin_{k}", spec.param_prefix);
        link_cell(model, sr_cell, name, &formula)?;
        parametric_cells.push(sr_cell);
    }

    prepare_parametric_cells(model, &parametric_cells);

    Ok(TransferSummary {
        n_bins,
        bin_params,
        extra_params,
        linked_cells: n_bins,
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
        let [p_crd, p_cr1, p_cr2] =
            ["crd", "cr1", "cr2"].map(|region| format!("{}_{region}_bin_{k}", spec.param_prefix));
        let values = fit_res.names.iter().zip(&fit_res.values);
        for (name, _) in values.filter(|(_, &value)| value <= floor_tol) {
            if *name == p_crd {
                denom_at_floor.push(name.clone());
            } else if *name == p_cr1 || *name == p_cr2 {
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

    let eigenvalue = min_hessian_eigenvalue.map(|e| format!("{e:.3e}"));
    let problem = if degenerate_denominator {
        let eig_txt = eigenvalue
            .map(|e| format!(", smallest Hessian eigenvalue = {e}"))
            .unwrap_or_default();
        Some(format!(
            "degenerate ABCD denominator at min_yield floor ({}; min_yield = {:.3e}{eig_txt}): B*C/A denominator is unconstrained/degenerate",
            denom_at_floor.join(", "),
            spec.min_yield,
        ))
    } else if empty_numerator_cr {
        let eig_txt = eigenvalue
            .map(|e| format!(" (smallest Hessian eigenvalue = {e})"))
            .unwrap_or_default();
        Some(format!(
            "empty/depleted ABCD numerator CR at min_yield floor ({}){eig_txt}: symmetric Hesse errors are unreliable at the boundary; use profile-likelihood one-sided intervals",
            numerator_at_floor.join(", "),
        ))
    } else if indefinite_hessian {
        Some(format!(
            "ABCD fit Hessian is indefinite or non-finite (smallest eigenvalue = {}); symmetric errors are unreliable",
            eigenvalue.as_deref().unwrap_or("NaN")
        ))
    } else {
        None
    };
    if let Some(msg) = problem {
        if degenerate_denominator || indefinite_hessian {
            fit_res.converged = false;
            fit_res.message = if empty_numerator_cr {
                format!(
                    "ABCD fit boundary with indefinite Hessian ({}): {msg}",
                    fit_res.message
                )
            } else {
                msg.clone()
            };
        }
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

/// The table of a specification of type `what`, and its process.
fn spec_table<'v>(root: &'v Value, what: &str) -> Result<(&'v Table, String), String> {
    let table = root
        .as_object()
        .ok_or_else(|| format!("{what} must be a TOML table / JSON object"))?;
    let process =
        text_of(table, &["process"]).ok_or_else(|| format!("{what}: missing string 'process'"))?;
    Ok((table, process))
}

/// The region at the first of `keys` that is there; `label` names it if it is malformed.
fn required_region(
    table: &Table,
    keys: &[&str],
    label: &str,
    missing: impl Fn() -> String,
) -> Result<RegionTarget, String> {
    parse_region_target(first_of(table, keys).ok_or_else(missing)?, label)
}

fn parse_region_target(v: &Value, ctx: &str) -> Result<RegionTarget, String> {
    if let Some(s) = v.as_str() {
        return Ok(RegionTarget::channel(s));
    }
    let names = v
        .as_array()
        .ok_or_else(|| format!("{ctx}: expected channel string or array of bin strings"))?;
    let names = names.iter().enumerate().map(|(i, item)| {
        let name = item.as_str().map(str::to_string);
        name.ok_or_else(|| format!("{ctx}[{i}]: expected bin/channel name string"))
    });
    names.collect::<Result<_, _>>().map(RegionTarget::Bins)
}

fn parse_transfer_exprs(table: &Table, label: &str, ctx: &str) -> Result<Vec<String>, String> {
    let exprs = first_of(table, &["transfer_exprs", "transfer_expr", "tf"])
        .ok_or_else(|| format!("{ctx} missing 'transfer_exprs' / 'tf'"))?;
    parse_expr_vec(exprs, label)
}

fn parse_expr_vec(v: &Value, ctx: &str) -> Result<Vec<String>, String> {
    let formula = |v: &Value| {
        let number = || v.as_f64().map(|x| format!("{x:.15e}"));
        v.as_str().map(str::to_string).or_else(number)
    };
    if let Some(shared) = formula(v) {
        return Ok(vec![shared]);
    }
    let per_bin = v
        .as_array()
        .ok_or_else(|| format!("{ctx}: expected formula string, number, or array"))?;
    let per_bin = per_bin.iter().enumerate().map(|(i, item)| {
        formula(item).ok_or_else(|| format!("{ctx}[{i}]: expected formula string or number"))
    });
    per_bin.collect()
}

fn parse_extra_params(table: &Table) -> Result<Vec<TransferParamSpec>, String> {
    let entries = first_of(table, &["extra_param", "extra_params", "param", "params"]);
    let mut out = Vec::new();
    for (idx, entry) in entries
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
    {
        let p = entry
            .as_object()
            .ok_or_else(|| format!("extra_params[{idx}] must be an object"))?;
        let name =
            text_of(p, &["name"]).ok_or_else(|| format!("extra_params[{idx}] missing 'name'"))?;
        let initial = number_of(p, &["initial"]).unwrap_or(0.0);
        let bound = |v: &Value, side: &str| {
            number_or_inf(v).ok_or_else(|| format!("extra_params[{idx}]: bad {side} bound"))
        };
        let bounds = match p.get("bounds").and_then(Value::as_array).map(Vec::as_slice) {
            None => (f64::NEG_INFINITY, f64::INFINITY),
            Some([lo, hi]) => (bound(lo, "lower")?, bound(hi, "upper")?),
            Some(_) => return Err(format!("extra_params[{idx}].bounds must have 2 entries")),
        };
        let sigma = number_of(p, &["sigma"]).map(|s| (s, s));
        let sides = number_of(p, &["sigma_down"]).zip(number_of(p, &["sigma_up"]));
        let mean = number_of(p, &["mean"]).unwrap_or(initial);
        out.push(TransferParamSpec {
            name,
            initial,
            bounds,
            constraint: sigma.or(sides).map(|(down, up)| (mean, down, up)),
        });
    }
    Ok(out)
}
