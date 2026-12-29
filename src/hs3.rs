//! Full bidirectional HS3 `v0.2` and `pyhf` JSON codec for binned `Model` datacards (`G3.02`).
//!
//! - [`export_model_to_hs3_json`] / [`import_model_from_hs3_json`]: official HS3 `v0.2` schema
//!   (`metadata`, `distributions` with `histfactory_dist`, `functions`, `data`, `likelihoods`,
//!   `domains`, `parameter_points`, `analyses`, and optional non-normative `misc` metadata for
//!   exact Combine round-trip parity `< 1e-10`). Shares its canonical HS3 distribution registry
//!   and dialect classifier with [`crate::workspace::declarative::schema`] (`ARCH-09`).
//! - [`import_pyhf_json`] / [`export_pyhf_json`]: ATLAS/HEPData `pyhf` `v1.0.0` JSON workspaces
//!   (`channels`, `samples`, `modifiers` [`normfactor`, `normsys`, `histosys`, `staterror`,
//!   `shapesys`, `lumi`, `shapefactor`], `observations`, `measurements`).
//! - [`datacard_to_pyhf`] / [`model_to_pyhf`] / [`datacard_to_hs3`] / [`pyhf_to_datacard`]:
//!   direct datacard-to-`pyhf`/HS3 open-oracle conversion helpers (`REV-PHYS-16`).
//! - [`apply_pyhf_patch`] / [`apply_pyhf_patchset`]: RFC 6902 JSON Patch and HEPData `pyhf`
//!   patchset application for CMS+ATLAS cross-combinations.

mod builder;
mod import;
mod json;
mod patch;
mod pyhf_export;
mod pyhf_import;
mod snapshot;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use serde_json::{json, Map, Value};

use crate::datacard::{AutoMcStats, Datacard, Effect, Gamma, LogNormal, Param, RateParam};
use crate::error::{EngineError, EngineResult};
use crate::formula::Expr;
use crate::model::{CellStat, Model, Morph, Template, TemplateMode, YieldScale};
use crate::workspace::declarative::schema::{
    comparison_symbol, logic_symbol, scan_formula_ident, PdfKind, HS3_DIST_BIFURCATED_GAUSSIAN,
    HS3_DIST_GAUSSIAN, HS3_DIST_GENERIC, HS3_DIST_HISTFACTORY, HS3_DIST_LOGNORMAL,
    HS3_DIST_POISSON, HS3_VERSION as SHARED_HS3_VERSION,
};

use patch::canonicalize_json_value;

pub use import::{
    import_model_from_hs3_json, import_model_from_hs3_json_typed,
    import_model_from_hs3_json_with_poi,
};
pub use patch::{
    apply_pyhf_patch, apply_pyhf_patch_with_options, apply_pyhf_patchset,
    apply_pyhf_patchset_with_options, pyhf_workspace_sha256,
};
pub use pyhf_export::{
    export_pyhf_json, export_pyhf_json_with_warnings, export_pyhf_json_with_warnings_typed,
    PyhfExport,
};
pub use pyhf_import::{import_pyhf_json, import_pyhf_json_with_warnings};

pub use crate::workspace::declarative::schema::{
    classify_hs3_dialect, resolve_hs3_dist_kind, Hs3Dialect, Hs3DistKind,
};

/// HS3 schema version emitted by [`export_model_to_hs3_json`].
pub const HS3_VERSION: &str = SHARED_HS3_VERSION;

/// `pyhf` schema version emitted by [`export_pyhf_json`].
pub const PYHF_VERSION: &str = "1.0.0";

/// Export dialect / numerical fidelity profile for HS3 `v0.2` serialization (`PROP-05`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Hs3ExportProfile {
    /// Default portable, strict, numerically exact HS3 `v0.2` export (`pyhs3` + ROOT compatible):
    /// - Zero custom keys inside normative nodes (all Combine round-trip metadata lives under
    ///   `misc.hep_combine` guarded by a FIPS 180-4 SHA-256 hash of canonical normative JSON).
    /// - Named variables and `pow(x, y)` in all `generic_function`/`generic_dist` expressions
    ///   (never `@k`, `^`, `&&`, `!`, or `?:`).
    /// - Asymmetric `lnN` encoded via branch-free quintic smoothstep `generic_function` grouped by
    ///   signature and attached as `normfactor` (or `shapefactor` when bin-varying), with explicit
    ///   `gaussian_dist` constraints in `aux_distributions`.
    /// - Gaussian `autoMCStats` BB-lite encoded via `barlow_beeston_method: "full"` per-sample
    ///   Gaussian γ parameters plus nominal / zero-nominal twin split for shape-morphed MC-stat
    ///   processes.
    /// - Bifurcated `param` constraints encoded via exact branch-free `generic_dist`.
    #[default]
    PortableExact,
    /// Compact portable HS3 `v0.2` export using shared-γ channel-level `staterror`
    /// (`barlow_beeston_method: "lite"`) for `autoMCStats` with an explicit approximation warning.
    /// Asymmetric `lnN` still uses the exact branch-free smoothstep `generic_function` encoding.
    CompactApprox,
    /// Legacy inline-metadata HS3 `v0.2` dialect (1-release transition compatibility): embeds
    /// `combine_*` fields, `AsymPow` `normsys`, and `@k` formulas inside normative nodes.
    LegacyInline,
}

/// Result of exporting a binned [`Model`] to HS3 `v0.2` JSON, including any diagnostic or
/// approximation warnings (e.g. `> 2,000` explicit BB γ parameters or `CompactApprox` warning).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hs3Export {
    pub json: String,
    pub warnings: Vec<String>,
}

// ============================================================================
// Internal Typed HS3 Modifier & Auxiliary-Constraint Enums (`ARCH-08`/`ARCH-09`)
// ============================================================================

/// Strongly typed HistFactory / HS3 sample modifier kind so modifier dispatch is exhaustive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Hs3ModifierKind {
    NormSys,
    HistoSys,
    NormFactor,
    ShapeFactor,
    ShapeSys,
    Lumi,
    StatError,
}

impl Hs3ModifierKind {
    fn parse(raw: &str, mname: &str, proc_name: &str) -> Result<Self, String> {
        Self::from_name(raw).ok_or_else(|| {
            format!(
                "import_model_from_hs3_json: unsupported modifier type '{raw}' (name '{mname}') on sample '{proc_name}'"
            )
        })
    }

    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "normsys" => Self::NormSys,
            "histosys" => Self::HistoSys,
            "normfactor" => Self::NormFactor,
            "shapefactor" => Self::ShapeFactor,
            "shapesys" => Self::ShapeSys,
            "lumi" => Self::Lumi,
            "staterror" => Self::StatError,
            _ => return None,
        })
    }
}

/// Auxiliary constraint distribution kinds supported by binned HistFactory [`Model`]s,
/// mapped exhaustively from the unified [`Hs3DistKind`] registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Hs3BinnedDistRole {
    HistFactoryChannel,
    GaussianConstraint,
    BifurGaussConstraint,
    PoissonConstraint,
    LogNormalConstraint,
    GenericConstraint,
    Unsupported,
}

fn classify_binned_dist_role(raw_type: &str) -> Hs3BinnedDistRole {
    match resolve_hs3_dist_kind(raw_type) {
        Some(Hs3DistKind::HistFactory) => Hs3BinnedDistRole::HistFactoryChannel,
        Some(Hs3DistKind::LogNormal | Hs3DistKind::Parametric(PdfKind::Lognormal)) => {
            Hs3BinnedDistRole::LogNormalConstraint
        }
        Some(Hs3DistKind::Parametric(PdfKind::Gaussian)) => Hs3BinnedDistRole::GaussianConstraint,
        Some(Hs3DistKind::Parametric(PdfKind::BifurGauss)) => {
            Hs3BinnedDistRole::BifurGaussConstraint
        }
        Some(Hs3DistKind::Parametric(PdfKind::Poisson)) => Hs3BinnedDistRole::PoissonConstraint,
        Some(Hs3DistKind::Parametric(PdfKind::GenericPdf)) => Hs3BinnedDistRole::GenericConstraint,
        Some(Hs3DistKind::Parametric(_)) | None => Hs3BinnedDistRole::Unsupported,
    }
}

fn is_histfactory_dist(d: &Value) -> bool {
    d.get("type")
        .and_then(Value::as_str)
        .is_some_and(|t| resolve_hs3_dist_kind(t) == Some(Hs3DistKind::HistFactory))
}

// ============================================================================
// Formula AST Serialization & Deduplicated Identifier Scanning (`PHYS-26`)
// ============================================================================

/// Serialize a [`crate::formula::Expr`] back to canonical text parseable by [`crate::formula::parse`].
#[deny(clippy::wildcard_enum_match_arm)]
fn expr_to_string(expr: &Expr) -> String {
    let text = expr_to_string;
    match expr {
        Expr::Number(v) if v.is_sign_negative() => format!("({v})"),
        Expr::Number(v) => v.to_string(),
        Expr::Arg(i) => format!("@{i}"),
        Expr::Neg(e) => format!("(-({}))", text(e)),
        Expr::Not(e) => format!("(!({}))", text(e)),
        Expr::Binary(op, a, b) => format!("(({}) {op} ({}))", text(a), text(b)),
        Expr::Compare(op, a, b) => {
            format!("(({}) {} ({}))", text(a), comparison_symbol(op), text(b))
        }
        Expr::Logic(op, a, b) => format!("(({}) {} ({}))", text(a), logic_symbol(op), text(b)),
        Expr::Ternary(c, t, f) => format!("(({}) ? ({}) : ({}))", text(c), text(t), text(f)),
        Expr::Call(name, args) => {
            let args: Vec<String> = args.iter().map(text).collect();
            format!("{name}({})", args.join(", "))
        }
    }
}

/// Canonicalize `-0.0` to `+0.0` before converting to IEEE-754 bits for signature keys.
fn canon_f64_bits(x: f64) -> u64 {
    let v = if x == 0.0 { 0.0 } else { x };
    v.to_bits()
}

/// Format a positive finite `f64` with full round-trip precision WITHOUT scientific notation
/// `'e'`/`'E'` (ROOT `6.34` `RooJSONFactoryWSTool`'s `RooFormulaArgFactory` scans `'e'` inside
/// `1.2e-5` as an undefined `RooAbsReal` dependency).
fn fmt_positive_no_sci(v: f64) -> String {
    let raw = format!("{v:?}");
    let Some(e_pos) = raw.find(['e', 'E']) else {
        return raw;
    };
    let mantissa = &raw[..e_pos];
    let exp_str = &raw[e_pos + 1..];
    let Ok(exp) = exp_str.parse::<i32>() else {
        return raw;
    };
    if (-12..=15).contains(&exp) {
        // Expand mantissa * 10^exp into exact fixed-point decimal without `'e'`.
        let (int_part, frac_part) = match mantissa.split_once('.') {
            Some((a, b)) => (a, b),
            None => (mantissa, ""),
        };
        let digits: String = format!("{int_part}{frac_part}");
        let new_dot = int_part.len() as i32 + exp;
        let out = if new_dot <= 0 {
            let zeros = "0".repeat((-new_dot) as usize);
            format!("0.{zeros}{digits}")
        } else if (new_dot as usize) >= digits.len() {
            let zeros = "0".repeat((new_dot as usize) - digits.len());
            format!("{digits}{zeros}.0")
        } else {
            let split = new_dot as usize;
            format!("{}.{}", &digits[..split], &digits[split..])
        };
        if out.contains('.') {
            let trimmed = out.trim_end_matches('0');
            if trimmed.ends_with('.') {
                format!("{trimmed}0")
            } else {
                trimmed.to_string()
            }
        } else {
            out
        }
    } else if exp < 0 {
        format!("({mantissa}*pow(10.0,({exp})))")
    } else {
        format!("({mantissa}*pow(10.0,{exp}))")
    }
}

/// Canonicalize `-0.0` to `+0.0` and format a finite `f64` with full round-trip precision
/// suitable for SymPy / `pyhs3` / ROOT `6.34+` `TFormula` expressions (never emitting `'e'`).
fn fmt_portable_f64(x: f64) -> String {
    let v = if x == 0.0 { 0.0 } else { x };
    let mag = fmt_positive_no_sci(v.abs());
    if v.is_sign_negative() {
        format!("(-{mag})")
    } else {
        mag
    }
}

fn normalize_portable_call_name(raw: &str) -> String {
    let stripped = ["TMath::", "tmath::", "std::"]
        .iter()
        .find_map(|namespace| raw.strip_prefix(namespace))
        .unwrap_or(raw);
    let name = stripped.to_ascii_lowercase();
    match name.as_str() {
        "power" => "pow".to_string(),
        "ln" => "log".to_string(),
        "fabs" => "abs".to_string(),
        _ => name,
    }
}

/// Serialize a [`crate::formula::Expr`] to portable HS3 `v0.2` / `pyhs3` (SymPy) syntax using
/// named variables and `pow(x, y)` (forbidding `@k`, `^`, `!`, `&&`, `||`, comparisons, and `?:`).
#[deny(clippy::wildcard_enum_match_arm)]
fn expr_to_portable_string(
    expr: &Expr,
    param_names: &[String],
    ctx: &str,
) -> Result<String, String> {
    let text = |e: &Expr| expr_to_portable_string(e, param_names, ctx);
    let unsupported = |what: &str, advice: &str| {
        Err(format!(
            "{ctx}: {what} not supported in portable HS3 v0.2 expressions ({advice})"
        ))
    };
    const USE_LEGACY: &str = "use Hs3ExportProfile::LegacyInline for legacy Combine syntax";
    const BRANCH_FREE: &str =
        "rewrite branch-free with abs/min/max or use Hs3ExportProfile::LegacyInline";
    match expr {
        Expr::Number(v) if v.is_finite() => Ok(fmt_portable_f64(*v)),
        Expr::Number(_) => Err(format!(
            "{ctx}: non-finite constant in portable HS3 expression"
        )),
        Expr::Arg(i) => param_names.get(*i).cloned().ok_or_else(|| {
            format!(
                "{ctx}: positional argument @{i} out of bounds for {} parameter(s)",
                param_names.len()
            )
        }),
        Expr::Neg(e) => Ok(format!("(-({}))", text(e)?)),
        Expr::Binary('^', a, b) => Ok(format!("pow({}, {})", text(a)?, text(b)?)),
        Expr::Binary(op, a, b) => Ok(format!("({} {op} {})", text(a)?, text(b)?)),
        Expr::Call(name, args) => {
            let args: Result<Vec<String>, String> = args.iter().map(text).collect();
            let name = normalize_portable_call_name(name);
            Ok(format!("{name}({})", args?.join(", ")))
        }
        Expr::Not(_) => unsupported("logical '!' operator is", USE_LEGACY),
        Expr::Logic(_, _, _) => unsupported("logical operators (&&, ||) are", USE_LEGACY),
        Expr::Compare(_, _, _) => unsupported(
            "comparison operators (<, <=, >, >=, ==, !=) are",
            BRANCH_FREE,
        ),
        Expr::Ternary(_, _, _) => unsupported("ternary conditional (?:) is", BRANCH_FREE),
    }
}

/// Shared identifier-level transform over an expression string using the canonical
/// [`scan_formula_ident`] scanner (preserves `::` namespaces and never eats ternary `:`).
fn visit_expr_idents(expr_text: &str, mut on_ident: impl FnMut(&str, bool, &mut String)) -> String {
    let bytes = expr_text.as_bytes();
    let mut out = String::with_capacity(expr_text.len());
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_alphabetic() || c == b'_' {
            let (end, is_call) = scan_formula_ident(bytes, i);
            let ident = &expr_text[i..end];
            on_ident(ident, is_call, &mut out);
            i = end;
        } else if let Some(ch) = expr_text[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Rewrite named identifiers (matching `param_names`) inside an external HS3 expression into `@0`, `@1`, ...
fn rewrite_named_to_positional(expr_text: &str, param_names: &[String]) -> String {
    if param_names.is_empty() || expr_text.contains('@') {
        return expr_text.to_string();
    }
    visit_expr_idents(expr_text, |ident, is_call, out| {
        if !is_call {
            if let Some(pos) = param_names.iter().position(|p| p == ident) {
                out.push('@');
                out.push_str(&pos.to_string());
                return;
            }
        }
        out.push_str(ident);
    })
}

/// Discover parameter names referenced inside an external HS3 `generic_function` expression
/// when the optional `"parameters"` list is omitted (e.g. `"expression": "mu*mu"`).
fn infer_expression_params(expr_text: &str, known_params: &HashMap<String, usize>) -> Vec<String> {
    let mut out = Vec::new();
    let _ = visit_expr_idents(expr_text, |ident, is_call, _| {
        if !is_call && known_params.contains_key(ident) && !out.iter().any(|p| p == ident) {
            out.push(ident.to_string());
        }
    });
    out
}

const UNBOUNDED: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);
const NON_NEGATIVE: (f64, f64) = (0.0, f64::INFINITY);

/// Default finite bound magnitude emitted when a `Model` parameter has an infinite bound,
/// because both the official `pyhf` `v1.0.0` schema and ROOT's HS3 `RooJSONFactoryWSTool`
/// require finite numeric bounds (never `null`).
const FINITE_JSON_DEFAULT_BOUND: f64 = 1e6;

/// Convert a `(lo, hi)` bound pair into strictly finite JSON-safe bounds containing `init`.
fn finite_json_bounds(lo: f64, hi: f64, init: f64) -> (f64, f64) {
    let mut flo = if lo.is_finite() {
        lo
    } else {
        (-FINITE_JSON_DEFAULT_BOUND).min(if init.is_finite() { init - 1.0 } else { -1.0 })
    };
    let mut fhi = if hi.is_finite() {
        hi
    } else {
        FINITE_JSON_DEFAULT_BOUND.max(if init.is_finite() { init + 1.0 } else { 1.0 })
    };
    if flo > fhi {
        std::mem::swap(&mut flo, &mut fhi);
    }
    if init.is_finite() {
        if init < flo {
            flo = init;
        }
        if init > fhi {
            fhi = init;
        }
    }
    (flo, fhi)
}

fn parse_optional_bound(
    v: Option<&Value>,
    default: f64,
    ctx: fmt::Arguments<'_>,
) -> Result<f64, String> {
    match v {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(n)) => {
            let x = n
                .as_f64()
                .ok_or_else(|| format!("{ctx}: bound is not representable as a finite f64"))?;
            if !x.is_finite() {
                return Err(format!("{ctx}: bound must be finite"));
            }
            Ok(x)
        }
        Some(other) => Err(format!("{ctx}: expected numeric bound, got {other}")),
    }
}

fn validate_bound_pair(lo: f64, hi: f64, ctx: fmt::Arguments<'_>) -> Result<(f64, f64), String> {
    if lo.is_nan() || hi.is_nan() || lo > hi {
        return Err(format!(
            "{ctx}: invalid bounds [{lo}, {hi}] (expected lo <= hi)"
        ));
    }
    Ok((lo, hi))
}

#[deny(clippy::wildcard_enum_match_arm)]
fn template_mode_str(mode: TemplateMode) -> &'static str {
    match mode {
        TemplateMode::Density => "Density",
        TemplateMode::Events => "Events",
        TemplateMode::Unnormalized => "Unnormalized",
    }
}

fn parse_template_mode(s: &str) -> TemplateMode {
    match s {
        "Density" => TemplateMode::Density,
        "Events" => TemplateMode::Events,
        _ => TemplateMode::Unnormalized,
    }
}

// ============================================================================
// What the HS3 and pyhf Exports Share
// ============================================================================

/// A model with the lookups that the exports need.
struct ExportContext<'a> {
    model: &'a Model,
    /// Nominal unit shape of each cell.
    nom_shapes: Vec<f64>,
    cell_template: Vec<Option<usize>>,
    /// Formula rateParams and `CellStat`s of each cell, as ascending indices.
    cell_formulas: Vec<Vec<usize>>,
    cell_stats: Vec<Vec<usize>>,
    /// `(log_hi, log_lo)` by cell for each lnN column.
    lnn_maps: Vec<HashMap<usize, (f64, f64)>>,
    poisson_set: HashSet<usize>,
    ignored_set: HashSet<usize>,
    const_set: HashSet<usize>,
}

impl<'a> ExportContext<'a> {
    fn new(model: &'a Model) -> Self {
        let (nom_shapes, cell_template) = nominal_template_shapes(model);
        let mut cell_formulas = vec![Vec::new(); model.cells.len()];
        for (fi, fm) in model.formulas.iter().enumerate() {
            for &c in &fm.cells {
                match cell_formulas.get_mut(c) {
                    Some(formulas) if formulas.last() != Some(&fi) => formulas.push(fi),
                    _ => {}
                }
            }
        }
        let mut cell_stats = vec![Vec::new(); model.cells.len()];
        for (i, cs) in model.cell_stats.iter().enumerate() {
            if let Some(stats) = cell_stats.get_mut(cs.cell) {
                stats.push(i);
            }
        }
        let lnn_maps = model
            .lnn
            .iter()
            .map(|col| {
                let sides = col.log_hi.iter().copied().zip(col.log_lo.iter().copied());
                col.cells.iter().map(|&c| c as usize).zip(sides).collect()
            })
            .collect();
        Self {
            model,
            nom_shapes,
            cell_template,
            cell_formulas,
            cell_stats,
            lnn_maps,
            poisson_set: model.poisson.iter().copied().collect(),
            ignored_set: model.ignored_constraints.iter().copied().collect(),
            const_set: model.constant.iter().copied().collect(),
        }
    }

    /// Whether this rateParam is a `gmN` event count.
    fn is_gmn(&self, rp: usize) -> bool {
        self.poisson_set.contains(&(self.model.n_lnn + rp))
    }

    fn param_name(&self, k: usize) -> String {
        self.model.names.get(k).cloned().unwrap_or_default()
    }

    fn param_names(&self, indices: &[usize]) -> Vec<String> {
        indices
            .iter()
            .filter_map(|&k| self.model.names.get(k).cloned())
            .collect()
    }

    /// Nominal yield and its MC error per bin, with a factor for (bin of the channel, cell).
    fn yields_and_errors(
        &self,
        sample: &Sample<'_>,
        factor: impl Fn(usize, usize) -> f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let model = self.model;
        let mut yields = vec![0.0; sample.slots.len()];
        let mut errors = vec![0.0; sample.slots.len()];
        for (loc, c) in sample.cells() {
            let factor = factor(loc, c);
            yields[loc] = model.rate[c] * self.nom_shapes[c] * factor;
            errors[loc] = model.rel_err[c] * model.rate[c] * factor;
        }
        (yields, errors)
    }

    /// The shape template of a sample, i.e. that of its first cell with one.
    fn template_of(&self, sample: &Sample<'_>) -> Option<&'a Template> {
        let ti = sample.cells().find_map(|(_, c)| self.cell_template[c])?;
        Some(&self.model.templates[ti])
    }

    /// The per-process MC-statistics parameters of a sample with the bin each acts on.
    fn stats_of(&self, sample: &Sample<'_>) -> Vec<(&'a CellStat, usize)> {
        let mut stats: Vec<(usize, usize)> = sample
            .cells()
            .flat_map(|(loc, c)| self.cell_stats[c].iter().map(move |&i| (i, loc)))
            .collect();
        stats.sort_unstable();
        stats
            .into_iter()
            .map(|(i, loc)| (&self.model.cell_stats[i], loc))
            .collect()
    }

    /// All parameters and functions that scale a sample, except `gmN` counts.
    fn scale_factors(&self, sample: &Sample<'_>) -> Vec<ScaleFactor> {
        let model = self.model;
        let mut factors = Vec::new();
        let mut push = |role, name, bins| factors.push(ScaleFactor { name, role, bins });
        let rate_params = |c: usize| model.cell_rate_params[c].iter().copied();
        for (rp, bins) in sample.bins_by(rate_params) {
            if !self.is_gmn(rp) {
                push("rate_param", model.rp_names[rp].clone(), bins);
            }
        }
        let mut formulas = sample.bins_by(|c| self.cell_formulas[c].iter().copied());
        formulas.sort_unstable();
        for (fi, bins) in formulas {
            push("formula", formula_name(model, fi), bins);
        }
        let yield_scales = sample.bins_by(|c| [model.cell_yield_scale[c]]);
        for (scale, bins) in &yield_scales {
            if let YieldScale::Param(k) = *scale {
                push("yield_scale_param", self.param_name(k), bins.clone());
            }
        }
        for (scale, bins) in yield_scales {
            if let YieldScale::Expr(e) = scale {
                push("yield_scale_expr", yield_expr_name(model, e), bins);
            }
        }
        factors
    }
}

/// The names of the exported functions for formula rateParams and yield expressions.
fn formula_name(model: &Model, fi: usize) -> String {
    format!("formula_rp_{fi}_{}", model.formulas[fi].name)
}

fn yield_expr_name(model: &Model, e: usize) -> String {
    format!("yield_expr_{e}_{}", model.yield_exprs[e].name)
}

/// A factor on the yield of a sample in some bins of its channel.
struct ScaleFactor {
    name: String,
    /// What the factor is in the model, for the legacy profile.
    role: &'static str,
    bins: Vec<usize>,
}

struct Channel<'a> {
    name: &'a str,
    /// Indices of its bins in the model.
    bins: Vec<usize>,
    samples: Vec<Sample<'a>>,
}

/// One process in one channel.
struct Sample<'a> {
    process: &'a str,
    /// The cell in each bin of the channel, where the process has one.
    slots: Vec<Option<usize>>,
}

impl Sample<'_> {
    /// Pairs of (bin of the channel, cell).
    fn cells(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(loc, cell)| Some((loc, (*cell)?)))
    }

    /// The bins with each key, keys in the order of their first bin.
    fn bins_by<K: PartialEq, I: IntoIterator<Item = K>>(
        &self,
        keys_of: impl Fn(usize) -> I,
    ) -> Vec<(K, Vec<usize>)> {
        let mut groups: Vec<(K, Vec<usize>)> = Vec::new();
        for (loc, c) in self.cells() {
            for key in keys_of(c) {
                match groups.iter_mut().find(|(known, _)| *known == key) {
                    Some((_, bins)) if bins.last() == Some(&loc) => {}
                    Some((_, bins)) => bins.push(loc),
                    None => groups.push((key, vec![loc])),
                }
            }
        }
        groups
    }

    /// Whether these are all bins in which the sample has a cell.
    fn is_covered_by(&self, bins: &[usize]) -> bool {
        self.cells().all(|(loc, _)| bins.contains(&loc))
    }
}

/// The channels, and the samples of each, in the order of the model's bins and cells.
fn channels_of(model: &Model) -> Vec<Channel<'_>> {
    let mut channels: Vec<Channel<'_>> = Vec::new();
    let mut index_of: HashMap<&str, usize> = HashMap::new();
    let mut position_of_bin = Vec::with_capacity(model.channel_of.len());
    for (b, name) in model.channel_of.iter().enumerate() {
        let ci = *index_of.entry(name).or_insert_with(|| {
            channels.push(Channel {
                name,
                bins: Vec::new(),
                samples: Vec::new(),
            });
            channels.len() - 1
        });
        position_of_bin.push((ci, channels[ci].bins.len()));
        channels[ci].bins.push(b);
    }
    let mut sample_index: HashMap<(usize, &str), usize> = HashMap::new();
    for (c, (_, process)) in model.cells.iter().enumerate() {
        let Some(&(ci, loc)) = position_of_bin.get(model.cell_bin[c]) else {
            continue;
        };
        let Channel { bins, samples, .. } = &mut channels[ci];
        let si = *sample_index.entry((ci, process)).or_insert_with(|| {
            samples.push(Sample {
                process,
                slots: vec![None; bins.len()],
            });
            samples.len() - 1
        });
        samples[si].slots[loc] = Some(c);
    }
    channels
}

fn is_renormalised(t: &Template) -> bool {
    t.mode == TemplateMode::Density || (t.log && t.mode != TemplateMode::Unnormalized)
}

fn sum_if_positive(values: &[f64]) -> Option<f64> {
    let sum: f64 = values.iter().sum();
    (sum > 0.0).then_some(sum)
}

/// What a shifted template that is normalised by itself, not by the nominal one, is divided by.
fn own_normalisation(t: &Template, shifted: &[f64]) -> Option<f64> {
    if is_renormalised(t) {
        sum_if_positive(shifted)
    } else {
        None
    }
}

/// What the nominal template of a shape is divided by to give a unit shape.
fn nominal_denominator(t: &Template) -> f64 {
    if is_renormalised(t) {
        sum_if_positive(&t.h0).unwrap_or(1.0)
    } else if t.integral > 0.0 {
        t.integral
    } else {
        1.0
    }
}

/// Compute nominal unit shape factor of each cell (at `theta = 0`, `cell_stats` nominal).
fn nominal_template_shapes(model: &Model) -> (Vec<f64>, Vec<Option<usize>>) {
    let mut shapes = vec![1.0; model.cells.len()];
    let mut cell_template: Vec<Option<usize>> = vec![None; model.cells.len()];
    for (ti, t) in model.templates.iter().enumerate() {
        let denom = nominal_denominator(t);
        for (loc, &c) in t.cells.iter().enumerate() {
            if c < shapes.len() {
                shapes[c] = t.h0.get(loc).copied().unwrap_or(0.0) / denom;
                cell_template[c] = Some(ti);
            }
        }
    }
    (shapes, cell_template)
}

/// The template at +1 and -1 sigma of a morph, in the units of `h0`.
fn morph_variations(t: &Template, m: &Morph, crop_negative: bool) -> (Vec<f64>, Vec<f64>) {
    let shifted = |b: usize, delta: f64| {
        let h0 = t.h0[b];
        if t.log {
            if h0 > 0.0 {
                h0 * delta.exp()
            } else {
                0.0
            }
        } else if crop_negative {
            (h0 + delta).max(0.0)
        } else {
            h0 + delta
        }
    };
    (0..t.h0.len())
        .map(|b| {
            let hi_delta = m.scale * 0.5 * (m.sum[b] + m.diff[b]);
            let lo_delta = m.scale * 0.5 * (m.sum[b] - m.diff[b]);
            (shifted(b, hi_delta), shifted(b, lo_delta))
        })
        .unzip()
}

/// The factor from the units of a (shifted) template to events.
fn events_per_unit(model: &Model, t: &Template, shifted: &[f64]) -> f64 {
    let rate = t
        .cells
        .first()
        .and_then(|&c| model.rate.get(c).copied())
        .unwrap_or(1.0);
    match own_normalisation(t, shifted) {
        Some(sum) => rate / sum,
        None if t.mode == TemplateMode::Density => rate,
        None if t.integral > 0.0 => rate / t.integral,
        None => 1.0,
    }
}

// ============================================================================
// HS3 v0.2 Export: the Document
// ============================================================================

/// A JSON array with one item for each of `items`.
fn json_list<T>(items: &[T], item: impl Fn(&T) -> Value) -> Value {
    Value::Array(items.iter().map(item).collect())
}

fn axis_json(name: &str, min: f64, max: f64) -> Value {
    json!({ "name": name, "min": min, "max": max })
}

fn param_json(name: &str, value: f64, is_const: bool) -> Value {
    json!({ "name": name, "value": value, "const": is_const })
}

/// The axis of a channel, which counts its bins.
fn channel_axes_json(channel: &Channel<'_>) -> Value {
    let nb = channel.bins.len();
    json!([{
        "name": format!("obs_{}", channel.name),
        "min": 0.0,
        "max": nb as f64,
        "nbins": nb,
    }])
}

/// Function and distribution entries of an HS3 document, which the export profiles fill in
/// differently.
struct Hs3Document<'a> {
    ctx: &'a ExportContext<'a>,
    distributions: Vec<Value>,
    functions: Vec<Value>,
    data: Vec<Value>,
    dist_names: Vec<String>,
    data_names: Vec<String>,
    aux_dist_names: Vec<String>,
    domain_axes: Vec<Value>,
    init_params: Vec<Value>,
    aux_observables: HashSet<String>,
}

impl<'a> Hs3Document<'a> {
    /// A document with the parameters of the model and nothing else.
    fn new(ctx: &'a ExportContext<'a>) -> Self {
        let model = ctx.model;
        let mut domain_axes = Vec::with_capacity(model.names.len());
        let mut init_params = Vec::with_capacity(model.names.len());
        for (k, name) in model.names.iter().enumerate() {
            let (lo, hi) = model.bounds[k];
            let (min, max) = finite_json_bounds(lo, hi, model.initial[k]);
            domain_axes.push(axis_json(name, min, max));
            init_params.push(param_json(
                name,
                model.initial[k],
                ctx.const_set.contains(&k),
            ));
        }
        Self {
            ctx,
            distributions: Vec::new(),
            functions: Vec::new(),
            data: Vec::new(),
            dist_names: Vec::new(),
            data_names: Vec::new(),
            aux_dist_names: Vec::new(),
            domain_axes,
            init_params,
            aux_observables: HashSet::new(),
        }
    }

    fn add_channel(&mut self, channel: &Channel<'_>, distribution: Value) {
        let n_obs = &self.ctx.model.n_obs;
        let contents: Vec<f64> = channel.bins.iter().map(|&b| n_obs[b]).collect();
        let data_name = format!("data_{}", channel.name);
        self.data.push(json!({
            "name": data_name,
            "type": "binned",
            "axes": channel_axes_json(channel),
            "contents": contents,
        }));
        self.data_names.push(data_name);
        self.distributions.push(distribution);
        self.dist_names.push(format!("model_{}", channel.name));
    }

    /// Declare the global observable of parameter `k`, once, and return its name.
    fn global_observable(&mut self, k: usize) -> String {
        let model = self.ctx.model;
        let name = format!("{}_obs", self.ctx.param_name(k));
        if self.aux_observables.insert(name.clone()) {
            let value = model.gobs.get(k).copied().unwrap_or(0.0);
            let (lo, hi) = model.gobs_bounds.get(k).copied().unwrap_or(UNBOUNDED);
            let (min, max) = finite_json_bounds(lo, hi, value);
            self.domain_axes.push(axis_json(&name, min, max));
            self.init_params.push(param_json(&name, value, true));
        }
        name
    }

    /// Write the constraints of all parameters except those in `with_unit_gaussian`, for which
    /// the modifiers of the samples already imply a unit Gaussian around 0.
    ///
    /// With `portable_functions`, the entries use only what portable HS3 has. Without, they are
    /// those of the legacy profile.
    fn add_constraints(
        &mut self,
        with_unit_gaussian: &HashSet<usize>,
        mut portable_functions: Option<&mut PortableFuncRegistry>,
    ) -> Result<(), String> {
        let ctx = self.ctx;
        let model = ctx.model;
        let is_portable = portable_functions.is_some();

        // 1. Gaussian & bifurcated-Gaussian constraints
        for c in &model.constraints {
            let is_ignored = ctx.ignored_set.contains(&c.index);
            let is_implied = with_unit_gaussian.contains(&c.index)
                && !c.is_asymmetric()
                && (c.sigma_up - 1.0).abs() < 1e-15
                && c.mean.abs() < 1e-15
                && model.gobs.get(c.index).copied().unwrap_or(0.0).abs() < 1e-15;
            // Only the legacy profile can mark a constraint as ignored.
            if (is_ignored && is_portable) || (is_implied && !is_ignored) {
                continue;
            }
            let param = ctx.param_name(c.index);
            let name = format!("constr_{param}");
            let gobs = self.global_observable(c.index);
            let mut dist = if !c.is_asymmetric() {
                json!({
                    "name": name,
                    "type": HS3_DIST_GAUSSIAN,
                    "x": gobs,
                    "mean": param,
                    "sigma": c.sigma_up,
                })
            } else if is_portable {
                // Exact branch-free bifurcated Gaussian `generic_dist`:
                // NLL = 0.5 * (max(p - obs, 0) / sigma_up)^2 + 0.5 * (max(obs - p, 0) / sigma_down)^2
                let su = fmt_portable_f64(c.sigma_up);
                let sd = fmt_portable_f64(c.sigma_down);
                json!({
                    "name": name,
                    "type": HS3_DIST_GENERIC,
                    "expression": format!(
                        "exp(-0.5*(pow(0.5*(({param} - {gobs})+abs({param} - {gobs}))/{su}, 2)\
                         +pow(0.5*(({gobs} - {param})+abs({gobs} - {param}))/{sd}, 2)))"
                    ),
                })
            } else {
                json!({
                    "name": name,
                    "type": HS3_DIST_BIFURCATED_GAUSSIAN,
                    "x": gobs,
                    "mean": param,
                    "sigma_down": c.sigma_down,
                    "sigma_up": c.sigma_up,
                })
            };
            if !is_portable {
                dist["nominal_mean"] = json!(c.mean);
            }
            if is_ignored {
                dist["ignored"] = json!(true);
            }
            self.distributions.push(dist);
            self.aux_dist_names.push(name);
        }

        // 2. Poisson constraints (gmN & per-process MC-stat Poisson)
        for &k in &model.poisson {
            let is_ignored = ctx.ignored_set.contains(&k);
            if is_ignored && is_portable {
                continue;
            }
            let param = ctx.param_name(k);
            let name = format!("constr_pois_{param}");
            let gobs = self.global_observable(k);
            let mut dist = json!({
                "name": name,
                "type": HS3_DIST_POISSON,
                "x": gobs,
                "mean": param,
            });
            if is_ignored {
                dist["ignored"] = json!(true);
            }
            self.distributions.push(dist);
            self.aux_dist_names.push(name);
        }

        // 3. Formula Gaussian constraints (`constr`)
        for (ci, fc) in model.formula_constraints.iter().enumerate() {
            let function = format!("constr_fn_{ci}_{}", fc.name);
            let name = format!("formula_constr_{ci}_{}", fc.name);
            let mut dist = json!({
                "name": name,
                "type": HS3_DIST_GAUSSIAN,
                "x": 0.0,
                "mean": function,
                "sigma": fc.sigma,
            });
            let params = ctx.param_names(&fc.args);
            if let Some(functions) = portable_functions.as_deref_mut() {
                let what = format!("formula constraint '{}'", fc.name);
                functions.push_formula(function, &fc.expr, &params, &what)?;
            } else {
                self.functions.push(json!({
                    "name": function,
                    "type": "generic_function",
                    "expression": expr_to_string(&fc.expr),
                    "parameters": params,
                    "combine_formula_constraint": fc.name,
                }));
                dist["combine_formula_constraint_name"] = json!(fc.name);
            }
            self.distributions.push(dist);
            self.aux_dist_names.push(name);
        }
        Ok(())
    }

    fn into_json(self, name: &str, global_observables: Vec<Value>) -> Value {
        let likelihood_name = format!("{name}_likelihood");
        json!({
            "metadata": {
                "hs3_version": HS3_VERSION,
                "generator": "hep-combine",
                "name": name,
            },
            "distributions": self.distributions,
            "functions": self.functions,
            "data": self.data,
            "likelihoods": [{
                "name": likelihood_name,
                "distributions": self.dist_names,
                "data": self.data_names,
                "aux_distributions": self.aux_dist_names,
            }],
            "domains": [{
                "name": "default_domain",
                "type": "product_domain",
                "axes": self.domain_axes,
            }],
            "parameter_points": [
                {
                    "name": "default_values",
                    "parameters": self.init_params,
                },
                {
                    "name": "global_observables",
                    "parameters": global_observables,
                }
            ],
            "analyses": [{
                "name": name,
                "likelihood": likelihood_name,
                "domains": ["default_domain"],
                "parameters_of_interest": self.ctx.param_names(&self.ctx.model.pois),
                "init": "default_values",
            }],
        })
    }
}

/// Serialize a finished document with its non-normative `misc` part.
fn finish_hs3_json(mut doc: Value, misc: Value) -> Result<String, String> {
    doc["misc"] = misc;
    serde_json::to_string_pretty(&doc)
        .map_err(|e| format!("export_model_to_hs3_json: failed to serialize JSON: {e}"))
}

// ============================================================================
// HS3 v0.2 Export: Legacy Profile
// ============================================================================

/// `"Gauss"`, unless the nuisance has no constraint. Parameters with one are added to `constrained`.
fn legacy_constraint_type(
    model: &Model,
    k: usize,
    constrained: &mut HashSet<usize>,
) -> &'static str {
    if model.is_flat(k) {
        return "Uniform";
    }
    constrained.insert(k);
    "Gauss"
}

fn legacy_normsys_modifiers(
    ctx: &ExportContext<'_>,
    sample: &Sample<'_>,
    constrained: &mut HashSet<usize>,
    modifiers: &mut Vec<Value>,
) {
    for (k, name) in ctx.model.lnn_names.iter().enumerate() {
        let effects: Vec<Option<(f64, f64)>> = sample
            .slots
            .iter()
            .map(|cell| ctx.lnn_maps[k].get(&(*cell)?).copied())
            .collect();
        let Some(&first) = effects.iter().flatten().next() else {
            continue;
        };
        let is_uniform = sample.cells().all(|(loc, _)| effects[loc] == Some(first));
        let mut data = json!({ "hi": first.0.exp(), "lo": (-first.1).exp() });
        if is_uniform {
            data["log_hi"] = json!(first.0);
            data["log_lo"] = json!(first.1);
        } else {
            let per_bin =
                |value: fn((f64, f64)) -> f64| json_list(&effects, |e| json!(e.map(value)));
            data["hi_bins"] = per_bin(|(log_hi, _)| log_hi.exp());
            data["lo_bins"] = per_bin(|(_, log_lo)| (-log_lo).exp());
            data["log_hi_bins"] = per_bin(|(log_hi, _)| log_hi);
            data["log_lo_bins"] = per_bin(|(_, log_lo)| log_lo);
        }
        modifiers.push(json!({
            "name": name,
            "type": "normsys",
            "parameter": name,
            "constraint": legacy_constraint_type(ctx.model, k, constrained),
            "interpolation": "AsymPow",
            "data": data,
        }));
    }
}

fn legacy_histosys_modifiers(
    model: &Model,
    t: &Template,
    constrained: &mut HashSet<usize>,
    modifiers: &mut Vec<Value>,
) {
    for m in &t.morphs {
        let (hi, lo) = morph_variations(t, m, true);
        let (hi_scale, lo_scale) = (
            events_per_unit(model, t, &hi),
            events_per_unit(model, t, &lo),
        );
        let hi: Vec<f64> = hi.iter().map(|&v| v * hi_scale).collect();
        let lo: Vec<f64> = lo.iter().map(|&v| v * lo_scale).collect();
        modifiers.push(json!({
            "name": m.name,
            "type": "histosys",
            "parameter": model.names.get(m.param).unwrap_or(&m.name),
            "constraint": legacy_constraint_type(model, m.param, constrained),
            "data": {
                "hi": { "contents": hi },
                "lo": { "contents": lo },
            },
            "combine_morph": {
                "scale": m.scale,
                "region": m.region,
                "diff": m.diff,
                "sum": m.sum,
            }
        }));
    }
}

fn legacy_sample_json(
    ctx: &ExportContext<'_>,
    channel: &Channel<'_>,
    sample: &Sample<'_>,
    constrained: &mut HashSet<usize>,
) -> Value {
    let model = ctx.model;
    let nb = sample.slots.len();
    let (contents, errors) = ctx.yields_and_errors(sample, |_, c| {
        model.cell_rate_params[c]
            .iter()
            .filter(|&&rp| ctx.is_gmn(rp))
            .fold(1.0, |product, rp| product * model.gobs[model.n_lnn + rp])
    });
    let mut raw_rates = vec![0.0; nb];
    let mut rel_errs = vec![0.0; nb];
    let mut is_signal = vec![false; nb];
    for (loc, c) in sample.cells() {
        raw_rates[loc] = model.rate[c];
        rel_errs[loc] = model.rel_err[c];
        is_signal[loc] = model.is_signal[c];
    }
    let present: Vec<bool> = sample.slots.iter().map(Option::is_some).collect();

    let mut modifiers: Vec<Value> = Vec::new();
    legacy_normsys_modifiers(ctx, sample, constrained, &mut modifiers);
    let template = ctx.template_of(sample);
    if let Some(t) = template {
        legacy_histosys_modifiers(model, t, constrained, &mut modifiers);
    }
    for factor in ctx.scale_factors(sample) {
        let mut modifier = json!({
            "name": factor.name,
            "type": "normfactor",
            "parameter": factor.name,
            "combine_role": factor.role,
        });
        if !sample.is_covered_by(&factor.bins) {
            modifier["bins"] = json!(factor.bins);
        }
        modifiers.push(modifier);
    }

    // gmN Poisson rateParams
    for (rp, bins) in sample.bins_by(|c| model.cell_rate_params[c].iter().copied()) {
        if !ctx.is_gmn(rp) {
            continue;
        }
        let name = &model.rp_names[rp];
        let n = model.gobs[model.n_lnn + rp];
        let mut vals = vec![0.0; nb];
        for (loc, c) in sample.cells().filter(|(loc, _)| bins.contains(loc)) {
            vals[loc] = model.rate[c] * ctx.nom_shapes[c] * n.max(0.0).sqrt();
        }
        modifiers.push(json!({
            "name": name,
            "type": "shapesys",
            "parameter": name,
            "constraint": "Poisson",
            "data": { "vals": vals },
            "combine_gmn": { "n": n, "bins": bins }
        }));
    }

    // Per-process autoMCStats below threshold (`CellStat`)
    for (cs, loc) in ctx.stats_of(sample) {
        let (kind, constraint, field) = match cs.poisson {
            Some(_) => ("shapesys", "Poisson", "vals"),
            None => ("staterror", "Gauss", "uncertainties"),
        };
        let mut vals = vec![0.0; nb];
        match cs.poisson {
            Some(n_eff) if n_eff > 0.0 => vals[loc] = contents[loc] / n_eff.sqrt(),
            Some(_) => {}
            None => vals[loc] = model.rel_err[cs.cell] * model.rate[cs.cell],
        }
        let name = ctx.param_name(cs.param);
        modifiers.push(json!({
            "name": name,
            "type": kind,
            "parameter": name,
            "constraint": constraint,
            "data": { field: vals },
            "combine_cell_stat": { "bin": loc, "poisson": cs.poisson }
        }));
    }

    // Merged Barlow-Beeston-lite (`autoMCStats`)
    let bins = || channel.bins.iter().enumerate();
    if bins().any(|(loc, &b)| model.bb[b] && rel_errs[loc] > 0.0) {
        modifiers.push(json!({
            "name": format!("staterror_{}", channel.name),
            "type": "staterror",
            "constraint": "Gauss",
            "data": { "uncertainties": errors_with_bb(model, channel, &errors) },
        }));
    }

    json!({
        "name": sample.process,
        "data": { "contents": contents, "errors": errors },
        "modifiers": modifiers,
        "combine_sample": {
            "present": present,
            "raw_rates": raw_rates,
            "rel_err": rel_errs,
            "is_signal": is_signal,
            "template": template.map(|t| json!({
                "mode": template_mode_str(t.mode),
                "log": t.log,
                "h0": t.h0,
                "integral": t.integral,
                "err": t.err,
            })),
        },
    })
}

/// The MC errors of a sample, 0 in bins without a merged MC-statistics parameter.
fn errors_with_bb(model: &Model, channel: &Channel<'_>, errors: &[f64]) -> Vec<f64> {
    channel
        .bins
        .iter()
        .zip(errors)
        .map(|(&b, &error)| if model.bb[b] { error } else { 0.0 })
        .collect()
}

fn legacy_function_json(
    ctx: &ExportContext<'_>,
    name: String,
    expr: &Expr,
    args: &[usize],
    source: (&str, &str),
) -> Value {
    let (source_key, source_name) = source;
    json!({
        "name": name,
        "type": "generic_function",
        "expression": expr_to_string(expr),
        "parameters": ctx.param_names(args),
        source_key: source_name,
    })
}

fn export_model_to_hs3_legacy(model: &Model, name: &str) -> Result<Hs3Export, String> {
    let ctx = ExportContext::new(model);
    let mut doc = Hs3Document::new(&ctx);
    for (fi, fm) in model.formulas.iter().enumerate() {
        let source = ("combine_formula_name", fm.name.as_str());
        let name = formula_name(model, fi);
        doc.functions
            .push(legacy_function_json(&ctx, name, &fm.expr, &fm.args, source));
    }
    for (e, ye) in model.yield_exprs.iter().enumerate() {
        let source = ("combine_yield_expr_name", ye.name.as_str());
        let name = yield_expr_name(model, e);
        doc.functions
            .push(legacy_function_json(&ctx, name, &ye.expr, &ye.args, source));
    }

    let mut constrained: HashSet<usize> = HashSet::new();
    let mut bin_meta: Vec<Value> = Vec::with_capacity(model.bins.len());
    for channel in channels_of(model) {
        let samples: Vec<Value> = channel
            .samples
            .iter()
            .map(|sample| legacy_sample_json(&ctx, &channel, sample, &mut constrained))
            .collect();
        let distribution = json!({
            "name": format!("model_{}", channel.name),
            "type": HS3_DIST_HISTFACTORY,
            "channel": channel.name,
            "axes": channel_axes_json(&channel),
            "samples": samples,
        });
        doc.add_channel(&channel, distribution);
        for &b in &channel.bins {
            let bb_bounds = model.bb_bounds[b].map(|(lo, hi)| {
                let (lo, hi) = finite_json_bounds(lo, hi, model.bb_initial[b]);
                json!([lo, hi])
            });
            bin_meta.push(json!({
                "bin": model.bins[b],
                "channel": channel.name,
                "masked": model.channel_mask[b],
                "bb": model.bb[b],
                "bb_name": model.bb_names[b],
                "bb_gobs": model.bb_gobs[b],
                "bb_initial": model.bb_initial[b],
                "bb_bounds": bb_bounds,
                "bb_frozen": model.bb_frozen[b],
            }));
        }
    }
    doc.add_constraints(&constrained, None)?;

    let global_observables = model.names.iter().enumerate().map(|(k, param)| {
        let (lo, hi) = model.gobs_bounds[k];
        let (lo, hi) = finite_json_bounds(lo, hi, model.gobs[k]);
        json!({
            "name": format!("{param}_obs"),
            "parameter": param,
            "value": model.gobs[k],
            "bounds": [lo, hi],
        })
    });
    let doc = doc.into_json(name, global_observables.collect());
    let misc = json!({
        "hep_combine": {
            "n_lnn": model.n_lnn,
            "n_rp": model.n_rp,
            "lnn_names": model.lnn_names,
            "rp_names": model.rp_names,
            "param_names": model.names,
            "cell_order": json_list(&model.cells, |(b, p)| json!([b, p])),
            "bin_meta": bin_meta,
            "bb_range": model.bb_range,
            "r_max": model.r_max,
            "groups": json_list(&model.groups, |(g, members)| json!({ "name": g, "members": members })),
            "flat_param_prior": model.flat_param_prior,
            "param_attributes": model.param_attributes,
            "ignored_constraints": ctx.param_names(&model.ignored_constraints),
        }
    });
    Ok(Hs3Export {
        json: finish_hs3_json(doc, misc)?,
        warnings: Vec::new(),
    })
}

// ============================================================================
// HS3 v0.2 Export: Portable Profiles
// ============================================================================

/// Maximum active explicit per-sample Barlow-Beeston γ parameters before emitting a diagnostic
/// warning in [`Hs3ExportProfile::PortableExact`].
const PORTABLE_BB_GAMMA_WARN_THRESHOLD: usize = 2_000;

/// Reserved constant unit parameter (`value = 1.0, const = true`) emitted when a bin-varying
/// `shapefactor` leaves some channel bins unmodified in portable HS3 `v0.2`.
const PORTABLE_UNIT_CONST_NAME: &str = "__hc_one";

/// Compute the FIPS 180-4 SHA-256 hex digest of the canonical normative HS3 JSON (strictly
/// excluding top-level `"misc"`).
fn hs3_normative_sha256(doc: &Value) -> Result<String, String> {
    let obj = doc
        .as_object()
        .ok_or_else(|| "hs3_normative_sha256: HS3 root must be a JSON object".to_string())?;
    let normative: Map<String, Value> = obj
        .iter()
        .filter(|(k, _)| *k != "misc")
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let canonical = canonicalize_json_value(&Value::Object(normative));
    let compact = serde_json::to_string(&canonical)
        .map_err(|e| format!("hs3_normative_sha256: failed to serialize canonical JSON: {e}"))?;
    Ok(crate::provenance::sha256_hex(compact.as_bytes()))
}

/// A bound pair with `null` for infinity.
fn bound_pair_to_json(&(lo, hi): &(f64, f64)) -> Value {
    let finite = |v: f64| v.is_finite().then_some(v);
    json!([finite(lo), finite(hi)])
}

/// Build the complete lossless Combine snapshot under `misc.hep_combine`, stamped with
/// `normative_sha256` so self-imports verify exact integrity and fall back strictly to normative
/// HS3 nodes on any tamper or edit.
fn export_hs3_combine_misc_snapshot(
    ctx: &ExportContext<'_>,
    profile: Hs3ExportProfile,
    normative_sha256: &str,
) -> Value {
    let model = ctx.model;
    let profile = match profile {
        Hs3ExportProfile::PortableExact => "portable_exact",
        Hs3ExportProfile::CompactApprox => "compact_approx",
        Hs3ExportProfile::LegacyInline => "legacy_inline",
    };
    let bin_meta: Vec<Value> = (0..model.bins.len())
        .map(|b| {
            json!({
                "bin": model.bins[b],
                "channel": model.channel_of[b],
                "n_obs": model.n_obs[b],
                "masked": model.channel_mask[b],
                "bb": model.bb[b],
                "bb_name": model.bb_names[b],
                "bb_gobs": model.bb_gobs[b],
                "bb_initial": model.bb_initial[b],
                "bb_bounds": model.bb_bounds[b].as_ref().map(bound_pair_to_json),
                "bb_frozen": model.bb_frozen[b],
            })
        })
        .collect();
    let lnn = json_list(&model.lnn, |col| {
        json!({
            "cells": col.cells,
            "log_hi": col.log_hi,
            "log_lo": col.log_lo,
        })
    });
    let formulas = json_list(&model.formulas, |fm| {
        json!({
            "name": fm.name,
            "expr": expr_to_string(&fm.expr),
            "args": fm.args,
            "cells": fm.cells,
        })
    });
    let yield_exprs = json_list(&model.yield_exprs, |ye| {
        json!({
            "name": ye.name,
            "expr": expr_to_string(&ye.expr),
            "args": ye.args,
        })
    });
    let cell_yield_scale = json_list(&model.cell_yield_scale, |scale| match scale {
        YieldScale::One => json!("one"),
        YieldScale::Param(k) => json!({ "param": k }),
        YieldScale::Expr(e) => json!({ "expr": e }),
    });
    let morph_json = |m: &Morph| {
        json!({
            "name": m.name,
            "param": m.param,
            "scale": m.scale,
            "region": m.region,
            "diff": m.diff,
            "sum": m.sum,
        })
    };
    let templates = json_list(&model.templates, |t| {
        json!({
            "cells": t.cells,
            "h0": t.h0,
            "morphs": json_list(&t.morphs, morph_json),
            "mode": template_mode_str(t.mode),
            "log": t.log,
            "integral": t.integral,
            "err": t.err,
        })
    });
    let cell_stats = json_list(&model.cell_stats, |cs| {
        json!({
            "param": cs.param,
            "cell": cs.cell,
            "poisson": cs.poisson,
        })
    });
    let constraints = json_list(&model.constraints, |c| {
        json!({
            "index": c.index,
            "mean": c.mean,
            "sigma_down": c.sigma_down,
            "sigma_up": c.sigma_up,
        })
    });
    let formula_constraints = json_list(&model.formula_constraints, |fc| {
        json!({
            "name": fc.name,
            "expr": expr_to_string(&fc.expr),
            "args": fc.args,
            "sigma": fc.sigma,
        })
    });
    let mc_stat_model = match model.mc_stat_model {
        crate::model::McStatModel::GaussianBbLite => "GaussianBbLite",
        crate::model::McStatModel::GammaBbLite => "GammaBbLite",
    };

    json!({
        "hep_combine": {
            "normative_sha256": normative_sha256,
            "profile": profile,
            "n_lnn": model.n_lnn,
            "n_rp": model.n_rp,
            "lnn_names": model.lnn_names,
            "rp_names": model.rp_names,
            "param_names": model.names,
            "poi": model.poi,
            "pois": model.pois,
            "initial": model.initial,
            "bounds": json_list(&model.bounds, bound_pair_to_json),
            "gobs": model.gobs,
            "gobs_bounds": json_list(&model.gobs_bounds, bound_pair_to_json),
            "constant": model.constant,
            "cell_order": json_list(&model.cells, |(b, p)| json!([b, p])),
            "cell_bin": model.cell_bin,
            "rate": model.rate,
            "rel_err": model.rel_err,
            "is_signal": model.is_signal,
            "bin_meta": bin_meta,
            "lnn": lnn,
            "cell_rate_params": model.cell_rate_params,
            "formulas": formulas,
            "yield_exprs": yield_exprs,
            "cell_yield_scale": cell_yield_scale,
            "templates": templates,
            "cell_stats": cell_stats,
            "constraints": constraints,
            "poisson": model.poisson,
            "formula_constraints": formula_constraints,
            "bb_range": model.bb_range,
            "r_max": model.r_max,
            "groups": json_list(&model.groups, |(g, members)| json!({ "name": g, "members": members })),
            "flat_param_prior": model.flat_param_prior,
            "param_attributes": model.param_attributes,
            "ignored_constraints": ctx.param_names(&model.ignored_constraints),
            "mc_stat_model": mc_stat_model,
        }
    })
}

struct PortableFuncRegistry {
    functions: Vec<Value>,
    seen_names: HashSet<String>,
    /// Signature metadata: `(col, log_hi, log_lo)`
    lnn_sigs: Vec<(usize, f64, f64)>,
    /// Deduplicated sorted `Vec<(col, sig_id)>` -> emitted `lnn_grp_*` function name(s)
    lnn_group_fns: HashMap<Vec<(usize, usize)>, Vec<String>>,
    /// The `(col, sig_id)` pairs of each cell, ascending (zero-rate cells skipped)
    cell_lnn_sigs: Vec<BTreeMap<usize, usize>>,
}

impl PortableFuncRegistry {
    fn build(model: &Model) -> Self {
        let mut lnn_sig_map: HashMap<(usize, u64, u64), usize> = HashMap::new();
        let mut lnn_sigs: Vec<(usize, f64, f64)> = Vec::new();
        let mut cell_lnn_sigs = vec![BTreeMap::new(); model.cells.len()];

        for (k, col) in model.structure.lnn.iter().enumerate() {
            for (i, &c) in col.cells.iter().enumerate() {
                let c = c as usize;
                if c >= model.rate.len() || model.rate[c] == 0.0 {
                    continue;
                }
                let lhi = col.log_hi[i];
                let llo = col.log_lo[i];
                if lhi == 0.0 && llo == 0.0 {
                    continue;
                }
                let key = (k, canon_f64_bits(lhi), canon_f64_bits(llo));
                let sig_id = *lnn_sig_map.entry(key).or_insert_with(|| {
                    lnn_sigs.push((k, lhi, llo));
                    lnn_sigs.len() - 1
                });
                cell_lnn_sigs[c].insert(k, sig_id);
            }
        }

        Self {
            functions: Vec::new(),
            seen_names: HashSet::new(),
            lnn_sigs,
            lnn_group_fns: HashMap::new(),
            cell_lnn_sigs,
        }
    }

    fn push_generic(&mut self, name: String, expression: String) {
        if self.seen_names.insert(name.clone()) {
            self.functions.push(json!({
                "name": name,
                "type": "generic_function",
                "expression": expression,
            }));
        }
    }

    /// Add a formula of the model with named variables, never `@k`, `^` or `?:`.
    /// `what` is how an error text calls it.
    fn push_formula(
        &mut self,
        name: String,
        expr: &Expr,
        params: &[String],
        what: &str,
    ) -> Result<(), String> {
        let ctx = format!("export_model_to_hs3_json: {what}");
        self.push_generic(name, expr_to_portable_string(expr, params, &ctx)?);
        Ok(())
    }

    fn ensure_smooth(&mut self, th: &str) {
        let c_name = format!("clamp2_{th}");
        let s_name = format!("smooth_{th}");
        self.push_generic(c_name.clone(), format!("0.5*(abs(2*{th}+1)-abs(2*{th}-1))"));
        self.push_generic(
            s_name,
            format!("0.125*{c_name}*({c_name}*{c_name}*(3*{c_name}*{c_name}-10)+15)"),
        );
    }

    fn format_lnn_term(&mut self, model: &Model, sig_id: usize) -> String {
        let (k, lhi, llo) = self.lnn_sigs[sig_id];
        let th = model
            .lnn_names
            .get(k)
            .map(String::as_str)
            .unwrap_or("theta");
        let avg = 0.5 * (lhi + llo);
        let hd = 0.5 * (lhi - llo);
        let avg_s = fmt_portable_f64(avg);
        if hd.abs() <= 1e-14 * avg.abs().max(1.0) {
            format!("{th}*{avg_s}")
        } else {
            self.ensure_smooth(th);
            let hd_s = fmt_portable_f64(hd);
            format!("{th}*({avg_s}+{hd_s}*smooth_{th})")
        }
    }

    fn ensure_single_sig_fn(&mut self, model: &Model, sig_id: usize) -> String {
        let fn_name = format!("lnn_sig_{sig_id}");
        if !self.seen_names.contains(&fn_name) {
            let term = self.format_lnn_term(model, sig_id);
            self.push_generic(fn_name.clone(), format!("exp({term})"));
        }
        fn_name
    }

    fn ensure_group_fns(&mut self, model: &Model, group_key: Vec<(usize, usize)>) -> Vec<String> {
        if let Some(existing) = self.lnn_group_fns.get(&group_key) {
            return existing.clone();
        }
        // Chunk very wide lnN groups (at most 32 terms per exp) so downstream symbolic parsers
        // never hit recursion limits while keeping 1 exp() per sample for standard models.
        const MAX_TERMS_PER_EXP: usize = 32;
        let base_gid = self.lnn_group_fns.len();
        let mut names = Vec::new();
        for (chunk_idx, chunk) in group_key.chunks(MAX_TERMS_PER_EXP).enumerate() {
            let fn_name = if group_key.len() <= MAX_TERMS_PER_EXP {
                format!("lnn_grp_{base_gid}")
            } else {
                format!("lnn_grp_{base_gid}_{chunk_idx}")
            };
            let mut terms = Vec::with_capacity(chunk.len());
            for &(_, sig_id) in chunk {
                terms.push(self.format_lnn_term(model, sig_id));
            }
            self.push_generic(fn_name.clone(), format!("exp({})", terms.join("+")));
            names.push(fn_name);
        }
        self.lnn_group_fns.insert(group_key, names.clone());
        names
    }
}

/// The state of a portable export while its channels are written.
struct PortableExport<'a> {
    ctx: &'a ExportContext<'a>,
    profile: Hs3ExportProfile,
    funcs: PortableFuncRegistry,
    /// Parameters of `histosys` modifiers, which imply a unit Gaussian constraint.
    hf_gauss_params: HashSet<usize>,
    /// Per-sample Barlow-Beeston γ parameters, and whether each is constant.
    gammas: Vec<(String, bool)>,
    needs_unit_const: bool,
    warnings: Vec<String>,
}

impl PortableExport<'_> {
    /// A factor of each bin, constant 1 where it is `None`. HS3 has no key to skip bins.
    fn shapefactor(&mut self, name: String, bin_factors: Vec<Option<String>>) -> Value {
        self.needs_unit_const |= bin_factors.iter().any(Option::is_none);
        let params: Vec<String> = bin_factors
            .into_iter()
            .map(|factor| factor.unwrap_or_else(|| PORTABLE_UNIT_CONST_NAME.to_string()))
            .collect();
        json!({ "name": name, "type": "shapefactor", "parameters": params })
    }

    /// One factor as `normfactor` if it acts on all bins of the sample, or else as `shapefactor`.
    fn factor(&mut self, channel: &str, sample: &Sample<'_>, name: &str, bins: &[usize]) -> Value {
        if sample.is_covered_by(bins) {
            return json!({ "name": name, "type": "normfactor", "parameter": name });
        }
        let bin_factors = (0..sample.slots.len())
            .map(|loc| bins.contains(&loc).then(|| name.to_string()))
            .collect();
        self.shapefactor(
            format!("sf_{channel}_{}_{name}", sample.process),
            bin_factors,
        )
    }

    /// Branch-free lnN `generic_function`s: one per group of columns that act on all bins alike.
    fn lnn_modifiers(&mut self, channel: &str, sample: &Sample<'_>) -> Vec<Value> {
        let model = self.ctx.model;
        let mut modifiers = Vec::new();
        let columns: BTreeSet<usize> = sample
            .cells()
            .flat_map(|(_, c)| self.funcs.cell_lnn_sigs[c].keys().copied())
            .collect();
        let mut uniform_sigs: Vec<(usize, usize)> = Vec::new();
        for k in columns {
            let sig_of = |cell: &Option<usize>| self.funcs.cell_lnn_sigs[(*cell)?].get(&k).copied();
            let sigs: Vec<Option<usize>> = sample.slots.iter().map(sig_of).collect();
            let Some(&first) = sigs.iter().flatten().next() else {
                continue;
            };
            if sample.cells().all(|(loc, _)| sigs[loc] == Some(first)) {
                uniform_sigs.push((k, first));
                continue;
            }
            let bin_factors = sigs
                .into_iter()
                .map(|sig| Some(self.funcs.ensure_single_sig_fn(model, sig?)))
                .collect();
            let lnn_name = model.lnn_names.get(k).map(String::as_str).unwrap_or("lnn");
            let name = format!("lnn_sf_{channel}_{}_{lnn_name}", sample.process);
            modifiers.push(self.shapefactor(name, bin_factors));
        }
        if !uniform_sigs.is_empty() {
            for name in self.funcs.ensure_group_fns(model, uniform_sigs) {
                modifiers.push(json!({ "name": name, "type": "normfactor", "parameter": name }));
            }
        }
        modifiers
    }

    /// Everything that multiplies the yields of a sample.
    fn multiplicative_modifiers(&mut self, channel: &str, sample: &Sample<'_>) -> Vec<Value> {
        let ctx = self.ctx;
        let model = ctx.model;
        let mut modifiers = self.lnn_modifiers(channel, sample);
        for factor in ctx.scale_factors(sample) {
            modifiers.push(self.factor(channel, sample, &factor.name, &factor.bins));
        }
        // gmN Poisson rateParams: exact scaling, with an explicit `poisson_dist` constraint
        for (rp, bins) in sample.bins_by(|c| model.cell_rate_params[c].iter().copied()) {
            if !ctx.is_gmn(rp) {
                continue;
            }
            let rp_name = &model.rp_names[rp];
            let n = model.gobs[model.n_lnn + rp];
            let mut name = rp_name.clone();
            if n > 0.0 {
                name = format!("gmn_scale_{rp_name}");
                let expression = format!("({rp_name} / {})", fmt_portable_f64(n));
                self.funcs.push_generic(name.clone(), expression);
            }
            modifiers.push(self.factor(channel, sample, &name, &bins));
        }
        // Per-process autoMCStats below threshold (`CellStat`)
        for (cs, loc) in ctx.stats_of(sample) {
            let param = ctx.param_name(cs.param);
            let expression = match cs.poisson {
                Some(n_eff) if n_eff > 0.0 => format!("({param} / {})", fmt_portable_f64(n_eff)),
                Some(_) => "0.0".to_string(),
                None => {
                    let shape = ctx.nom_shapes[cs.cell];
                    let coeff = if shape > 0.0 {
                        model.rel_err[cs.cell] / shape
                    } else {
                        0.0
                    };
                    format!("(1.0 + ({} * {param}))", fmt_portable_f64(coeff))
                }
            };
            let name = format!("cellstat_{param}");
            self.funcs.push_generic(name.clone(), expression);
            modifiers.push(self.factor(channel, sample, &name, &[loc]));
        }
        modifiers
    }

    /// Template vertical shape morphing (`histosys`, standard HS3 `code4p`).
    fn histosys_modifiers(&mut self, sample: &Sample<'_>, contents: &[f64]) -> Vec<Value> {
        let model = self.ctx.model;
        let Some(t) = self.ctx.template_of(sample) else {
            return Vec::new();
        };
        let mut modifiers = Vec::with_capacity(t.morphs.len());
        for m in &t.morphs {
            let (hi, lo) = morph_variations(t, m, false);
            let hi_scale = events_per_unit(model, t, &hi);
            let lo_scale = events_per_unit(model, t, &lo);
            let mut hi_contents = vec![0.0; sample.slots.len()];
            let mut lo_contents = vec![0.0; sample.slots.len()];
            for (loc, c) in sample.cells() {
                let (up, down) = match t.cells.iter().position(|&tc| tc == c) {
                    Some(b) => (hi[b] * hi_scale, lo[b] * lo_scale),
                    None => (contents[loc], contents[loc]),
                };
                hi_contents[loc] = up;
                lo_contents[loc] = down;
            }
            if !model.is_flat(m.param) {
                self.hf_gauss_params.insert(m.param);
            }
            modifiers.push(json!({
                "name": m.name,
                "type": "histosys",
                "parameter": model.names.get(m.param).unwrap_or(&m.name),
                "constraint": "Gauss",
                "data": {
                    "hi": { "contents": hi_contents },
                    "lo": { "contents": lo_contents },
                    "interpolation": "code4p",
                }
            }));
        }
        modifiers
    }

    /// The samples of a process: itself and, if it has both `staterror` and `histosys`, a twin.
    fn sample_jsons(
        &mut self,
        channel: &Channel<'_>,
        sample: &Sample<'_>,
    ) -> (Value, Option<Value>, bool) {
        let ctx = self.ctx;
        let model = ctx.model;
        let ch_name = channel.name;
        let process = sample.process;
        let (contents, mut errors) = ctx.yields_and_errors(sample, |_, c| {
            model.cell_rate_params[c]
                .iter()
                .filter(|&&rp| ctx.is_gmn(rp) && model.gobs[model.n_lnn + rp] > 0.0)
                .fold(1.0, |product, rp| product * model.gobs[model.n_lnn + rp])
        });
        let mut modifiers = self.multiplicative_modifiers(ch_name, sample);
        let mut histosys = self.histosys_modifiers(sample, &contents);

        // Barlow-Beeston-lite `autoMCStats` (`staterror`)
        let has_bb = sample.cells().any(|(loc, c)| {
            model.bb[channel.bins[loc]] && model.rel_err[c] > 0.0 && errors[loc] > 0.0
        });
        let bb_errors = errors_with_bb(model, channel, &errors);
        let mut twin = None;
        if has_bb && self.profile == Hs3ExportProfile::PortableExact {
            // Nominal / zero-nominal twin split when this sample carries BOTH
            // `staterror` AND `histosys`: ensures multiplicative γ acts ONLY on the
            // nominal template (matching Combine's MC error variance scaling).
            if !histosys.is_empty() {
                let mut twin_modifiers = modifiers.clone();
                for mut shifted in std::mem::take(&mut histosys) {
                    shift_histosys(&mut shifted, &contents, -1.0);
                    twin_modifiers.push(shifted);
                }
                let zeros = vec![0.0; contents.len()];
                twin = Some(json!({
                    "name": format!("{process}__shape"),
                    "data": { "contents": zeros, "errors": zeros },
                    "modifiers": twin_modifiers,
                }));
            }
            let mut gamma_names = Vec::with_capacity(contents.len());
            for (loc, (&error, &content)) in bb_errors.iter().zip(&contents).enumerate() {
                let name = format!("gamma_model_{ch_name}_{process}_bin{loc}");
                let is_const = !(error > 0.0 && content > 0.0);
                self.gammas.push((name.clone(), is_const));
                gamma_names.push(name);
            }
            modifiers.push(json!({
                "name": format!("staterror_model_{ch_name}_{process}"),
                "type": "staterror",
                "parameters": gamma_names,
                "constraint": "Gauss",
                "data": { "uncertainties": bb_errors },
            }));
        }
        modifiers.extend(histosys);
        if self.profile == Hs3ExportProfile::CompactApprox {
            if has_bb {
                modifiers.push(json!({
                    "name": format!("staterror_{ch_name}"),
                    "type": "staterror",
                    "constraint": "Gauss",
                }));
            }
            // Zero errors where `bb[b]` is false, so that `pyhs3` lite mode only applies BB-lite to
            // bins with `model.bb[b] == true`.
            errors = bb_errors;
        }
        let nominal = json!({
            "name": process,
            "data": { "contents": contents, "errors": errors },
            "modifiers": modifiers,
        });
        (nominal, twin, has_bb)
    }

    fn channel_json(&mut self, channel: &Channel<'_>) -> Value {
        let mut samples = Vec::with_capacity(channel.samples.len());
        let mut twins = Vec::new();
        let mut channel_has_bb = false;
        for sample in &channel.samples {
            let (nominal, twin, has_bb) = self.sample_jsons(channel, sample);
            samples.push(nominal);
            twins.extend(twin);
            channel_has_bb |= has_bb;
        }
        samples.extend(twins);

        let mut distribution = json!({
            "name": format!("model_{}", channel.name),
            "type": HS3_DIST_HISTFACTORY,
        });
        if channel_has_bb && self.profile == Hs3ExportProfile::PortableExact {
            distribution["barlow_beeston_method"] = json!("full");
        } else if channel_has_bb {
            distribution["barlow_beeston_method"] = json!("lite");
            self.warnings.push(format!(
                "CompactApprox HS3 export uses shared-gamma channel-level staterror \
                 (barlow_beeston_method=\"lite\") for autoMCStats in channel '{}'; \
                 this approximates Combine's per-process variance scaling",
                channel.name
            ));
        }
        distribution["axes"] = channel_axes_json(channel);
        distribution["samples"] = Value::Array(samples);
        distribution
    }
}

/// Add `sign * nominal` to the `hi` and `lo` contents of a `histosys` modifier.
fn shift_histosys(histosys: &mut Value, nominal: &[f64], sign: f64) {
    for side in ["/data/hi/contents", "/data/lo/contents"] {
        let contents = histosys.pointer_mut(side).and_then(Value::as_array_mut);
        for (item, nominal) in contents.into_iter().flatten().zip(nominal) {
            if let Some(v) = item.as_f64() {
                *item = json!(v + sign * nominal);
            }
        }
    }
}

/// Pass a document through JSON text until that no longer changes it, so that its serialized float
/// representations are a strict fixed point of `to_string_pretty` -> `from_str`. This guarantees
/// identical `normative_sha256` across export and self-import even when `serde_json` parses
/// 17-digit decimals to their 1-ULP 16-digit neighbor.
fn stabilized_json(doc: &Value) -> Result<Value, String> {
    let to_text = |doc: &Value| {
        serde_json::to_string(doc).map_err(|e| {
            format!("export_model_to_hs3_json: failed to serialize normative JSON: {e}")
        })
    };
    let from_text = |text: &str| -> Result<Value, String> {
        serde_json::from_str(text).map_err(|e| {
            format!("export_model_to_hs3_json: failed to normalize normative JSON: {e}")
        })
    };
    let mut text = to_text(doc)?;
    let mut doc = from_text(&text)?;
    for _ in 1..4 {
        let next = to_text(&doc)?;
        if next == text {
            break;
        }
        doc = from_text(&next)?;
        text = next;
    }
    Ok(doc)
}

fn export_model_to_hs3_portable(
    model: &Model,
    name: &str,
    profile: Hs3ExportProfile,
) -> Result<Hs3Export, String> {
    if !model.exotic_constraints.is_empty() {
        return Err(format!(
            "export_model_to_hs3_json: model contains {} exotic constraint(s) (gmM/trG/unif/dFD) \
             which have no standard portable HS3 v0.2 encoding; use Hs3ExportProfile::LegacyInline",
            model.exotic_constraints.len()
        ));
    }
    let ctx = ExportContext::new(model);
    let mut export = PortableExport {
        ctx: &ctx,
        profile,
        funcs: PortableFuncRegistry::build(model),
        hf_gauss_params: HashSet::new(),
        gammas: Vec::new(),
        needs_unit_const: false,
        warnings: Vec::new(),
    };
    for (fi, fm) in model.formulas.iter().enumerate() {
        let what = format!("formula rateParam '{}'", fm.name);
        let params = ctx.param_names(&fm.args);
        export
            .funcs
            .push_formula(formula_name(model, fi), &fm.expr, &params, &what)?;
    }
    for (e, ye) in model.yield_exprs.iter().enumerate() {
        let what = format!("yield expression '{}'", ye.name);
        let params = ctx.param_names(&ye.args);
        export
            .funcs
            .push_formula(yield_expr_name(model, e), &ye.expr, &params, &what)?;
    }

    let mut doc = Hs3Document::new(&ctx);
    for channel in channels_of(model) {
        let distribution = export.channel_json(&channel);
        doc.add_channel(&channel, distribution);
    }
    let n_active_gammas = export
        .gammas
        .iter()
        .filter(|(_, is_const)| !is_const)
        .count();
    if n_active_gammas > PORTABLE_BB_GAMMA_WARN_THRESHOLD {
        export.warnings.push(format!(
            "PortableExact HS3 export emitted {n_active_gammas} explicit per-sample Barlow-Beeston \
             gamma parameters (> {PORTABLE_BB_GAMMA_WARN_THRESHOLD}); consider Hs3ExportProfile::CompactApprox \
             if downstream symbolic compilation becomes slow"
        ));
    }

    doc.add_constraints(&export.hf_gauss_params, Some(&mut export.funcs))?;
    doc.functions = export.funcs.functions;
    for (gamma, is_const) in &export.gammas {
        doc.domain_axes.push(axis_json(gamma, 1e-3, 10.0));
        doc.init_params.push(param_json(gamma, 1.0, *is_const));
    }
    if export.needs_unit_const {
        doc.domain_axes
            .push(axis_json(PORTABLE_UNIT_CONST_NAME, 1.0, 1.0));
        doc.init_params
            .push(param_json(PORTABLE_UNIT_CONST_NAME, 1.0, true));
    }

    // Strictly normative parameter points: no custom `parameter`/`bounds` keys.
    let global_observables = (model.names.iter().zip(&model.gobs))
        .map(|(param, &value)| param_json(&format!("{param}_obs"), value, true))
        .collect();
    let doc = stabilized_json(&doc.into_json(name, global_observables))?;
    let normative_sha256 = hs3_normative_sha256(&doc)?;
    let misc = export_hs3_combine_misc_snapshot(&ctx, profile, &normative_sha256);
    Ok(Hs3Export {
        json: finish_hs3_json(doc, misc)?,
        warnings: export.warnings,
    })
}

/// Export a binned [`Model`] to an official HS3 `v0.2` JSON string using the selected
/// [`Hs3ExportProfile`], returning both the JSON payload and any diagnostic/approximation warnings.
pub fn export_model_to_hs3_json_with_profile(
    model: &Model,
    name: &str,
    profile: Hs3ExportProfile,
) -> Result<Hs3Export, String> {
    if model.bins.is_empty() {
        return Err("export_model_to_hs3_json: model has no bins".into());
    }
    match profile {
        Hs3ExportProfile::PortableExact | Hs3ExportProfile::CompactApprox => {
            export_model_to_hs3_portable(model, name, profile)
        }
        Hs3ExportProfile::LegacyInline => export_model_to_hs3_legacy(model, name),
    }
}

/// Typed variant of [`export_model_to_hs3_json_with_profile`].
pub fn export_model_to_hs3_json_with_profile_typed(
    model: &Model,
    name: &str,
    profile: Hs3ExportProfile,
) -> EngineResult<Hs3Export> {
    export_model_to_hs3_json_with_profile(model, name, profile)
        .map_err(|e| EngineError::workspace("hs3_export", e))
}

/// Export a binned [`Model`] to an official HS3 `v0.2` JSON string using the default
/// [`Hs3ExportProfile::PortableExact`] profile (`pyhs3` + ROOT compatible, exact Combine parity,
/// SHA-256 guarded `misc.hep_combine` self-round-trip).
pub fn export_model_to_hs3_json(model: &Model, name: &str) -> Result<String, String> {
    export_model_to_hs3_json_with_profile(model, name, Hs3ExportProfile::PortableExact)
        .map(|e| e.json)
}

/// Export a binned [`Model`] directly to an official HS3 `v0.2` JSON string
/// (alias for [`export_model_to_hs3_json`]).
pub fn model_to_hs3(model: &Model, name: &str) -> Result<String, String> {
    export_model_to_hs3_json(model, name)
}

/// Typed variant of [`model_to_hs3`].
pub fn model_to_hs3_typed(model: &Model, name: &str) -> EngineResult<String> {
    export_model_to_hs3_json_with_profile_typed(model, name, Hs3ExportProfile::PortableExact)
        .map(|e| e.json)
}

/// Export a parametric [`crate::workspace::RooWorkspaceGraph`] to HS3 `v0.2` JSON under the
/// requested [`Hs3ExportProfile`], refusing `RooMultiPdf` / discrete profiling in portable modes
/// with a clear diagnostic.
pub fn export_workspace_to_hs3_json_with_profile(
    graph: &crate::workspace::RooWorkspaceGraph,
    profile: Hs3ExportProfile,
) -> Result<String, String> {
    if profile != Hs3ExportProfile::LegacyInline {
        let mut multipdfs: Vec<&str> = graph
            .pdfs
            .iter()
            .filter_map(|(name, pdef)| {
                if matches!(pdef, crate::workspace::RooPdfDef::MultiPdf { .. }) {
                    Some(name.as_str())
                } else {
                    None
                }
            })
            .collect();
        multipdfs.sort_unstable();
        if !multipdfs.is_empty() || !graph.discrete_params.is_empty() {
            return Err(format!(
                "export_workspace_to_hs3_json_with_profile: workspace '{}' contains RooMultiPdf \
                 discrete-profiling construct(s) (pdfs=[{}], discrete_params=[{}]) which have no \
                 normative HS3 v0.2 representation in portable/pyhs3 mode; use \
                 Hs3ExportProfile::LegacyInline or export_hs3_json for lossless hep-combine round-trips",
                graph.name,
                multipdfs.join(", "),
                graph.discrete_params.join(", ")
            ));
        }
    }
    crate::workspace::export_hs3_json(graph)
}

// ============================================================================
// Direct Datacard <-> pyhf / HS3 Open-Oracle Codec Helpers (REV-PHYS-16)
// ============================================================================

/// Build a binned [`Model`] from a [`Datacard`], expanding `shapes` histograms when present.
fn build_model_from_datacard(card: &Datacard, mass: &str) -> Result<Model, String> {
    if let Some((expanded, mc, extra)) = crate::shapes::expand(card, mass, &crate::quiet)? {
        Model::build(&expanded, Some(&mc), Some(extra)).map_err(String::from)
    } else {
        Model::new(card, None).map_err(String::from)
    }
}

/// Export a binned [`Model`] directly to a schema-valid `pyhf` `v1.0.0` JSON workspace string.
///
/// Alias for [`export_pyhf_json`] completing the `REV-PHYS-16` open-oracle codec API.
pub fn model_to_pyhf(model: &Model) -> Result<String, String> {
    export_pyhf_json(model)
}

/// Typed variant of [`model_to_pyhf`] returning [`EngineError::Unsupported`] for unsupported
/// Combine constructs (`REV-41`).
pub fn model_to_pyhf_typed(model: &Model) -> EngineResult<String> {
    export_pyhf_json_with_warnings_typed(model).map(|e| e.json)
}

/// Export a Combine [`Datacard`] (counting or multi-bin shapes with `lnN`, `lnU`, `shape*`,
/// `autoMCStats`, `gmN`, `rateParam`) directly to a schema-valid `pyhf` `v1.0.0` JSON string.
///
/// `mass` substitutes `$MASS` in any `shapes` line (Combine's default is `"120"`).
pub fn datacard_to_pyhf(card: &Datacard, mass: &str) -> Result<String, String> {
    let model = build_model_from_datacard(card, mass)?;
    export_pyhf_json(&model)
}

/// Export a Combine [`Datacard`] directly to an official HS3 `v0.2` JSON string.
///
/// `mass` substitutes `$MASS` in any `shapes` line and `name` sets the HS3 analysis/model name.
pub fn datacard_to_hs3(card: &Datacard, mass: &str, name: &str) -> Result<String, String> {
    let model = build_model_from_datacard(card, mass)?;
    export_model_to_hs3_json(&model, name)
}

/// Convert an ATLAS/HEPData `pyhf` `v1.0.0` JSON workspace into a Combine [`Datacard`].
///
/// Preserves bins, observations, processes, yields, signal designations, `lnN` (`normsys`),
/// `rateParam` (`normfactor`/`shapefactor`/`lumi`), Gaussian `param` constraints, `gmN`
/// (`shapesys`), `autoMCStats` declarations (`staterror`), and `constants` (`fixed`).
///
/// For `pyhf` workspaces with `histosys` or `staterror` modifiers (which require in-memory
/// histogram templates / MC errors beyond plain counting text cards), use [`import_pyhf_json`]
/// directly to obtain the exact full [`Model`].
pub fn pyhf_to_datacard(json_str: &str) -> Result<Datacard, String> {
    let model = import_pyhf_json(json_str)?;
    // `PHYS-23`: Refuse workspaces with `histosys` or `staterror` rather than silently dropping
    // shape variations or emitting `autoMCStats` with no histogram MC errors behind it.
    if !model.templates.is_empty() {
        return Err(
            "pyhf_to_datacard: cannot convert pyhf workspace containing 'histosys' shape modifiers \
             into a text-only Datacard without dropping shape variations; use import_pyhf_json directly"
                .into(),
        );
    }
    if model.bb.iter().any(|&b| b) {
        return Err(
            "pyhf_to_datacard: cannot convert pyhf workspace containing 'staterror' modifiers \
             into a text-only Datacard without dropping MC statistical uncertainties; use import_pyhf_json directly"
                .into(),
        );
    }
    let (nom_shapes, _) = nominal_template_shapes(&model);

    let rates: Vec<f64> = (0..model.cells.len())
        .map(|c| model.rate[c] * nom_shapes[c])
        .collect();

    let mut signals: HashSet<String> = HashSet::new();
    for (c, (_, proc_name)) in model.cells.iter().enumerate() {
        if model.is_signal[c] {
            signals.insert(proc_name.clone());
        }
    }

    // Assign Combine process IDs: <= 0 for signals (0, -1, ...), >= 1 for backgrounds (1, 2, ...)
    let mut proc_id_map: HashMap<String, i64> = HashMap::new();
    let mut next_sig_id: i64 = 0;
    let mut next_bkg_id: i64 = 1;
    let mut process_ids: Vec<i64> = Vec::with_capacity(model.cells.len());
    for (_, proc_name) in &model.cells {
        let id = *proc_id_map.entry(proc_name.clone()).or_insert_with(|| {
            if signals.contains(proc_name) {
                let v = next_sig_id;
                next_sig_id -= 1;
                v
            } else {
                let v = next_bkg_id;
                next_bkg_id += 1;
                v
            }
        });
        process_ids.push(id);
    }

    let mut systematics: Vec<String> = Vec::new();
    let mut first_kinds: Vec<String> = Vec::new();

    // 1. Log-normal systematics (`normsys`)
    let mut lognormals: Vec<LogNormal> = Vec::new();
    for (k, name) in model.lnn_names.iter().enumerate() {
        let col = &model.lnn[k];
        if col.cells.is_empty() {
            continue;
        }
        let effects: Vec<Effect> = col
            .cells
            .iter()
            .enumerate()
            .map(|(i, &c)| Effect {
                cell: c as usize,
                kappa_down: (-col.log_lo[i]).exp(),
                kappa_up: col.log_hi[i].exp(),
            })
            .collect();
        let flat = model.is_flat(k);
        lognormals.push(LogNormal {
            name: name.clone(),
            effects,
            flat,
        });
        systematics.push(name.clone());
        first_kinds.push(if flat { "lnU" } else { "lnN" }.to_string());
    }

    // 2. Rate parameters & Gaussian constraints (`normfactor`, `shapefactor`, `lumi`)
    let mut rate_params: Vec<RateParam> = Vec::new();
    let mut params: Vec<Param> = Vec::new();
    for (j, rp_name) in model.rp_names.iter().enumerate() {
        let p_idx = model.n_lnn + j;
        let targets: Vec<(String, String)> = model.rate_param_cells[j]
            .iter()
            .map(|&c| {
                (
                    model.bins[model.cell_bin[c]].clone(),
                    model.cells[c].1.clone(),
                )
            })
            .collect();
        let (lo, hi) = model.bounds[p_idx];
        let bounds = if lo.is_finite() || hi.is_finite() {
            Some((lo, hi))
        } else {
            None
        };
        rate_params.push(RateParam {
            name: rp_name.clone(),
            targets,
            initial: model.initial[p_idx],
            bounds,
        });
        if let Some(c) = model.constraints.iter().find(|c| c.index == p_idx) {
            params.push(Param {
                name: rp_name.clone(),
                mean: c.mean,
                sigma_down: c.sigma_down,
                sigma_up: c.sigma_up,
                range: bounds,
            });
            systematics.push(rp_name.clone());
            first_kinds.push("param".to_string());
        }
    }

    // 3. Poisson MC-stat / shapesys -> gmN
    let mut gammas: Vec<Gamma> = Vec::new();
    for &p_idx in &model.poisson {
        let cs_hits: Vec<(usize, f64)> = model
            .cell_stats
            .iter()
            .filter_map(|cs| {
                if cs.param == p_idx {
                    cs.poisson.map(|n_eff| (cs.cell, n_eff))
                } else {
                    None
                }
            })
            .collect();
        if cs_hits.is_empty() {
            continue;
        }
        let n_eff = cs_hits[0].1;
        if n_eff <= 0.0 {
            continue;
        }
        let alphas: Vec<(usize, f64)> = cs_hits
            .iter()
            .map(|&(cell, _)| (cell, rates[cell] / n_eff))
            .collect();
        let gname = model.names[p_idx].clone();
        gammas.push(Gamma {
            name: gname.clone(),
            n: n_eff,
            alphas,
        });
        systematics.push(gname);
        first_kinds.push("gmN".to_string());
    }

    // 4. Merged BB-lite staterror -> autoMCStats declarations
    let mut auto_mc_stats: Vec<AutoMcStats> = Vec::new();
    let mut seen_bb_ch: HashSet<String> = HashSet::new();
    for (j, &is_bb) in model.bb.iter().enumerate() {
        if is_bb {
            let ch = &model.channel_of[j];
            if seen_bb_ch.insert(ch.clone()) {
                auto_mc_stats.push(AutoMcStats {
                    channel: ch.clone(),
                    threshold: 0.0,
                    include_signal: true,
                    hist_mode: 1,
                });
            }
        }
    }

    // 5. Fixed/constant parameters
    let constants: Vec<String> = model
        .constant
        .iter()
        .filter_map(|&k| model.names.get(k).cloned())
        .collect();

    Ok(Datacard {
        path: "pyhf.json".to_string(),
        bins: model.structure.bins.clone(),
        observation: model.n_obs,
        cells: model.structure.cells.clone(),
        rates,
        signals,
        shapes: Vec::new(),
        lognormals,
        rate_params,
        params,
        auto_mc_stats,
        gammas,
        shape_systs: Vec::new(),
        formulas: Vec::new(),
        ext_args: Vec::new(),
        constants,
        groups: Vec::new(),
        systematics,
        first_kinds,
        constrs: Vec::new(),
        discretes: Vec::new(),
        nuisance_edits: Vec::new(),
        frozen_nuisances: Vec::new(),
        shape_rename_map: HashMap::new(),
        param_rename_map: HashMap::new(),
        flipped_shapes: HashSet::new(),
        shape_opt_asym: HashMap::new(),
        process_ids,
        flat_params: Vec::new(),
        nofloat: HashSet::new(),
        edits_applied: false,
    })
}
