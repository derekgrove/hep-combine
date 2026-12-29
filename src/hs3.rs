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

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::ops::Range;

use serde_json::{json, Map, Value};

use crate::datacard::{AutoMcStats, Datacard, Effect, Gamma, LogNormal, Param, RateParam};
use crate::error::{EngineError, EngineResult};
use crate::formula::{CmpOp, Expr, LogicOp};
use crate::model::{
    CellStat, Constraint, Formula, FormulaConstraint, LnNColumn, McStatModel, Model, ModelOverlay,
    ModelStructure, Morph, Template, TemplateMode, YieldExpr, YieldScale,
};
use crate::workspace::declarative::schema::{
    scan_formula_ident, PdfKind, HS3_DIST_BIFURCATED_GAUSSIAN, HS3_DIST_GAUSSIAN, HS3_DIST_GENERIC,
    HS3_DIST_HISTFACTORY, HS3_DIST_LOGNORMAL, HS3_DIST_POISSON, HS3_VERSION as SHARED_HS3_VERSION,
};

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

#[deny(clippy::wildcard_enum_match_arm)]
fn classify_binned_dist_role(raw_type: &str) -> Hs3BinnedDistRole {
    let Some(kind) = resolve_hs3_dist_kind(raw_type) else {
        return Hs3BinnedDistRole::Unsupported;
    };
    match kind {
        Hs3DistKind::HistFactory => Hs3BinnedDistRole::HistFactoryChannel,
        Hs3DistKind::LogNormal => Hs3BinnedDistRole::LogNormalConstraint,
        Hs3DistKind::Parametric(pk) => match pk {
            PdfKind::Gaussian => Hs3BinnedDistRole::GaussianConstraint,
            PdfKind::BifurGauss => Hs3BinnedDistRole::BifurGaussConstraint,
            PdfKind::Poisson => Hs3BinnedDistRole::PoissonConstraint,
            PdfKind::Lognormal => Hs3BinnedDistRole::LogNormalConstraint,
            PdfKind::GenericPdf => Hs3BinnedDistRole::GenericConstraint,
            PdfKind::CrystalBall
            | PdfKind::DoubleCrystalBall
            | PdfKind::Voigtian
            | PdfKind::BreitWigner
            | PdfKind::Landau
            | PdfKind::Argus
            | PdfKind::Exponential
            | PdfKind::SumExp
            | PdfKind::PowerLaw
            | PdfKind::Laurent
            | PdfKind::Dijet
            | PdfKind::Bernstein
            | PdfKind::Chebychev
            | PdfKind::Polynomial
            | PdfKind::HistPdf
            | PdfKind::ParametricShapeBinPdf
            | PdfKind::AddPdf
            | PdfKind::ExtendPdf
            | PdfKind::ProdPdf
            | PdfKind::Simultaneous
            | PdfKind::MultiPdf
            | PdfKind::Uniform
            | PdfKind::Gamma
            | PdfKind::ParametricHist
            | PdfKind::RealSumPdf
            | PdfKind::FftConv
            | PdfKind::FastVerticalInterpHistPdf2D
            | PdfKind::ModZ
            | PdfKind::SumTwoExp
            | PdfKind::Novosibirsk
            | PdfKind::Johnson
            | PdfKind::ExpPdf
            | PdfKind::PowerLawPdf
            | PdfKind::FastVerticalInterpHistPdf
            | PdfKind::VerticalInterpPdf
            | PdfKind::MultiVarGaussian
            | PdfKind::Unsupported => Hs3BinnedDistRole::Unsupported,
        },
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
    match expr {
        Expr::Number(v) => {
            if v.is_sign_negative() {
                format!("({v})")
            } else {
                v.to_string()
            }
        }
        Expr::Arg(i) => format!("@{i}"),
        Expr::Neg(e) => format!("(-({}))", expr_to_string(e)),
        Expr::Not(e) => format!("(!({}))", expr_to_string(e)),
        Expr::Binary(op, a, b) => format!("(({}) {op} ({}))", expr_to_string(a), expr_to_string(b)),
        Expr::Compare(op, a, b) => {
            let sym = match op {
                CmpOp::Lt => "<",
                CmpOp::Le => "<=",
                CmpOp::Gt => ">",
                CmpOp::Ge => ">=",
                CmpOp::Eq => "==",
                CmpOp::Ne => "!=",
            };
            format!("(({}) {sym} ({}))", expr_to_string(a), expr_to_string(b))
        }
        Expr::Logic(op, a, b) => {
            let sym = match op {
                LogicOp::And => "&&",
                LogicOp::Or => "||",
            };
            format!("(({}) {sym} ({}))", expr_to_string(a), expr_to_string(b))
        }
        Expr::Ternary(c, t, f) => format!(
            "(({}) ? ({}) : ({}))",
            expr_to_string(c),
            expr_to_string(t),
            expr_to_string(f)
        ),
        Expr::Call(name, args) => {
            let inner: Vec<String> = args.iter().map(expr_to_string).collect();
            format!("{name}({})", inner.join(", "))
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
    let stripped = raw
        .strip_prefix("TMath::")
        .or_else(|| raw.strip_prefix("tmath::"))
        .or_else(|| raw.strip_prefix("std::"))
        .unwrap_or(raw);
    match stripped.to_ascii_lowercase().as_str() {
        "power" | "pow" => "pow".to_string(),
        "ln" | "log" => "log".to_string(),
        "log10" => "log10".to_string(),
        "fabs" | "abs" => "abs".to_string(),
        "exp" => "exp".to_string(),
        "sqrt" => "sqrt".to_string(),
        "min" => "min".to_string(),
        "max" => "max".to_string(),
        "sin" => "sin".to_string(),
        "cos" => "cos".to_string(),
        "tan" => "tan".to_string(),
        "asin" => "asin".to_string(),
        "acos" => "acos".to_string(),
        "atan" => "atan".to_string(),
        "atan2" => "atan2".to_string(),
        "sinh" => "sinh".to_string(),
        "cosh" => "cosh".to_string(),
        "tanh" => "tanh".to_string(),
        "erf" => "erf".to_string(),
        "erfc" => "erfc".to_string(),
        other => other.to_string(),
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
    match expr {
        Expr::Number(v) => {
            if !v.is_finite() {
                return Err(format!("{ctx}: non-finite constant in portable HS3 expression"));
            }
            Ok(fmt_portable_f64(*v))
        }
        Expr::Arg(i) => param_names.get(*i).cloned().ok_or_else(|| {
            format!(
                "{ctx}: positional argument @{i} out of bounds for {} parameter(s)",
                param_names.len()
            )
        }),
        Expr::Neg(e) => Ok(format!("(-({}))", expr_to_portable_string(e, param_names, ctx)?)),
        Expr::Not(_) => Err(format!(
            "{ctx}: logical '!' operator is not supported in portable HS3 v0.2 expressions \
             (use Hs3ExportProfile::LegacyInline for legacy Combine syntax)"
        )),
        Expr::Binary('^', a, b) => Ok(format!(
            "pow({}, {})",
            expr_to_portable_string(a, param_names, ctx)?,
            expr_to_portable_string(b, param_names, ctx)?
        )),
        Expr::Binary(op, a, b) => Ok(format!(
            "({} {op} {})",
            expr_to_portable_string(a, param_names, ctx)?,
            expr_to_portable_string(b, param_names, ctx)?
        )),
        Expr::Compare(_, _, _) => Err(format!(
            "{ctx}: comparison operators (<, <=, >, >=, ==, !=) are not supported in portable HS3 v0.2 expressions \
             (rewrite branch-free with abs/min/max or use Hs3ExportProfile::LegacyInline)"
        )),
        Expr::Logic(_, _, _) => Err(format!(
            "{ctx}: logical operators (&&, ||) are not supported in portable HS3 v0.2 expressions \
             (use Hs3ExportProfile::LegacyInline for legacy Combine syntax)"
        )),
        Expr::Ternary(_, _, _) => Err(format!(
            "{ctx}: ternary conditional (?:) is not supported in portable HS3 v0.2 expressions \
             (rewrite branch-free with abs/min/max or use Hs3ExportProfile::LegacyInline)"
        )),
        Expr::Call(name, args) => {
            let norm = normalize_portable_call_name(name);
            let mut inner = Vec::with_capacity(args.len());
            for a in args {
                inner.push(expr_to_portable_string(a, param_names, ctx)?);
            }
            Ok(format!("{norm}({})", inner.join(", ")))
        }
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
// Reading JSON
// ============================================================================

/// What a field that is missing reads as. (`value["key"]` gives this, too.)
static NULL: Value = Value::Null;

/// The items of a JSON array, none if the value is something else.
fn items(value: &Value) -> &[Value] {
    value.as_array().map_or(&[], Vec::as_slice)
}

/// The strings in a JSON array.
fn strings(value: &Value) -> impl Iterator<Item = &str> {
    items(value).iter().filter_map(Value::as_str)
}

fn owned_strings(value: &Value) -> Vec<String> {
    strings(value).map(str::to_string).collect()
}

/// The field with the first of these names that the object has.
fn find_field<'a>(object: &'a Value, keys: &[&str]) -> Option<&'a Value> {
    keys.iter().find_map(|&key| object.get(key))
}

/// Same, with `Null` if there is none.
fn first_field<'a>(object: &'a Value, keys: &[&str]) -> &'a Value {
    find_field(object, keys).unwrap_or(&NULL)
}

/// The named entries of a list. Of entries with the same name, the last one counts.
fn by_name(list: &[Value]) -> HashMap<&str, &Value> {
    list.iter()
        .filter_map(|entry| Some((entry["name"].as_str()?, entry)))
        .collect()
}

fn parse_list<T>(
    value: &Value,
    ctx: fmt::Arguments<'_>,
    (items_are, item_is): (&str, &str),
    read: impl Fn(&Value) -> Option<T>,
) -> Result<Vec<T>, String> {
    let list = value
        .as_array()
        .ok_or_else(|| format!("{ctx}: expected JSON array of {items_are}"))?;
    let read_item = |(i, item)| read(item).ok_or_else(|| format!("{ctx}[{i}]: expected {item_is}"));
    list.iter().enumerate().map(read_item).collect()
}

/// Read an array of numbers, which are finite because JSON has no others.
fn parse_f64_vec(value: &Value, ctx: fmt::Arguments<'_>) -> Result<Vec<f64>, String> {
    parse_list(value, ctx, ("numbers", "number"), Value::as_f64)
}

fn parse_usize_vec(value: &Value, ctx: fmt::Arguments<'_>) -> Result<Vec<usize>, String> {
    parse_list(value, ctx, ("integers", "non-negative integer"), as_index)
}

fn parse_string_vec(value: &Value, ctx: fmt::Arguments<'_>) -> Result<Vec<String>, String> {
    parse_list(value, ctx, ("strings", "string"), |item| {
        item.as_str().map(str::to_string)
    })
}

fn as_index(value: &Value) -> Option<usize> {
    value.as_u64().map(|i| i as usize)
}

/// Read optional lower and upper bounds, which `labels` name in errors.
fn parse_bounds(
    lo: Option<&Value>,
    hi: Option<&Value>,
    labels: [&str; 2],
    ctx: fmt::Arguments<'_>,
) -> Result<(f64, f64), String> {
    let [lo_label, hi_label] = labels;
    let lo = parse_optional_bound(lo, UNBOUNDED.0, format_args!("{ctx}{lo_label}"))?;
    let hi = parse_optional_bound(hi, UNBOUNDED.1, format_args!("{ctx}{hi_label}"))?;
    validate_bound_pair(lo, hi, ctx)
}

fn parse_bound_pair(value: &Value, ctx: fmt::Arguments<'_>) -> Result<(f64, f64), String> {
    let pair = value
        .as_array()
        .ok_or_else(|| format!("{ctx}: expected [min, max] array"))?;
    parse_bounds(pair.first(), pair.get(1), ["[0]", "[1]"], ctx)
}

// ============================================================================
// Building a Model
// ============================================================================

/// Different names in the order in which they were added.
#[derive(Default)]
struct NameList {
    names: Vec<String>,
    known: HashSet<String>,
}

impl NameList {
    fn contains(&self, name: &str) -> bool {
        self.known.contains(name)
    }

    /// Append a name even if the list has it.
    fn push(&mut self, name: &str) {
        self.known.insert(name.to_string());
        self.names.push(name.to_string());
    }

    fn add(&mut self, name: &str) {
        if !self.contains(name) {
            self.push(name);
        }
    }
}

/// The parameters of a model in the order of their indices.
#[derive(Default)]
struct ParamNames {
    lnn: NameList,
    rate_params: NameList,
    others: NameList,
}

impl ParamNames {
    fn contains(&self, name: &str) -> bool {
        self.lnn.contains(name) || self.rate_params.contains(name) || self.others.contains(name)
    }
}

/// The name of a parameter that acts on one bin of a sample.
fn bin_param_name(modifier: &str, loc: usize) -> String {
    format!("{modifier}_bin{loc}")
}

/// The bins of a model with their Barlow-Beeston-lite parameters.
#[derive(Default)]
struct Bins {
    names: Vec<String>,
    channel_of: Vec<String>,
    n_obs: Vec<f64>,
    masked: Vec<bool>,
    bb: Vec<bool>,
    bb_names: Vec<String>,
    bb_gobs: Vec<f64>,
    bb_initial: Vec<f64>,
    bb_bounds: Vec<Option<(f64, f64)>>,
    bb_frozen: Vec<Option<f64>>,
}

impl Bins {
    fn push(&mut self, name: String, channel: &str, n_obs: f64, bb_name: String) {
        self.names.push(name);
        self.channel_of.push(channel.to_string());
        self.n_obs.push(n_obs);
        self.masked.push(false);
        self.bb.push(false);
        self.bb_names.push(bb_name);
        self.bb_gobs.push(0.0);
        self.bb_initial.push(0.0);
        self.bb_bounds.push(None);
        self.bb_frozen.push(None);
    }

    /// Append the bins of a channel and return their indices.
    fn add_channel(&mut self, channel: &str, n_obs: &[f64]) -> Range<usize> {
        let first = self.names.len();
        for (loc, &count) in n_obs.iter().enumerate() {
            let name = if n_obs.len() == 1 {
                channel.to_string()
            } else {
                format!("{channel}__b{}", loc + 1)
            };
            let bb_name = format!("prop_bin{channel}_bin{loc}");
            self.push(name, channel, count, bb_name);
        }
        first..self.names.len()
    }

    /// Set what an entry of `bin_meta` says about a bin, except for names and bounds.
    fn read_meta(&mut self, bin: usize, meta: &Value) {
        self.masked[bin] = meta["masked"].as_bool().unwrap_or(false);
        self.bb[bin] = meta["bb"].as_bool().unwrap_or(false);
        self.bb_gobs[bin] = meta["bb_gobs"].as_f64().unwrap_or(0.0);
        self.bb_initial[bin] = meta["bb_initial"].as_f64().unwrap_or(0.0);
        self.bb_frozen[bin] = meta["bb_frozen"].as_f64();
    }
}

fn lnn_column(cells: Vec<u32>, log_hi: Vec<f64>, log_lo: Vec<f64>) -> LnNColumn {
    let half = |combine: fn(f64, f64) -> f64| {
        let sides = log_hi.iter().zip(&log_lo);
        sides.map(|(&hi, &lo)| 0.5 * combine(hi, lo)).collect()
    };
    LnNColumn {
        avg: half(|hi, lo| hi + lo),
        halfdiff: half(|hi, lo| hi - lo),
        cells,
        log_hi,
        log_lo,
    }
}

/// A vertical morph from the contents of a template at +1 and -1 sigma.
fn morph_between(name: &str, param: usize, h0: &[f64], hi: &[f64], lo: &[f64]) -> Morph {
    let shifts = h0.iter().zip(hi).zip(lo);
    let (diff, sum) = shifts
        .map(|((&h0, &hi), &lo)| {
            let (hi, lo) = (hi - h0, lo - h0);
            (hi - lo, hi + lo)
        })
        .unzip();
    Morph {
        name: name.to_string(),
        param,
        scale: 1.0,
        region: 1.0,
        diff,
        sum,
    }
}

fn unit_gaussian(index: usize) -> Constraint {
    Constraint {
        index,
        mean: 0.0,
        sigma_down: 1.0,
        sigma_up: 1.0,
    }
}

/// A template of contents in events, `integral` in total.
fn unnormalized_template(
    cells: Vec<usize>,
    h0: Vec<f64>,
    integral: f64,
    err: Vec<f64>,
) -> Template {
    Template {
        cells,
        h0,
        morphs: Vec::new(),
        mode: TemplateMode::Unnormalized,
        log: false,
        integral,
        err,
    }
}

/// A [`Model`] to which the modifiers of an HS3 or pyhf document are added one by one.
struct ModelBuilder {
    structure: ModelStructure,
    overlay: ModelOverlay,
    param_index: HashMap<String, usize>,
    /// (cell, log kappa up, -log kappa down) for each lnN nuisance.
    lnn_entries: Vec<Vec<(u32, f64, f64)>>,
}

impl ModelBuilder {
    fn new(
        bins: Bins,
        cells: Vec<(String, String)>,
        cell_bin: Vec<usize>,
        params: ParamNames,
    ) -> Self {
        let ParamNames {
            lnn,
            rate_params,
            others,
        } = params;
        let (n_lnn, n_rp) = (lnn.names.len(), rate_params.names.len());
        let mut names = [lnn.names.clone(), rate_params.names.clone()].concat();
        names.extend(others.names);
        let param_index = names.iter().cloned().zip(0..).collect();
        let (n_cells, n_params) = (cells.len(), names.len());
        Self {
            param_index,
            lnn_entries: vec![Vec::new(); n_lnn],
            structure: ModelStructure {
                bins: bins.names,
                channel_of: bins.channel_of,
                bb_names: bins.bb_names,
                cells,
                cell_bin,
                rate: vec![0.0; n_cells],
                rel_err: vec![0.0; n_cells],
                is_signal: vec![false; n_cells],
                cell_yield_scale: vec![YieldScale::One; n_cells],
                cell_rate_params: vec![Vec::new(); n_cells],
                rate_param_cells: vec![Vec::new(); n_rp],
                lnn_names: lnn.names,
                rp_names: rate_params.names,
                n_lnn,
                n_rp,
                param_attributes: vec![Vec::new(); n_params],
                lnn: Vec::new(),
                groups: Vec::new(),
                templates: Vec::new(),
                cell_stats: Vec::new(),
                formulas: Vec::new(),
                yield_exprs: Vec::new(),
                formula_constraints: Vec::new(),
                exotic_constraints: Vec::new(),
            },
            overlay: ModelOverlay {
                n_obs: bins.n_obs,
                channel_mask: bins.masked,
                bb: bins.bb,
                bb_gobs: bins.bb_gobs,
                bb_initial: bins.bb_initial,
                bb_bounds: bins.bb_bounds,
                bb_frozen: bins.bb_frozen,
                bb_range: None,
                names,
                initial: vec![0.0; n_params],
                bounds: vec![UNBOUNDED; n_params],
                gobs: vec![0.0; n_params],
                gobs_bounds: vec![UNBOUNDED; n_params],
                poi: String::new(),
                pois: Vec::new(),
                constant: Vec::new(),
                constraints: Vec::new(),
                poisson: Vec::new(),
                ignored_constraints: Vec::new(),
                r_max: None,
                flat_param_prior: false,
                mc_stat_model: McStatModel::default(),
            },
        }
    }

    fn param(&self, name: &str) -> Option<usize> {
        self.param_index.get(name).copied()
    }

    /// Set the Gaussian constraint of a parameter in place of any that it has.
    fn set_constraint(&mut self, index: usize, mean: f64, (sigma_down, sigma_up): (f64, f64)) {
        let constraint = Constraint {
            index,
            mean,
            sigma_down,
            sigma_up,
        };
        let constraints = &mut self.overlay.constraints;
        match constraints.iter_mut().find(|c| c.index == index) {
            Some(existing) => *existing = constraint,
            None => constraints.push(constraint),
        }
    }

    fn add_poisson_constraint(&mut self, param: usize) {
        if !self.overlay.poisson.contains(&param) {
            self.overlay.poisson.push(param);
        }
    }

    fn ignore_constraint(&mut self, param: usize) {
        if !self.overlay.ignored_constraints.contains(&param) {
            self.overlay.ignored_constraints.push(param);
        }
    }

    /// Let a parameter scale a cell, if it is a rateParam.
    fn scale_by_rate_param(&mut self, cell: usize, param: usize) {
        let model = &mut self.structure;
        if let Some(rp) = param.checked_sub(model.n_lnn).filter(|&rp| rp < model.n_rp) {
            model.cell_rate_params[cell].push(rp);
            model.rate_param_cells[rp].push(cell);
        }
    }

    /// Let a parameter count the effective MC events of a cell, `n_eff` nominally.
    fn add_poisson_stat(&mut self, param: usize, cell: usize, n_eff: f64) {
        self.overlay.initial[param] = n_eff;
        self.overlay.gobs[param] = n_eff;
        self.overlay.bounds[param] = NON_NEGATIVE;
        self.add_poisson_constraint(param);
        self.structure.cell_stats.push(CellStat {
            param,
            cell,
            poisson: Some(n_eff),
        });
    }

    fn finish(mut self) -> Model {
        let model = &mut self.structure;
        for mut entries in self.lnn_entries {
            entries.sort_by_key(|&(c, _, _)| c);
            entries.dedup_by_key(|entry| entry.0);
            let cells = entries.iter().map(|entry| entry.0).collect();
            let (log_hi, log_lo) = entries.iter().map(|entry| (entry.1, entry.2)).unzip();
            model.lnn.push(lnn_column(cells, log_hi, log_lo));
        }
        let index_lists = (model.cell_rate_params.iter_mut())
            .chain(&mut model.rate_param_cells)
            .chain(model.formulas.iter_mut().map(|formula| &mut formula.cells));
        for indices in index_lists {
            indices.sort_unstable();
            indices.dedup();
        }
        Model::from_parts(self.structure, self.overlay)
    }

    /// Set what the metadata of an export says about the fit and the parameters.
    fn read_fit_settings(&mut self, meta: &Value) {
        self.overlay.bb_range = meta["bb_range"].as_f64();
        self.overlay.r_max = meta["r_max"].as_f64();
        self.overlay.flat_param_prior = meta["flat_param_prior"].as_bool().unwrap_or(false);
        self.structure.groups = items(&meta["groups"])
            .iter()
            .filter(|group| group["members"].is_array())
            .filter_map(|group| {
                let name = group["name"].as_str()?.to_string();
                Some((name, owned_strings(&group["members"])))
            })
            .collect();
        let attributes = items(&meta["param_attributes"]);
        let n_params = self.overlay.names.len();
        self.structure.param_attributes = if attributes.len() == n_params {
            attributes.iter().map(owned_strings).collect()
        } else {
            vec![Vec::new(); n_params]
        };
    }
}

// ============================================================================
// HS3 v0.2 Import: Channels, Samples and Parameters
// ============================================================================

/// The name of a channel. `unnamed` stands in for a missing name of its distribution.
fn channel_name<'a>(dist: &'a Value, unnamed: &'a str) -> &'a str {
    let name = dist["name"].as_str().unwrap_or(unnamed);
    dist["channel"]
        .as_str()
        .unwrap_or_else(|| name.strip_prefix("model_").unwrap_or(name))
}

/// The `histfactory_dist`s of the likelihood in the first analysis, or else of the first
/// likelihood, with their data. Without any likelihood, all distributions with data by the
/// name of the channel.
fn select_channels(root: &Value) -> Result<Vec<(&Value, &Value)>, String> {
    let distributions = items(&root["distributions"]);
    let dist_by_name = by_name(distributions);
    let data_by_name = by_name(items(&root["data"]));
    let likelihoods = items(&root["likelihoods"]);
    let selected = root["analyses"]
        .get(0)
        .and_then(|a| a["likelihood"].as_str());
    let likelihood = match selected {
        Some(name) => {
            let mut found = likelihoods.iter();
            Some(found.find(|l| l["name"].as_str() == Some(name)).ok_or_else(|| {
                format!("import_model_from_hs3_json: analysis references unknown likelihood '{name}'")
            })?)
        }
        None => likelihoods.first().filter(|l| l.is_object()),
    };

    let mut channels = Vec::new();
    if let Some(likelihood) = likelihood {
        let ctx = format!(
            "import_model_from_hs3_json: likelihood '{}'",
            likelihood["name"].as_str().unwrap_or("<unnamed>")
        );
        let data_names = items(&likelihood["data"]);
        for (i, name) in items(&likelihood["distributions"]).iter().enumerate() {
            let name = name
                .as_str()
                .ok_or_else(|| format!("{ctx} distributions[{i}] must be a string"))?;
            let &dist = dist_by_name
                .get(name)
                .ok_or_else(|| format!("{ctx} references missing distribution '{name}'"))?;
            if !is_histfactory_dist(dist) {
                continue;
            }
            let data_name = data_names.get(i).and_then(Value::as_str).ok_or_else(|| {
                format!("{ctx} missing data entry at index {i} for distribution '{name}'")
            })?;
            let &data = data_by_name.get(data_name).ok_or_else(|| {
                format!("{ctx} references missing dataset '{data_name}' for distribution '{name}'")
            })?;
            channels.push((dist, data));
        }
        for (i, name) in items(&likelihood["aux_distributions"]).iter().enumerate() {
            let name = name
                .as_str()
                .ok_or_else(|| format!("{ctx} aux_distributions[{i}] must be a string"))?;
            if !dist_by_name.contains_key(name) {
                return Err(format!(
                    "{ctx} references missing aux_distribution '{name}'"
                ));
            }
        }
    } else {
        for dist in distributions
            .iter()
            .filter(|dist| is_histfactory_dist(dist))
        {
            let channel = channel_name(dist, "");
            let &data = data_by_name
                .get(format!("data_{channel}").as_str())
                .or_else(|| data_by_name.get(channel))
                .ok_or_else(|| {
                    format!(
                        "import_model_from_hs3_json: missing observed dataset for histfactory_dist '{}' (channel '{channel}')",
                        dist["name"].as_str().unwrap_or("")
                    )
                })?;
            channels.push((dist, data));
        }
    }
    if !channels.is_empty() {
        return Ok(channels);
    }

    let mut message =
        "import_model_from_hs3_json: no 'histfactory_dist' channel distributions found".to_string();
    if classify_hs3_dialect(root) == Hs3Dialect::ParametricWorkspace {
        let found_types: Vec<&str> = distributions
            .iter()
            .filter_map(|dist| dist["type"].as_str())
            .collect();
        message += &format!(
            " (detected parametric HS3 workspace distributions: [{}]; use crate::workspace::parse_hs3_json instead)",
            found_types.join(", ")
        );
    }
    Err(message)
}

/// The bins of all channels, and those of each. `meta` is the metadata of the legacy profile.
fn read_hs3_bins(
    channels: &[(&Value, &Value)],
    meta: &Value,
) -> Result<(Bins, Vec<Range<usize>>), String> {
    let mut meta_of: HashMap<&str, Vec<&Value>> = HashMap::new();
    for entry in items(&meta["bin_meta"]) {
        if let Some(channel) = entry["channel"].as_str() {
            meta_of.entry(channel).or_default().push(entry);
        }
    }
    let mut bins = Bins::default();
    let mut bins_of_channel = Vec::with_capacity(channels.len());
    for (dist, data) in channels {
        let channel = channel_name(dist, "ch");
        let contents = data.get("contents").ok_or_else(|| {
            format!(
                "import_model_from_hs3_json: channel '{channel}' is missing observed binned data 'contents'"
            )
        })?;
        let n_obs = parse_f64_vec(contents, format_args!("data[{channel}].contents"))?;
        if n_obs.is_empty() {
            return Err(format!(
                "import_model_from_hs3_json: channel '{channel}' has 0 bins"
            ));
        }
        let channel_bins = bins.add_channel(channel, &n_obs);
        let entries = meta_of.get(channel).into_iter().flatten();
        for (bin, entry) in channel_bins.clone().zip(entries) {
            if let Some(name) = entry["bin"].as_str() {
                bins.names[bin] = name.to_string();
            }
            if let Some(name) = entry["bb_name"].as_str() {
                bins.bb_names[bin] = name.to_string();
            }
            bins.read_meta(bin, entry);
            let bounds = &entry["bb_bounds"];
            if bounds.is_array() {
                let ctx = format_args!(
                    "import_model_from_hs3_json: bin '{}'.bb_bounds",
                    bins.names[bin]
                );
                bins.bb_bounds[bin] = Some(parse_bound_pair(bounds, ctx)?);
            }
        }
        bins_of_channel.push(channel_bins);
    }
    Ok((bins, bins_of_channel))
}

struct Hs3Sample<'a> {
    process: &'a str,
    /// The bins of its channel in the model.
    bins: Range<usize>,
    contents: Vec<f64>,
    errors: Vec<f64>,
    modifiers: Vec<Cow<'a, Value>>,
    /// Whether the model has a cell for the sample in each bin.
    present: Vec<bool>,
    // Metadata of the legacy profile
    raw_rates: Option<Vec<f64>>,
    rel_err: Option<Vec<f64>>,
    is_signal: Option<Vec<bool>>,
    template: &'a Value,
}

fn read_hs3_samples<'a>(
    dist: &'a Value,
    bins: &Range<usize>,
) -> Result<Vec<Hs3Sample<'a>>, String> {
    let samples = dist["samples"].as_array().ok_or_else(|| {
        format!(
            "import_model_from_hs3_json: channel '{}' missing 'samples' array",
            channel_name(dist, "ch")
        )
    })?;
    samples.iter().map(|s| read_hs3_sample(s, bins)).collect()
}

fn read_hs3_sample<'a>(sample: &'a Value, bins: &Range<usize>) -> Result<Hs3Sample<'a>, String> {
    let nb = bins.len();
    let process = sample["name"]
        .as_str()
        .ok_or("import_model_from_hs3_json: sample missing 'name'")?;
    let missing = |what| format!("import_model_from_hs3_json: sample '{process}' missing '{what}'");
    let data = sample.get("data").ok_or_else(|| missing("data"))?;
    let contents = data
        .get("contents")
        .ok_or_else(|| missing("data.contents"))?;
    let contents = parse_f64_vec(contents, format_args!("sample[{process}].contents"))?;
    if contents.len() != nb {
        return Err(format!(
            "import_model_from_hs3_json: sample '{process}' has {} bins, expected {nb}",
            contents.len()
        ));
    }
    let errors = match data.get("errors") {
        Some(errors) => parse_f64_vec(errors, format_args!("sample[{process}].errors"))?,
        None => vec![0.0; nb],
    };

    let meta = &sample["combine_sample"];
    let numbers = |key: &str| parse_f64_vec(&meta[key], format_args!("combine_sample.{key}")).ok();
    let flags = |key: &str, default: bool| -> Option<Vec<bool>> {
        let flags = meta[key].as_array()?.iter();
        Some(flags.map(|v| v.as_bool().unwrap_or(default)).collect())
    };
    let present = flags("present", true).filter(|present| present.len() == nb);
    Ok(Hs3Sample {
        process,
        bins: bins.clone(),
        contents,
        errors,
        modifiers: items(&sample["modifiers"])
            .iter()
            .map(Cow::Borrowed)
            .collect(),
        present: present.unwrap_or_else(|| vec![true; nb]),
        raw_rates: numbers("raw_rates"),
        rel_err: numbers("rel_err"),
        is_signal: flags("is_signal", false),
        template: &meta["template"],
    })
}

fn is_histosys(modifier: &Value) -> bool {
    modifier["type"].as_str() == Some("histosys")
}

/// Merge zero-nominal `{base}__shape` twin samples of a channel back into `{base}`, so that
/// `Template` morphing preserves exact negative deltas without hitting `Template`'s 1e-9 positive
/// floor on zero-nominal standalone templates.
fn merge_shape_twins(mut samples: Vec<Hs3Sample<'_>>) -> Vec<Hs3Sample<'_>> {
    let has_histosys = |s: &Hs3Sample<'_>| s.modifiers.iter().any(|m| is_histosys(m));
    let mut is_merged = vec![false; samples.len()];
    for twin in 0..samples.len() {
        let Some(base_name) = samples[twin].process.strip_suffix("__shape") else {
            continue;
        };
        let mut nominal = samples[twin].contents.iter().chain(&samples[twin].errors);
        if !nominal.all(|&v| v == 0.0) || !has_histosys(&samples[twin]) {
            continue;
        }
        let Some(base) = samples
            .iter()
            .position(|s| s.process == base_name && !has_histosys(s))
        else {
            continue;
        };
        let mut shifted = samples[twin].modifiers.clone();
        shifted.retain(|m| is_histosys(m));
        for modifier in &mut shifted {
            shift_histosys(modifier.to_mut(), &samples[base].contents, 1.0);
        }
        samples[base].modifiers.extend(shifted);
        is_merged[twin] = true;
    }
    let mut is_merged = is_merged.into_iter();
    samples.retain(|_| is_merged.next() == Some(false));
    samples
}

fn read_hs3_domains(domains: &[Value]) -> Result<HashMap<&str, (f64, f64)>, String> {
    let mut bounds = HashMap::new();
    for axis in domains.iter().flat_map(|domain| items(&domain["axes"])) {
        if let Some(name) = axis["name"].as_str() {
            let ctx = format_args!("import_model_from_hs3_json: domain axis '{name}'");
            let (min, max) = (axis.get("min"), axis.get("max"));
            bounds.insert(name, parse_bounds(min, max, [".min", ".max"], ctx)?);
        }
    }
    Ok(bounds)
}

/// The values that a document gives for its parameters and global observables.
#[derive(Default)]
struct Hs3Values<'a> {
    /// Parameters of the default point, in its order.
    params: Vec<&'a str>,
    initial: HashMap<&'a str, f64>,
    const_names: HashSet<&'a str>,
    /// Global observables, by the name of their parameter.
    gobs: HashMap<&'a str, f64>,
    gobs_bounds: HashMap<&'a str, (f64, f64)>,
    gobs_names: HashSet<&'a str>,
    /// All of the above by their own names.
    any: HashMap<&'a str, f64>,
}

impl<'a> Hs3Values<'a> {
    fn read(root: &'a Value) -> Result<Self, String> {
        let init_point = root["analyses"].get(0).and_then(|a| a["init"].as_str());
        let mut values = Self::default();
        for point in items(&root["parameter_points"]) {
            let point_name = point["name"].as_str().unwrap_or("");
            let entries = items(&point["parameters"]);
            if point_name == "default_values" || Some(point_name) == init_point {
                entries.iter().for_each(|entry| values.read_param(entry));
            } else if point_name == "global_observables" {
                for entry in entries {
                    values.read_gobs(entry)?;
                }
            }
        }
        for data in items(&root["data"]) {
            if data["type"].as_str() != Some("point") {
                continue;
            }
            if let (Some(name), Some(value)) = (data["name"].as_str(), data["value"].as_f64()) {
                values.any.entry(name).or_insert(value);
                if let Some(param) = name.strip_suffix("_obs") {
                    values.gobs.entry(param).or_insert(value);
                }
            }
        }
        Ok(values)
    }

    fn read_param(&mut self, entry: &'a Value) {
        let Some(name) = entry["name"].as_str() else {
            return;
        };
        self.params.push(name);
        if let Some(value) = entry["value"].as_f64() {
            self.initial.insert(name, value);
            self.any.insert(name, value);
        }
        if entry["const"].as_bool() == Some(true) {
            self.const_names.insert(name);
        }
    }

    fn read_gobs(&mut self, entry: &'a Value) -> Result<(), String> {
        let name = entry["name"].as_str();
        let value = entry["value"].as_f64();
        self.gobs_names.extend(name);
        self.any.extend(name.zip(value));
        let param = entry["parameter"]
            .as_str()
            .or_else(|| name?.strip_suffix("_obs"));
        let Some(param) = param else {
            return Ok(());
        };
        if let Some(value) = value {
            self.gobs.insert(param, value);
        }
        if let Some(bounds) = entry["bounds"].as_array() {
            let labels = [".bounds[0]", ".bounds[1]"];
            let ctx = format_args!("import_model_from_hs3_json: global_observables '{param}'");
            let bounds = parse_bounds(bounds.first(), bounds.get(1), labels, ctx)?;
            self.gobs_bounds.insert(param, bounds);
        }
        Ok(())
    }

    /// A number, given directly or by the name of a parameter or observable.
    fn number(&self, value: &Value) -> Option<f64> {
        match value {
            Value::String(name) => self.any.get(name.as_str()).copied(),
            _ => value.as_f64(),
        }
    }
}

/// The parameters of interest: the requested one, or those of the first analysis. Without any
/// analysis, the first parameter that is a `normfactor` (and not a function or the unit constant).
fn hs3_pois(
    root: &Value,
    poi_override: Option<&str>,
    samples: &[Hs3Sample<'_>],
    functions: &HashMap<&str, &Value>,
) -> Vec<String> {
    if let Some(poi) = poi_override {
        return vec![poi.to_string()];
    }
    if let Some(analysis) = root["analyses"].get(0) {
        return owned_strings(&analysis["parameters_of_interest"]);
    }
    let first_factor = samples
        .iter()
        .flat_map(|sample| &sample.modifiers)
        .filter(|m| m["type"].as_str() == Some("normfactor"))
        .map(|m| modifier_param(m))
        .find(|&name| {
            !name.is_empty() && name != PORTABLE_UNIT_CONST_NAME && !functions.contains_key(name)
        });
    first_factor.map(str::to_string).into_iter().collect()
}

/// The parameter or function that a modifier applies.
fn modifier_param(modifier: &Value) -> &str {
    let name = modifier["parameter"].as_str();
    name.or_else(|| modifier["name"].as_str()).unwrap_or("")
}

/// The bins in which a `shapesys` with uncertainties acts, with their effective MC event counts.
fn shapesys_effective_counts(modifier: &Value, contents: &[f64]) -> Vec<(usize, f64)> {
    let vals = &modifier["data"]["vals"];
    let Ok(vals) = parse_f64_vec(vals, format_args!("shapesys.vals")) else {
        return Vec::new();
    };
    let mut counts = Vec::new();
    for (loc, &val) in vals.iter().enumerate() {
        if val > 0.0 && contents[loc] > 0.0 {
            counts.push((loc, (contents[loc] / val).powi(2)));
        }
    }
    counts
}

/// Pass each name in an HS3 `functions` entry that can be a parameter to `visit`, so that
/// parameters used only inside functions are found even without a `"parameters"` array.
fn visit_function_names(function: &Value, mut visit: impl FnMut(&str)) {
    const LISTS: [&str; 11] = [
        "factors",
        "summands",
        "terms",
        "args",
        "vars",
        "high",
        "low",
        "thetaList",
        "asymmThetaList",
        "otherFactorList",
        "other_factors",
    ];
    const SCALARS: [&str; 6] = [
        "nom",
        "kappaLow",
        "kappaHigh",
        "kappa_low",
        "kappa_high",
        "theta",
    ];
    strings(&function["parameters"]).for_each(&mut visit);
    if let Some(expression) = first_field(function, &["expression", "formula"]).as_str() {
        let _ = visit_expr_idents(expression, |ident, is_call, _| {
            if !is_call {
                visit(ident);
            }
        });
    }
    for list in LISTS {
        strings(&function[list]).for_each(&mut visit);
    }
    for list in ["sym_log_kappas", "asym_log_kappas"] {
        let entries = items(&function[list]).iter();
        entries
            .filter_map(|entry| entry.get(0)?.as_str())
            .for_each(&mut visit);
    }
    let scalars = SCALARS.iter().filter_map(|&key| function[key].as_str());
    scalars.for_each(visit);
}

/// Find the parameters of a model, and which lnN nuisances have a flat prior.
#[deny(clippy::wildcard_enum_match_arm)]
fn discover_hs3_params(
    root: &Value,
    meta: &Value,
    samples: &[Hs3Sample<'_>],
    functions: &HashMap<&str, &Value>,
    pois: &[String],
    values: &Hs3Values<'_>,
) -> Result<(ParamNames, HashSet<String>), String> {
    let mut params = ParamNames::default();
    strings(&meta["lnn_names"]).for_each(|name| params.lnn.push(name));
    strings(&meta["rp_names"]).for_each(|name| params.rate_params.push(name));
    for name in strings(&meta["param_names"]) {
        if !params.contains(name) {
            params.others.push(name);
        }
    }

    let is_poi = |name: &str| pois.iter().any(|poi| poi == name);
    let mut flat_lnn: HashSet<String> = HashSet::new();
    let mut staterror_gammas: HashSet<&str> = HashSet::new();
    for sample in samples {
        for m in &sample.modifiers {
            let name = modifier_param(m);
            let is_new = !name.is_empty() && !params.contains(name);
            let has_cell_stat = m.get("combine_cell_stat").is_some();
            match Hs3ModifierKind::parse(m["type"].as_str().unwrap_or(""), name, sample.process)? {
                Hs3ModifierKind::NormSys | Hs3ModifierKind::HistoSys => {
                    if !name.is_empty() {
                        params.lnn.add(name);
                    }
                    if m["constraint"].as_str() == Some("Uniform") {
                        flat_lnn.insert(name.to_string());
                    }
                }
                Hs3ModifierKind::NormFactor => {
                    let role = m["combine_role"].as_str().unwrap_or("");
                    let is_function = matches!(role, "formula" | "yield_scale_expr")
                        || functions.contains_key(name);
                    if is_new && !is_function && name != PORTABLE_UNIT_CONST_NAME {
                        if role == "yield_scale_param" || is_poi(name) {
                            params.others.push(name);
                        } else {
                            params.rate_params.push(name);
                        }
                    }
                }
                Hs3ModifierKind::ShapeFactor if m["parameters"].is_array() => {
                    for name in strings(&m["parameters"]) {
                        let is_unit = name.is_empty() || name == PORTABLE_UNIT_CONST_NAME;
                        if is_unit || functions.contains_key(name) || params.contains(name) {
                            continue;
                        }
                        if is_poi(name) {
                            params.others.push(name);
                        } else {
                            params.rate_params.push(name);
                        }
                    }
                }
                Hs3ModifierKind::ShapeFactor => {
                    for loc in 0..sample.contents.len() {
                        let name = bin_param_name(name, loc);
                        if !params.contains(&name) {
                            params.rate_params.push(&name);
                        }
                    }
                }
                Hs3ModifierKind::ShapeSys if m.get("combine_gmn").is_some() => {
                    if !name.is_empty() && !params.lnn.contains(name) {
                        params.rate_params.add(name);
                    }
                }
                Hs3ModifierKind::ShapeSys if has_cell_stat => {
                    if is_new {
                        params.others.push(name);
                    }
                }
                Hs3ModifierKind::ShapeSys => {
                    for (loc, _) in shapesys_effective_counts(m, &sample.contents) {
                        let name = bin_param_name(name, loc);
                        if !params.contains(&name) {
                            params.others.push(&name);
                        }
                    }
                }
                Hs3ModifierKind::Lumi => {
                    if is_new {
                        params.rate_params.push(name);
                    }
                }
                Hs3ModifierKind::StatError => {
                    if has_cell_stat && is_new {
                        params.others.push(name);
                    } else {
                        staterror_gammas.extend(strings(&m["parameters"]));
                    }
                }
            }
        }
    }

    for poi in pois {
        if !params.contains(poi) {
            params.others.push(poi);
        }
    }
    for function in items(&root["functions"]) {
        visit_function_names(function, |name| {
            let is_other = name.is_empty()
                || matches!(name, "pi" | "e" | "inf" | "nan" | PORTABLE_UNIT_CONST_NAME)
                || functions.contains_key(name)
                || staterror_gammas.contains(name);
            if !is_other && !params.contains(name) {
                params.others.push(name);
            }
        });
    }

    let observables = hs3_aux_observables(root, functions, &params, values);
    for &name in &values.params {
        let is_unit_const = name == PORTABLE_UNIT_CONST_NAME && values.const_names.contains(name);
        let is_other =
            is_unit_const || observables.contains(name) || staterror_gammas.contains(name);
        if !is_other && !params.contains(name) {
            params.others.push(name);
        }
    }
    Ok((params, flat_lnn))
}

/// The observables of the ROOT/HS3 auxiliary distributions, which `parameter_points` declares like
/// parameters, so that they are NOT imported as phantom model parameters (`PHYS-02`).
#[deny(clippy::wildcard_enum_match_arm)]
fn hs3_aux_observables(
    root: &Value,
    functions: &HashMap<&str, &Value>,
    params: &ParamNames,
    values: &Hs3Values<'_>,
) -> HashSet<String> {
    let mut observables: HashSet<String> = HashSet::new();
    let mut add = |name: &str| {
        if !params.contains(name) {
            observables.insert(name.to_string());
        }
    };
    values.gobs_names.iter().for_each(|name| add(name));
    let is_named_as_observable = |name: &str| {
        name.ends_with("_obs")
            || name.starts_with("nom_")
            || name.starts_with("nominal")
            || values.gobs_names.contains(name)
    };
    for dist in items(&root["distributions"]) {
        match classify_binned_dist_role(dist["type"].as_str().unwrap_or("")) {
            Hs3BinnedDistRole::GaussianConstraint
            | Hs3BinnedDistRole::BifurGaussConstraint
            | Hs3BinnedDistRole::PoissonConstraint
            | Hs3BinnedDistRole::LogNormalConstraint => {
                let mean = first_field(dist, &["mean", "mu", "m0"]).as_str();
                let (Some(x), Some(mean)) = (dist["x"].as_str(), mean) else {
                    continue;
                };
                if functions.contains_key(x) || functions.contains_key(mean) {
                    continue;
                }
                // Prefer the one that is no parameter, then the constant one, then the name.
                let is_mean = [
                    (params.contains(x), params.contains(mean)),
                    (
                        values.const_names.contains(mean),
                        values.const_names.contains(x),
                    ),
                    (is_named_as_observable(mean), is_named_as_observable(x)),
                ]
                .into_iter()
                .find(|(for_mean, for_x)| for_mean != for_x)
                .is_some_and(|(for_mean, _)| for_mean);
                add(if is_mean { mean } else { x });
            }
            Hs3BinnedDistRole::GenericConstraint => {
                let expression = dist["expression"].as_str().unwrap_or("");
                if let Some((_, observable, _, _)) = parse_bifur_generic_dist_expr(expression) {
                    add(&observable);
                }
            }
            Hs3BinnedDistRole::HistFactoryChannel | Hs3BinnedDistRole::Unsupported => {}
        }
    }
    observables
}

// ============================================================================
// HS3 v0.2 Import: Constraints, Functions and Modifiers
// ============================================================================

/// Parse our portable branch-free bifurcated Gaussian `generic_dist` expression back into
/// `(param_name, obs_name, sigma_down, sigma_up)`.
fn parse_bifur_generic_dist_expr(expr_raw: &str) -> Option<(String, String, f64, f64)> {
    let s = expr_raw.trim();
    let rest = s.strip_prefix("exp(-0.5*(pow(0.5*((")?;
    let (lhs_diff, rest) = rest.split_once(")+abs(")?;
    let (p_name, gobs_name) = lhs_diff.split_once(" - ")?;
    let expected_abs = format!("{p_name} - {gobs_name}))/");
    let rest = rest.strip_prefix(&expected_abs)?;
    let (su_str, rest) = rest.split_once(", 2)+pow(0.5*((")?;
    let expected_rev = format!("{gobs_name} - {p_name})+abs({gobs_name} - {p_name}))/");
    let rest = rest.strip_prefix(&expected_rev)?;
    let sd_str = rest.strip_suffix(", 2)))")?;
    let parse_f = |tok: &str| -> Option<f64> {
        let trimmed = tok.trim().trim_start_matches('(').trim_end_matches(')');
        let v: f64 = trimmed.parse().ok()?;
        (v.is_finite() && v > 0.0).then_some(v)
    };
    let su = parse_f(su_str)?;
    let sd = parse_f(sd_str)?;
    Some((
        p_name.trim().to_string(),
        gobs_name.trim().to_string(),
        sd,
        su,
    ))
}

/// Compile an expression of named parameters, either the given ones or those that it contains.
///
/// Errors start with `ctx` for a syntax error and with `unknown_ctx` for an unknown parameter.
fn compile_hs3_expr(
    expression: &str,
    params: Option<Vec<String>>,
    param_index: &HashMap<String, usize>,
    ctx: fmt::Arguments<'_>,
    unknown_ctx: fmt::Arguments<'_>,
) -> Result<(Expr, Vec<usize>), String> {
    let params = params.unwrap_or_else(|| infer_expression_params(expression, param_index));
    let positional = rewrite_named_to_positional(expression, &params);
    let expr = crate::formula::parse(&positional).map_err(|e| format!("{ctx}: {e}"))?;
    let index_of = |name: &String| {
        let index = param_index.get(name).copied();
        index.ok_or_else(|| format!("{unknown_ctx} unknown param '{name}'"))
    };
    let args: Result<Vec<usize>, String> = params.iter().map(index_of).collect();
    Ok((expr, args?))
}

/// The explicit `"parameters"` of a function.
fn function_params(function: &Value) -> Option<Vec<String>> {
    let params = &function["parameters"];
    params.is_array().then(|| owned_strings(params))
}

/// Builds a model from the nodes of an HS3 document.
struct Hs3Importer<'a> {
    values: Hs3Values<'a>,
    functions: HashMap<&'a str, &'a Value>,
    pois: Vec<String>,
    model: ModelBuilder,
    /// Indices of the formula rateParams and yield expressions that each function became.
    formulas_of: HashMap<&'a str, Vec<usize>>,
    yield_expr_of: HashMap<&'a str, usize>,
}

impl<'a> Hs3Importer<'a> {
    /// Set the initial values, bounds and global observables of all parameters.
    fn set_params(&mut self, bounds: &HashMap<&str, (f64, f64)>, flat_lnn: &HashSet<String>) {
        let n_lnn = self.model.structure.n_lnn;
        let overlay = &mut self.model.overlay;
        for (k, name) in overlay.names.iter().enumerate() {
            let is_lnn = k < n_lnn;
            let default_value = if is_lnn { 0.0 } else { 1.0 };
            let name = name.as_str();
            overlay.initial[k] = self
                .values
                .initial
                .get(name)
                .copied()
                .unwrap_or(default_value);
            if let Some(&bounds) = bounds.get(name) {
                overlay.bounds[k] = bounds;
            } else if is_lnn && flat_lnn.contains(name) {
                overlay.bounds[k] = (-1.0, 1.0);
            } else if self.pois.iter().any(|poi| poi == name) {
                overlay.bounds[k] = NON_NEGATIVE;
            }
            if let Some(&value) = self.values.gobs.get(name) {
                overlay.gobs[k] = value;
            }
            if let Some(&bounds) = self.values.gobs_bounds.get(name) {
                overlay.gobs_bounds[k] = bounds;
            }
            if self.values.const_names.contains(name) {
                overlay.constant.push(k);
            }
        }
    }

    fn add_constraints(
        &mut self,
        distributions: &[Value],
        meta: &Value,
        flat_lnn: &HashSet<String>,
    ) -> Result<(), String> {
        for name in strings(&meta["ignored_constraints"]) {
            if let Some(k) = self.model.param(name) {
                self.model.ignore_constraint(k);
            }
        }
        for dist in distributions {
            self.add_constraint(dist)?;
        }
        // Track constraints per parameter (`PHYS-02`): keep the default N(0,1) constraint for EVERY
        // non-flat normsys/histosys modifier not already covered by an explicit auxiliary distribution.
        let ModelBuilder {
            structure, overlay, ..
        } = &mut self.model;
        for (k, name) in structure.lnn_names.iter().enumerate() {
            if !flat_lnn.contains(name)
                && !overlay.constraints.iter().any(|c| c.index == k)
                && !overlay.poisson.contains(&k)
            {
                overlay.constraints.push(unit_gaussian(k));
            }
        }
        Ok(())
    }

    #[deny(clippy::wildcard_enum_match_arm)]
    fn add_constraint(&mut self, dist: &Value) -> Result<(), String> {
        let raw_type = dist["type"].as_str().unwrap_or("");
        let name = dist["name"].as_str().unwrap_or("<unnamed>");
        let no_param = |raw_type: &str, fields: &str| {
            format!(
                "import_model_from_hs3_json: auxiliary distribution '{name}' ({raw_type}) does not reference a known model parameter in {fields}"
            )
        };
        let role = classify_binned_dist_role(raw_type);
        match role {
            Hs3BinnedDistRole::HistFactoryChannel => {}
            Hs3BinnedDistRole::GaussianConstraint | Hs3BinnedDistRole::BifurGaussConstraint => {
                if let Some(function) = self.function_in(dist) {
                    return self.add_formula_constraint(dist, function);
                }
                let (param, observed) = self
                    .constrained_param(dist)
                    .ok_or_else(|| no_param(raw_type, "'x' or 'mean'"))?;
                let sigma =
                    |keys: &[&str]| self.values.number(first_field(dist, keys)).unwrap_or(1.0);
                let sigmas = if role == Hs3BinnedDistRole::BifurGaussConstraint {
                    (
                        sigma(&["sigma_down", "sigma_l", "sigma_L", "sigmaL"]),
                        sigma(&["sigma_up", "sigma_r", "sigma_R", "sigmaR"]),
                    )
                } else {
                    (sigma(&["sigma"]), sigma(&["sigma"]))
                };
                let is_valid = |sigma: f64| sigma.is_finite() && sigma > 0.0;
                if !(is_valid(sigmas.0) && is_valid(sigmas.1)) {
                    return Err(format!(
                        "import_model_from_hs3_json: constraint '{name}' has non-positive sigma ({}, {})",
                        sigmas.0, sigmas.1
                    ));
                }
                let is_lnn = param < self.model.structure.n_lnn;
                let default_mean = if is_lnn {
                    0.0
                } else {
                    self.model.overlay.initial[param]
                };
                let mean = dist["nominal_mean"].as_f64().or(observed);
                self.add_gaussian(param, mean, observed, default_mean, sigmas);
                self.read_ignored(dist, param);
            }
            Hs3BinnedDistRole::PoissonConstraint => {
                let (param, observed) = self
                    .constrained_param(dist)
                    .ok_or_else(|| no_param(HS3_DIST_POISSON, "'x' or 'mean'"))?;
                self.model.add_poisson_constraint(param);
                if let Some(observed) = observed {
                    self.set_default_gobs(param, observed);
                }
                self.read_ignored(dist, param);
            }
            Hs3BinnedDistRole::LogNormalConstraint => {
                let has_param = self.add_lognormal_constraint(name, dist)?;
                if !has_param {
                    return Err(no_param(raw_type, "'x' or 'mu'/'m0'"));
                }
            }
            Hs3BinnedDistRole::GenericConstraint => {
                let expression = dist["expression"].as_str().ok_or_else(|| {
                    format!(
                        "import_model_from_hs3_json: generic_dist auxiliary distribution '{name}' missing 'expression'"
                    )
                })?;
                let (param, observable, sigma_down, sigma_up) =
                    parse_bifur_generic_dist_expr(expression).ok_or_else(|| {
                        format!(
                            "import_model_from_hs3_json: unsupported generic_dist auxiliary distribution '{name}' (only bifurcated-Gaussian generic_dist constraints are supported in binned HistFactory models)"
                        )
                    })?;
                let k = self.model.param(&param).ok_or_else(|| {
                    format!(
                        "import_model_from_hs3_json: generic_dist '{name}' references unknown parameter '{param}'"
                    )
                })?;
                let observed = self.observed_value(&observable, &param);
                let default_mean = self.model.overlay.initial[k];
                let sigmas = (sigma_down, sigma_up);
                self.add_gaussian(k, observed, observed, default_mean, sigmas);
            }
            Hs3BinnedDistRole::Unsupported => {
                return Err(format!(
                    "import_model_from_hs3_json: unsupported auxiliary distribution '{name}' of type '{raw_type}' \
                     (supported: {HS3_DIST_HISTFACTORY}, {HS3_DIST_GAUSSIAN}, {HS3_DIST_BIFURCATED_GAUSSIAN}, {HS3_DIST_POISSON}, {HS3_DIST_LOGNORMAL}, {HS3_DIST_GENERIC})"
                ));
            }
        }
        Ok(())
    }

    /// The function that is the mean, or else the variable, of a Gaussian.
    fn function_in(&self, dist: &Value) -> Option<(&'a str, &'a Value)> {
        [first_field(dist, &["mean", "mu"]), &dist["x"]]
            .into_iter()
            .filter_map(Value::as_str)
            .find_map(|name| self.functions.get_key_value(name))
            .map(|(&name, &function)| (name, function))
    }

    fn add_formula_constraint(
        &mut self,
        dist: &Value,
        (function_name, function): (&str, &Value),
    ) -> Result<(), String> {
        let expression = first_field(function, &["expression", "formula"]).as_str();
        let expression = expression.ok_or_else(|| {
            format!(
                "import_model_from_hs3_json: formula constraint function '{function_name}' missing 'expression'"
            )
        })?;
        let (expr, args) = compile_hs3_expr(
            expression,
            function_params(function),
            &self.model.param_index,
            format_args!("import_model_from_hs3_json: formula constraint '{function_name}'"),
            format_args!("import_model_from_hs3_json: formula constraint"),
        )?;
        let name = dist["combine_formula_constraint_name"]
            .as_str()
            .or_else(|| dist["name"].as_str())
            .unwrap_or(function_name);
        let constraint = FormulaConstraint {
            name: name.to_string(),
            expr,
            args,
            sigma: dist["sigma"].as_f64().unwrap_or(1.0),
        };
        self.model.structure.formula_constraints.push(constraint);
        Ok(())
    }

    /// The parameter that a distribution of `x` and `mean` constrains, and its observed value if
    /// the document has one.
    fn constrained_param(&self, dist: &Value) -> Option<(usize, Option<f64>)> {
        let param = |name: &str| self.model.param(name);
        let is_const = |name: &str| self.values.const_names.contains(name);
        match (&dist["x"], first_field(dist, &["mean", "mu"])) {
            (Value::String(x), Value::String(mean)) => {
                let (name, k, observable) = match (param(x), param(mean)) {
                    (Some(k), None) => (x, k, mean),
                    (Some(k), Some(_)) if is_const(mean) && !is_const(x) => (x, k, mean),
                    (_, Some(k)) => (mean, k, x),
                    (None, None) => return None,
                };
                Some((k, self.observed_value(observable, name)))
            }
            (Value::String(name), Value::Number(value))
            | (Value::Number(value), Value::String(name)) => Some((param(name)?, value.as_f64())),
            _ => None,
        }
    }

    fn observed_value(&self, observable: &str, param: &str) -> Option<f64> {
        let by_name = self.values.any.get(observable);
        by_name.or_else(|| self.values.gobs.get(param)).copied()
    }

    /// Set the global observable of a parameter, unless the document gives its value.
    fn set_default_gobs(&mut self, param: usize, value: f64) {
        let overlay = &mut self.model.overlay;
        if !self.values.gobs.contains_key(overlay.names[param].as_str()) {
            overlay.gobs[param] = value;
        }
    }

    /// Constrain a parameter to `mean`, or else to its global observable, or else to
    /// `default_mean`.
    fn add_gaussian(
        &mut self,
        param: usize,
        mean: Option<f64>,
        observed: Option<f64>,
        default_mean: f64,
        sigmas: (f64, f64),
    ) {
        self.set_default_gobs(param, default_mean);
        let mean = mean.unwrap_or(self.model.overlay.gobs[param]);
        self.set_default_gobs(param, observed.unwrap_or(mean));
        self.model.set_constraint(param, mean, sigmas);
    }

    fn read_ignored(&mut self, dist: &Value, param: usize) {
        if dist["ignored"].as_bool() == Some(true) {
            self.model.ignore_constraint(param);
        }
    }

    /// Add a constraint from a standard HS3/pyhs3 `lognormal_dist(x, mu, sigma)` or a RooFit
    /// `roolognormal_dist(x, m0, k)`. Returns false if none of its fields is a parameter.
    fn add_lognormal_constraint(&mut self, name: &str, dist: &Value) -> Result<bool, String> {
        let ctx = format!("import_model_from_hs3_json: lognormal constraint '{name}'");
        let x = &dist["x"];
        let location = first_field(dist, &["mu", "mean", "m0"]);
        let is_roofit = dist.get("m0").is_some() || dist.get("k").is_some();
        let sigma = if is_roofit {
            let k = self.values.number(first_field(dist, &["k", "sigma"]));
            let k = k.ok_or_else(|| format!("{ctx} missing numeric 'k'/'sigma'"))?;
            if !(k.is_finite() && k > 0.0 && (k - 1.0).abs() > 1e-15) {
                return Err(format!("{ctx} has invalid k={k}"));
            }
            k.ln().abs()
        } else {
            let sigma = self.values.number(&dist["sigma"]).unwrap_or(1.0);
            if !(sigma.is_finite() && sigma > 0.0) {
                return Err(format!("{ctx} has non-positive sigma={sigma}"));
            }
            sigma
        };

        let param = |field: &Value| self.model.param(field.as_str()?);
        let is_const_x = x
            .as_str()
            .is_some_and(|x| self.values.const_names.contains(x));
        let (param, shift) = match (param(x), param(location)) {
            // `mu`/`m0` is the model parameter, `x` is the constant auxiliary observable `x_obs > 0`
            (x_param, Some(param)) if x_param.is_none() || is_const_x => {
                let gobs = || {
                    let gobs = &self.values.gobs;
                    gobs.get(location.as_str()?).copied()
                };
                let x_obs = self.values.number(x).or_else(gobs).unwrap_or(1.0);
                if !(x_obs.is_finite() && x_obs > 0.0) {
                    return Err(format!("{ctx} requires positive x_obs, got {x_obs}"));
                }
                let ln_x = x_obs.ln();
                if !is_roofit {
                    self.set_default_gobs(param, ln_x);
                    self.model.set_constraint(param, ln_x, (sigma, sigma));
                    return Ok(true);
                }
                (param, ln_x)
            }
            // `x` is the positive model parameter, `mu`/`m0` is the constant log-location
            (Some(param), _) => {
                let location = self.values.number(location).unwrap_or(0.0);
                let is_median = is_roofit && location > 0.0;
                (param, if is_median { location.ln() } else { location })
            }
            (None, _) => return Ok(false),
        };
        let expression = format!("log(@0) - ({})", fmt_portable_f64(shift));
        let constraint = FormulaConstraint {
            name: name.to_string(),
            expr: crate::formula::parse(&expression).map_err(|e| format!("{ctx}: {e}"))?,
            args: vec![param],
            sigma,
        };
        self.model.structure.formula_constraints.push(constraint);
        Ok(true)
    }
}

/// Substitute already-expanded helper function names inside an expression string with
/// parenthesized definitions, skipping function calls (`ident(...)`) and non-function variables.
fn inline_func_refs_in_expr(expr_text: &str, expanded_funcs: &HashMap<&str, String>) -> String {
    visit_expr_idents(expr_text, |ident, is_call, out| {
        match expanded_funcs.get(ident).filter(|_| !is_call) {
            Some(body) => {
                out.push('(');
                out.push_str(body);
                out.push(')');
            }
            None => out.push_str(ident),
        }
    })
}

/// If `s` is `exp(<inner>)` where `<inner>` is a top-level sum `t1 + t2 + ...` of >= 2 additive
/// terms (at parenthesis depth 0, ignoring scientific-notation exponents like `1e+5`), return
/// `Some(vec![t1, t2, ...])` so `exp(t1 + t2 + ...)` can be compiled as a product of compact
/// `Formula` factors `[exp(t1), exp(t2), ...]` without ever hitting `MAX_FORMULA_NODES`.
fn split_top_level_exp_sum(s: &str) -> Option<Vec<&str>> {
    let inner = s.trim().strip_prefix("exp(")?.strip_suffix(')')?;
    let bytes = inner.as_bytes();
    let mut terms = Vec::new();
    let mut start = 0;
    let mut depth = 0;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => depth += 1,
            // The parenthesis after `exp` ends before the end of the text.
            b')' if depth == 0 => return None,
            b')' => depth -= 1,
            b'+' if depth == 0 && i > start => {
                let is_exponent = i >= 2
                    && matches!(bytes[i - 1], b'e' | b'E')
                    && (bytes[i - 2].is_ascii_digit() || bytes[i - 2] == b'.');
                if !is_exponent {
                    terms.push(inner[start..i].trim());
                    start = i + 1;
                }
            }
            _ => {}
        }
    }
    terms.push(inner[start..].trim());
    let is_sum = depth == 0 && terms.len() >= 2 && terms.iter().all(|term| !term.is_empty());
    is_sum.then_some(terms)
}

fn hs3_expr_atom(value: &Value, ctx: fmt::Arguments<'_>) -> Result<String, String> {
    match value {
        Value::Number(n) => {
            let number = n
                .as_f64()
                .ok_or_else(|| format!("{ctx}: non-finite number"))?;
            Ok(fmt_portable_f64(number))
        }
        Value::String(name) if !name.trim().is_empty() => Ok(name.trim().to_string()),
        other => Err(format!(
            "{ctx}: expected number or parameter/function name, got {other}"
        )),
    }
}

/// The items of a list as operands in parentheses.
fn hs3_operands(list: &[Value], ctx: fmt::Arguments<'_>) -> Result<Vec<String>, String> {
    let operand = |(i, item)| {
        let atom = hs3_expr_atom(item, format_args!("{ctx}[{i}]"))?;
        Ok(format!("({atom})"))
    };
    list.iter().enumerate().map(operand).collect()
}

fn build_combine_smoothstep_expr(th: &str, lhi: f64, llo: f64) -> String {
    let avg = 0.5 * (lhi + llo);
    let hd = 0.5 * (lhi - llo);
    let avg_s = fmt_portable_f64(avg);
    if hd == 0.0 {
        format!("({th}*{avg_s})")
    } else {
        let hd_s = fmt_portable_f64(hd);
        let c = format!("(0.5*(abs(2*({th})+1)-abs(2*({th})-1)))");
        let sm = format!("(0.125*{c}*({c}*{c}*(3*{c}*{c}-10)+15))");
        format!("(({th})*({avg_s}+{hd_s}*{sm}))")
    }
}

/// Lower any supported HS3 `v0.2` function JSON node into its name and an expression string (still
/// referencing parameter or upstream function names), returning a hard `Err` on missing required
/// fields or unsupported function types (NEVER silently defaulting to `"1"`!).
fn lower_hs3_function_to_expr(function: &Value) -> Result<(&str, String), String> {
    let non_empty = |key: &str| function[key].as_str().filter(|s| !s.is_empty());
    let name = non_empty("name")
        .ok_or("import_model_from_hs3_json: function entry missing non-empty 'name'")?;
    let raw_type = non_empty("type").ok_or_else(|| {
        format!("import_model_from_hs3_json: function '{name}' missing non-empty 'type'")
    })?;
    let kind = raw_type.to_ascii_lowercase();
    // The error for a field without a usable value
    let missing = |kind: &str, what: &str| {
        format!("import_model_from_hs3_json: {kind} '{name}' missing {what}")
    };

    let expression = match kind.as_str() {
        "generic_function" | "formula" => {
            let expression = first_field(function, &["expression", "formula"]).as_str();
            expression
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| missing("generic_function", "required non-empty 'expression'"))?
                .to_string()
        }
        "constant" | "const" => {
            let value = function["value"].as_f64();
            fmt_portable_f64(value.ok_or_else(|| missing("constant function", "finite 'value'"))?)
        }
        "product" => {
            let factors = first_field(function, &["factors", "args"])
                .as_array()
                .ok_or_else(|| missing("product function", "'factors' array"))?;
            let ctx = format_args!("import_model_from_hs3_json: product '{name}'.factors");
            match hs3_operands(factors, ctx)?.as_slice() {
                [] => "1.0".to_string(),
                factors => factors.join(" * "),
            }
        }
        "sum" | "addition" => {
            let summands = first_field(function, &["summands", "terms", "args"])
                .as_array()
                .ok_or_else(|| missing("sum function", "'summands' array"))?;
            let ctx = format_args!("import_model_from_hs3_json: sum '{name}'.summands");
            match hs3_operands(summands, ctx)?.as_slice() {
                [] => "0.0".to_string(),
                summands => summands.join(" + "),
            }
        }
        "interpolation" => lower_hs3_interpolation(name, function)?,
        "cms::process_normalization" | "process_normalization" | "process_norm" => {
            lower_hs3_process_normalization(name, function)?
        }
        "cms::asympow" | "asym_pow" => {
            let atom = |keys: &[&str], what: &str| {
                let field =
                    find_field(function, keys).ok_or_else(|| missing("asympow function", what))?;
                let ctx = format_args!("import_model_from_hs3_json: asympow '{name}'.{}", keys[0]);
                hs3_expr_atom(field, ctx)
            };
            let kappa_low = atom(&["kappaLow", "kappa_low"], "'kappaLow'/'kappa_low'")?;
            let kappa_high = atom(&["kappaHigh", "kappa_high"], "'kappaHigh'/'kappa_high'")?;
            let theta = atom(&["theta"], "'theta'")?;
            format!(
                "((({theta}) < 0) ? pow(({kappa_low}), -({theta})) : pow(({kappa_high}), ({theta})))"
            )
        }
        other => {
            return Err(format!(
                "import_model_from_hs3_json: function '{name}' has unsupported type '{other}' \
                 (supported: generic_function, constant, product, sum, interpolation, \
                 CMS::process_normalization, CMS::asympow)"
            ));
        }
    };
    Ok((name, expression))
}

fn lower_hs3_interpolation(name: &str, function: &Value) -> Result<String, String> {
    let ctx = format!("import_model_from_hs3_json: interpolation '{name}'");
    let missing = |what: fmt::Arguments<'_>| {
        format!("import_model_from_hs3_json: interpolation function '{name}' missing {what}")
    };
    let list = |key: &str| {
        let list = function[key].as_array();
        list.ok_or_else(|| missing(format_args!("'{key}' array")))
    };
    let nominal = function
        .get("nom")
        .ok_or_else(|| missing(format_args!("'nom'")))?;
    let nom = hs3_expr_atom(nominal, format_args!("{ctx}.nom"))?;
    let highs = list("high")?;
    let lows = list("low")?;
    let vars = list("vars")?;
    let codes = list("interpolationCodes")?;
    let n = vars.len();
    if highs.len() != n || lows.len() != n || codes.len() != n {
        return Err(format!(
            "import_model_from_hs3_json: interpolation function '{name}' array length mismatch (vars={n}, high={}, low={}, codes={})",
            highs.len(),
            lows.len(),
            codes.len()
        ));
    }
    let mut add_terms: Vec<String> = Vec::new();
    let mut mult_terms: Vec<String> = Vec::new();
    for i in 0..n {
        let v = hs3_expr_atom(&vars[i], format_args!("{ctx}.vars[{i}]"))?;
        let hi = hs3_expr_atom(&highs[i], format_args!("{ctx}.high[{i}]"))?;
        let lo = hs3_expr_atom(&lows[i], format_args!("{ctx}.low[{i}]"))?;
        let code = match codes[i].as_str() {
            Some("code0") => Some(0),
            Some("code1") => Some(1),
            Some("code2") => Some(2),
            Some("code4") => Some(4),
            Some("code4p") => Some(6),
            _ => codes[i].as_i64(),
        };
        match code {
            // Piecewise linear additive
            Some(0) => add_terms.push(format!(
                "(({v} >= 0) ? (({v})*(({hi}) - ({nom}))) : (({v})*(({nom}) - ({lo}))))"
            )),
            // Piecewise exponential multiplicative
            Some(1) => mult_terms.push(format!(
                "(({v} >= 0) ? pow(({hi})/({nom}), {v}) : pow(({lo})/({nom}), -({v})))"
            )),
            // Quadratic interpolation for |v| < 1, linear outside
            Some(2) => add_terms.push(format!(
                "(({v} >= 1) ? (({v})*(({hi}) - ({nom}))) : \
                 (({v} <= -1) ? ((-({v}))*(({lo}) - ({nom}))) : \
                 (0.5*({v})*(({hi}) - ({lo})) + 0.5*({v})*({v})*(({hi}) + ({lo}) - 2.0*({nom})))))"
            )),
            // Poly6 log-interpolation in |v| < 1, exponential outside (multiplicative)
            Some(4) => mult_terms.push(format!(
                "(({v} >= 1) ? pow(({hi})/({nom}), {v}) : \
                 (({v} <= -1) ? pow(({lo})/({nom}), -({v})) : \
                 exp(({v})*(0.5*(log(({hi})/({nom})) - log(({lo})/({nom}))) + \
                 0.0625*({v})*(log(({hi})/({nom})) + log(({lo})/({nom})))*(15 + ({v})*({v})*(3*({v})*({v}) - 10))))))"
            )),
            // Poly6 linear-extrapolated additive (code4p / code6)
            Some(6) => add_terms.push(format!(
                "(({v} >= 1) ? (({v})*(({hi}) - ({nom}))) : \
                 (({v} <= -1) ? ((-({v}))*(({lo}) - ({nom}))) : \
                 (({v})*(0.5*(({hi}) - ({lo})) + 0.0625*({v})*(({hi}) + ({lo}) - 2.0*({nom}))*(15 + ({v})*({v})*(3*({v})*({v}) - 10))))))"
            )),
            _ => {
                return Err(format!(
                    "import_model_from_hs3_json: interpolation function '{name}' has unsupported interpolation code {}",
                    codes[i]
                ));
            }
        }
    }
    let mut result = format!("({nom})");
    if !add_terms.is_empty() {
        result = format!("({result} + {})", add_terms.join(" + "));
    }
    if !mult_terms.is_empty() {
        result = format!("({result} * {})", mult_terms.join(" * "));
    }
    if function["positiveDefinite"].as_bool() == Some(true) {
        result = format!("max({result}, 0.0)");
    }
    Ok(result)
}

fn lower_hs3_process_normalization(name: &str, function: &Value) -> Result<String, String> {
    let ctx = format!("import_model_from_hs3_json: process_normalization '{name}'");
    let text = |value: &Value, at: fmt::Arguments<'_>| {
        let text = value.as_str().map(str::to_string);
        text.ok_or_else(|| format!("{ctx}.{at} must be string"))
    };
    let number = |value: &Value, at: fmt::Arguments<'_>| {
        let number = value.as_f64();
        number.ok_or_else(|| format!("{ctx}.{at} must be number"))
    };
    let check_list = |value: &Value, at: fmt::Arguments<'_>, shape: &str| {
        let is_list = value.is_array().then_some(());
        is_list.ok_or_else(|| format!("{ctx}.{at} must be {shape}"))
    };
    let symmetric = |theta: &str, log_kappa| format!("(({theta})*{})", fmt_portable_f64(log_kappa));

    let mut exp_terms: Vec<String> = Vec::new();
    if let Some(thetas) = function["thetaList"].as_array() {
        let log_kappas = items(&function["logKappa"]);
        if !log_kappas.is_empty() && log_kappas.len() != thetas.len() {
            return Err(format!("{ctx} thetaList/logKappa length mismatch"));
        }
        for (i, theta) in thetas.iter().enumerate() {
            let theta = theta
                .as_str()
                .ok_or_else(|| format!("{ctx}.thetaList[{i}] must be a string"))?;
            let log_kappa = log_kappas.get(i).and_then(Value::as_f64);
            exp_terms.push(symmetric(theta, log_kappa.unwrap_or(0.0)));
        }
    }
    for (i, entry) in items(&function["sym_log_kappas"]).iter().enumerate() {
        let at = format!("sym_log_kappas[{i}]");
        check_list(entry, format_args!("{at}"), "[param, log_kappa]")?;
        let theta = text(&entry[0], format_args!("{at}[0]"))?;
        let log_kappa = number(&entry[1], format_args!("{at}[1]"))?;
        exp_terms.push(symmetric(&theta, log_kappa));
    }
    if let Some(thetas) = function["asymmThetaList"].as_array() {
        let log_kappas = function["logAsymmKappa"]
            .as_array()
            .ok_or_else(|| format!("{ctx} missing 'logAsymmKappa'"))?;
        if log_kappas.len() != thetas.len() {
            return Err(format!(
                "{ctx} asymmThetaList/logAsymmKappa length mismatch"
            ));
        }
        for (i, (theta, sides)) in thetas.iter().zip(log_kappas).enumerate() {
            let theta = text(theta, format_args!("asymmThetaList[{i}]"))?;
            let at = format!("logAsymmKappa[{i}]");
            check_list(sides, format_args!("{at}"), "[log_lo, log_hi]")?;
            let log_lo = number(&sides[0], format_args!("{at}[0]"))?;
            let log_hi = number(&sides[1], format_args!("{at}[1]"))?;
            exp_terms.push(build_combine_smoothstep_expr(&theta, log_hi, -log_lo));
        }
    }
    for (i, entry) in items(&function["asym_log_kappas"]).iter().enumerate() {
        let at = format!("asym_log_kappas[{i}]");
        check_list(entry, format_args!("{at}"), "[param, log_lo, log_hi]")?;
        let theta = text(&entry[0], format_args!("{at}[0]"))?;
        let log_lo = number(&entry[1], format_args!("{at}[1]"))?;
        let log_hi = number(&entry[2], format_args!("{at}[2]"))?;
        exp_terms.push(build_combine_smoothstep_expr(&theta, log_hi, -log_lo));
    }

    let nominal = first_field(function, &["nominalValue", "nominal"]);
    let mut factors = vec![fmt_portable_f64(nominal.as_f64().unwrap_or(1.0))];
    if !exp_terms.is_empty() {
        factors.push(format!("exp({})", exp_terms.join(" + ")));
    }
    let others = items(first_field(function, &["otherFactorList", "other_factors"]));
    factors.extend(hs3_operands(others, format_args!("{ctx}.otherFactorList"))?);
    Ok(factors.join(" * "))
}

struct Hs3Function<'a> {
    name: &'a str,
    expression: String,
    node: &'a Value,
    /// Indices of the functions that the expression uses.
    uses: Vec<usize>,
}

/// Validate and lower all functions (P0 fix: NEVER default missing expression or unknown type to
/// `"1"`!), and order them such that each comes after those that it uses.
fn sorted_hs3_functions(nodes: &[Value]) -> Result<Vec<Hs3Function<'_>>, String> {
    let mut functions: Vec<Hs3Function<'_>> = Vec::with_capacity(nodes.len());
    let mut index_of: HashMap<&str, usize> = HashMap::with_capacity(nodes.len());
    for node in nodes {
        if node.get("combine_formula_constraint").is_some() {
            continue;
        }
        let (name, expression) = lower_hs3_function_to_expr(node)?;
        if index_of.insert(name, functions.len()).is_some() {
            return Err(format!(
                "import_model_from_hs3_json: duplicate function name '{name}'"
            ));
        }
        functions.push(Hs3Function {
            name,
            expression,
            node,
            uses: Vec::new(),
        });
    }
    for function in &mut functions {
        let _ = visit_expr_idents(&function.expression, |ident, is_call, _| {
            if let Some(&used) = index_of.get(ident).filter(|_| !is_call) {
                if !function.uses.contains(&used) {
                    function.uses.push(used);
                }
            }
        });
    }

    #[derive(Clone, Copy, PartialEq)]
    enum State {
        New,
        Open,
        Done,
    }
    let mut state = vec![State::New; functions.len()];
    let mut order = Vec::with_capacity(functions.len());
    for start in 0..functions.len() {
        if state[start] != State::New {
            continue;
        }
        state[start] = State::Open;
        // Depth-first search; each entry is a function and how many of those it uses are done.
        let mut stack = vec![(start, 0)];
        while let Some((current, n_done)) = stack.pop() {
            let Some(&used) = functions[current].uses.get(n_done) else {
                state[current] = State::Done;
                order.push(current);
                continue;
            };
            stack.push((current, n_done + 1));
            match state[used] {
                State::New => {
                    state[used] = State::Open;
                    stack.push((used, 0));
                }
                State::Open => {
                    return Err(format!(
                        "import_model_from_hs3_json: cyclic function dependency involving '{}'",
                        functions[used].name
                    ));
                }
                State::Done => {}
            }
        }
    }
    let mut functions: Vec<Option<Hs3Function<'_>>> = functions.into_iter().map(Some).collect();
    Ok(order.iter().filter_map(|&i| functions[i].take()).collect())
}

impl<'a> Hs3Importer<'a> {
    /// Turn each function into formula rateParams or a yield expression of parameters only.
    fn add_functions(&mut self, nodes: &'a [Value]) -> Result<(), String> {
        let mut expanded: HashMap<&str, String> = HashMap::with_capacity(nodes.len());
        for function in sorted_hs3_functions(nodes)? {
            let Hs3Function {
                name,
                expression,
                node,
                uses,
            } = function;
            let params = function_params(node);
            let yield_expr_name = node["combine_yield_expr_name"].as_str();
            let is_yield_expr = node.get("combine_yield_expr_name").is_some();

            // If the expression is `exp(t1 + t2 + ...)` referencing helper functions (e.g. our grouped
            // smoothstep `lnN` functions), compile each `exp(t_j)` as an independent `Formula` factor
            // so `exp(t1) * exp(t2) * ...` stays compact and never hits `MAX_FORMULA_NODES`.
            let terms = Some(&expression)
                .filter(|_| !is_yield_expr && !uses.is_empty() && params.is_none())
                .and_then(|expression| split_top_level_exp_sum(expression));
            let inlined = inline_func_refs_in_expr(&expression, &expanded);
            if let Some(terms) = terms {
                for (i, term) in terms.iter().enumerate() {
                    let factor = format!("exp({})", inline_func_refs_in_expr(term, &expanded));
                    let label = format!("{name}#{i}");
                    let (expr, args) = self.compile_function(&label, &factor, None)?;
                    self.add_formula(name, format!("{name}_{i}"), expr, args);
                }
                expanded.insert(name, inlined);
                continue;
            }

            let (expr, args) = self.compile_function(name, &inlined, params)?;
            expanded.insert(name, inlined);
            if let Some(yield_expr_name) = yield_expr_name {
                let yield_exprs = &mut self.model.structure.yield_exprs;
                self.yield_expr_of.insert(name, yield_exprs.len());
                yield_exprs.push(YieldExpr {
                    name: yield_expr_name.to_string(),
                    expr,
                    args,
                });
            } else {
                let formula_name = node["combine_formula_name"].as_str().unwrap_or(name);
                self.add_formula(name, formula_name.to_string(), expr, args);
            }
        }
        Ok(())
    }

    fn compile_function(
        &self,
        name: &str,
        expression: &str,
        params: Option<Vec<String>>,
    ) -> Result<(Expr, Vec<usize>), String> {
        let ctx = format_args!("import_model_from_hs3_json: function '{name}'");
        compile_hs3_expr(expression, params, &self.model.param_index, ctx, ctx)
    }

    fn add_formula(&mut self, function: &'a str, name: String, expr: Expr, args: Vec<usize>) {
        let formulas = &mut self.model.structure.formulas;
        let indices = self.formulas_of.entry(function).or_default();
        indices.push(formulas.len());
        formulas.push(Formula {
            name,
            expr,
            args,
            cells: Vec::new(),
        });
    }

    fn scale_by_formulas(&mut self, function: &str, cell: usize) {
        for &i in self.formulas_of.get(function).into_iter().flatten() {
            self.model.structure.formulas[i].cells.push(cell);
        }
    }

    /// Let a parameter scale a cell: as its signal strength, or as a rateParam.
    fn scale_by_param(&mut self, param: usize, is_poi: bool, cell: usize, sample: &Hs3Sample<'_>) {
        if !is_poi {
            return self.model.scale_by_rate_param(cell, param);
        }
        let model = &mut self.model.structure;
        model.cell_yield_scale[cell] = YieldScale::Param(param);
        if sample.is_signal.is_none() {
            model.is_signal[cell] = true;
        }
    }

    /// Set the yields of a sample and apply its modifiers.
    fn add_sample(
        &mut self,
        sample: &Hs3Sample<'_>,
        cell_of: &HashMap<(usize, &str), usize>,
    ) -> Result<(), String> {
        let mut slots: Vec<Option<usize>> = vec![None; sample.bins.len()];
        let model = &mut self.model.structure;
        for (loc, bin) in sample.bins.clone().enumerate() {
            let cell = cell_of.get(&(bin, sample.process)).copied();
            let Some(cell) = cell.filter(|_| sample.present[loc]) else {
                continue;
            };
            slots[loc] = Some(cell);
            let content = sample.contents[loc];
            let from_meta = |values: &Option<Vec<f64>>| values.as_ref()?.get(loc).copied();
            model.rate[cell] = from_meta(&sample.raw_rates).unwrap_or(content);
            model.rel_err[cell] = from_meta(&sample.rel_err).unwrap_or_else(|| {
                if content > 0.0 {
                    sample.errors[loc] / content
                } else {
                    0.0
                }
            });
            if let Some(&is_signal) = sample.is_signal.as_ref().and_then(|flags| flags.get(loc)) {
                model.is_signal[cell] = is_signal;
            }
        }

        let mut histosys: Vec<&Value> = Vec::new();
        for modifier in &sample.modifiers {
            self.add_modifier(modifier, sample, &slots, &mut histosys)?;
        }
        if !sample.template.is_null() || !histosys.is_empty() {
            self.add_template(sample, &slots, &histosys)?;
        }
        Ok(())
    }

    /// Apply a modifier to the cells of its sample. Those that need a template go to `histosys`.
    #[deny(clippy::wildcard_enum_match_arm)]
    fn add_modifier<'m>(
        &mut self,
        modifier: &'m Value,
        sample: &Hs3Sample<'_>,
        slots: &[Option<usize>],
        histosys: &mut Vec<&'m Value>,
    ) -> Result<(), String> {
        let name = modifier_param(modifier);
        let raw_type = modifier["type"].as_str().unwrap_or("");
        let kind = Hs3ModifierKind::parse(raw_type, name, sample.process)?;
        let param = self.model.param(name);
        let cell_at = |loc: usize| slots.get(loc).copied().flatten();
        let cells = slots.iter().enumerate();
        let cells = cells.filter_map(|(loc, &slot)| Some((loc, slot?)));
        let locs_in = |list: &Value| -> Option<Vec<usize>> {
            Some(list.as_array()?.iter().filter_map(as_index).collect())
        };
        let active_locs = locs_in(&modifier["bins"]);
        let is_active = |loc: &usize| active_locs.as_ref().is_none_or(|locs| locs.contains(loc));
        let active_cells = cells.clone().filter(|(loc, _)| is_active(loc));

        match kind {
            Hs3ModifierKind::NormSys => {
                let Some(k) = param.filter(|&k| k < self.model.structure.n_lnn) else {
                    return Ok(());
                };
                let effect_in = normsys_effects(&modifier["data"]);
                for (loc, cell) in active_cells {
                    if let Some((log_hi, log_lo)) = effect_in(loc) {
                        self.model.lnn_entries[k].push((cell as u32, log_hi, log_lo));
                    }
                }
            }
            Hs3ModifierKind::HistoSys => histosys.push(modifier),
            Hs3ModifierKind::NormFactor => {
                let role = modifier["combine_role"].as_str().unwrap_or("");
                if role == "yield_scale_expr" {
                    if let Some(&e) = self.yield_expr_of.get(name) {
                        for (_, cell) in active_cells {
                            self.model.structure.cell_yield_scale[cell] = YieldScale::Expr(e);
                        }
                    }
                } else if role == "formula" || self.formulas_of.contains_key(name) {
                    active_cells.for_each(|(_, cell)| self.scale_by_formulas(name, cell));
                } else if let Some(k) = param {
                    let is_poi =
                        role == "yield_scale_param" || (role.is_empty() && self.is_poi(name));
                    for (_, cell) in active_cells {
                        self.scale_by_param(k, is_poi, cell, sample);
                    }
                }
            }
            Hs3ModifierKind::ShapeFactor => {
                let Some(names) = modifier["parameters"].as_array() else {
                    for (loc, cell) in cells {
                        if let Some(k) = self.model.param(&bin_param_name(name, loc)) {
                            self.model.scale_by_rate_param(cell, k);
                        }
                    }
                    return Ok(());
                };
                for (loc, cell) in cells {
                    let Some(name) = names.get(loc).and_then(Value::as_str) else {
                        continue;
                    };
                    if name.is_empty() || name == PORTABLE_UNIT_CONST_NAME {
                        continue;
                    }
                    if let Some(&e) = self.yield_expr_of.get(name) {
                        self.model.structure.cell_yield_scale[cell] = YieldScale::Expr(e);
                    } else if self.formulas_of.contains_key(name) {
                        self.scale_by_formulas(name, cell);
                    } else if let Some(k) = self.model.param(name) {
                        self.scale_by_param(k, self.is_poi(name), cell, sample);
                    }
                }
            }
            Hs3ModifierKind::ShapeSys if modifier["combine_gmn"].is_object() => {
                let locs = locs_in(&modifier["combine_gmn"]["bins"]);
                if let Some(k) = param {
                    for loc in locs.unwrap_or_else(|| (0..slots.len()).collect()) {
                        if let Some(cell) = cell_at(loc) {
                            self.model.scale_by_rate_param(cell, k);
                        }
                    }
                }
            }
            Hs3ModifierKind::ShapeSys | Hs3ModifierKind::StatError
                if modifier["combine_cell_stat"].is_object() =>
            {
                let stat = &modifier["combine_cell_stat"];
                let loc = as_index(&stat["bin"]).unwrap_or(0);
                let is_poisson = kind == Hs3ModifierKind::ShapeSys;
                if let (Some(cell), Some(param)) = (cell_at(loc), param) {
                    self.model.structure.cell_stats.push(CellStat {
                        param,
                        cell,
                        poisson: stat["poisson"].as_f64().filter(|_| is_poisson),
                    });
                }
            }
            Hs3ModifierKind::ShapeSys => {
                for (loc, n_eff) in shapesys_effective_counts(modifier, &sample.contents) {
                    let param = self.model.param(&bin_param_name(name, loc));
                    if let (Some(cell), Some(param)) = (cell_at(loc), param) {
                        self.model.add_poisson_stat(param, cell, n_eff);
                    }
                }
            }
            Hs3ModifierKind::Lumi => {
                if let Some(k) = param {
                    for (_, cell) in active_cells {
                        self.model.scale_by_rate_param(cell, k);
                    }
                }
            }
            Hs3ModifierKind::StatError => {
                let explicit = match modifier["data"].get("uncertainties") {
                    Some(errors) => Some(parse_f64_vec(
                        errors,
                        format_args!("staterror.uncertainties"),
                    )?),
                    None => None,
                };
                let errors = explicit.as_ref().unwrap_or(&sample.errors);
                if errors.len() != slots.len() {
                    return Err(format!(
                        "import_model_from_hs3_json: staterror '{name}' has {} bins, expected {}",
                        errors.len(),
                        slots.len()
                    ));
                }
                for (loc, &error) in errors.iter().enumerate().filter(|(_, &error)| error > 0.0) {
                    self.model.overlay.bb[sample.bins.start + loc] = true;
                    let model = &mut self.model.structure;
                    if let Some(cell) = cell_at(loc).filter(|_| sample.rel_err.is_none()) {
                        if model.rate[cell] > 0.0 {
                            model.rel_err[cell] = error / model.rate[cell];
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn is_poi(&self, name: &str) -> bool {
        self.pois.iter().any(|poi| poi == name)
    }

    fn add_template(
        &mut self,
        sample: &Hs3Sample<'_>,
        slots: &[Option<usize>],
        histosys: &[&Value],
    ) -> Result<(), String> {
        let cells: Vec<usize> = slots.iter().copied().flatten().collect();
        let zeros = || vec![0.0; cells.len()];
        let numbers = |object: &Value, key: &str, ctx: &str| match object.get(key) {
            Some(values) => parse_f64_vec(values, format_args!("{ctx}.{key}")).map(Some),
            None => Ok(None),
        };
        let meta = sample.template;
        let mut template = if meta.is_null() {
            let model = &mut self.model.structure;
            let present = |values: &[f64]| -> Vec<f64> {
                let values = values.iter().zip(slots);
                values
                    .filter_map(|(&value, slot)| slot.map(|_| value))
                    .collect()
            };
            let h0 = present(&sample.contents);
            let total: f64 = h0.iter().sum();
            let integral = if total > 0.0 { total } else { 1.0 };
            let mut err = present(&sample.errors);
            for (&cell, error) in cells.iter().zip(&mut err) {
                model.rate[cell] = integral;
                let is_positive = *error > 0.0;
                *error /= integral;
                if is_positive {
                    model.rel_err[cell] = *error;
                }
            }
            unnormalized_template(cells.clone(), h0, integral, err)
        } else {
            let h0 = numbers(meta, "h0", "template")?.unwrap_or_else(|| sample.contents.clone());
            Template {
                cells: cells.clone(),
                morphs: Vec::new(),
                mode: parse_template_mode(meta["mode"].as_str().unwrap_or("Events")),
                log: meta["log"].as_bool().unwrap_or(false),
                integral: meta["integral"].as_f64().unwrap_or_else(|| h0.iter().sum()),
                err: numbers(meta, "err", "template")?.unwrap_or_else(zeros),
                h0,
            }
        };
        for modifier in histosys {
            let param_name = modifier_param(modifier);
            let Some(param) = self.model.param(param_name) else {
                continue;
            };
            let name = modifier["name"].as_str().unwrap_or(param_name);
            let morph = &modifier["combine_morph"];
            if morph.is_object() {
                template.morphs.push(Morph {
                    name: name.to_string(),
                    param,
                    scale: morph["scale"].as_f64().unwrap_or(1.0),
                    region: morph["region"].as_f64().unwrap_or(1.0),
                    diff: numbers(morph, "diff", "combine_morph")?.unwrap_or_else(zeros),
                    sum: numbers(morph, "sum", "combine_morph")?.unwrap_or_else(zeros),
                });
                continue;
            }
            let contents = |side: &str| {
                let shifted = modifier["data"].get(side).ok_or_else(|| {
                    format!("import_model_from_hs3_json: histosys '{name}' missing {side} contents")
                })?;
                Ok::<_, String>(shifted.get("contents").unwrap_or(shifted))
            };
            let (hi, lo) = (contents("hi")?, contents("lo")?);
            let hi = parse_f64_vec(hi, format_args!("histosys[{name}].hi"))?;
            let lo = parse_f64_vec(lo, format_args!("histosys[{name}].lo"))?;
            let h0 = &template.h0;
            if hi.len() != h0.len() || lo.len() != h0.len() {
                return Err(format!(
                    "import_model_from_hs3_json: histosys '{name}' length mismatch"
                ));
            }
            let morph = morph_between(name, param, h0, &hi, &lo);
            template.morphs.push(morph);
        }
        self.model.structure.templates.push(template);
        Ok(())
    }
}

/// The function from a bin to the (log kappa up, -log kappa down) of a `normsys` there.
fn normsys_effects(data: &Value) -> impl Fn(usize) -> Option<(f64, f64)> + '_ {
    let from_kappas = |(hi, lo): (f64, f64)| (hi > 0.0 && lo > 0.0).then(|| (hi.ln(), -lo.ln()));
    let lists = |hi: &str, lo: &str| data[hi].as_array().zip(data[lo].as_array());
    let log_lists = lists("log_hi_bins", "log_lo_bins");
    let kappa_lists = lists("hi_bins", "lo_bins");
    let logs = data["log_hi"].as_f64().zip(data["log_lo"].as_f64());
    let kappa = |key: &str| data[key].as_f64().unwrap_or(1.0);
    let in_all_bins = logs.or_else(|| from_kappas((kappa("hi"), kappa("lo"))));
    move |loc| {
        let sides_at =
            |(hi, lo): (&Vec<Value>, &Vec<Value>)| hi.get(loc)?.as_f64().zip(lo.get(loc)?.as_f64());
        match (log_lists, kappa_lists) {
            (Some(logs), _) => sides_at(logs),
            (None, Some(kappas)) => sides_at(kappas).and_then(from_kappas),
            (None, None) => in_all_bins,
        }
    }
}
/// The cells of a model: in the order of the metadata, then those that are only in the samples.
///
/// Returns the names of the cells, their bins, and the cell of each bin and process.
#[allow(clippy::type_complexity)]
fn hs3_cells<'a>(
    meta: &'a Value,
    bin_names: &[String],
    samples: &[Hs3Sample<'a>],
) -> (
    Vec<(String, String)>,
    Vec<usize>,
    HashMap<(usize, &'a str), usize>,
) {
    let bin_index: HashMap<&str, usize> = bin_names.iter().map(String::as_str).zip(0..).collect();
    let mut cells: Vec<(String, String)> = Vec::new();
    let mut cell_of = HashMap::new();
    for pair in items(&meta["cell_order"]) {
        if let (Some(bin), Some(process)) = (pair[0].as_str(), pair[1].as_str()) {
            if let Some(&b) = bin_index.get(bin) {
                cell_of.insert((b, process), cells.len());
                cells.push((bin.to_string(), process.to_string()));
            }
        }
    }
    for sample in samples {
        for (bin, _) in sample.bins.clone().zip(&sample.present).filter(|(_, &p)| p) {
            cell_of.entry((bin, sample.process)).or_insert_with(|| {
                cells.push((bin_names[bin].clone(), sample.process.to_string()));
                cells.len() - 1
            });
        }
    }
    let cell_bin = cells
        .iter()
        .map(|(bin, _)| bin_index[bin.as_str()])
        .collect();
    (cells, cell_bin, cell_of)
}

/// Import a binned [`Model`] from an HS3 `v0.2` JSON string, with an optional explicit POI
/// override (e.g. from CLI `--poi`) when `analyses` is omitted or overridden (`PROP-05`).
pub fn import_model_from_hs3_json_with_poi(
    json_str: &str,
    poi_override: Option<&str>,
) -> Result<Model, String> {
    let root: Value = serde_json::from_str(json_str)
        .map_err(|e| format!("import_model_from_hs3_json: invalid JSON: {e}"))?;
    if !root.is_object() {
        return Err("import_model_from_hs3_json: top-level JSON must be an object".into());
    }
    if let Some(version) = root["metadata"]["hs3_version"].as_str() {
        if !version.starts_with(HS3_VERSION) {
            return Err(format!(
                "import_model_from_hs3_json: unsupported hs3_version '{version}' (expected '{HS3_VERSION}')"
            ));
        }
    }

    // Check `misc.hep_combine`: if a `normative_sha256` digest is present, verify it against
    // the canonical normative JSON (excluding `misc`). Only trust `misc.hep_combine` when the
    // digest matches; on ANY mismatch, ignore `misc.hep_combine` and parse strictly from the
    // normative HS3 nodes!
    let mut meta = first_field(&root["misc"], &["hep_combine", "combine_fit"]);
    if let Some(expected_sha) = meta["normative_sha256"].as_str() {
        let actual_sha = hs3_normative_sha256(&root)?;
        if actual_sha.eq_ignore_ascii_case(expected_sha) {
            return import_model_from_combine_snapshot(meta, poi_override);
        }
        // Tampered or stale hash: fall back strictly to normative HS3 nodes!
        meta = &NULL;
    }
    // From here on, `meta` is that of a legacy v2.0.1 / LegacyInline file without
    // `normative_sha256`, or `Null`.
    let has_meta = meta.is_object();

    if !root["distributions"].is_array() {
        return Err("import_model_from_hs3_json: missing 'distributions' array".into());
    }
    let functions = by_name(items(&root["functions"]));
    let channels = select_channels(&root)?;
    let bounds = read_hs3_domains(items(&root["domains"]))?;
    let values = Hs3Values::read(&root)?;
    let (bins, bins_of_channel) = read_hs3_bins(&channels, meta)?;
    let mut samples = Vec::new();
    for ((dist, _), bins) in channels.iter().zip(&bins_of_channel) {
        let channel_samples = read_hs3_samples(dist, bins)?;
        samples.extend(if has_meta {
            channel_samples
        } else {
            merge_shape_twins(channel_samples)
        });
    }
    let pois = hs3_pois(&root, poi_override, &samples, &functions);
    let (cells, cell_bin, cell_of) = hs3_cells(meta, &bins.names, &samples);
    let (params, flat_lnn) =
        discover_hs3_params(&root, meta, &samples, &functions, &pois, &values)?;
    if pois.is_empty() {
        return Err(
            "import_model_from_hs3_json: no 'parameters_of_interest' declared in 'analyses'".into(),
        );
    }

    let mut importer = Hs3Importer {
        values,
        functions,
        pois,
        model: ModelBuilder::new(bins, cells, cell_bin, params),
        formulas_of: HashMap::new(),
        yield_expr_of: HashMap::new(),
    };
    importer.set_params(&bounds, &flat_lnn);
    importer.add_constraints(items(&root["distributions"]), meta, &flat_lnn)?;
    importer.add_functions(items(&root["functions"]))?;
    for sample in &samples {
        importer.add_sample(sample, &cell_of)?;
    }

    let Hs3Importer {
        mut model, pois, ..
    } = importer;
    model.read_fit_settings(meta);
    model.overlay.pois = pois.iter().filter_map(|name| model.param(name)).collect();
    let Some(&poi) = model.overlay.pois.first() else {
        return Err("import_model_from_hs3_json: failed to resolve any POI".into());
    };
    model.overlay.poi = model.overlay.names[poi].clone();
    Ok(model.finish())
}

/// Import a binned [`Model`] from an HS3 `v0.2` JSON string.
///
/// Supports both HS3 `v0.2` models exported by [`export_model_to_hs3_json`] (verifying the
/// `misc.hep_combine.normative_sha256` digest for exact `< 1e-11` self-round-trip parity and
/// falling back strictly to normative HS3 nodes on any tamper/edit) and pure external HS3 `v0.2`
/// workspaces (`pyhs3`, ROOT `RooJSONFactoryWSTool`, HEPData).
pub fn import_model_from_hs3_json(json_str: &str) -> Result<Model, String> {
    import_model_from_hs3_json_with_poi(json_str, None)
}

/// Typed variant of [`import_model_from_hs3_json`].
pub fn import_model_from_hs3_json_typed(json_str: &str) -> EngineResult<Model> {
    import_model_from_hs3_json(json_str).map_err(|e| EngineError::workspace("hs3_import", e))
}

// ============================================================================
// Import of the `misc.hep_combine` Snapshot
// ============================================================================

const SNAPSHOT: &str = "misc.hep_combine";

/// An object in the snapshot, with its path for errors.
struct SnapshotNode<'a> {
    value: &'a Value,
    path: String,
}

impl<'a> SnapshotNode<'a> {
    fn missing(&self, key: &str) -> String {
        format!("{}.{key} missing", self.path)
    }

    fn text(&self, key: &str) -> Result<&'a str, String> {
        let text = self.value[key].as_str();
        text.ok_or_else(|| self.missing(key))
    }

    fn index(&self, key: &str) -> Result<usize, String> {
        as_index(&self.value[key]).ok_or_else(|| self.missing(key))
    }

    fn numbers(&self, key: &str) -> Result<Vec<f64>, String> {
        let values = self.value.get(key).ok_or_else(|| self.missing(key))?;
        parse_f64_vec(values, format_args!("{}.{key}", self.path))
    }

    fn indices(&self, key: &str) -> Result<Vec<usize>, String> {
        let values = self.value.get(key).ok_or_else(|| self.missing(key))?;
        parse_usize_vec(values, format_args!("{}.{key}", self.path))
    }

    fn expr(&self) -> Result<Expr, String> {
        crate::formula::parse(self.text("expr")?).map_err(|e| format!("{}: {e}", self.path))
    }

    fn number_or(&self, key: &str, default: f64) -> f64 {
        self.value[key].as_f64().unwrap_or(default)
    }

    fn text_or_empty(&self, key: &str) -> String {
        self.value[key].as_str().unwrap_or("").to_string()
    }
}

/// Read each object of a list in the snapshot.
fn read_snapshot_nodes<'a, T>(
    list: &'a [Value],
    path: &str,
    mut read: impl FnMut(SnapshotNode<'a>) -> Result<T, String>,
) -> Result<Vec<T>, String> {
    let mut nodes = Vec::with_capacity(list.len());
    for (i, value) in list.iter().enumerate() {
        let path = format!("{path}[{i}]");
        if !value.is_object() {
            return Err(format!("{path} must be object"));
        }
        nodes.push(read(SnapshotNode { value, path })?);
    }
    Ok(nodes)
}

fn read_snapshot_template(node: SnapshotNode<'_>) -> Result<Template, String> {
    let cells = node.indices("cells")?;
    let h0 = node.numbers("h0")?;
    let err = node.numbers("err")?;
    let morphs = items(&node.value["morphs"]);
    let morphs = read_snapshot_nodes(morphs, &format!("{}.morphs", node.path), |morph| {
        Ok(Morph {
            name: morph.text_or_empty("name"),
            param: morph.index("param")?,
            scale: morph.number_or("scale", 1.0),
            region: morph.number_or("region", 1.0),
            diff: morph.numbers("diff")?,
            sum: morph.numbers("sum")?,
        })
    })?;
    Ok(Template {
        cells,
        morphs,
        mode: parse_template_mode(node.value["mode"].as_str().unwrap_or("Events")),
        log: node.value["log"].as_bool().unwrap_or(false),
        integral: node.number_or("integral", h0.iter().sum()),
        h0,
        err,
    })
}

fn read_snapshot_lnn(node: SnapshotNode<'_>) -> Result<LnNColumn, String> {
    let cells = node.value["cells"]
        .as_array()
        .ok_or_else(|| node.missing("cells"))?;
    let cells: Option<Vec<u32>> = cells
        .iter()
        .map(|cell| cell.as_u64().map(|cell| cell as u32))
        .collect();
    let cells = cells.ok_or_else(|| format!("{}.cells element invalid", node.path))?;
    let log_hi = node.numbers("log_hi")?;
    let log_lo = node.numbers("log_lo")?;
    Ok(lnn_column(cells, log_hi, log_lo))
}

/// Losslessly reconstruct a [`Model`] from a SHA-256-verified `misc.hep_combine` snapshot.
fn import_model_from_combine_snapshot(
    snapshot: &Value,
    poi_override: Option<&str>,
) -> Result<Model, String> {
    let required = |key: &str| {
        snapshot.get(key).ok_or_else(|| {
            format!("import_model_from_hs3_json: misc.hep_combine snapshot missing '{key}'")
        })
    };
    let wrong_type = |key: &str, is: &str| format!("{SNAPSHOT}.{key} must be {is}");
    let index = |key: &str| as_index(required(key)?).ok_or_else(|| wrong_type(key, "integer"));
    let list = |key: &str| {
        let list = required(key)?.as_array();
        list.ok_or_else(|| wrong_type(key, "array"))
    };
    let numbers = |key: &str| parse_f64_vec(required(key)?, format_args!("{SNAPSHOT}.{key}"));
    let indices = |key: &str| parse_usize_vec(required(key)?, format_args!("{SNAPSHOT}.{key}"));
    let names = |key: &str| parse_string_vec(required(key)?, format_args!("{SNAPSHOT}.{key}"));
    let bounds = |key: &str| -> Result<Vec<(f64, f64)>, String> {
        let pairs = list(key)?.iter().enumerate();
        pairs
            .map(|(i, pair)| parse_bound_pair(pair, format_args!("{SNAPSHOT}.{key}[{i}]")))
            .collect()
    };

    let mut bins = Bins::default();
    read_snapshot_nodes(list("bin_meta")?, "misc.hep_combine.bin_meta", |node| {
        let bin = bins.names.len();
        let name = node.text("bin")?.to_string();
        let channel = node.text("channel")?;
        let n_obs = node.value["n_obs"].as_f64();
        let n_obs = n_obs.ok_or_else(|| node.missing("n_obs"))?;
        bins.push(name, channel, n_obs, node.text_or_empty("bb_name"));
        bins.read_meta(bin, node.value);
        let bounds = &node.value["bb_bounds"];
        if !bounds.is_null() {
            let ctx = format_args!("{}.bb_bounds", node.path);
            bins.bb_bounds[bin] = Some(parse_bound_pair(bounds, ctx)?);
        }
        Ok(())
    })?;
    let mut cells = Vec::new();
    for (i, pair) in list("cell_order")?.iter().enumerate() {
        let path = format!("{SNAPSHOT}.cell_order[{i}]");
        if !pair.is_array() {
            return Err(format!("{path} must be [bin, proc]"));
        }
        let name = |side: usize| {
            let name = pair[side].as_str().map(str::to_string);
            name.ok_or_else(|| format!("{path}[{side}] missing"))
        };
        cells.push((name(0)?, name(1)?));
    }

    let mut params = ParamNames::default();
    for name in names("param_names")? {
        params.others.push(&name);
    }
    let mut model = ModelBuilder::new(bins, cells, indices("cell_bin")?, params);
    model.read_fit_settings(snapshot);

    let structure = &mut model.structure;
    structure.n_lnn = index("n_lnn")?;
    structure.n_rp = index("n_rp")?;
    structure.lnn_names = names("lnn_names")?;
    structure.rp_names = names("rp_names")?;
    structure.rate = numbers("rate")?;
    structure.rel_err = numbers("rel_err")?;
    let is_signal = list("is_signal")?.iter();
    structure.is_signal = is_signal.map(|v| v.as_bool().unwrap_or(false)).collect();
    structure.lnn = read_snapshot_nodes(list("lnn")?, "misc.hep_combine.lnn", read_snapshot_lnn)?;
    structure.cell_rate_params.clear();
    structure.rate_param_cells = vec![Vec::new(); structure.n_rp];
    for (cell, rate_params) in list("cell_rate_params")?.iter().enumerate() {
        let ctx = format_args!("{SNAPSHOT}.cell_rate_params[{cell}]");
        let rate_params = parse_usize_vec(rate_params, ctx)?;
        for &rp in &rate_params {
            if let Some(cells) = structure.rate_param_cells.get_mut(rp) {
                cells.push(cell);
            }
        }
        structure.cell_rate_params.push(rate_params);
    }
    let formulas = list("formulas")?;
    structure.formulas = read_snapshot_nodes(formulas, "misc.hep_combine.formulas", |node| {
        Ok(Formula {
            name: node.text("name")?.to_string(),
            expr: node.expr()?,
            args: node.indices("args")?,
            cells: node.indices("cells")?,
        })
    })?;
    let yield_exprs = list("yield_exprs")?;
    structure.yield_exprs =
        read_snapshot_nodes(yield_exprs, "misc.hep_combine.yield_exprs", |node| {
            Ok(YieldExpr {
                name: node.text("name")?.to_string(),
                expr: node.expr()?,
                args: node.indices("args")?,
            })
        })?;
    structure.cell_yield_scale.clear();
    for (cell, scale) in list("cell_yield_scale")?.iter().enumerate() {
        let scale = if scale.as_str() == Some("one") {
            YieldScale::One
        } else if let Some(param) = as_index(&scale["param"]) {
            YieldScale::Param(param)
        } else if let Some(expr) = as_index(&scale["expr"]) {
            YieldScale::Expr(expr)
        } else {
            return Err(format!("{SNAPSHOT}.cell_yield_scale[{cell}] invalid entry"));
        };
        structure.cell_yield_scale.push(scale);
    }
    let templates = list("templates")?;
    structure.templates = read_snapshot_nodes(
        templates,
        "misc.hep_combine.templates",
        read_snapshot_template,
    )?;
    let cell_stats = list("cell_stats")?;
    structure.cell_stats =
        read_snapshot_nodes(cell_stats, "misc.hep_combine.cell_stats", |node| {
            Ok(CellStat {
                param: node.index("param")?,
                cell: node.index("cell")?,
                poisson: node.value["poisson"].as_f64(),
            })
        })?;
    let constraints = list("formula_constraints")?;
    structure.formula_constraints = read_snapshot_nodes(
        constraints,
        "misc.hep_combine.formula_constraints",
        |node| {
            Ok(FormulaConstraint {
                name: node.text_or_empty("name"),
                expr: node.expr()?,
                args: node.indices("args")?,
                sigma: node.number_or("sigma", 1.0),
            })
        },
    )?;

    let poi = required("poi")?.as_str();
    let poi = poi.ok_or_else(|| wrong_type("poi", "string"))?;
    let mut pois = indices("pois")?;
    if let Some(poi) = poi_override {
        pois = vec![model.param(poi).ok_or_else(|| {
            format!("import_model_from_hs3_json: requested --poi '{poi}' not found in model")
        })?];
    }
    let ignored = strings(&snapshot["ignored_constraints"]);
    let ignored = ignored.filter_map(|name| model.param(name)).collect();
    let overlay = &mut model.overlay;
    overlay.poi = poi_override.unwrap_or(poi).to_string();
    overlay.pois = pois;
    overlay.ignored_constraints = ignored;
    overlay.initial = numbers("initial")?;
    overlay.gobs = numbers("gobs")?;
    overlay.constant = indices("constant")?;
    overlay.bounds = bounds("bounds")?;
    overlay.gobs_bounds = bounds("gobs_bounds")?;
    overlay.poisson = indices("poisson")?;
    let constraints = list("constraints")?;
    overlay.constraints =
        read_snapshot_nodes(constraints, "misc.hep_combine.constraints", |node| {
            Ok(Constraint {
                index: node.index("index")?,
                mean: node.number_or("mean", 0.0),
                sigma_down: node.number_or("sigma_down", 1.0),
                sigma_up: node.number_or("sigma_up", 1.0),
            })
        })?;
    if snapshot["mc_stat_model"].as_str() == Some("GammaBbLite") {
        overlay.mc_stat_model = McStatModel::GammaBbLite;
    }
    Ok(Model::from_parts(model.structure, model.overlay))
}

// ============================================================================
// pyhf Import
// ============================================================================

/// What a measurement says about a parameter, with one value for each bin that it acts on.
#[derive(Default)]
struct PyhfParamConfig {
    inits: Vec<f64>,
    bounds: Vec<(f64, f64)>,
    is_fixed: bool,
    auxdata: Option<Vec<f64>>,
    sigmas: Option<Vec<f64>>,
}

/// The value for a bin, or else the first one.
fn value_for_bin<T: Copy>(values: &[T], loc: usize) -> Option<T> {
    values.get(loc).or(values.first()).copied()
}

fn read_pyhf_param_config(name: &str, config: &Value) -> Result<PyhfParamConfig, String> {
    let ctx = format!("import_pyhf_json: parameter '{name}'");
    let numbers = |key: &str| {
        let values = config.get(key);
        let values = values.map(|values| parse_f64_vec(values, format_args!("{ctx}.{key}")));
        values.transpose()
    };
    let inits = numbers("inits")?.unwrap_or_default();
    let mut bounds = Vec::new();
    if let Some(pairs) = config.get("bounds") {
        let pairs = pairs
            .as_array()
            .ok_or_else(|| format!("{ctx}.bounds must be an array of [lo, hi] pairs"))?;
        for (i, pair) in pairs.iter().enumerate() {
            let at = format!("{ctx}.bounds[{i}]");
            let pair = pair
                .as_array()
                .ok_or_else(|| format!("{at} must be a [lo, hi] array"))?;
            if pair.len() != 2 {
                return Err(format!("{at} must have length 2, got {}", pair.len()));
            }
            let side = |side: usize| {
                let bound = pair[side].as_f64();
                bound.ok_or_else(|| format!("{at}[{side}] must be a finite number"))
            };
            bounds.push(validate_bound_pair(
                side(0)?,
                side(1)?,
                format_args!("{at}"),
            )?);
        }
    }
    let is_fixed = match config.get("fixed") {
        Some(fixed) => fixed
            .as_bool()
            .ok_or_else(|| format!("{ctx}.fixed must be a boolean"))?,
        None => false,
    };
    let auxdata = numbers("auxdata")?;
    let sigmas = numbers("sigmas")?;
    for (i, sigma) in sigmas.iter().flatten().enumerate() {
        if *sigma <= 0.0 {
            return Err(format!(
                "{ctx}.sigmas[{i}] must be finite and > 0, got {sigma}"
            ));
        }
    }
    Ok(PyhfParamConfig {
        inits,
        bounds,
        is_fixed,
        auxdata,
        sigmas,
    })
}

/// The name of the POI, and the configurations of the parameters in the first measurement.
fn read_pyhf_measurement(root: &Value) -> Result<(&str, HashMap<&str, PyhfParamConfig>), String> {
    let measurement = root["measurements"]
        .as_array()
        .ok_or("import_pyhf_json: missing 'measurements' array")?
        .first()
        .ok_or("import_pyhf_json: 'measurements' array is empty")?;
    let config = &measurement["config"];
    if !config.is_object() {
        return Err("import_pyhf_json: measurements[0] missing 'config' object".into());
    }
    let poi = match config.get("poi") {
        Some(Value::String(poi)) if !poi.trim().is_empty() => poi,
        Some(other) => {
            return Err(format!(
                "import_pyhf_json: measurements[0].config.poi must be a non-empty string, got {other}"
            ));
        }
        None => {
            return Err(
                "import_pyhf_json: measurements[0].config missing required 'poi' parameter name"
                    .into(),
            );
        }
    };
    let mut configs = HashMap::new();
    let entries = &config["parameters"];
    if config.get("parameters").is_some() && !entries.is_array() {
        return Err("import_pyhf_json: measurements[0].config.parameters must be an array".into());
    }
    for (i, entry) in items(entries).iter().enumerate() {
        let at = format!("import_pyhf_json: measurements[0].config.parameters[{i}]");
        if !entry.is_object() {
            return Err(format!("{at} must be an object"));
        }
        let name = entry["name"].as_str().filter(|name| !name.is_empty());
        let name = name.ok_or_else(|| format!("{at} missing non-empty string 'name'"))?;
        configs.insert(name, read_pyhf_param_config(name, entry)?);
    }
    Ok((poi, configs))
}

struct PyhfSample<'a> {
    channel: &'a str,
    /// The bins of its channel, and its cells in them.
    bins: Range<usize>,
    cells: Range<usize>,
    data: Vec<f64>,
    modifiers: Vec<(Hs3ModifierKind, &'a str, &'a Value)>,
}

/// The parameters that the modifiers of a pyhf workspace need.
struct PyhfParams<'a> {
    names: ParamNames,
    poi: &'a str,
    // Track per-modifier constraint categories (`PHYS-09`):
    /// Gaussian-constrained multiplicative scalars (default auxdata = 1.0)
    lumi: HashSet<&'a str>,
    /// `normfactor` / `shapefactor`, which NEVER receive a Gaussian constraint
    unconstrained: HashSet<String>,
}

impl<'a> PyhfParams<'a> {
    fn add_rate_param(&mut self, name: &str) {
        if !self.names.lnn.contains(name) {
            self.names.rate_params.add(name);
        }
    }

    fn add_modifier(
        &mut self,
        kind: Hs3ModifierKind,
        name: &'a str,
        modifier: &Value,
        contents: &[f64],
    ) -> Result<(), String> {
        match kind {
            Hs3ModifierKind::NormSys | Hs3ModifierKind::HistoSys => self.names.lnn.add(name),
            Hs3ModifierKind::NormFactor => {
                self.unconstrained.insert(name.to_string());
                if name != self.poi {
                    self.add_rate_param(name);
                }
            }
            Hs3ModifierKind::Lumi => {
                self.lumi.insert(name);
                self.add_rate_param(name);
            }
            Hs3ModifierKind::ShapeFactor => {
                for loc in 0..contents.len() {
                    let name = bin_param_name(name, loc);
                    self.add_rate_param(&name);
                    self.unconstrained.insert(name);
                }
            }
            Hs3ModifierKind::ShapeSys => {
                let deltas = pyhf_modifier_data("shapesys", name, modifier)?;
                for (loc, (&delta, &content)) in deltas.iter().zip(contents).enumerate() {
                    if delta > 0.0 && content > 0.0 {
                        self.names.others.add(&bin_param_name(name, loc));
                    }
                }
            }
            Hs3ModifierKind::StatError => {}
        }
        Ok(())
    }
}

/// The `data` of a modifier that has one number per bin.
fn pyhf_modifier_data(kind: &str, name: &str, modifier: &Value) -> Result<Vec<f64>, String> {
    let data = modifier
        .get("data")
        .ok_or_else(|| format!("import_pyhf_json: {kind} '{name}' missing 'data'"))?;
    parse_f64_vec(data, format_args!("{kind}[{name}].data"))
}

fn check_pyhf_bins(kind: &str, name: &str, n: usize, expected: usize) -> Result<(), String> {
    if n != expected {
        return Err(format!(
            "import_pyhf_json: {kind} '{name}' has {n} bins, expected {expected}"
        ));
    }
    Ok(())
}

impl<'a> PyhfSample<'a> {
    /// Read a sample of a channel whose bins are `bins`. Its cells come after `n_cells` others.
    fn read(
        sample: &'a Value,
        channel: &'a str,
        bins: &Range<usize>,
        n_cells: usize,
        params: &mut PyhfParams<'a>,
    ) -> Result<(&'a str, Self), String> {
        let nb = bins.len();
        let name = sample["name"]
            .as_str()
            .ok_or_else(|| format!("import_pyhf_json: sample in '{channel}' missing 'name'"))?;
        let ctx = format!("import_pyhf_json: sample '{name}' in '{channel}'");
        let data = sample
            .get("data")
            .ok_or_else(|| format!("{ctx} missing 'data'"))?;
        let data = parse_f64_vec(
            data,
            format_args!("channels[{channel}].samples[{name}].data"),
        )?;
        if data.len() != nb {
            return Err(format!(
                "{ctx} has {} bins, observation has {nb}",
                data.len()
            ));
        }
        let list = sample.get("modifiers");
        if list.is_some_and(|list| !list.is_array()) {
            return Err(format!("{ctx} field 'modifiers' must be an array"));
        }
        let mut modifiers = Vec::new();
        for (i, modifier) in list.into_iter().flat_map(items).enumerate() {
            let on_sample = format!("on sample '{name}' in '{channel}'");
            if !modifier.is_object() {
                return Err(format!(
                    "import_pyhf_json: modifier[{i}] {on_sample} must be an object"
                ));
            }
            let raw_type = modifier["type"].as_str().ok_or_else(|| {
                format!("import_pyhf_json: modifier[{i}] {on_sample} missing string 'type'")
            })?;
            let modifier_name = modifier["name"].as_str().filter(|name| !name.is_empty());
            let modifier_name = modifier_name.ok_or_else(|| {
                format!(
                    "import_pyhf_json: modifier[{i}] ('{raw_type}') {on_sample} missing non-empty string 'name'"
                )
            })?;
            let kind = Hs3ModifierKind::from_name(raw_type).ok_or_else(|| {
                format!("import_pyhf_json: unsupported modifier type '{raw_type}' on '{name}'")
            })?;
            params.add_modifier(kind, modifier_name, modifier, &data)?;
            modifiers.push((kind, modifier_name, modifier));
        }
        let sample = Self {
            channel,
            bins: bins.clone(),
            cells: n_cells..n_cells + nb,
            data,
            modifiers,
        };
        Ok((name, sample))
    }
}

/// Builds a model from the samples of a pyhf workspace.
struct PyhfImporter<'a> {
    configs: HashMap<&'a str, PyhfParamConfig>,
    poi: &'a str,
    poi_index: usize,
    model: ModelBuilder,
    /// The effective MC event count of each `shapesys` parameter.
    shapesys_counts: HashMap<usize, f64>,
    // Names for the approximation warnings
    asymmetric_normsys: NameList,
    staterror_channels: NameList,
    ignored_configs: NameList,
}

impl PyhfImporter<'_> {
    /// Set the default constraints, values and bounds of all parameters, and then what the
    /// measurement says about them, in the order of the parameters (REV-ARCH-15).
    fn set_params(&mut self, lumi: &HashSet<&str>, unconstrained: &HashSet<String>) {
        let n_lnn = self.model.structure.n_lnn;
        let first_other = n_lnn + self.model.structure.n_rp;
        self.model.overlay.constraints = (0..n_lnn).map(unit_gaussian).collect();
        for k in (n_lnn..first_other).chain([self.poi_index]) {
            self.model.overlay.initial[k] = 1.0;
            self.model.overlay.bounds[k] = NON_NEGATIVE;
        }
        for k in 0..self.model.overlay.names.len() {
            let name = self.model.overlay.names[k].clone();
            // Supports both scalar parameter names and per-bin vector configs (`<base>_bin<loc>`).
            let of_bin = || {
                let (base, loc) = name.rsplit_once("_bin")?;
                Some((self.configs.get(base)?, loc.parse().ok()?))
            };
            let config = self.configs.get(name.as_str()).map(|config| (config, 0));
            let Some((config, loc)) = config.or_else(of_bin) else {
                continue;
            };
            let overlay = &mut self.model.overlay;
            if let Some(value) = value_for_bin(&config.inits, loc) {
                overlay.initial[k] = value;
            }
            if let Some(bounds) = value_for_bin(&config.bounds, loc) {
                overlay.bounds[k] = bounds;
            }
            if config.is_fixed {
                overlay.constant.push(k);
            }

            // `PHYS-09`: Never attach a Gaussian constraint to unconstrained `normfactor`/`shapefactor`
            // modifiers (pyhf's unconstrained paramset ignores `auxdata`/`sigmas`), and default missing
            // `auxdata` per modifier type (0.0 for normsys/histosys, 1.0 for lumi/shapesys).
            if unconstrained.contains(&name) && !lumi.contains(name.as_str()) {
                if config.sigmas.is_some() || config.auxdata.is_some() {
                    self.ignored_configs.add(&name);
                }
                continue;
            }
            let value = |values: &Option<Vec<f64>>| value_for_bin(values.as_ref()?, loc);
            let observed = value(&config.auxdata);
            if let Some(observed) = observed {
                overlay.gobs[k] = observed;
                if let Some(constraint) = overlay.constraints.iter_mut().find(|c| c.index == k) {
                    constraint.mean = observed;
                }
            }
            let is_shapesys = k >= first_other && k != self.poi_index;
            if let Some(sigma) = value(&config.sigmas).filter(|_| !is_shapesys) {
                let mean = observed.unwrap_or(if k < n_lnn { 0.0 } else { 1.0 });
                overlay.gobs[k] = mean;
                self.model.set_constraint(k, mean, (sigma, sigma));
            }
        }
    }

    fn add_sample(&mut self, sample: &PyhfSample<'_>) -> Result<(), String> {
        let nb = sample.data.len();
        let mut morphs: Vec<Morph> = Vec::new();
        let mut staterror: Vec<f64> = Vec::new();
        for &(kind, name, modifier) in &sample.modifiers {
            let param = self.model.param(name);
            match kind {
                Hs3ModifierKind::NormFactor if name == self.poi => {
                    let scale = YieldScale::Param(self.poi_index);
                    self.model.structure.cell_yield_scale[sample.cells.clone()].fill(scale);
                }
                Hs3ModifierKind::NormFactor | Hs3ModifierKind::Lumi => {
                    let Some(k) = param else {
                        continue;
                    };
                    for cell in sample.cells.clone() {
                        self.model.scale_by_rate_param(cell, k);
                    }
                    if kind == Hs3ModifierKind::Lumi {
                        self.check_lumi(name, k)?;
                    }
                }
                Hs3ModifierKind::ShapeFactor => {
                    for (loc, cell) in sample.cells.clone().enumerate() {
                        if let Some(k) = self.model.param(&bin_param_name(name, loc)) {
                            self.model.scale_by_rate_param(cell, k);
                        }
                    }
                }
                Hs3ModifierKind::NormSys => {
                    if let Some(k) = param.filter(|&k| k < self.model.structure.n_lnn) {
                        self.add_normsys(sample, name, k, &modifier["data"])?;
                    }
                }
                Hs3ModifierKind::HistoSys => {
                    let (hi, lo) = read_pyhf_histosys(name, &modifier["data"], nb)?;
                    if let Some(k) = param {
                        morphs.push(morph_between(name, k, &sample.data, &hi, &lo));
                    }
                }
                Hs3ModifierKind::StatError => {
                    staterror = pyhf_modifier_data("staterror", name, modifier)?;
                    check_pyhf_bins("staterror", name, staterror.len(), nb)?;
                    if staterror.iter().any(|&error| error > 0.0) {
                        self.staterror_channels.add(sample.channel);
                    }
                }
                Hs3ModifierKind::ShapeSys => {
                    let deltas = pyhf_modifier_data("shapesys", name, modifier)?;
                    check_pyhf_bins("shapesys", name, deltas.len(), nb)?;
                    for (loc, (&delta, &content)) in deltas.iter().zip(&sample.data).enumerate() {
                        let param = self.model.param(&bin_param_name(name, loc));
                        if let Some(k) = param.filter(|_| delta > 0.0 && content > 0.0) {
                            let n_eff = (content / delta).powi(2);
                            let n_eff = *self.shapesys_counts.entry(k).or_insert(n_eff);
                            let cell = sample.cells.start + loc;
                            self.model.add_poisson_stat(k, cell, n_eff);
                        }
                    }
                }
            }
        }
        self.add_shape(sample, morphs, &staterror);
        Ok(())
    }

    /// Require explicit lumi constraint configuration (sigmas & auxdata) in measurements;
    /// never silently invent a default 0.017 uncertainty (EXT-37).
    fn check_lumi(&self, name: &str, param: usize) -> Result<(), String> {
        let model = &self.model;
        let rate_params = model.structure.n_lnn..model.structure.n_lnn + model.structure.n_rp;
        let has_values = |values: &Option<Vec<f64>>| values.as_ref().is_some_and(|v| !v.is_empty());
        let config = self.configs.get(name);
        let is_configured = config.is_some_and(|c| has_values(&c.sigmas) && has_values(&c.auxdata))
            && model.overlay.constraints.iter().any(|c| c.index == param);
        if rate_params.contains(&param) && !is_configured {
            return Err(format!(
                "import_pyhf_json: 'lumi' modifier '{name}' requires explicit 'sigmas' and 'auxdata' in measurements[0].config.parameters"
            ));
        }
        Ok(())
    }

    fn add_normsys(
        &mut self,
        sample: &PyhfSample<'_>,
        name: &str,
        param: usize,
        data: &Value,
    ) -> Result<(), String> {
        let missing = |what: &str| format!("import_pyhf_json: normsys '{name}' missing '{what}'");
        if !data.is_object() {
            return Err(missing("data"));
        }
        let hi = data["hi"].as_f64().ok_or_else(|| missing("hi"))?;
        let lo = data["lo"].as_f64().ok_or_else(|| missing("lo"))?;
        if !(hi > 0.0 && lo > 0.0) {
            return Err(format!(
                "import_pyhf_json: normsys '{name}' requires hi > 0 and lo > 0"
            ));
        }
        let (log_hi, log_lo) = (hi.ln(), -lo.ln());
        if (log_hi - log_lo).abs() > 1e-9 {
            self.asymmetric_normsys.add(name);
        }
        let entries = sample.cells.clone().map(|c| (c as u32, log_hi, log_lo));
        self.model.lnn_entries[param].extend(entries);
        Ok(())
    }

    /// Set the relative MC errors of a sample, and give it a template if it has shape variations or
    /// if its MC error in bins without yield would be lost.
    fn add_shape(&mut self, sample: &PyhfSample<'_>, morphs: Vec<Morph>, staterror: &[f64]) {
        let total: f64 = sample.data.iter().sum();
        let mut bins = staterror.iter().zip(&sample.data);
        let has_error_without_yield = bins.any(|(&error, &yield_)| error > 0.0 && yield_ <= 0.0);
        let model = &mut self.model.structure;
        let integral = if total > 0.0 { total } else { 1.0 };
        let needs_template = !morphs.is_empty() || (has_error_without_yield && total > 0.0);
        if needs_template {
            model.rate[sample.cells.clone()].fill(integral);
        }
        let mut rel_err = vec![0.0; sample.data.len()];
        for (loc, &error) in staterror.iter().enumerate().filter(|(_, &e)| e > 0.0) {
            self.model.overlay.bb[sample.bins.start + loc] = true;
            let cell = sample.cells.start + loc;
            if model.rate[cell] > 0.0 {
                rel_err[loc] = error / model.rate[cell];
                model.rel_err[cell] = rel_err[loc];
            }
        }
        if needs_template {
            let cells = sample.cells.clone().collect();
            let mut template = unnormalized_template(cells, sample.data.clone(), integral, rel_err);
            template.morphs = morphs;
            model.templates.push(template);
        }
    }

    fn warnings(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        let mut warn = |names: &NameList, before: &str, after: &str| {
            if !names.names.is_empty() {
                warnings.push(format!("{before} [{}] {after}", names.names.join(", ")));
            }
        };
        warn(
            &self.asymmetric_normsys,
            "pyhf import approximation: asymmetric normsys systematic(s)",
            "imported as Combine AsymPow lnN \
             (Combine uses log-normal smoothstep in |theta|<0.5 vs pyhf's code4 polynomial interpolation in |alpha|<1)",
        );
        warn(
            &self.staterror_channels,
            "pyhf import approximation: staterror in channel(s)",
            "imported as Combine Barlow-Beeston-lite autoMCStats \
             (Combine recomputes relative MC error dynamically as yields scale with mu vs pyhf's fixed nominal relative error; \
             per-sample staterror modifiers in the same channel are merged per bin)",
        );
        warn(
            &self.ignored_configs,
            "pyhf import: ignored 'sigmas'/'auxdata' on unconstrained modifier(s)",
            "(normfactor/shapefactor parameters are unconstrained in pyhf)",
        );
        warnings
    }
}

fn read_pyhf_histosys(name: &str, data: &Value, nb: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    let missing = |what: &str| format!("import_pyhf_json: histosys '{name}' missing '{what}'");
    if !data.is_object() {
        return Err(missing("data"));
    }
    let side = |key: &str| {
        let values = data.get(key).ok_or_else(|| missing(key))?;
        parse_f64_vec(values, format_args!("histosys[{name}].{key}"))
    };
    let (hi, lo) = (side("hi_data")?, side("lo_data")?);
    if hi.len() != nb || lo.len() != nb {
        return Err(format!(
            "import_pyhf_json: histosys '{name}' length mismatch (got {}/{}, expected {nb})",
            hi.len(),
            lo.len()
        ));
    }
    Ok((hi, lo))
}

/// Import an ATLAS/HEPData `pyhf` JSON workspace directly into a runnable [`Model`], returning
/// both the imported model and explicit approximation/diagnostic warnings (`PHYS-13`).
///
/// Supports `channels`, `samples`, `observations`, `measurements` (`poi`, `parameters` with
/// `inits`, `bounds`, `fixed`, `auxdata`, `sigmas`), and all standard `pyhf` modifiers:
/// - `normfactor` (POI signal scaling or free `rateParam`)
/// - `normsys` (Gaussian log-normal `lnN` nuisance)
/// - `histosys` (correlated bin-by-bin shape morphing `Template`)
/// - `staterror` (merged bin-level Barlow-Beeston-lite `autoMCStats`)
/// - `shapesys` (uncorrelated per-bin Poisson-constrained MC stat / `gmN`)
/// - `lumi` (luminosity `rateParam` with Gaussian constraint from `measurements` config)
/// - `shapefactor` (unconstrained per-bin multiplicative factors)
pub fn import_pyhf_json_with_warnings(json_str: &str) -> Result<(Model, Vec<String>), String> {
    let root: Value = serde_json::from_str(json_str)
        .map_err(|e| format!("import_pyhf_json: invalid JSON: {e}"))?;
    if !root.is_object() {
        return Err("import_pyhf_json: top-level JSON must be an object".into());
    }
    let channels = root["channels"]
        .as_array()
        .ok_or("import_pyhf_json: missing 'channels' array")?;
    if channels.is_empty() {
        return Err("import_pyhf_json: 'channels' array is empty".into());
    }
    let observations = root["observations"]
        .as_array()
        .ok_or("import_pyhf_json: missing 'observations' array")?;
    let mut observation_of: HashMap<&str, Vec<f64>> = HashMap::new();
    for observation in observations {
        let name = observation["name"]
            .as_str()
            .ok_or("import_pyhf_json: observation missing 'name'")?;
        let data = observation
            .get("data")
            .ok_or_else(|| format!("import_pyhf_json: observation '{name}' missing 'data'"))?;
        let data = parse_f64_vec(data, format_args!("observations[{name}].data"))?;
        observation_of.insert(name, data);
    }
    let (poi, configs) = read_pyhf_measurement(&root)?;

    // Pass 1: build bins, observations, cells, and discover all parameters
    let mut bins = Bins::default();
    let mut cells: Vec<(String, String)> = Vec::new();
    let mut cell_bin: Vec<usize> = Vec::new();
    let mut samples: Vec<PyhfSample<'_>> = Vec::new();
    let mut params = PyhfParams {
        names: ParamNames::default(),
        poi,
        lumi: HashSet::new(),
        unconstrained: HashSet::from([poi.to_string()]),
    };
    for channel in channels {
        let name = channel["name"]
            .as_str()
            .ok_or("import_pyhf_json: channel missing 'name'")?;
        let channel_samples = channel["samples"]
            .as_array()
            .ok_or_else(|| format!("import_pyhf_json: channel '{name}' missing 'samples'"))?;
        let n_obs = observation_of
            .get(name)
            .ok_or_else(|| format!("import_pyhf_json: missing observation for channel '{name}'"))?;
        if n_obs.is_empty() {
            return Err(format!("import_pyhf_json: channel '{name}' has 0 bins"));
        }
        let channel_bins = bins.add_channel(name, n_obs);
        for sample in channel_samples {
            let (process, sample) =
                PyhfSample::read(sample, name, &channel_bins, cells.len(), &mut params)?;
            for bin in channel_bins.clone() {
                cells.push((bins.names[bin].clone(), process.to_string()));
                cell_bin.push(bin);
            }
            samples.push(sample);
        }
    }
    let has_poi = |sample: &PyhfSample<'_>| {
        let mut modifiers = sample.modifiers.iter();
        modifiers.any(|&(kind, name, _)| kind == Hs3ModifierKind::NormFactor && name == poi)
    };
    if !samples.iter().any(has_poi) {
        return Err(format!(
            "import_pyhf_json: POI '{poi}' is not referenced as a 'normfactor' modifier on any sample in the workspace"
        ));
    }
    // Ensure the POI is not duplicated among the rateParams
    let mut names = params.names;
    names.rate_params.names.retain(|name| name != poi);
    names.others.push(poi);

    // Pass 2: build LnN columns, rate_param maps, templates, BB-lite staterror, and shapesys CellStats
    let mut model = ModelBuilder::new(bins, cells, cell_bin, names);
    for sample in &samples {
        let structure = &mut model.structure;
        structure.rate[sample.cells.clone()].copy_from_slice(&sample.data);
        structure.is_signal[sample.cells.clone()].fill(has_poi(sample));
    }
    let poi_index = model.overlay.names.len() - 1;
    model.overlay.poi = poi.to_string();
    model.overlay.pois = vec![poi_index];
    let mut importer = PyhfImporter {
        configs,
        poi,
        poi_index,
        model,
        shapesys_counts: HashMap::new(),
        asymmetric_normsys: NameList::default(),
        staterror_channels: NameList::default(),
        ignored_configs: NameList::default(),
    };
    importer.set_params(&params.lumi, &params.unconstrained);
    for sample in &samples {
        importer.add_sample(sample)?;
    }
    let warnings = importer.warnings();
    Ok((importer.model.finish(), warnings))
}

/// Import an ATLAS/HEPData `pyhf` JSON workspace directly into a runnable [`Model`].
///
/// Thin wrapper around [`import_pyhf_json_with_warnings`]; callers that want to surface
/// pyhf-to-Combine approximation warnings should call [`import_pyhf_json_with_warnings`] directly.
pub fn import_pyhf_json(json_str: &str) -> Result<Model, String> {
    import_pyhf_json_with_warnings(json_str).map(|(m, _)| m)
}

/// Result of exporting a binned [`Model`] to a `pyhf` `v1.0.0` JSON workspace, including any
/// explicit likelihood-approximation warnings (`EXT-21`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyhfExport {
    /// Pretty-printed, schema-valid `pyhf` `v1.0.0` JSON string.
    pub json: String,
    /// Human-readable warnings describing constructs exported with known `pyhf` approximations
    /// (e.g. asymmetric `lnN` `normsys` code4 vs Combine AsymPow, Gaussian `autoMCStats` -> `staterror`).
    pub warnings: Vec<String>,
}

/// Decompose a pure linear single-parameter scaling `Expr` (`c`, `@i`, `c * @i`, `@i * c`, `@i / c`)
/// into `(const_scale, Option<param_idx>)`.
///
/// Returns `None` for ANY general, non-linear, or multi-parameter formula (such as `(@0*@0)`,
/// `(@0*@1)`, or `0.8 + 0.2*@0`) that `pyhf` `v1.0.0` cannot represent faithfully (`EXT-21`).
fn extract_linear_single_param_formula(
    expr: &Expr,
    args: &[usize],
) -> Option<(f64, Option<usize>)> {
    match expr {
        Expr::Number(v) if v.is_finite() => Some((*v, None)),
        Expr::Arg(i) => args.get(*i).copied().map(|p| (1.0, Some(p))),
        Expr::Binary('*', a, b) => {
            let (ca, pa) = extract_linear_single_param_formula(a, args)?;
            let (cb, pb) = extract_linear_single_param_formula(b, args)?;
            match (pa, pb) {
                (None, p) | (p, None) => Some((ca * cb, p)),
                (Some(_), Some(_)) => None,
            }
        }
        Expr::Binary('/', a, b) => {
            let (ca, pa) = extract_linear_single_param_formula(a, args)?;
            let (cb, pb) = extract_linear_single_param_formula(b, args)?;
            if pb.is_none() && cb != 0.0 && cb.is_finite() {
                Some((ca / cb, pa))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Extract a `pyhf` `shapesys` base name from an imported `pyhf` `shapesys` `CellStat` parameter name.
fn pyhf_shapesys_base_name(full: &str, ch_name: &str, proc_name: &str) -> String {
    if let Some((prefix, suffix)) = full.rsplit_once("_bin") {
        if !prefix.is_empty() && !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) {
            return prefix.to_string();
        }
    }
    format!("shapesys_{ch_name}_{proc_name}")
}

/// Export a binned [`Model`] to a standard, deterministic, schema-valid `pyhf` `v1.0.0` JSON
/// workspace together with explicit approximation warnings (`EXT-21`).
///
/// Refuses loudly (`Err`) naming the offending construct/parameter for anything `pyhf` `v1.0.0`
/// cannot represent faithfully:
/// - Non-trivial / non-linear / multi-parameter `rateParam` formulas (e.g. `(@0*@0)`),
///   `YieldScale::Expr` physics-model formulas, and `constr` formula constraints;
/// - Combine `gmN` Poisson systematics;
/// - Combine per-process `autoMCStats` (`CellStat` Poisson/Gaussian below threshold);
/// - Non-uniform flat `lnU` nuisances that cannot map to a bounded `normfactor`;
/// - Asymmetric (bifurcated Gaussian) `param` constraints and masked channels.
///
/// Records explicit warnings in [`PyhfExport::warnings`] whenever an exported construct uses an
/// approximate `pyhf` counterpart (asymmetric `lnN` `normsys`, Gaussian `autoMCStats` `staterror`,
/// or `shape` morphing with `scale != 1` / `log` morphing). All emitted bounds are strictly finite.
pub fn export_pyhf_json_with_warnings(model: &Model) -> Result<PyhfExport, String> {
    export_pyhf_json_with_warnings_typed(model).map_err(String::from)
}

/// An [`EngineError::Unsupported`] that points to the HS3 export.
fn not_in_pyhf(code: &'static str, message: fmt::Arguments<'_>) -> EngineError {
    EngineError::unsupported(
        code,
        format!("export_pyhf_json: {message}; use HS3 v0.2 (--to-hs3) for exact export"),
    )
}

fn name_or<'n>(names: &'n [String], index: usize, fallback: &'n str) -> &'n str {
    names.get(index).map_or(fallback, String::as_str)
}

/// Refuse constructs that pyhf cannot represent at all (`EXT-21`).
fn check_pyhf_can_represent(ctx: &ExportContext<'_>) -> EngineResult<()> {
    let model = ctx.model;
    if let Some(ye) = model.yield_exprs.first() {
        return Err(not_in_pyhf(
            "pyhf_yield_formula",
            format_args!(
                "cannot represent yield formula '{}' ({}) in pyhf v1.0.0 (pyhf has no formula modifier)",
                ye.name,
                expr_to_string(&ye.expr)
            ),
        ));
    }
    if let Some(fc) = model.formula_constraints.first() {
        return Err(not_in_pyhf(
            "pyhf_formula_constraint",
            format_args!(
                "cannot represent formula constraint '{}' ({}) in pyhf v1.0.0 (pyhf has no formula constraint)",
                fc.name,
                expr_to_string(&fc.expr)
            ),
        ));
    }
    if let Some(ex) = model.exotic_constraints.first() {
        return Err(not_in_pyhf(
            "pyhf_exotic_constraint",
            format_args!(
                "cannot represent exotic constraint '{}' in pyhf v1.0.0",
                ex.name()
            ),
        ));
    }
    if model.channel_mask.contains(&true) {
        let mut masked: Vec<&str> = Vec::new();
        for channel in channels_of(model) {
            if channel.bins.iter().any(|&b| model.channel_mask[b]) {
                masked.push(channel.name);
            }
        }
        return Err(not_in_pyhf(
            "pyhf_masked_channel",
            format_args!(
                "cannot represent masked channel(s) [{}] in pyhf v1.0.0",
                masked.join(", ")
            ),
        ));
    }
    if let Some(c) = model.constraints.iter().find(|c| c.is_asymmetric()) {
        return Err(not_in_pyhf(
            "pyhf_asymmetric_constraint",
            format_args!(
                "cannot represent asymmetric bifurcated Gaussian constraint on parameter '{}' (sigma_down={}, sigma_up={}) in pyhf v1.0.0",
                name_or(&model.names, c.index, "<unknown>"),
                c.sigma_down,
                c.sigma_up
            ),
        ));
    }
    if !model.ignored_constraints.is_empty() {
        return Err(not_in_pyhf(
            "pyhf_ignored_constraint",
            format_args!(
                "cannot represent ignored constraint(s) [{}] in pyhf v1.0.0",
                ctx.param_names(&model.ignored_constraints).join(", ")
            ),
        ));
    }
    let constraint_of = |k: usize| model.constraints.iter().find(|c| c.index == k);
    for rp in 0..model.n_rp {
        let k = model.n_lnn + rp;
        if ctx.is_gmn(rp) {
            return Err(not_in_pyhf(
                "pyhf_gmn",
                format_args!(
                    "cannot faithfully represent Combine 'gmN' systematic '{}' (N={}) in pyhf v1.0.0 (pyhf has no exact equivalent for Combine gmN event-count/cross-channel Poisson systematics)",
                    name_or(&model.rp_names, rp, "<gmN>"),
                    model.gobs.get(k).copied().unwrap_or(0.0)
                ),
            ));
        }
        // `PHYS-10`: Refuse Gaussian-constrained non-`lumi` `rateParam`s rather than silently
        // exporting them as unconstrained `normfactor`s (pyhf ignores `auxdata`/`sigmas` on `normfactor`).
        let name = name_or(&model.rp_names, rp, "<rateParam>");
        let is_active = !model.rate_param_cells[rp].is_empty()
            || model
                .formulas
                .iter()
                .any(|f| !f.cells.is_empty() && f.args.contains(&k));
        if let Some(c) = constraint_of(k).filter(|_| is_active && name != "lumi") {
            return Err(not_in_pyhf(
                "pyhf_constrained_rate_param",
                format_args!(
                    "cannot faithfully represent Gaussian-constrained rateParam '{name}' \
                     (mean={}, sigma={}) in pyhf v1.0.0 (pyhf 'normfactor' is unconstrained and ignores \
                     auxdata/sigmas; only 'lumi' supports a Gaussian constraint)",
                    c.mean, c.sigma_up
                ),
            ));
        }
    }
    // Also refuse Gaussian-constrained non-`lumi` POIs exported as `normfactor` (`PHYS-10`).
    for &poi in &model.pois {
        let name = name_or(&model.names, poi, "<poi>");
        if let Some(c) = constraint_of(poi).filter(|_| name != "lumi") {
            return Err(not_in_pyhf(
                "pyhf_constrained_poi",
                format_args!(
                    "cannot faithfully represent Gaussian-constrained POI '{name}' \
                     (mean={}, sigma={}) in pyhf v1.0.0 (pyhf 'normfactor' is unconstrained)",
                    c.mean, c.sigma_up
                ),
            ));
        }
    }
    // Combine per-process `autoMCStats`, Gaussian or Poisson (`prop_bin*`). Other Poisson `CellStat`s
    // come from an imported pyhf `shapesys`.
    for cs in &model.cell_stats {
        let name = name_or(&model.names, cs.param, "<cell_stat>");
        if cs.poisson.is_none() {
            return Err(not_in_pyhf(
                "pyhf_per_process_mc_stats",
                format_args!(
                    "cannot faithfully represent Combine per-process Gaussian autoMCStats parameter '{name}' in pyhf v1.0.0"
                ),
            ));
        }
        if name.starts_with("prop_bin") {
            return Err(not_in_pyhf(
                "pyhf_per_process_mc_stats",
                format_args!(
                    "cannot faithfully represent Combine Poisson-regime per-process autoMCStats parameter '{name}' in pyhf v1.0.0 (pyhf shapesys semantics differ and collide across processes)"
                ),
            ));
        }
    }
    Ok(())
}

/// Bounds of the uniform flat `lnU` nuisances, which map EXACTLY to a bounded `pyhf` `normfactor`
/// (`inits = [1.0]`, `bounds = [[lo, hi]]`) with zero likelihood distortion.
///
/// Refuses any non-uniform/morphed flat `lnU` rather than silently adding a Gaussian constraint.
fn uniform_lnu_bounds(model: &Model) -> EngineResult<HashMap<usize, (f64, f64)>> {
    let is_morph = |k: usize| {
        let mut morphs = model.templates.iter().flat_map(|t| &t.morphs);
        morphs.any(|m| m.param == k)
    };
    let mut bounds = HashMap::new();
    for (k, col) in model.lnn.iter().enumerate().take(model.n_lnn) {
        if col.cells.is_empty() || !model.is_flat(k) {
            continue;
        }
        let name = name_or(&model.lnn_names, k, "<lnU>");
        if is_morph(k) {
            return Err(not_in_pyhf(
                "pyhf_flat_shape",
                format_args!(
                    "cannot faithfully represent flat shape nuisance '{name}' (`shapeU`) in pyhf v1.0.0 (pyhf histosys always adds a unit Gaussian constraint)"
                ),
            ));
        }
        let (log_hi, log_lo) = (col.log_hi[0], col.log_lo[0]);
        if log_hi.abs() < 1e-15 && log_lo.abs() < 1e-15 {
            continue;
        }
        let is_uniform = col
            .log_hi
            .iter()
            .zip(&col.log_lo)
            .all(|(&a, &b)| (a - log_hi).abs() < 1e-14 && (b - log_lo).abs() < 1e-14);
        if !is_uniform {
            return Err(not_in_pyhf(
                "pyhf_nonuniform_lnu",
                format_args!(
                    "cannot faithfully represent non-uniform flat 'lnU' systematic '{name}' in pyhf v1.0.0 (pyhf normsys adds a unit Gaussian constraint)"
                ),
            ));
        }
        let (hi, lo) = (log_hi.exp(), (-log_lo).exp());
        bounds.insert(k, if lo <= hi { (lo, hi) } else { (hi, lo) });
    }
    Ok(bounds)
}

/// A constant times at most one parameter.
type LinearFormula = (f64, Option<usize>);

/// The `rateParam` formulas in the only form pyhf can represent, `c` or `c * @0` with `c > 0` and
/// a non-Poisson parameter (`EXT-21`). `None` for formulas without cells.
fn linear_rate_param_formulas(ctx: &ExportContext<'_>) -> EngineResult<Vec<Option<LinearFormula>>> {
    const CODE: &str = "pyhf_rate_param_formula";
    let model = ctx.model;
    let mut linear = Vec::with_capacity(model.formulas.len());
    for fm in &model.formulas {
        if fm.cells.is_empty() {
            linear.push(None);
            continue;
        }
        let Some((scale, param)) = extract_linear_single_param_formula(&fm.expr, &fm.args) else {
            return Err(not_in_pyhf(
                CODE,
                format_args!(
                    "cannot represent rateParam formula '{}' = '{}' (args: [{}]) in pyhf v1.0.0 (pyhf has no formula modifier)",
                    fm.name,
                    expr_to_string(&fm.expr),
                    ctx.param_names(&fm.args).join(", ")
                ),
            ));
        };
        if !(scale.is_finite() && scale > 0.0) {
            return Err(not_in_pyhf(
                CODE,
                format_args!(
                    "cannot represent rateParam formula '{}' = '{}' with non-positive scale {scale} in pyhf v1.0.0",
                    fm.name,
                    expr_to_string(&fm.expr)
                ),
            ));
        }
        if let Some(k) = param.filter(|k| ctx.poisson_set.contains(k)) {
            return Err(not_in_pyhf(
                CODE,
                format_args!(
                    "cannot represent rateParam formula '{}' referencing Poisson parameter '{}' in pyhf v1.0.0",
                    fm.name,
                    name_or(&model.names, k, "<param>")
                ),
            ));
        }
        linear.push(Some((scale, param)));
    }
    Ok(linear)
}

fn push_unique_name(names: &mut Vec<String>, name: &str) {
    if !names.iter().any(|known| known == name) {
        names.push(name.to_string());
    }
}

/// The state of a pyhf export while its samples are written.
struct PyhfExporter<'a> {
    ctx: &'a ExportContext<'a>,
    lnu_bounds: HashMap<usize, (f64, f64)>,
    linear_formulas: Vec<Option<LinearFormula>>,
    /// Names of all modifiers written so far.
    emitted_params: HashSet<String>,
    /// The channel and process of each `shapesys`, whose names must be unique.
    shapesys_owner: HashMap<String, (String, String)>,
    // Names for the approximation warnings, in the order of their first use.
    asymmetric_lnn: Vec<String>,
    staterror_channels: Vec<String>,
    interpolated_shapes: Vec<String>,
}

/// A shape variation: its parameter's index and name, and the yields at +1 and -1 sigma.
type Histosys = (usize, String, Vec<f64>, Vec<f64>);

impl PyhfExporter<'_> {
    fn push_modifier(&mut self, modifiers: &mut Vec<Value>, name: &str, kind: &str, data: Value) {
        self.emitted_params.insert(name.to_string());
        modifiers.push(json!({ "name": name, "type": kind, "data": data }));
    }

    fn push_normsys(
        &mut self,
        modifiers: &mut Vec<Value>,
        name: &str,
        (hi, lo): (f64, f64),
        is_asymmetric: bool,
    ) {
        if is_asymmetric {
            push_unique_name(&mut self.asymmetric_lnn, name);
        }
        self.push_modifier(modifiers, name, "normsys", json!({ "hi": hi, "lo": lo }));
    }

    /// The constant factors of the `rateParam` formulas per bin, and the parameters in them.
    fn formula_factors(
        &self,
        channel: &str,
        sample: &Sample<'_>,
    ) -> EngineResult<(Vec<f64>, Vec<usize>)> {
        let model = self.ctx.model;
        let n_present = sample.cells().count();
        let mut scales = vec![1.0; sample.slots.len()];
        let mut params: Vec<usize> = Vec::new();
        let mut formulas = sample.bins_by(|c| self.ctx.cell_formulas[c].iter().copied());
        formulas.sort_unstable();
        for (fi, bins) in formulas {
            let name = &model.formulas[fi].name;
            let process = sample.process;
            let Some((scale, param)) = self.linear_formulas[fi] else {
                continue;
            };
            if param.is_some() && bins.len() != n_present {
                return Err(not_in_pyhf(
                    "pyhf_partial_bin_formula",
                    format_args!(
                        "rateParam formula '{name}' applies to only {}/{n_present} bins of sample '{process}' in channel '{channel}' (pyhf normfactor scales all bins equally)",
                        bins.len()
                    ),
                ));
            }
            for loc in bins {
                scales[loc] *= scale;
            }
            let Some(k) = param else {
                continue;
            };
            let is_already_a_factor = params.contains(&k)
                || sample.cells().any(|(_, c)| {
                    model.cell_yield_scale[c] == YieldScale::Param(k)
                        || model.cell_rate_params[c]
                            .iter()
                            .any(|&rp| model.n_lnn + rp == k)
                });
            if is_already_a_factor {
                return Err(not_in_pyhf(
                    "pyhf_quadratic_formula",
                    format_args!(
                        "rateParam formula '{name}' multiplies sample '{process}' in '{channel}' by parameter '{}' which already scales that sample (quadratic scaling is not representable in pyhf v1.0.0)",
                        name_or(&model.names, k, "<param>")
                    ),
                ));
            }
            params.push(k);
        }
        Ok((scales, params))
    }

    /// Factors of all bins of a sample: POIs, then rateParams and the parameters of their formulas,
    /// then uniform flat `lnU` nuisances (exact likelihood parity).
    fn normfactors(
        &mut self,
        sample: &Sample<'_>,
        formula_params: Vec<usize>,
        modifiers: &mut Vec<Value>,
    ) {
        let ctx = self.ctx;
        let model = ctx.model;
        let pois: BTreeSet<usize> = sample
            .cells()
            .filter_map(|(_, c)| match model.cell_yield_scale[c] {
                YieldScale::Param(k) => Some(k),
                YieldScale::One | YieldScale::Expr(_) => None,
            })
            .collect();
        let mut rate_params: BTreeSet<usize> = formula_params.into_iter().collect();
        for (_, c) in sample.cells() {
            rate_params.extend(model.cell_rate_params[c].iter().map(|&rp| model.n_lnn + rp));
        }
        let lnu = (0..model.lnn_names.len()).filter(|k| {
            self.lnu_bounds.contains_key(k)
                && sample
                    .cells()
                    .any(|(_, c)| ctx.lnn_maps[*k].contains_key(&c))
        });
        let mut factors: Vec<(&String, &str)> = Vec::new();
        for k in pois {
            factors.extend(model.names.get(k).map(|name| (name, "normfactor")));
        }
        for k in rate_params {
            let is_constrained = model.constraints.iter().any(|c| c.index == k);
            factors.extend(model.names.get(k).map(|name| match name.as_str() {
                "lumi" if is_constrained => (name, "lumi"),
                _ => (name, "normfactor"),
            }));
        }
        factors.extend(lnu.map(|k| (&model.lnn_names[k], "normfactor")));
        let mut seen: HashSet<&String> = HashSet::new();
        for (name, kind) in factors {
            if seen.insert(name) {
                self.push_modifier(modifiers, name, kind, Value::Null);
            }
        }
    }

    /// lnN effects as `normsys`. Where they differ between bins, the rest goes to a `histosys`,
    /// unless the nuisance already morphs the template of the sample.
    fn lnn_modifiers(
        &mut self,
        sample: &Sample<'_>,
        yields: &[f64],
        modifiers: &mut Vec<Value>,
    ) -> Vec<Histosys> {
        let ctx = self.ctx;
        let model = ctx.model;
        let template_morphs = ctx.template_of(sample).map_or(&[][..], |t| &t.morphs);
        let differs_from_1 = |v: f64| (v - 1.0).abs() > 1e-14;
        let mut histosys = Vec::new();
        for (k, name) in model.lnn_names.iter().enumerate() {
            if self.lnu_bounds.contains_key(&k) {
                continue;
            }
            // (log_hi, log_lo) per bin, 0 in cells the nuisance does not act on
            let effects: Vec<Option<(f64, f64)>> = sample
                .slots
                .iter()
                .map(|cell| Some(ctx.lnn_maps[k].get(&(*cell)?).copied().unwrap_or_default()))
                .collect();
            let present = || effects.iter().flatten().copied();
            let Some((log_hi, log_lo)) =
                present().find(|(hi, lo)| hi.abs() > 1e-15 || lo.abs() > 1e-15)
            else {
                continue;
            };
            let (first_hi, first_lo) = present().next().unwrap_or_default();
            let is_uniform = !present()
                .any(|(hi, lo)| (hi - first_hi).abs() > 1e-14 || (lo - first_lo).abs() > 1e-14);
            if is_uniform {
                let (hi, lo) = (first_hi.exp(), (-first_lo).exp());
                if differs_from_1(hi) || differs_from_1(lo) {
                    let is_asymmetric = (first_hi - first_lo).abs() > 1e-9;
                    self.push_normsys(modifiers, name, (hi, lo), is_asymmetric);
                }
                continue;
            }

            let shifted = |factor: fn((f64, f64)) -> f64| -> Vec<f64> {
                (yields.iter().zip(&effects))
                    .map(|(y, effect)| y * factor(effect.unwrap_or_default()))
                    .collect()
            };
            let hi_yields = shifted(|(log_hi, _)| log_hi.exp());
            let lo_yields = shifted(|(_, log_lo)| (-log_lo).exp());
            let nominal: f64 = yields.iter().sum();
            let hi_sum: f64 = hi_yields.iter().sum();
            let lo_sum: f64 = lo_yields.iter().sum();
            if !(nominal > 0.0 && hi_sum > 0.0 && lo_sum > 0.0) {
                let is_asymmetric = (log_hi - log_lo).abs() > 1e-9;
                let sides = (log_hi.exp(), (-log_lo).exp());
                self.push_normsys(modifiers, name, sides, is_asymmetric);
                continue;
            }
            let (hi_norm, lo_norm) = (hi_sum / nominal, lo_sum / nominal);
            if differs_from_1(hi_norm) || differs_from_1(lo_norm) {
                let is_asymmetric = (hi_norm.ln() + lo_norm.ln()).abs() > 1e-9;
                self.push_normsys(modifiers, name, (hi_norm, lo_norm), is_asymmetric);
            }
            if template_morphs.iter().any(|m| m.param == k) {
                continue;
            }
            let hi_shape: Vec<f64> = hi_yields.iter().map(|v| v / hi_norm).collect();
            let lo_shape: Vec<f64> = lo_yields.iter().map(|v| v / lo_norm).collect();
            let differs_from_nominal =
                |shape: &[f64]| shape.iter().zip(yields).any(|(v, y)| (v - y).abs() > 1e-12);
            if differs_from_nominal(&hi_shape) || differs_from_nominal(&lo_shape) {
                histosys.push((k, name.clone(), hi_shape, lo_shape));
            }
        }
        histosys
    }

    /// The morphs of the template of a sample in events; `scales` are its constant factors.
    fn template_histosys(&mut self, sample: &Sample<'_>, scales: &[f64]) -> Vec<Histosys> {
        let model = self.ctx.model;
        let Some(t) = self.ctx.template_of(sample) else {
            return Vec::new();
        };
        let template_bin: HashMap<usize, usize> =
            t.cells.iter().enumerate().map(|(tb, &c)| (c, tb)).collect();
        let mut histosys = Vec::with_capacity(t.morphs.len());
        for m in &t.morphs {
            let (hi, lo) = morph_variations(t, m, true);
            let hi_denom = own_normalisation(t, &hi).unwrap_or_else(|| nominal_denominator(t));
            let lo_denom = own_normalisation(t, &lo).unwrap_or_else(|| nominal_denominator(t));
            let mut hi_data = vec![0.0; sample.slots.len()];
            let mut lo_data = vec![0.0; sample.slots.len()];
            for (loc, c) in sample.cells() {
                if let Some(&tb) = template_bin.get(&c) {
                    let coeff = model.rate[c] * scales[loc];
                    hi_data[loc] = hi[tb] * coeff / hi_denom;
                    lo_data[loc] = lo[tb] * coeff / lo_denom;
                }
            }
            let name = model.names.get(m.param).unwrap_or(&m.name);
            if (m.scale - 1.0).abs() > 1e-9 || t.log {
                push_unique_name(&mut self.interpolated_shapes, name);
            }
            histosys.push((m.param, name.clone(), hi_data, lo_data));
        }
        histosys
    }

    /// Poisson `CellStat`s, which come from the `shapesys` modifiers of an imported pyhf workspace.
    fn shapesys_modifiers(
        &mut self,
        channel: &str,
        sample: &Sample<'_>,
        yields: &[f64],
        modifiers: &mut Vec<Value>,
    ) -> EngineResult<()> {
        let process = sample.process;
        let mut uncertainties: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for (cs, loc) in self.ctx.stats_of(sample) {
            let Some(n_eff) = cs.poisson.filter(|&n| n > 0.0 && yields[loc] > 0.0) else {
                continue;
            };
            let param = name_or(&self.ctx.model.names, cs.param, "");
            let name = pyhf_shapesys_base_name(param, channel, process);
            uncertainties
                .entry(name)
                .or_insert_with(|| vec![0.0; yields.len()])[loc] = yields[loc] / n_eff.sqrt();
        }
        for (name, data) in uncertainties {
            let owner = (channel.to_string(), process.to_string());
            if let Some((other_channel, other_process)) =
                self.shapesys_owner.insert(name.clone(), owner)
            {
                return Err(EngineError::unsupported(
                    "pyhf_duplicate_shapesys",
                    format!(
                        "export_pyhf_json: shapesys modifier '{name}' collides between ({other_channel}, {other_process}) and ({channel}, {process}); pyhf forbids duplicate shapesys names"
                    ),
                ));
            }
            self.push_modifier(modifiers, &name, "shapesys", json!(data));
        }
        Ok(())
    }

    fn sample_json(&mut self, channel: &Channel<'_>, sample: &Sample<'_>) -> EngineResult<Value> {
        let model = self.ctx.model;
        let (scales, formula_params) = self.formula_factors(channel.name, sample)?;
        let (yields, errors) = self.ctx.yields_and_errors(sample, |loc, _| scales[loc]);

        let mut modifiers: Vec<Value> = Vec::new();
        self.normfactors(sample, formula_params, &mut modifiers);
        let lnn_shapes = self.lnn_modifiers(sample, &yields, &mut modifiers);
        let mut histosys = self.template_histosys(sample, &scales);
        histosys.extend(lnn_shapes);
        histosys.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (_, name, hi, lo) in histosys {
            let data = json!({ "hi_data": hi, "lo_data": lo });
            self.push_modifier(&mut modifiers, &name, "histosys", data);
        }
        self.shapesys_modifiers(channel.name, sample, &yields, &mut modifiers)?;

        // Merged BB-lite (`autoMCStats` Gaussian regime — approximate in pyhf)
        let bb_errors = errors_with_bb(model, channel, &errors);
        if bb_errors.iter().any(|&error| error > 0.0) {
            push_unique_name(&mut self.staterror_channels, channel.name);
            let name = format!("staterror_{}", channel.name);
            self.push_modifier(&mut modifiers, &name, "staterror", json!(bb_errors));
        }
        Ok(json!({
            "name": sample.process,
            "data": yields,
            "modifiers": modifiers,
        }))
    }

    fn warnings(&self) -> Vec<String> {
        let mut warnings: Vec<String> = Vec::new();
        if !self.asymmetric_lnn.is_empty() {
            warnings.push(format!(
                "pyhf approximation: asymmetric lnN systematic(s) [{}] exported as 'normsys' (pyhf uses code4 polynomial interpolation in |alpha|<1 vs Combine's AsymPow log-normal smoothstep in |theta|<0.5)",
                self.asymmetric_lnn.join(", ")
            ));
        }
        if !self.staterror_channels.is_empty() {
            warnings.push(format!(
                "pyhf approximation: Gaussian autoMCStats (Barlow-Beeston-lite) in channel(s) [{}] exported as 'staterror' (pyhf fixes relative MC error at nominal yields whereas Combine recomputes T_b(r) dynamically)",
                self.staterror_channels.join(", ")
            ));
        }
        if !self.interpolated_shapes.is_empty() {
            warnings.push(format!(
                "pyhf approximation: shape systematic(s) [{}] with non-unit morph scale or log-morphing exported as standard 'histosys' (pyhf uses fixed interpcode region 1.0 and additive morphing)",
                self.interpolated_shapes.join(", ")
            ));
        }
        warnings
    }

    /// Parameter overrides of the measurement in the order of `model.names`: only for parameters
    /// present in the exported pyhf model, never for Poisson/shapesys parameters, and always with
    /// strictly finite JSON bounds.
    fn measurement_parameters(&self) -> Vec<Value> {
        let model = self.ctx.model;
        let mut params: Vec<Value> = Vec::new();
        for (k, name) in model.names.iter().enumerate() {
            if !self.emitted_params.contains(name) || self.ctx.poisson_set.contains(&k) {
                continue;
            }
            let is_factor =
                model.pois.contains(&k) || (model.n_lnn..model.n_lnn + model.n_rp).contains(&k);
            let is_const = self.ctx.const_set.contains(&k);
            let lnu_bounds = self.lnu_bounds.get(&k).copied();
            let is_lnn = k < model.n_lnn && lnu_bounds.is_none();
            let (min, max) = model.bounds[k];
            let has_bounds = min.is_finite() || max.is_finite();
            let is_default = !is_factor
                && !is_const
                && lnu_bounds.is_none()
                && !has_bounds
                && !(is_lnn && (model.gobs[k].abs() > 0.0 || model.initial[k].abs() > 0.0));
            if is_default {
                continue;
            }

            let mut param = json!({ "name": name });
            let mut init = model.initial[k];
            let mut bounds = (is_factor || has_bounds).then_some((min, max));
            if lnu_bounds.is_some() {
                // The parameter of the `normfactor` is the factor itself.
                bounds = lnu_bounds;
                init = match init {
                    _ if !is_const => 1.0,
                    t if t >= 0.0 => (t * model.lnn[k].log_hi[0]).exp(),
                    t => (t * model.lnn[k].log_lo[0]).exp(),
                };
            }
            param["inits"] = json!([init]);
            if let Some((min, max)) = bounds {
                let (min, max) = finite_json_bounds(min, max, init);
                param["bounds"] = json!([[min, max]]);
            }
            if is_const {
                param["fixed"] = json!(true);
            }
            let rate_param_constraint = model
                .constraints
                .iter()
                .find(|c| c.index == k && (model.n_lnn..model.n_lnn + model.n_rp).contains(&k));
            if let Some(c) = rate_param_constraint {
                if name == "lumi" {
                    param["auxdata"] = json!([model.gobs[k]]);
                    param["sigmas"] = json!([0.5 * (c.sigma_down + c.sigma_up)]);
                }
            } else if is_lnn && model.gobs[k].abs() > 0.0 {
                param["auxdata"] = json!([model.gobs[k]]);
            }
            params.push(param);
        }
        params
    }
}

/// Typed variant of [`export_pyhf_json_with_warnings`] returning [`EngineError::Unsupported`] for
/// unsupported Combine constructs (`gmN`, yield/constraint formulas, masked channels, asymmetric
/// constraints, per-process `autoMCStats`, non-uniform `lnU`, etc.) (`REV-41`).
pub fn export_pyhf_json_with_warnings_typed(model: &Model) -> EngineResult<PyhfExport> {
    if model.bins.is_empty() {
        return Err(EngineError::invalid_argument(
            "export_pyhf_json",
            "model has no bins",
        ));
    }
    let ctx = ExportContext::new(model);
    check_pyhf_can_represent(&ctx)?;
    let mut exporter = PyhfExporter {
        ctx: &ctx,
        lnu_bounds: uniform_lnu_bounds(model)?,
        linear_formulas: linear_rate_param_formulas(&ctx)?,
        emitted_params: HashSet::from([model.poi.clone()]),
        shapesys_owner: HashMap::new(),
        asymmetric_lnn: Vec::new(),
        staterror_channels: Vec::new(),
        interpolated_shapes: Vec::new(),
    };
    let mut channels: Vec<Value> = Vec::new();
    let mut observations: Vec<Value> = Vec::new();
    for channel in channels_of(model) {
        let samples: EngineResult<Vec<Value>> = channel
            .samples
            .iter()
            .map(|sample| exporter.sample_json(&channel, sample))
            .collect();
        channels.push(json!({ "name": channel.name, "samples": samples? }));
        let n_obs: Vec<f64> = channel.bins.iter().map(|&b| model.n_obs[b]).collect();
        observations.push(json!({ "name": channel.name, "data": n_obs }));
    }
    let doc = json!({
        "channels": channels,
        "observations": observations,
        "measurements": [{
            "name": "Measurement",
            "config": {
                "poi": model.poi,
                "parameters": exporter.measurement_parameters(),
            }
        }],
        "version": PYHF_VERSION,
    });

    let json_str = serde_json::to_string_pretty(&doc).map_err(|e| {
        EngineError::internal(format!("export_pyhf_json: failed to serialize JSON: {e}"))
    })?;
    Ok(PyhfExport {
        json: json_str,
        warnings: exporter.warnings(),
    })
}

/// Export a binned [`Model`] to a standard, deterministic, schema-valid `pyhf` `v1.0.0` JSON
/// workspace string.
///
/// Wraps [`export_pyhf_json_with_warnings`]; callers that also want explicit approximation
/// warnings (asymmetric `lnN`, Gaussian `autoMCStats` -> `staterror`) should call
/// [`export_pyhf_json_with_warnings`] directly.
pub fn export_pyhf_json(model: &Model) -> Result<String, String> {
    export_pyhf_json_with_warnings(model).map(|e| e.json)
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

// ============================================================================
// RFC 6902 JSON Patch & pyhf Patchset Application
// ============================================================================

fn decode_json_pointer(pointer: &str) -> Result<Vec<String>, String> {
    if pointer.is_empty() {
        return Ok(Vec::new());
    }
    if !pointer.starts_with('/') {
        return Err(format!(
            "JSON pointer '{pointer}' must be empty or start with '/'"
        ));
    }
    Ok(pointer[1..]
        .split('/')
        .map(|tok| tok.replace("~1", "/").replace("~0", "~"))
        .collect())
}

/// Strictly validate an RFC 6901 §4 JSON Pointer array index (`"0"` or `[1-9][0-9]*`,
/// rejecting signs like `"+1"` and leading zeros like `"01"`, `PHYS-24`).
fn parse_rfc6901_array_index(tok: &str, ctx: &str) -> Result<usize, String> {
    let bytes = tok.as_bytes();
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
        return Err(format!("{ctx}: invalid array index '{tok}'"));
    }
    if bytes.len() > 1 && bytes[0] == b'0' {
        return Err(format!(
            "{ctx}: invalid RFC 6901 array index '{tok}' (leading zeros are forbidden)"
        ));
    }
    tok.parse::<usize>()
        .map_err(|_| format!("{ctx}: array index '{tok}' out of range"))
}

fn pointer_get<'a>(doc: &'a Value, tokens: &[String]) -> Result<&'a Value, String> {
    let mut cur = doc;
    for tok in tokens {
        match cur {
            Value::Object(map) => {
                cur = map
                    .get(tok)
                    .ok_or_else(|| format!("JSON pointer key '{tok}' not found"))?;
            }
            Value::Array(arr) => {
                let idx = parse_rfc6901_array_index(tok, "JSON pointer")?;
                cur = arr
                    .get(idx)
                    .ok_or_else(|| format!("JSON pointer array index {idx} out of bounds"))?;
            }
            _ => {
                return Err(format!(
                    "JSON pointer cannot traverse non-container at '{tok}'"
                ));
            }
        }
    }
    Ok(cur)
}

fn pointer_parent_mut<'a, 'b>(
    doc: &'a mut Value,
    tokens: &'b [String],
) -> Result<(&'a mut Value, &'b str), String> {
    let (last, parents) = tokens
        .split_last()
        .ok_or_else(|| "JSON pointer cannot be empty for container mutation".to_string())?;
    let mut cur = doc;
    for tok in parents {
        match cur {
            Value::Object(map) => {
                cur = map
                    .get_mut(tok)
                    .ok_or_else(|| format!("JSON pointer key '{tok}' not found"))?;
            }
            Value::Array(arr) => {
                let idx = parse_rfc6901_array_index(tok, "JSON pointer")?;
                cur = arr
                    .get_mut(idx)
                    .ok_or_else(|| format!("JSON pointer array index {idx} out of bounds"))?;
            }
            _ => {
                return Err(format!(
                    "JSON pointer cannot traverse non-container at '{tok}'"
                ));
            }
        }
    }
    Ok((cur, last.as_str()))
}

fn patch_add(doc: &mut Value, path: &str, val: Value) -> Result<(), String> {
    let tokens = decode_json_pointer(path)?;
    if tokens.is_empty() {
        *doc = val;
        return Ok(());
    }
    let (parent, key) = pointer_parent_mut(doc, &tokens)?;
    match parent {
        Value::Object(map) => {
            map.insert(key.to_string(), val);
            Ok(())
        }
        Value::Array(arr) => {
            if key == "-" {
                arr.push(val);
                Ok(())
            } else {
                let idx = parse_rfc6901_array_index(key, "patch add")?;
                if idx > arr.len() {
                    return Err(format!(
                        "patch add: index {idx} out of bounds for len {}",
                        arr.len()
                    ));
                }
                arr.insert(idx, val);
                Ok(())
            }
        }
        _ => Err(format!("patch add: parent at '{path}' is not a container")),
    }
}

fn patch_remove(doc: &mut Value, path: &str) -> Result<Value, String> {
    let tokens = decode_json_pointer(path)?;
    let (parent, key) = pointer_parent_mut(doc, &tokens)?;
    match parent {
        Value::Object(map) => map
            .shift_remove(key)
            .ok_or_else(|| format!("patch remove: key '{key}' not found at '{path}'")),
        Value::Array(arr) => {
            let idx = parse_rfc6901_array_index(key, "patch remove")?;
            if idx >= arr.len() {
                return Err(format!(
                    "patch remove: index {idx} out of bounds for len {}",
                    arr.len()
                ));
            }
            Ok(arr.remove(idx))
        }
        _ => Err(format!(
            "patch remove: parent at '{path}' is not a container"
        )),
    }
}

fn patch_replace(doc: &mut Value, path: &str, val: Value) -> Result<(), String> {
    let tokens = decode_json_pointer(path)?;
    if tokens.is_empty() {
        *doc = val;
        return Ok(());
    }
    let (parent, key) = pointer_parent_mut(doc, &tokens)?;
    match parent {
        Value::Object(map) => {
            if let Some(slot) = map.get_mut(key) {
                *slot = val;
                Ok(())
            } else {
                Err(format!("patch replace: key '{key}' not found at '{path}'"))
            }
        }
        Value::Array(arr) => {
            let idx = parse_rfc6901_array_index(key, "patch replace")?;
            let len = arr.len();
            let slot = arr
                .get_mut(idx)
                .ok_or_else(|| format!("patch replace: index {idx} out of bounds for len {len}"))?;
            *slot = val;
            Ok(())
        }
        _ => Err(format!(
            "patch replace: parent at '{path}' is not a container"
        )),
    }
}

fn apply_rfc6902_ops(doc: &mut Value, ops: &[Value]) -> Result<(), String> {
    for (i, op_val) in ops.iter().enumerate() {
        let op_obj = op_val
            .as_object()
            .ok_or_else(|| format!("apply_pyhf_patch: op[{i}] must be a JSON object"))?;
        let op = op_obj
            .get("op")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("apply_pyhf_patch: op[{i}] missing 'op'"))?;
        let path = op_obj
            .get("path")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("apply_pyhf_patch: op[{i}] missing 'path'"))?;
        match op {
            "add" => {
                let val = op_obj
                    .get("value")
                    .cloned()
                    .ok_or_else(|| format!("apply_pyhf_patch: op[{i}] add missing 'value'"))?;
                patch_add(doc, path, val)?;
            }
            "remove" => {
                patch_remove(doc, path)?;
            }
            "replace" => {
                let val = op_obj
                    .get("value")
                    .cloned()
                    .ok_or_else(|| format!("apply_pyhf_patch: op[{i}] replace missing 'value'"))?;
                patch_replace(doc, path, val)?;
            }
            "move" => {
                let from = op_obj
                    .get("from")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("apply_pyhf_patch: op[{i}] move missing 'from'"))?;
                let moved = patch_remove(doc, from)?;
                patch_add(doc, path, moved)?;
            }
            "copy" => {
                let from = op_obj
                    .get("from")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("apply_pyhf_patch: op[{i}] copy missing 'from'"))?;
                let tokens = decode_json_pointer(from)?;
                let copied = pointer_get(doc, &tokens)?.clone();
                patch_add(doc, path, copied)?;
            }
            "test" => {
                let expected = op_obj
                    .get("value")
                    .ok_or_else(|| format!("apply_pyhf_patch: op[{i}] test missing 'value'"))?;
                let tokens = decode_json_pointer(path)?;
                let actual = pointer_get(doc, &tokens)?;
                if actual != expected {
                    return Err(format!("apply_pyhf_patch: op[{i}] test failed at '{path}'"));
                }
            }
            other => {
                return Err(format!(
                    "apply_pyhf_patch: op[{i}] unknown JSON Patch op '{other}'"
                ));
            }
        }
    }
    Ok(())
}

/// Recursively sort all JSON object keys in lexicographic order so serialization produces
/// canonical JSON matching `pyhf.utils.digest` (`json.dumps(obj, sort_keys=True, separators=(",", ":"))`).
fn canonicalize_json_value(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let sorted: BTreeMap<&str, Value> = map
                .iter()
                .map(|(k, v)| (k.as_str(), canonicalize_json_value(v)))
                .collect();
            let mut out = Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k.to_string(), v);
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonicalize_json_value).collect()),
        other => other.clone(),
    }
}

/// Compute the canonical SHA-256 hex digest of a `pyhf` JSON workspace value matching
/// `pyhf.utils.digest(obj, algorithm="sha256")` (sorted keys, compact separators `","` / `":"`).
fn pyhf_value_sha256(doc: &Value) -> Result<String, String> {
    let canonical = canonicalize_json_value(doc);
    let compact = serde_json::to_string(&canonical)
        .map_err(|e| format!("pyhf_workspace_sha256: failed to serialize canonical JSON: {e}"))?;
    Ok(crate::provenance::sha256_hex(compact.as_bytes()))
}

/// Compute the canonical SHA-256 hex digest of a `pyhf` JSON workspace string matching
/// `pyhf.utils.digest(..., algorithm="sha256")` (`PHYS-12`).
pub fn pyhf_workspace_sha256(workspace_json: &str) -> Result<String, String> {
    let doc: Value = serde_json::from_str(workspace_json)
        .map_err(|e| format!("pyhf_workspace_sha256: invalid JSON: {e}"))?;
    pyhf_value_sha256(&doc)
}

/// Verify `metadata.digests.sha256` on a `pyhf` patchset/patch object against `base_doc` (`PHYS-12`).
fn verify_patchset_digests(base_doc: &Value, patch_obj: &Value, ctx: &str) -> Result<(), String> {
    let Some(digests) = patch_obj
        .get("metadata")
        .and_then(|m| m.get("digests"))
        .and_then(Value::as_object)
    else {
        return Ok(());
    };
    if digests.is_empty() {
        return Ok(());
    }
    if let Some(expected) = digests.get("sha256").and_then(Value::as_str) {
        let actual = pyhf_value_sha256(base_doc)?;
        if !actual.eq_ignore_ascii_case(expected) {
            return Err(format!(
                "{ctx}: base workspace SHA-256 digest mismatch (patchset metadata.digests.sha256 expects '{expected}', computed '{actual}'); pass verify_digest=false to override"
            ));
        }
        return Ok(());
    }
    let algs: Vec<&str> = digests.keys().map(String::as_str).collect();
    Err(format!(
        "{ctx}: patchset metadata.digests specifies unsupported algorithm(s) [{}] without 'sha256'; pass verify_digest=false to override",
        algs.join(", ")
    ))
}

/// Apply an RFC 6902 `pyhf` JSON patch (or single-patch HEPData patch object) to a background-only
/// `pyhf` workspace JSON string, verifying `metadata.digests.sha256` when `verify_digest` is `true`
/// (`PHYS-12`).
pub fn apply_pyhf_patch_with_options(
    base_json: &str,
    patch_json: &str,
    verify_digest: bool,
) -> Result<String, String> {
    let mut doc: Value = serde_json::from_str(base_json)
        .map_err(|e| format!("apply_pyhf_patch: invalid base JSON: {e}"))?;
    let patch_val: Value = serde_json::from_str(patch_json)
        .map_err(|e| format!("apply_pyhf_patch: invalid patch JSON: {e}"))?;

    if verify_digest && patch_val.is_object() {
        verify_patchset_digests(&doc, &patch_val, "apply_pyhf_patch")?;
    }

    let ops: &[Value] = if let Some(arr) = patch_val.as_array() {
        arr.as_slice()
    } else if let Some(arr) = patch_val.get("patch").and_then(Value::as_array) {
        arr.as_slice()
    } else if let Some(patches) = patch_val.get("patches").and_then(Value::as_array) {
        if patches.len() != 1 {
            return Err(format!(
                "apply_pyhf_patch: patchset contains {} patches; use apply_pyhf_patchset to select one by name",
                patches.len()
            ));
        }
        if verify_digest {
            verify_patchset_digests(&doc, &patches[0], "apply_pyhf_patch")?;
        }
        patches[0]
            .get("patch")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .ok_or_else(|| "apply_pyhf_patch: patchset entry missing 'patch' array".to_string())?
    } else {
        return Err(
            "apply_pyhf_patch: patch JSON must be an RFC 6902 array or object with 'patch'"
                .to_string(),
        );
    };

    apply_rfc6902_ops(&mut doc, ops)?;
    serde_json::to_string_pretty(&doc)
        .map_err(|e| format!("apply_pyhf_patch: failed to serialize patched JSON: {e}"))
}

/// Apply an RFC 6902 `pyhf` JSON patch (or single-patch HEPData patch object) to a background-only
/// `pyhf` workspace JSON string, returning the patched workspace JSON string.
///
/// Verifies `metadata.digests.sha256` against canonicalized JSON when present; call
/// [`apply_pyhf_patch_with_options`] with `verify_digest = false` to explicitly opt out.
pub fn apply_pyhf_patch(base_json: &str, patch_json: &str) -> Result<String, String> {
    apply_pyhf_patch_with_options(base_json, patch_json, true)
}

/// Select a named signal patch (`metadata.name == patch_name`) from an ATLAS/HEPData `pyhf`
/// `patchset.json` and apply it to `base_json`, verifying `metadata.digests.sha256` when
/// `verify_digest` is `true` (`PHYS-12`).
pub fn apply_pyhf_patchset_with_options(
    base_json: &str,
    patchset_json: &str,
    patch_name: &str,
    verify_digest: bool,
) -> Result<String, String> {
    let mut doc: Value = serde_json::from_str(base_json)
        .map_err(|e| format!("apply_pyhf_patchset: invalid base JSON: {e}"))?;
    let ps: Value = serde_json::from_str(patchset_json)
        .map_err(|e| format!("apply_pyhf_patchset: invalid patchset JSON: {e}"))?;
    if verify_digest {
        verify_patchset_digests(&doc, &ps, "apply_pyhf_patchset")?;
    }
    let patches = ps
        .get("patches")
        .and_then(Value::as_array)
        .ok_or_else(|| "apply_pyhf_patchset: missing 'patches' array".to_string())?;

    let entry = patches
        .iter()
        .find(|p| {
            p.get("metadata")
                .and_then(|m| m.get("name"))
                .and_then(Value::as_str)
                == Some(patch_name)
                || p.get("name").and_then(Value::as_str) == Some(patch_name)
        })
        .ok_or_else(|| {
            format!("apply_pyhf_patchset: patch '{patch_name}' not found in patchset")
        })?;
    if verify_digest {
        verify_patchset_digests(&doc, entry, "apply_pyhf_patchset")?;
    }
    let ops = entry
        .get("patch")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            format!("apply_pyhf_patchset: patch '{patch_name}' missing 'patch' array")
        })?;

    apply_rfc6902_ops(&mut doc, ops)?;
    serde_json::to_string_pretty(&doc)
        .map_err(|e| format!("apply_pyhf_patchset: failed to serialize patched JSON: {e}"))
}

/// Select a named signal patch (`metadata.name == patch_name`) from an ATLAS/HEPData `pyhf`
/// `patchset.json` and apply it to `base_json`.
///
/// Verifies `metadata.digests.sha256` against canonicalized JSON when present; call
/// [`apply_pyhf_patchset_with_options`] with `verify_digest = false` to explicitly opt out.
pub fn apply_pyhf_patchset(
    base_json: &str,
    patchset_json: &str,
    patch_name: &str,
) -> Result<String, String> {
    apply_pyhf_patchset_with_options(base_json, patchset_json, patch_name, true)
}
