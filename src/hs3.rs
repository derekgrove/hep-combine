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

use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::{json, Map, Value};

use crate::datacard::{AutoMcStats, Datacard, Effect, Gamma, LogNormal, Param, RateParam};
use crate::error::{EngineError, EngineResult};
use crate::formula::{CmpOp, Expr, LogicOp};
use crate::model::{
    CellStat, Constraint, Formula, FormulaConstraint, LnNColumn, Model, Morph, Template,
    TemplateMode, YieldExpr, YieldScale,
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
        match raw {
            "normsys" => Ok(Self::NormSys),
            "histosys" => Ok(Self::HistoSys),
            "normfactor" => Ok(Self::NormFactor),
            "shapefactor" => Ok(Self::ShapeFactor),
            "shapesys" => Ok(Self::ShapeSys),
            "lumi" => Ok(Self::Lumi),
            "staterror" => Ok(Self::StatError),
            other => Err(format!(
                "import_model_from_hs3_json: unsupported modifier type '{other}' (name '{mname}') on sample '{proc_name}'"
            )),
        }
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

fn parse_optional_bound(v: Option<&Value>, default: f64, ctx: &str) -> Result<f64, String> {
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

fn validate_bound_pair(lo: f64, hi: f64, ctx: &str) -> Result<(f64, f64), String> {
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

/// Group bin indices by `model.channel_of` preserving first-seen channel order.
fn group_channels(model: &Model) -> Vec<(String, Vec<usize>)> {
    let mut order: Vec<String> = Vec::new();
    let mut map: HashMap<&str, Vec<usize>> = HashMap::new();
    for (b, ch) in model.channel_of.iter().enumerate() {
        let entry = map.entry(ch.as_str()).or_insert_with(|| {
            order.push(ch.clone());
            Vec::new()
        });
        entry.push(b);
    }
    order
        .into_iter()
        .map(|ch| {
            let bins = map.remove(ch.as_str()).unwrap_or_default();
            (ch, bins)
        })
        .collect()
}

/// Compute nominal unit shape factor of each cell (at `theta = 0`, `cell_stats` nominal).
fn nominal_template_shapes(model: &Model) -> (Vec<f64>, Vec<Option<usize>>) {
    let mut shapes = vec![1.0; model.cells.len()];
    let mut cell_template: Vec<Option<usize>> = vec![None; model.cells.len()];
    for (ti, t) in model.templates.iter().enumerate() {
        let renormalise =
            t.mode == TemplateMode::Density || (t.log && t.mode != TemplateMode::Unnormalized);
        let denom = if renormalise {
            let s: f64 = t.h0.iter().sum();
            if s > 0.0 {
                s
            } else {
                1.0
            }
        } else if t.integral > 0.0 {
            t.integral
        } else {
            1.0
        };
        for (loc, &c) in t.cells.iter().enumerate() {
            if c < shapes.len() {
                shapes[c] = t.h0.get(loc).copied().unwrap_or(0.0) / denom;
                cell_template[c] = Some(ti);
            }
        }
    }
    (shapes, cell_template)
}

// ============================================================================
// HS3 v0.2 Export (Modularized per Distribution / Modifier)
// ============================================================================

struct Hs3ExportContext<'a> {
    model: &'a Model,
    nom_shapes: Vec<f64>,
    cell_template: Vec<Option<usize>>,
    poisson_set: HashSet<usize>,
    ignored_set: HashSet<usize>,
    const_set: HashSet<usize>,
    lnn_maps: Vec<HashMap<usize, (f64, f64)>>,
}

struct ExportedChannel {
    dist_name: String,
    dist_json: Value,
    data_name: String,
    data_json: Value,
    bin_meta: Vec<Value>,
}

struct AuxObsDecl {
    name: String,
    value: f64,
    bounds: (f64, f64),
}

fn export_hs3_formula_functions(model: &Model, functions: &mut Vec<Value>) {
    let mut emitted: HashSet<String> = HashSet::new();
    for (fi, fm) in model.formulas.iter().enumerate() {
        let fn_name = format!("formula_rp_{fi}_{}", fm.name);
        if emitted.insert(fn_name.clone()) {
            let param_names: Vec<String> = fm
                .args
                .iter()
                .filter_map(|&k| model.names.get(k).cloned())
                .collect();
            functions.push(json!({
                "name": fn_name,
                "type": "generic_function",
                "expression": expr_to_string(&fm.expr),
                "parameters": param_names,
                "combine_formula_name": fm.name,
            }));
        }
    }
    for (ei, ye) in model.yield_exprs.iter().enumerate() {
        let fn_name = format!("yield_expr_{ei}_{}", ye.name);
        if emitted.insert(fn_name.clone()) {
            let param_names: Vec<String> = ye
                .args
                .iter()
                .filter_map(|&k| model.names.get(k).cloned())
                .collect();
            functions.push(json!({
                "name": fn_name,
                "type": "generic_function",
                "expression": expr_to_string(&ye.expr),
                "parameters": param_names,
                "combine_yield_expr_name": ye.name,
            }));
        }
    }
}

fn export_sample_normsys_modifiers(
    ctx: &Hs3ExportContext<'_>,
    slots: &[Option<usize>],
    present_bins: &[bool],
    hf_gauss_params: &mut HashSet<usize>,
    modifiers: &mut Vec<Value>,
) {
    let model = ctx.model;
    let nb = slots.len();
    for (k, lnn_name) in model.lnn_names.iter().enumerate() {
        let lmap = &ctx.lnn_maps[k];
        let mut hi_bins: Vec<Option<f64>> = vec![None; nb];
        let mut lo_bins: Vec<Option<f64>> = vec![None; nb];
        let mut log_hi_bins: Vec<Option<f64>> = vec![None; nb];
        let mut log_lo_bins: Vec<Option<f64>> = vec![None; nb];
        let mut any = false;
        for (loc, &opt_c) in slots.iter().enumerate() {
            if let Some(c) = opt_c {
                if let Some(&(lhi, llo)) = lmap.get(&c) {
                    any = true;
                    hi_bins[loc] = Some(lhi.exp());
                    lo_bins[loc] = Some((-llo).exp());
                    log_hi_bins[loc] = Some(lhi);
                    log_lo_bins[loc] = Some(llo);
                }
            }
        }
        if !any {
            continue;
        }
        let first_present = hi_bins.iter().position(Option::is_some).unwrap_or(0);
        let ref_hi = hi_bins[first_present].unwrap_or(1.0);
        let ref_lo = lo_bins[first_present].unwrap_or(1.0);
        let ref_log_hi = log_hi_bins[first_present].unwrap_or(0.0);
        let ref_log_lo = log_lo_bins[first_present].unwrap_or(0.0);
        let uniform = (0..nb).all(|loc| {
            !present_bins[loc]
                || (log_hi_bins[loc] == Some(ref_log_hi) && log_lo_bins[loc] == Some(ref_log_lo))
        });
        let constraint = if model.is_flat(k) {
            "Uniform"
        } else {
            hf_gauss_params.insert(k);
            "Gauss"
        };
        let mut data_obj = Map::new();
        data_obj.insert("hi".into(), json!(ref_hi));
        data_obj.insert("lo".into(), json!(ref_lo));
        if uniform {
            data_obj.insert("log_hi".into(), json!(ref_log_hi));
            data_obj.insert("log_lo".into(), json!(ref_log_lo));
        } else {
            data_obj.insert("hi_bins".into(), json!(hi_bins));
            data_obj.insert("lo_bins".into(), json!(lo_bins));
            data_obj.insert("log_hi_bins".into(), json!(log_hi_bins));
            data_obj.insert("log_lo_bins".into(), json!(log_lo_bins));
        }
        modifiers.push(json!({
            "name": lnn_name,
            "type": "normsys",
            "parameter": lnn_name,
            "constraint": constraint,
            "interpolation": "AsymPow",
            "data": Value::Object(data_obj),
        }));
    }
}

fn export_sample_histosys_modifiers(
    ctx: &Hs3ExportContext<'_>,
    slots: &[Option<usize>],
    hf_gauss_params: &mut HashSet<usize>,
    modifiers: &mut Vec<Value>,
) -> Option<Value> {
    let model = ctx.model;
    let mut sample_templates: Vec<usize> = Vec::new();
    for &opt_c in slots {
        if let Some(c) = opt_c {
            if let Some(ti) = ctx.cell_template[c] {
                if !sample_templates.contains(&ti) {
                    sample_templates.push(ti);
                }
            }
        }
    }
    let &ti = sample_templates.first()?;
    let t = &model.templates[ti];
    let rate0 = t
        .cells
        .first()
        .and_then(|&c| model.rate.get(c).copied())
        .unwrap_or(1.0);
    let scale_to_events = if t.mode == TemplateMode::Density {
        rate0
    } else if t.integral > 0.0 {
        rate0 / t.integral
    } else {
        1.0
    };
    let template_meta = json!({
        "mode": template_mode_str(t.mode),
        "log": t.log,
        "h0": t.h0,
        "integral": t.integral,
        "err": t.err,
    });
    let renormalise =
        t.mode == TemplateMode::Density || (t.log && t.mode != TemplateMode::Unnormalized);
    for m in &t.morphs {
        let m_len = t.h0.len();
        let mut hi_raw = vec![0.0; m_len];
        let mut lo_raw = vec![0.0; m_len];
        for b in 0..m_len {
            let hi_delta = m.scale * 0.5 * (m.sum[b] + m.diff[b]);
            let lo_delta = m.scale * 0.5 * (m.sum[b] - m.diff[b]);
            if t.log {
                hi_raw[b] = if t.h0[b] > 0.0 {
                    t.h0[b] * hi_delta.exp()
                } else {
                    0.0
                };
                lo_raw[b] = if t.h0[b] > 0.0 {
                    t.h0[b] * lo_delta.exp()
                } else {
                    0.0
                };
            } else {
                hi_raw[b] = (t.h0[b] + hi_delta).max(0.0);
                lo_raw[b] = (t.h0[b] + lo_delta).max(0.0);
            }
        }
        let (hi_scale, lo_scale) = if renormalise {
            let hs: f64 = hi_raw.iter().sum();
            let ls: f64 = lo_raw.iter().sum();
            (
                if hs > 0.0 {
                    rate0 / hs
                } else {
                    scale_to_events
                },
                if ls > 0.0 {
                    rate0 / ls
                } else {
                    scale_to_events
                },
            )
        } else {
            (scale_to_events, scale_to_events)
        };
        let hi_c: Vec<f64> = hi_raw.iter().map(|&v| v * hi_scale).collect();
        let lo_c: Vec<f64> = lo_raw.iter().map(|&v| v * lo_scale).collect();
        let constraint = if model.is_flat(m.param) {
            "Uniform"
        } else {
            hf_gauss_params.insert(m.param);
            "Gauss"
        };
        modifiers.push(json!({
            "name": m.name,
            "type": "histosys",
            "parameter": model.names.get(m.param).cloned().unwrap_or_else(|| m.name.clone()),
            "constraint": constraint,
            "data": {
                "hi": { "contents": hi_c },
                "lo": { "contents": lo_c },
            },
            "combine_morph": {
                "scale": m.scale,
                "region": m.region,
                "diff": m.diff,
                "sum": m.sum,
            }
        }));
    }
    Some(template_meta)
}

#[deny(clippy::wildcard_enum_match_arm)]
fn export_sample_normfactor_modifiers(
    ctx: &Hs3ExportContext<'_>,
    slots: &[Option<usize>],
    present_bins: &[bool],
    modifiers: &mut Vec<Value>,
) {
    let model = ctx.model;
    let nb = slots.len();

    // Non-gmN rateParams
    let mut non_gmn_rps: Vec<usize> = Vec::new();
    for &opt_c in slots {
        if let Some(c) = opt_c {
            for &rp_j in &model.cell_rate_params[c] {
                let p_idx = model.n_lnn + rp_j;
                if !ctx.poisson_set.contains(&p_idx) && !non_gmn_rps.contains(&rp_j) {
                    non_gmn_rps.push(rp_j);
                }
            }
        }
    }
    for rp_j in non_gmn_rps {
        let rp_name = &model.rp_names[rp_j];
        let mut hit_bins: Vec<usize> = Vec::new();
        for (loc, &opt_c) in slots.iter().enumerate() {
            if let Some(c) = opt_c {
                if model.cell_rate_params[c].contains(&rp_j) {
                    hit_bins.push(loc);
                }
            }
        }
        push_normfactor_modifier(
            modifiers,
            rp_name,
            "rate_param",
            &hit_bins,
            present_bins,
            nb,
        );
    }

    // Formula rateParams
    for (fi, fm) in model.formulas.iter().enumerate() {
        let mut hit_bins: Vec<usize> = Vec::new();
        for (loc, &opt_c) in slots.iter().enumerate() {
            if let Some(c) = opt_c {
                if fm.cells.contains(&c) {
                    hit_bins.push(loc);
                }
            }
        }
        if !hit_bins.is_empty() {
            let fn_name = format!("formula_rp_{fi}_{}", fm.name);
            push_normfactor_modifier(modifiers, &fn_name, "formula", &hit_bins, present_bins, nb);
        }
    }

    // Physics-model YieldScale (POIs & yield_exprs)
    let mut scale_param_bins: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut scale_param_order: Vec<usize> = Vec::new();
    let mut scale_expr_bins: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut scale_expr_order: Vec<usize> = Vec::new();
    for (loc, &opt_c) in slots.iter().enumerate() {
        if let Some(c) = opt_c {
            match model.cell_yield_scale[c] {
                YieldScale::One => {}
                YieldScale::Param(k) => {
                    scale_param_bins
                        .entry(k)
                        .or_insert_with(|| {
                            scale_param_order.push(k);
                            Vec::new()
                        })
                        .push(loc);
                }
                YieldScale::Expr(e_idx) => {
                    scale_expr_bins
                        .entry(e_idx)
                        .or_insert_with(|| {
                            scale_expr_order.push(e_idx);
                            Vec::new()
                        })
                        .push(loc);
                }
            }
        }
    }
    for k in scale_param_order {
        let hit_bins = scale_param_bins.get(&k).cloned().unwrap_or_default();
        let p_name = model.names.get(k).cloned().unwrap_or_default();
        push_normfactor_modifier(
            modifiers,
            &p_name,
            "yield_scale_param",
            &hit_bins,
            present_bins,
            nb,
        );
    }
    for e_idx in scale_expr_order {
        let hit_bins = scale_expr_bins.get(&e_idx).cloned().unwrap_or_default();
        let ye = &model.yield_exprs[e_idx];
        let fn_name = format!("yield_expr_{e_idx}_{}", ye.name);
        push_normfactor_modifier(
            modifiers,
            &fn_name,
            "yield_scale_expr",
            &hit_bins,
            present_bins,
            nb,
        );
    }
}

fn push_normfactor_modifier(
    modifiers: &mut Vec<Value>,
    name: &str,
    role: &str,
    hit_bins: &[usize],
    present_bins: &[bool],
    nb: usize,
) {
    let all_present = (0..nb).all(|loc| !present_bins[loc] || hit_bins.contains(&loc));
    let mut m_obj = Map::new();
    m_obj.insert("name".into(), json!(name));
    m_obj.insert("type".into(), json!("normfactor"));
    m_obj.insert("parameter".into(), json!(name));
    m_obj.insert("combine_role".into(), json!(role));
    if !all_present {
        m_obj.insert("bins".into(), json!(hit_bins));
    }
    modifiers.push(Value::Object(m_obj));
}

#[allow(clippy::too_many_arguments)]
fn export_sample_shapesys_and_staterror_modifiers(
    ctx: &Hs3ExportContext<'_>,
    ch_name: &str,
    ch_bins: &[usize],
    slots: &[Option<usize>],
    contents: &[f64],
    errors: &[f64],
    rel_errs: &[f64],
    gmn_rp_indices: &[usize],
    modifiers: &mut Vec<Value>,
) {
    let model = ctx.model;
    let nb = slots.len();

    // gmN Poisson rateParams
    for &rp_j in gmn_rp_indices {
        let p_idx = model.n_lnn + rp_j;
        let rp_name = &model.rp_names[rp_j];
        let n_gmn = model.gobs[p_idx];
        let mut vals = vec![0.0; nb];
        let mut hit_bins: Vec<usize> = Vec::new();
        for (loc, &opt_c) in slots.iter().enumerate() {
            if let Some(c) = opt_c {
                if model.cell_rate_params[c].contains(&rp_j) {
                    hit_bins.push(loc);
                    vals[loc] = model.rate[c] * ctx.nom_shapes[c] * n_gmn.max(0.0).sqrt();
                }
            }
        }
        modifiers.push(json!({
            "name": rp_name,
            "type": "shapesys",
            "parameter": rp_name,
            "constraint": "Poisson",
            "data": { "vals": vals },
            "combine_gmn": {
                "n": n_gmn,
                "bins": hit_bins,
            }
        }));
    }

    // Per-process autoMCStats below threshold (`CellStat`)
    for cs in &model.cell_stats {
        if let Some(loc) = slots.iter().position(|&oc| oc == Some(cs.cell)) {
            let p_name = model.names.get(cs.param).cloned().unwrap_or_default();
            let mut vals = vec![0.0; nb];
            match cs.poisson {
                Some(n_eff) => {
                    if n_eff > 0.0 {
                        vals[loc] = contents[loc] / n_eff.sqrt();
                    }
                    modifiers.push(json!({
                        "name": p_name,
                        "type": "shapesys",
                        "parameter": p_name,
                        "constraint": "Poisson",
                        "data": { "vals": vals },
                        "combine_cell_stat": {
                            "bin": loc,
                            "poisson": n_eff,
                        }
                    }));
                }
                None => {
                    vals[loc] = model.rel_err[cs.cell] * model.rate[cs.cell];
                    modifiers.push(json!({
                        "name": p_name,
                        "type": "staterror",
                        "parameter": p_name,
                        "constraint": "Gauss",
                        "data": { "uncertainties": vals },
                        "combine_cell_stat": {
                            "bin": loc,
                            "poisson": null,
                        }
                    }));
                }
            }
        }
    }

    // Merged Barlow-Beeston-lite (`autoMCStats`)
    let has_bb_in_sample = ch_bins
        .iter()
        .enumerate()
        .any(|(loc, &b)| model.bb[b] && rel_errs[loc] > 0.0);
    if has_bb_in_sample {
        let mut unc = vec![0.0; nb];
        for (loc, &b) in ch_bins.iter().enumerate() {
            if model.bb[b] {
                unc[loc] = errors[loc];
            }
        }
        modifiers.push(json!({
            "name": format!("staterror_{ch_name}"),
            "type": "staterror",
            "constraint": "Gauss",
            "data": { "uncertainties": unc },
        }));
    }
}

fn export_histfactory_channel(
    ctx: &Hs3ExportContext<'_>,
    ch_name: &str,
    ch_bins: &[usize],
    hf_gauss_params: &mut HashSet<usize>,
) -> ExportedChannel {
    let model = ctx.model;
    let nb = ch_bins.len();
    let bin_to_loc: HashMap<usize, usize> = ch_bins
        .iter()
        .enumerate()
        .map(|(loc, &b)| (b, loc))
        .collect();

    let mut proc_order: Vec<String> = Vec::new();
    let mut proc_cells: HashMap<String, Vec<Option<usize>>> = HashMap::new();
    for (c, (_, proc_name)) in model.cells.iter().enumerate() {
        if let Some(&loc) = bin_to_loc.get(&model.cell_bin[c]) {
            let slots = proc_cells.entry(proc_name.clone()).or_insert_with(|| {
                proc_order.push(proc_name.clone());
                vec![None; nb]
            });
            slots[loc] = Some(c);
        }
    }

    let mut samples_json: Vec<Value> = Vec::with_capacity(proc_order.len());
    for proc_name in &proc_order {
        let slots = proc_cells
            .get(proc_name)
            .cloned()
            .unwrap_or_else(|| vec![None; nb]);

        let mut contents = vec![0.0; nb];
        let mut errors = vec![0.0; nb];
        let mut raw_rates = vec![0.0; nb];
        let mut rel_errs = vec![0.0; nb];
        let mut is_sig_bins = vec![false; nb];
        let mut present_bins = vec![false; nb];

        let mut gmn_rp_indices: Vec<usize> = Vec::new();
        for &opt_c in &slots {
            if let Some(c) = opt_c {
                for &rp_j in &model.cell_rate_params[c] {
                    let p_idx = model.n_lnn + rp_j;
                    if ctx.poisson_set.contains(&p_idx) && !gmn_rp_indices.contains(&rp_j) {
                        gmn_rp_indices.push(rp_j);
                    }
                }
            }
        }

        for (loc, &opt_c) in slots.iter().enumerate() {
            if let Some(c) = opt_c {
                present_bins[loc] = true;
                raw_rates[loc] = model.rate[c];
                rel_errs[loc] = model.rel_err[c];
                is_sig_bins[loc] = model.is_signal[c];
                let mut gmn_scale = 1.0;
                for &rp_j in &model.cell_rate_params[c] {
                    let p_idx = model.n_lnn + rp_j;
                    if ctx.poisson_set.contains(&p_idx) {
                        gmn_scale *= model.gobs[p_idx];
                    }
                }
                contents[loc] = model.rate[c] * ctx.nom_shapes[c] * gmn_scale;
                errors[loc] = model.rel_err[c] * model.rate[c] * gmn_scale;
            }
        }

        let mut modifiers: Vec<Value> = Vec::new();
        export_sample_normsys_modifiers(
            ctx,
            &slots,
            &present_bins,
            hf_gauss_params,
            &mut modifiers,
        );
        let template_meta =
            export_sample_histosys_modifiers(ctx, &slots, hf_gauss_params, &mut modifiers);
        export_sample_normfactor_modifiers(ctx, &slots, &present_bins, &mut modifiers);
        export_sample_shapesys_and_staterror_modifiers(
            ctx,
            ch_name,
            ch_bins,
            &slots,
            &contents,
            &errors,
            &rel_errs,
            &gmn_rp_indices,
            &mut modifiers,
        );

        let mut sample_obj = Map::new();
        sample_obj.insert("name".into(), json!(proc_name));
        sample_obj.insert(
            "data".into(),
            json!({
                "contents": contents,
                "errors": errors,
            }),
        );
        sample_obj.insert("modifiers".into(), Value::Array(modifiers));
        sample_obj.insert(
            "combine_sample".into(),
            json!({
                "present": present_bins,
                "raw_rates": raw_rates,
                "rel_err": rel_errs,
                "is_signal": is_sig_bins,
                "template": template_meta,
            }),
        );
        samples_json.push(Value::Object(sample_obj));
    }

    let dist_name = format!("model_{ch_name}");
    let data_name = format!("data_{ch_name}");
    let axis_name = format!("obs_{ch_name}");
    let obs_contents: Vec<f64> = ch_bins.iter().map(|&b| model.n_obs[b]).collect();

    let dist_json = json!({
        "name": dist_name,
        "type": HS3_DIST_HISTFACTORY,
        "channel": ch_name,
        "axes": [{
            "name": axis_name,
            "min": 0.0,
            "max": nb as f64,
            "nbins": nb,
        }],
        "samples": samples_json,
    });
    let data_json = json!({
        "name": data_name,
        "type": "binned",
        "axes": [{
            "name": axis_name,
            "min": 0.0,
            "max": nb as f64,
            "nbins": nb,
        }],
        "contents": obs_contents,
    });

    let mut bin_meta = Vec::with_capacity(nb);
    for &b in ch_bins {
        let bb_b = model.bb_bounds[b].map(|(lo, hi)| {
            let (flo, fhi) = finite_json_bounds(lo, hi, model.bb_initial[b]);
            json!([flo, fhi])
        });
        bin_meta.push(json!({
            "bin": model.bins[b],
            "channel": ch_name,
            "masked": model.channel_mask[b],
            "bb": model.bb[b],
            "bb_name": model.bb_names[b],
            "bb_gobs": model.bb_gobs[b],
            "bb_initial": model.bb_initial[b],
            "bb_bounds": bb_b,
            "bb_frozen": model.bb_frozen[b],
        }));
    }

    ExportedChannel {
        dist_name,
        dist_json,
        data_name,
        data_json,
        bin_meta,
    }
}

fn export_hs3_constraints(
    ctx: &Hs3ExportContext<'_>,
    hf_gauss_params: &HashSet<usize>,
    distributions: &mut Vec<Value>,
    functions: &mut Vec<Value>,
    aux_dist_names: &mut Vec<String>,
) -> Vec<AuxObsDecl> {
    let model = ctx.model;
    let mut emitted_aux_obs: Vec<AuxObsDecl> = Vec::new();
    let mut emitted_aux_obs_seen: HashSet<String> = HashSet::new();
    let mut register_aux_obs = |k: usize, obs_name: &str| {
        if emitted_aux_obs_seen.insert(obs_name.to_string()) {
            let val = model.gobs.get(k).copied().unwrap_or(0.0);
            let (raw_lo, raw_hi) = model
                .gobs_bounds
                .get(k)
                .copied()
                .unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
            let bounds = finite_json_bounds(raw_lo, raw_hi, val);
            emitted_aux_obs.push(AuxObsDecl {
                name: obs_name.to_string(),
                value: val,
                bounds,
            });
        }
    };

    // 1. Gaussian and bifurcated-Gaussian auxiliary constraint distributions
    for c in &model.constraints {
        let covered_by_hf_default = hf_gauss_params.contains(&c.index)
            && !c.is_asymmetric()
            && (c.sigma_up - 1.0).abs() < 1e-15
            && c.mean.abs() < 1e-15
            && model.gobs.get(c.index).copied().unwrap_or(0.0).abs() < 1e-15
            && !ctx.ignored_set.contains(&c.index);
        if covered_by_hf_default {
            continue;
        }
        let p_name = model.names.get(c.index).cloned().unwrap_or_default();
        let cname = format!("constr_{p_name}");
        let gobs_name = format!("{p_name}_obs");
        register_aux_obs(c.index, &gobs_name);
        let mut obj = Map::new();
        obj.insert("name".into(), json!(cname));
        if c.is_asymmetric() {
            obj.insert("type".into(), json!(HS3_DIST_BIFURCATED_GAUSSIAN));
            obj.insert("x".into(), json!(gobs_name));
            obj.insert("mean".into(), json!(p_name));
            obj.insert("sigma_down".into(), json!(c.sigma_down));
            obj.insert("sigma_up".into(), json!(c.sigma_up));
        } else {
            obj.insert("type".into(), json!(HS3_DIST_GAUSSIAN));
            obj.insert("x".into(), json!(gobs_name));
            obj.insert("mean".into(), json!(p_name));
            obj.insert("sigma".into(), json!(c.sigma_up));
        }
        obj.insert("nominal_mean".into(), json!(c.mean));
        if ctx.ignored_set.contains(&c.index) {
            obj.insert("ignored".into(), json!(true));
        }
        distributions.push(Value::Object(obj));
        aux_dist_names.push(cname);
    }

    // 2. Poisson constraint distributions (gmN & per-process MC-stat Poisson)
    for &k in &model.poisson {
        let p_name = model.names.get(k).cloned().unwrap_or_default();
        let cname = format!("constr_pois_{p_name}");
        let gobs_name = format!("{p_name}_obs");
        register_aux_obs(k, &gobs_name);
        let mut obj = Map::new();
        obj.insert("name".into(), json!(cname));
        obj.insert("type".into(), json!(HS3_DIST_POISSON));
        obj.insert("x".into(), json!(gobs_name));
        obj.insert("mean".into(), json!(p_name));
        if ctx.ignored_set.contains(&k) {
            obj.insert("ignored".into(), json!(true));
        }
        distributions.push(Value::Object(obj));
        aux_dist_names.push(cname);
    }

    // 3. Formula Gaussian constraints (`constr`)
    for (ci, fc) in model.formula_constraints.iter().enumerate() {
        let fn_name = format!("constr_fn_{ci}_{}", fc.name);
        let param_names: Vec<String> = fc
            .args
            .iter()
            .filter_map(|&k| model.names.get(k).cloned())
            .collect();
        functions.push(json!({
            "name": fn_name,
            "type": "generic_function",
            "expression": expr_to_string(&fc.expr),
            "parameters": param_names,
            "combine_formula_constraint": fc.name,
        }));
        let cname = format!("formula_constr_{ci}_{}", fc.name);
        distributions.push(json!({
            "name": cname,
            "type": HS3_DIST_GAUSSIAN,
            "x": 0.0,
            "mean": fn_name,
            "sigma": fc.sigma,
            "combine_formula_constraint_name": fc.name,
        }));
        aux_dist_names.push(cname);
    }

    emitted_aux_obs
}

fn export_hs3_domains_and_params(
    ctx: &Hs3ExportContext<'_>,
    emitted_aux_obs: &[AuxObsDecl],
) -> (Vec<Value>, Vec<Value>, Vec<Value>) {
    let model = ctx.model;
    let mut domain_axes: Vec<Value> = model
        .names
        .iter()
        .enumerate()
        .map(|(k, pname)| {
            let (lo, hi) = model.bounds[k];
            let (flo, fhi) = finite_json_bounds(lo, hi, model.initial[k]);
            json!({
                "name": pname,
                "min": flo,
                "max": fhi,
            })
        })
        .collect();
    for aux in emitted_aux_obs {
        domain_axes.push(json!({
            "name": aux.name,
            "min": aux.bounds.0,
            "max": aux.bounds.1,
        }));
    }

    let mut init_params: Vec<Value> = model
        .names
        .iter()
        .enumerate()
        .map(|(k, pname)| {
            json!({
                "name": pname,
                "value": model.initial[k],
                "const": ctx.const_set.contains(&k),
            })
        })
        .collect();
    for aux in emitted_aux_obs {
        init_params.push(json!({
            "name": aux.name,
            "value": aux.value,
            "const": true,
        }));
    }

    let gobs_params: Vec<Value> = model
        .names
        .iter()
        .enumerate()
        .map(|(k, pname)| {
            let (glo, ghi) = finite_json_bounds(
                model.gobs_bounds[k].0,
                model.gobs_bounds[k].1,
                model.gobs[k],
            );
            json!({
                "name": format!("{pname}_obs"),
                "parameter": pname,
                "value": model.gobs[k],
                "bounds": [glo, ghi],
            })
        })
        .collect();

    (domain_axes, init_params, gobs_params)
}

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
    let mut norm_map = Map::with_capacity(obj.len());
    for (k, v) in obj {
        if k != "misc" {
            norm_map.insert(k.clone(), v.clone());
        }
    }
    let canonical = canonicalize_json_value(&Value::Object(norm_map));
    let compact = serde_json::to_string(&canonical)
        .map_err(|e| format!("hs3_normative_sha256: failed to serialize canonical JSON: {e}"))?;
    Ok(crate::provenance::sha256_hex(compact.as_bytes()))
}

fn bound_pair_to_json(lo: f64, hi: f64) -> Value {
    let lo_v = if lo.is_finite() {
        json!(lo)
    } else {
        Value::Null
    };
    let hi_v = if hi.is_finite() {
        json!(hi)
    } else {
        Value::Null
    };
    json!([lo_v, hi_v])
}

/// Build the complete lossless Combine snapshot under `misc.hep_combine`, stamped with
/// `normative_sha256` so self-imports verify exact integrity and fall back strictly to normative
/// HS3 nodes on any tamper or edit.
fn export_hs3_combine_misc_snapshot(
    model: &Model,
    profile: Hs3ExportProfile,
    normative_sha256: &str,
) -> Value {
    let profile_str = match profile {
        Hs3ExportProfile::PortableExact => "portable_exact",
        Hs3ExportProfile::CompactApprox => "compact_approx",
        Hs3ExportProfile::LegacyInline => "legacy_inline",
    };
    let groups_json: Vec<Value> = model
        .groups
        .iter()
        .map(|(g, members)| json!({ "name": g, "members": members }))
        .collect();
    let cell_order_json: Vec<Value> = model.cells.iter().map(|(b, p)| json!([b, p])).collect();
    let ignored_names: Vec<String> = model
        .ignored_constraints
        .iter()
        .filter_map(|&k| model.names.get(k).cloned())
        .collect();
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
                "bb_bounds": model.bb_bounds[b].map(|(lo, hi)| bound_pair_to_json(lo, hi)),
                "bb_frozen": model.bb_frozen[b],
            })
        })
        .collect();
    let bounds_json: Vec<Value> = model
        .bounds
        .iter()
        .map(|&(lo, hi)| bound_pair_to_json(lo, hi))
        .collect();
    let gobs_bounds_json: Vec<Value> = model
        .gobs_bounds
        .iter()
        .map(|&(lo, hi)| bound_pair_to_json(lo, hi))
        .collect();
    let lnn_json: Vec<Value> = model
        .lnn
        .iter()
        .map(|col| {
            json!({
                "cells": col.cells,
                "log_hi": col.log_hi,
                "log_lo": col.log_lo,
            })
        })
        .collect();
    let formulas_json: Vec<Value> = model
        .formulas
        .iter()
        .map(|fm| {
            json!({
                "name": fm.name,
                "expr": expr_to_string(&fm.expr),
                "args": fm.args,
                "cells": fm.cells,
            })
        })
        .collect();
    let yield_exprs_json: Vec<Value> = model
        .yield_exprs
        .iter()
        .map(|ye| {
            json!({
                "name": ye.name,
                "expr": expr_to_string(&ye.expr),
                "args": ye.args,
            })
        })
        .collect();
    let cell_yield_scale_json: Vec<Value> = model
        .cell_yield_scale
        .iter()
        .map(|ys| match ys {
            YieldScale::One => json!("one"),
            YieldScale::Param(k) => json!({ "param": k }),
            YieldScale::Expr(e) => json!({ "expr": e }),
        })
        .collect();
    let templates_json: Vec<Value> = model
        .templates
        .iter()
        .map(|t| {
            let morphs: Vec<Value> = t
                .morphs
                .iter()
                .map(|m| {
                    json!({
                        "name": m.name,
                        "param": m.param,
                        "scale": m.scale,
                        "region": m.region,
                        "diff": m.diff,
                        "sum": m.sum,
                    })
                })
                .collect();
            json!({
                "cells": t.cells,
                "h0": t.h0,
                "morphs": morphs,
                "mode": template_mode_str(t.mode),
                "log": t.log,
                "integral": t.integral,
                "err": t.err,
            })
        })
        .collect();
    let cell_stats_json: Vec<Value> = model
        .cell_stats
        .iter()
        .map(|cs| {
            json!({
                "param": cs.param,
                "cell": cs.cell,
                "poisson": cs.poisson,
            })
        })
        .collect();
    let constraints_json: Vec<Value> = model
        .constraints
        .iter()
        .map(|c| {
            json!({
                "index": c.index,
                "mean": c.mean,
                "sigma_down": c.sigma_down,
                "sigma_up": c.sigma_up,
            })
        })
        .collect();
    let formula_constraints_json: Vec<Value> = model
        .formula_constraints
        .iter()
        .map(|fc| {
            json!({
                "name": fc.name,
                "expr": expr_to_string(&fc.expr),
                "args": fc.args,
                "sigma": fc.sigma,
            })
        })
        .collect();
    let mc_stat_model_str = match model.mc_stat_model {
        crate::model::McStatModel::GaussianBbLite => "GaussianBbLite",
        crate::model::McStatModel::GammaBbLite => "GammaBbLite",
    };

    json!({
        "hep_combine": {
            "normative_sha256": normative_sha256,
            "profile": profile_str,
            "n_lnn": model.n_lnn,
            "n_rp": model.n_rp,
            "lnn_names": model.lnn_names,
            "rp_names": model.rp_names,
            "param_names": model.names,
            "poi": model.poi,
            "pois": model.pois,
            "initial": model.initial,
            "bounds": bounds_json,
            "gobs": model.gobs,
            "gobs_bounds": gobs_bounds_json,
            "constant": model.constant,
            "cell_order": cell_order_json,
            "cell_bin": model.cell_bin,
            "rate": model.rate,
            "rel_err": model.rel_err,
            "is_signal": model.is_signal,
            "bin_meta": bin_meta,
            "lnn": lnn_json,
            "cell_rate_params": model.cell_rate_params,
            "formulas": formulas_json,
            "yield_exprs": yield_exprs_json,
            "cell_yield_scale": cell_yield_scale_json,
            "templates": templates_json,
            "cell_stats": cell_stats_json,
            "constraints": constraints_json,
            "poisson": model.poisson,
            "formula_constraints": formula_constraints_json,
            "bb_range": model.bb_range,
            "r_max": model.r_max,
            "groups": groups_json,
            "flat_param_prior": model.flat_param_prior,
            "param_attributes": model.param_attributes,
            "ignored_constraints": ignored_names,
            "mc_stat_model": mc_stat_model_str,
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
    /// Per-cell map `cell_idx -> HashMap<col, sig_id>` (zero-rate cells skipped)
    cell_lnn_sigs: Vec<HashMap<usize, usize>>,
}

impl PortableFuncRegistry {
    fn build(model: &Model) -> Self {
        let mut lnn_sig_map: HashMap<(usize, u64, u64), usize> = HashMap::new();
        let mut lnn_sigs: Vec<(usize, f64, f64)> = Vec::new();
        let mut cell_lnn_sigs: Vec<HashMap<usize, usize>> = vec![HashMap::new(); model.cells.len()];

        for (k, col) in model.structure.lnn.iter().enumerate() {
            for (i, &c_u32) in col.cells.iter().enumerate() {
                let c = c_u32 as usize;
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
                    let id = lnn_sigs.len();
                    lnn_sigs.push((k, lhi, llo));
                    id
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

struct PortableGammaDecl {
    name: String,
    is_const: bool,
}

#[allow(clippy::too_many_arguments)]
fn export_portable_channel(
    ctx: &Hs3ExportContext<'_>,
    ch_name: &str,
    ch_bins: &[usize],
    profile: Hs3ExportProfile,
    funcs: &mut PortableFuncRegistry,
    hf_gauss_params: &mut HashSet<usize>,
    gamma_decls: &mut Vec<PortableGammaDecl>,
    active_gamma_count: &mut usize,
    need_unit_const: &mut bool,
    warnings: &mut Vec<String>,
) -> Result<(String, Value, String, Value), String> {
    let model = ctx.model;
    let nb = ch_bins.len();
    let dist_name = format!("model_{ch_name}");
    let data_name = format!("data_{ch_name}");
    let axis_name = format!("obs_{ch_name}");

    let bin_to_loc: HashMap<usize, usize> = ch_bins
        .iter()
        .enumerate()
        .map(|(loc, &b)| (b, loc))
        .collect();

    let mut proc_order: Vec<String> = Vec::new();
    let mut proc_cells: HashMap<String, Vec<Option<usize>>> = HashMap::new();
    for (c, (_, proc_name)) in model.cells.iter().enumerate() {
        if let Some(&loc) = bin_to_loc.get(&model.cell_bin[c]) {
            let slots = proc_cells.entry(proc_name.clone()).or_insert_with(|| {
                proc_order.push(proc_name.clone());
                vec![None; nb]
            });
            slots[loc] = Some(c);
        }
    }

    let mut samples_json: Vec<Value> = Vec::with_capacity(proc_order.len());
    let mut twin_samples_json: Vec<Value> = Vec::new();
    let mut channel_has_bb = false;

    for proc_name in &proc_order {
        let slots = proc_cells
            .get(proc_name)
            .cloned()
            .unwrap_or_else(|| vec![None; nb]);

        let mut contents = vec![0.0; nb];
        let mut errors = vec![0.0; nb];
        let mut rel_errs = vec![0.0; nb];
        let mut present_bins = vec![false; nb];

        let mut gmn_rp_indices: Vec<usize> = Vec::new();
        for &opt_c in &slots {
            if let Some(c) = opt_c {
                for &rp_j in &model.cell_rate_params[c] {
                    let p_idx = model.n_lnn + rp_j;
                    if ctx.poisson_set.contains(&p_idx) && !gmn_rp_indices.contains(&rp_j) {
                        gmn_rp_indices.push(rp_j);
                    }
                }
            }
        }

        for (loc, &opt_c) in slots.iter().enumerate() {
            if let Some(c) = opt_c {
                present_bins[loc] = true;
                rel_errs[loc] = model.rel_err[c];
                let mut gmn_scale = 1.0;
                for &rp_j in &model.cell_rate_params[c] {
                    let p_idx = model.n_lnn + rp_j;
                    if ctx.poisson_set.contains(&p_idx) && model.gobs[p_idx] > 0.0 {
                        gmn_scale *= model.gobs[p_idx];
                    }
                }
                contents[loc] = model.rate[c] * ctx.nom_shapes[c] * gmn_scale;
                errors[loc] = model.rel_err[c] * model.rate[c] * gmn_scale;
            }
        }

        let mut mult_modifiers: Vec<Value> = Vec::new();
        let mut histosys_modifiers: Vec<Value> = Vec::new();

        // 1. Branch-free lnN generic_functions grouped by signature
        let mut active_lnn_cols: Vec<usize> = Vec::new();
        for &opt_c in &slots {
            if let Some(c) = opt_c {
                for &k in funcs.cell_lnn_sigs[c].keys() {
                    if !active_lnn_cols.contains(&k) {
                        active_lnn_cols.push(k);
                    }
                }
            }
        }
        active_lnn_cols.sort_unstable();

        let mut uniform_sigs: Vec<(usize, usize)> = Vec::new();
        for k in active_lnn_cols {
            let mut bin_sigs: Vec<Option<usize>> = vec![None; nb];
            for (loc, &opt_c) in slots.iter().enumerate() {
                if let Some(c) = opt_c {
                    bin_sigs[loc] = funcs.cell_lnn_sigs[c].get(&k).copied();
                }
            }
            let first_sig = bin_sigs.iter().copied().flatten().next();
            let Some(ref_sig) = first_sig else {
                continue;
            };
            let is_uniform =
                (0..nb).all(|loc| !present_bins[loc] || bin_sigs[loc] == Some(ref_sig));
            if is_uniform {
                uniform_sigs.push((k, ref_sig));
            } else {
                let mut sf_params = Vec::with_capacity(nb);
                for bin_sig in bin_sigs {
                    if let Some(sig_id) = bin_sig {
                        sf_params.push(funcs.ensure_single_sig_fn(model, sig_id));
                    } else {
                        *need_unit_const = true;
                        sf_params.push(PORTABLE_UNIT_CONST_NAME.to_string());
                    }
                }
                let lnn_name = model.lnn_names.get(k).map(String::as_str).unwrap_or("lnn");
                mult_modifiers.push(json!({
                    "name": format!("lnn_sf_{ch_name}_{proc_name}_{lnn_name}"),
                    "type": "shapefactor",
                    "parameters": sf_params,
                }));
            }
        }
        if !uniform_sigs.is_empty() {
            let grp_fns = funcs.ensure_group_fns(model, uniform_sigs);
            for fn_name in grp_fns {
                mult_modifiers.push(json!({
                    "name": fn_name,
                    "type": "normfactor",
                    "parameter": fn_name,
                }));
            }
        }

        // Helper to push a multiplicative factor as normfactor (uniform across present bins)
        // or shapefactor (bin-specific, using __hc_one on inactive bins) — zero custom `bins` key!
        let mut push_portable_mult =
            |factor_name: &str, hit_bins: &[usize], need_unit: &mut bool| {
                let all_present = (0..nb).all(|loc| !present_bins[loc] || hit_bins.contains(&loc));
                if all_present {
                    mult_modifiers.push(json!({
                        "name": factor_name,
                        "type": "normfactor",
                        "parameter": factor_name,
                    }));
                } else {
                    let mut sf_params = Vec::with_capacity(nb);
                    for loc in 0..nb {
                        if hit_bins.contains(&loc) {
                            sf_params.push(factor_name.to_string());
                        } else {
                            *need_unit = true;
                            sf_params.push(PORTABLE_UNIT_CONST_NAME.to_string());
                        }
                    }
                    mult_modifiers.push(json!({
                        "name": format!("sf_{ch_name}_{proc_name}_{factor_name}"),
                        "type": "shapefactor",
                        "parameters": sf_params,
                    }));
                }
            };

        // 2. Non-gmN rateParams
        let mut non_gmn_rps: Vec<usize> = Vec::new();
        for &opt_c in &slots {
            if let Some(c) = opt_c {
                for &rp_j in &model.cell_rate_params[c] {
                    let p_idx = model.n_lnn + rp_j;
                    if !ctx.poisson_set.contains(&p_idx) && !non_gmn_rps.contains(&rp_j) {
                        non_gmn_rps.push(rp_j);
                    }
                }
            }
        }
        for rp_j in non_gmn_rps {
            let rp_name = &model.rp_names[rp_j];
            let mut hit_bins = Vec::new();
            for (loc, &opt_c) in slots.iter().enumerate() {
                if let Some(c) = opt_c {
                    if model.cell_rate_params[c].contains(&rp_j) {
                        hit_bins.push(loc);
                    }
                }
            }
            push_portable_mult(rp_name, &hit_bins, need_unit_const);
        }

        // 3. Formula rateParams
        for (fi, fm) in model.formulas.iter().enumerate() {
            let mut hit_bins = Vec::new();
            for (loc, &opt_c) in slots.iter().enumerate() {
                if let Some(c) = opt_c {
                    if fm.cells.contains(&c) {
                        hit_bins.push(loc);
                    }
                }
            }
            if !hit_bins.is_empty() {
                let fn_name = format!("formula_rp_{fi}_{}", fm.name);
                push_portable_mult(&fn_name, &hit_bins, need_unit_const);
            }
        }

        // 4. Physics-model YieldScale (POIs & yield_exprs)
        let mut scale_param_bins: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut scale_param_order: Vec<usize> = Vec::new();
        let mut scale_expr_bins: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut scale_expr_order: Vec<usize> = Vec::new();
        for (loc, &opt_c) in slots.iter().enumerate() {
            if let Some(c) = opt_c {
                match model.cell_yield_scale[c] {
                    YieldScale::One => {}
                    YieldScale::Param(k) => {
                        scale_param_bins
                            .entry(k)
                            .or_insert_with(|| {
                                scale_param_order.push(k);
                                Vec::new()
                            })
                            .push(loc);
                    }
                    YieldScale::Expr(e_idx) => {
                        scale_expr_bins
                            .entry(e_idx)
                            .or_insert_with(|| {
                                scale_expr_order.push(e_idx);
                                Vec::new()
                            })
                            .push(loc);
                    }
                }
            }
        }
        for k in scale_param_order {
            let hit_bins = scale_param_bins.get(&k).cloned().unwrap_or_default();
            let p_name = model.names.get(k).cloned().unwrap_or_default();
            push_portable_mult(&p_name, &hit_bins, need_unit_const);
        }
        for e_idx in scale_expr_order {
            let hit_bins = scale_expr_bins.get(&e_idx).cloned().unwrap_or_default();
            let ye = &model.yield_exprs[e_idx];
            let fn_name = format!("yield_expr_{e_idx}_{}", ye.name);
            push_portable_mult(&fn_name, &hit_bins, need_unit_const);
        }

        // 5. gmN Poisson rateParams (exact normfactor/shapefactor scaling + explicit poisson_dist aux)
        for &rp_j in &gmn_rp_indices {
            let p_idx = model.n_lnn + rp_j;
            let rp_name = &model.rp_names[rp_j];
            let n_gmn = model.gobs[p_idx];
            let mut hit_bins = Vec::new();
            for (loc, &opt_c) in slots.iter().enumerate() {
                if let Some(c) = opt_c {
                    if model.cell_rate_params[c].contains(&rp_j) {
                        hit_bins.push(loc);
                    }
                }
            }
            if n_gmn > 0.0 {
                let fn_name = format!("gmn_scale_{rp_name}");
                funcs.push_generic(
                    fn_name.clone(),
                    format!("({rp_name} / {})", fmt_portable_f64(n_gmn)),
                );
                push_portable_mult(&fn_name, &hit_bins, need_unit_const);
            } else {
                push_portable_mult(rp_name, &hit_bins, need_unit_const);
            }
        }

        // 6. Per-process autoMCStats below threshold (`CellStat`)
        for cs in &model.cell_stats {
            if let Some(loc) = slots.iter().position(|&oc| oc == Some(cs.cell)) {
                let p_name = model.names.get(cs.param).cloned().unwrap_or_default();
                let fn_name = format!("cellstat_{p_name}");
                let expr = match cs.poisson {
                    Some(n_eff) if n_eff > 0.0 => {
                        format!("({p_name} / {})", fmt_portable_f64(n_eff))
                    }
                    Some(_) => "0.0".to_string(),
                    None => {
                        let nom_sh = ctx.nom_shapes[cs.cell];
                        let coeff = if nom_sh > 0.0 {
                            model.rel_err[cs.cell] / nom_sh
                        } else {
                            0.0
                        };
                        format!("(1.0 + ({} * {p_name}))", fmt_portable_f64(coeff))
                    }
                };
                funcs.push_generic(fn_name.clone(), expr);
                push_portable_mult(&fn_name, &[loc], need_unit_const);
            }
        }

        // 7. Template vertical shape morphing (`histosys`, standard HS3 `code4p`)
        let mut sample_templates: Vec<usize> = Vec::new();
        for &opt_c in &slots {
            if let Some(c) = opt_c {
                if let Some(ti) = ctx.cell_template[c] {
                    if !sample_templates.contains(&ti) {
                        sample_templates.push(ti);
                    }
                }
            }
        }
        if let Some(&ti) = sample_templates.first() {
            let t = &model.templates[ti];
            let rate0 = t
                .cells
                .first()
                .and_then(|&c| model.rate.get(c).copied())
                .unwrap_or(1.0);
            let scale_to_events = if t.mode == TemplateMode::Density {
                rate0
            } else if t.integral > 0.0 {
                rate0 / t.integral
            } else {
                1.0
            };
            let renormalise =
                t.mode == TemplateMode::Density || (t.log && t.mode != TemplateMode::Unnormalized);
            for m in &t.morphs {
                let m_len = t.h0.len();
                let mut hi_raw = vec![0.0; m_len];
                let mut lo_raw = vec![0.0; m_len];
                for b in 0..m_len {
                    let hi_delta = m.scale * 0.5 * (m.sum[b] + m.diff[b]);
                    let lo_delta = m.scale * 0.5 * (m.sum[b] - m.diff[b]);
                    if t.log {
                        hi_raw[b] = if t.h0[b] > 0.0 {
                            t.h0[b] * hi_delta.exp()
                        } else {
                            0.0
                        };
                        lo_raw[b] = if t.h0[b] > 0.0 {
                            t.h0[b] * lo_delta.exp()
                        } else {
                            0.0
                        };
                    } else {
                        hi_raw[b] = t.h0[b] + hi_delta;
                        lo_raw[b] = t.h0[b] + lo_delta;
                    }
                }
                let (hi_scale, lo_scale) = if renormalise {
                    let hs: f64 = hi_raw.iter().sum();
                    let ls: f64 = lo_raw.iter().sum();
                    (
                        if hs > 0.0 {
                            rate0 / hs
                        } else {
                            scale_to_events
                        },
                        if ls > 0.0 {
                            rate0 / ls
                        } else {
                            scale_to_events
                        },
                    )
                } else {
                    (scale_to_events, scale_to_events)
                };
                let mut hi_c = vec![0.0; nb];
                let mut lo_c = vec![0.0; nb];
                for (loc, &opt_c) in slots.iter().enumerate() {
                    if let Some(c) = opt_c {
                        if let Some(b) = t.cells.iter().position(|&tc| tc == c) {
                            hi_c[loc] = hi_raw[b] * hi_scale;
                            lo_c[loc] = lo_raw[b] * lo_scale;
                        } else {
                            hi_c[loc] = contents[loc];
                            lo_c[loc] = contents[loc];
                        }
                    }
                }
                if !model.is_flat(m.param) {
                    hf_gauss_params.insert(m.param);
                }
                histosys_modifiers.push(json!({
                    "name": m.name,
                    "type": "histosys",
                    "parameter": model.names.get(m.param).cloned().unwrap_or_else(|| m.name.clone()),
                    "constraint": "Gauss",
                    "data": {
                        "hi": { "contents": hi_c },
                        "lo": { "contents": lo_c },
                        "interpolation": "code4p",
                    }
                }));
            }
        }

        // 8. Barlow-Beeston-lite `autoMCStats` (`staterror`) + zero-nominal twin split
        let has_bb_in_sample = ch_bins
            .iter()
            .enumerate()
            .any(|(loc, &b)| model.bb[b] && rel_errs[loc] > 0.0 && errors[loc] > 0.0);

        let mut nominal_modifiers = mult_modifiers.clone();
        if has_bb_in_sample {
            channel_has_bb = true;
            let mut unc = vec![0.0; nb];
            for (loc, &b) in ch_bins.iter().enumerate() {
                if model.bb[b] {
                    unc[loc] = errors[loc];
                }
            }
            match profile {
                Hs3ExportProfile::PortableExact => {
                    let mut gamma_names = Vec::with_capacity(nb);
                    for loc in 0..nb {
                        let gname = format!("gamma_{dist_name}_{proc_name}_bin{loc}");
                        let active = unc[loc] > 0.0 && contents[loc] > 0.0;
                        if active {
                            *active_gamma_count += 1;
                        }
                        gamma_decls.push(PortableGammaDecl {
                            name: gname.clone(),
                            is_const: !active,
                        });
                        gamma_names.push(gname);
                    }
                    nominal_modifiers.push(json!({
                        "name": format!("staterror_{dist_name}_{proc_name}"),
                        "type": "staterror",
                        "parameters": gamma_names,
                        "constraint": "Gauss",
                        "data": { "uncertainties": unc },
                    }));
                    // Nominal / zero-nominal twin split when this sample carries BOTH
                    // `staterror` AND `histosys`: ensures multiplicative γ acts ONLY on the
                    // nominal template (matching Combine's MC error variance scaling).
                    if !histosys_modifiers.is_empty() {
                        let mut twin_mods = mult_modifiers;
                        for hm in histosys_modifiers {
                            let mut shifted = hm.clone();
                            if let Some(data_obj) =
                                shifted.get_mut("data").and_then(Value::as_object_mut)
                            {
                                for side in ["hi", "lo"] {
                                    if let Some(arr) = data_obj
                                        .get_mut(side)
                                        .and_then(|s| s.get_mut("contents"))
                                        .and_then(Value::as_array_mut)
                                    {
                                        for (loc, item) in arr.iter_mut().enumerate() {
                                            if let Some(v) = item.as_f64() {
                                                let nom = contents.get(loc).copied().unwrap_or(0.0);
                                                *item = json!(v - nom);
                                            }
                                        }
                                    }
                                }
                            }
                            twin_mods.push(shifted);
                        }
                        twin_samples_json.push(json!({
                            "name": format!("{proc_name}__shape"),
                            "data": {
                                "contents": vec![0.0; nb],
                                "errors": vec![0.0; nb],
                            },
                            "modifiers": twin_mods,
                        }));
                    }
                }
                Hs3ExportProfile::CompactApprox => {
                    nominal_modifiers.extend(histosys_modifiers);
                    nominal_modifiers.push(json!({
                        "name": format!("staterror_{ch_name}"),
                        "type": "staterror",
                        "constraint": "Gauss",
                    }));
                }
                Hs3ExportProfile::LegacyInline => {
                    nominal_modifiers.extend(histosys_modifiers);
                }
            }
        } else {
            nominal_modifiers.extend(histosys_modifiers);
        }

        // In CompactApprox, zero out `errors` on bins where `bb[b]` is false so `pyhs3` lite mode
        // only applies BB-lite to bins with `model.bb[b] == true`.
        let sample_errors: Vec<f64> = if profile == Hs3ExportProfile::CompactApprox {
            ch_bins
                .iter()
                .enumerate()
                .map(|(loc, &b)| if model.bb[b] { errors[loc] } else { 0.0 })
                .collect()
        } else {
            errors
        };

        samples_json.push(json!({
            "name": proc_name,
            "data": {
                "contents": contents,
                "errors": sample_errors,
            },
            "modifiers": nominal_modifiers,
        }));
    }

    samples_json.extend(twin_samples_json);

    let obs_contents: Vec<f64> = ch_bins.iter().map(|&b| model.n_obs[b]).collect();
    let mut dist_obj = Map::new();
    dist_obj.insert("name".into(), json!(dist_name));
    dist_obj.insert("type".into(), json!(HS3_DIST_HISTFACTORY));
    if channel_has_bb {
        match profile {
            Hs3ExportProfile::PortableExact => {
                dist_obj.insert("barlow_beeston_method".into(), json!("full"));
            }
            Hs3ExportProfile::CompactApprox => {
                dist_obj.insert("barlow_beeston_method".into(), json!("lite"));
                warnings.push(format!(
                    "CompactApprox HS3 export uses shared-gamma channel-level staterror \
                     (barlow_beeston_method=\"lite\") for autoMCStats in channel '{ch_name}'; \
                     this approximates Combine's per-process variance scaling"
                ));
            }
            Hs3ExportProfile::LegacyInline => {}
        }
    }
    dist_obj.insert(
        "axes".into(),
        json!([{
            "name": axis_name,
            "min": 0.0,
            "max": nb as f64,
            "nbins": nb,
        }]),
    );
    dist_obj.insert("samples".into(), Value::Array(samples_json));

    let data_json = json!({
        "name": data_name,
        "type": "binned",
        "axes": [{
            "name": axis_name,
            "min": 0.0,
            "max": nb as f64,
            "nbins": nb,
        }],
        "contents": obs_contents,
    });

    Ok((dist_name, Value::Object(dist_obj), data_name, data_json))
}

fn export_portable_constraints(
    ctx: &Hs3ExportContext<'_>,
    hf_gauss_params: &HashSet<usize>,
    distributions: &mut Vec<Value>,
    funcs: &mut PortableFuncRegistry,
    aux_dist_names: &mut Vec<String>,
) -> Result<Vec<AuxObsDecl>, String> {
    let model = ctx.model;
    let mut emitted_aux_obs: Vec<AuxObsDecl> = Vec::new();
    let mut emitted_aux_obs_seen: HashSet<String> = HashSet::new();
    let mut register_aux_obs = |k: usize, obs_name: &str| {
        if emitted_aux_obs_seen.insert(obs_name.to_string()) {
            let val = model.gobs.get(k).copied().unwrap_or(0.0);
            let (raw_lo, raw_hi) = model
                .gobs_bounds
                .get(k)
                .copied()
                .unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
            let bounds = finite_json_bounds(raw_lo, raw_hi, val);
            emitted_aux_obs.push(AuxObsDecl {
                name: obs_name.to_string(),
                value: val,
                bounds,
            });
        }
    };

    // 1. Gaussian & bifurcated-Gaussian auxiliary constraints (skip ignored constraints!)
    for c in &model.constraints {
        if ctx.ignored_set.contains(&c.index) {
            continue;
        }
        let covered_by_hf_default = hf_gauss_params.contains(&c.index)
            && !c.is_asymmetric()
            && (c.sigma_up - 1.0).abs() < 1e-15
            && c.mean.abs() < 1e-15
            && model.gobs.get(c.index).copied().unwrap_or(0.0).abs() < 1e-15;
        if covered_by_hf_default {
            continue;
        }
        let p_name = model.names.get(c.index).cloned().unwrap_or_default();
        let cname = format!("constr_{p_name}");
        let gobs_name = format!("{p_name}_obs");
        register_aux_obs(c.index, &gobs_name);

        if c.is_asymmetric() {
            // Exact branch-free bifurcated Gaussian `generic_dist`:
            // NLL = 0.5 * (max(p - obs, 0) / sigma_up)^2 + 0.5 * (max(obs - p, 0) / sigma_down)^2
            let su = fmt_portable_f64(c.sigma_up);
            let sd = fmt_portable_f64(c.sigma_down);
            let expr = format!(
                "exp(-0.5*(pow(0.5*(({p_name} - {gobs_name})+abs({p_name} - {gobs_name}))/{su}, 2)\
                 +pow(0.5*(({gobs_name} - {p_name})+abs({gobs_name} - {p_name}))/{sd}, 2)))"
            );
            distributions.push(json!({
                "name": cname,
                "type": HS3_DIST_GENERIC,
                "expression": expr,
            }));
        } else {
            distributions.push(json!({
                "name": cname,
                "type": HS3_DIST_GAUSSIAN,
                "x": gobs_name,
                "mean": p_name,
                "sigma": c.sigma_up,
            }));
        }
        aux_dist_names.push(cname);
    }

    // 2. Poisson constraints (gmN & per-process MC-stat Poisson)
    for &k in &model.poisson {
        if ctx.ignored_set.contains(&k) {
            continue;
        }
        let p_name = model.names.get(k).cloned().unwrap_or_default();
        let cname = format!("constr_pois_{p_name}");
        let gobs_name = format!("{p_name}_obs");
        register_aux_obs(k, &gobs_name);
        distributions.push(json!({
            "name": cname,
            "type": HS3_DIST_POISSON,
            "x": gobs_name,
            "mean": p_name,
        }));
        aux_dist_names.push(cname);
    }

    // 3. Formula Gaussian constraints (`constr`)
    for (ci, fc) in model.formula_constraints.iter().enumerate() {
        let fn_name = format!("constr_fn_{ci}_{}", fc.name);
        let param_names: Vec<String> = fc
            .args
            .iter()
            .filter_map(|&k| model.names.get(k).cloned())
            .collect();
        let expr = expr_to_portable_string(
            &fc.expr,
            &param_names,
            &format!("export_model_to_hs3_json: formula constraint '{}'", fc.name),
        )?;
        funcs.push_generic(fn_name.clone(), expr);
        let cname = format!("formula_constr_{ci}_{}", fc.name);
        distributions.push(json!({
            "name": cname,
            "type": HS3_DIST_GAUSSIAN,
            "x": 0.0,
            "mean": fn_name,
            "sigma": fc.sigma,
        }));
        aux_dist_names.push(cname);
    }

    Ok(emitted_aux_obs)
}

fn export_model_to_hs3_portable(
    model: &Model,
    name: &str,
    profile: Hs3ExportProfile,
) -> Result<Hs3Export, String> {
    if model.bins.is_empty() {
        return Err("export_model_to_hs3_json: model has no bins".into());
    }
    if !model.exotic_constraints.is_empty() {
        return Err(format!(
            "export_model_to_hs3_json: model contains {} exotic constraint(s) (gmM/trG/unif/dFD) \
             which have no standard portable HS3 v0.2 encoding; use Hs3ExportProfile::LegacyInline",
            model.exotic_constraints.len()
        ));
    }

    let channels = group_channels(model);
    let (nom_shapes, cell_template) = nominal_template_shapes(model);
    let lnn_maps: Vec<HashMap<usize, (f64, f64)>> = model
        .lnn
        .iter()
        .map(|col| {
            col.cells
                .iter()
                .enumerate()
                .map(|(i, &c)| (c as usize, (col.log_hi[i], col.log_lo[i])))
                .collect()
        })
        .collect();

    let ctx = Hs3ExportContext {
        model,
        nom_shapes,
        cell_template,
        poisson_set: model.poisson.iter().copied().collect(),
        ignored_set: model.ignored_constraints.iter().copied().collect(),
        const_set: model.constant.iter().copied().collect(),
        lnn_maps,
    };

    let mut funcs = PortableFuncRegistry::build(model);
    // Emit named portable formulas & yield_exprs (never `@k` or `^` or `?:`)
    for (fi, fm) in model.formulas.iter().enumerate() {
        let fn_name = format!("formula_rp_{fi}_{}", fm.name);
        let param_names: Vec<String> = fm
            .args
            .iter()
            .filter_map(|&k| model.names.get(k).cloned())
            .collect();
        let expr = expr_to_portable_string(
            &fm.expr,
            &param_names,
            &format!("export_model_to_hs3_json: formula rateParam '{}'", fm.name),
        )?;
        funcs.push_generic(fn_name, expr);
    }
    for (ei, ye) in model.yield_exprs.iter().enumerate() {
        let fn_name = format!("yield_expr_{ei}_{}", ye.name);
        let param_names: Vec<String> = ye
            .args
            .iter()
            .filter_map(|&k| model.names.get(k).cloned())
            .collect();
        let expr = expr_to_portable_string(
            &ye.expr,
            &param_names,
            &format!("export_model_to_hs3_json: yield expression '{}'", ye.name),
        )?;
        funcs.push_generic(fn_name, expr);
    }

    let mut distributions: Vec<Value> = Vec::new();
    let mut data_entries: Vec<Value> = Vec::new();
    let mut dist_names: Vec<String> = Vec::new();
    let mut data_names: Vec<String> = Vec::new();
    let mut aux_dist_names: Vec<String> = Vec::new();
    let mut hf_gauss_params: HashSet<usize> = HashSet::new();
    let mut gamma_decls: Vec<PortableGammaDecl> = Vec::new();
    let mut active_gamma_count: usize = 0;
    let mut need_unit_const = false;
    let mut warnings: Vec<String> = Vec::new();

    for (ch_name, ch_bins) in &channels {
        let (dname, djson, dat_name, dat_json) = export_portable_channel(
            &ctx,
            ch_name,
            ch_bins,
            profile,
            &mut funcs,
            &mut hf_gauss_params,
            &mut gamma_decls,
            &mut active_gamma_count,
            &mut need_unit_const,
            &mut warnings,
        )?;
        distributions.push(djson);
        data_entries.push(dat_json);
        dist_names.push(dname);
        data_names.push(dat_name);
    }

    if profile == Hs3ExportProfile::PortableExact
        && active_gamma_count > PORTABLE_BB_GAMMA_WARN_THRESHOLD
    {
        warnings.push(format!(
            "PortableExact HS3 export emitted {active_gamma_count} explicit per-sample Barlow-Beeston \
             gamma parameters (> {PORTABLE_BB_GAMMA_WARN_THRESHOLD}); consider Hs3ExportProfile::CompactApprox \
             if downstream symbolic compilation becomes slow"
        ));
    }

    let emitted_aux_obs = export_portable_constraints(
        &ctx,
        &hf_gauss_params,
        &mut distributions,
        &mut funcs,
        &mut aux_dist_names,
    )?;

    // Build strictly normative domains & parameter_points (zero custom `parameter`/`bounds` keys!)
    let mut domain_axes: Vec<Value> = model
        .names
        .iter()
        .enumerate()
        .map(|(k, pname)| {
            let (lo, hi) = model.bounds[k];
            let (flo, fhi) = finite_json_bounds(lo, hi, model.initial[k]);
            json!({
                "name": pname,
                "min": flo,
                "max": fhi,
            })
        })
        .collect();
    let mut init_params: Vec<Value> = model
        .names
        .iter()
        .enumerate()
        .map(|(k, pname)| {
            json!({
                "name": pname,
                "value": model.initial[k],
                "const": ctx.const_set.contains(&k),
            })
        })
        .collect();
    for aux in &emitted_aux_obs {
        domain_axes.push(json!({
            "name": aux.name,
            "min": aux.bounds.0,
            "max": aux.bounds.1,
        }));
        init_params.push(json!({
            "name": aux.name,
            "value": aux.value,
            "const": true,
        }));
    }
    for gd in &gamma_decls {
        domain_axes.push(json!({
            "name": gd.name,
            "min": 1e-3,
            "max": 10.0,
        }));
        init_params.push(json!({
            "name": gd.name,
            "value": 1.0,
            "const": gd.is_const,
        }));
    }
    if need_unit_const {
        domain_axes.push(json!({
            "name": PORTABLE_UNIT_CONST_NAME,
            "min": 1.0,
            "max": 1.0,
        }));
        init_params.push(json!({
            "name": PORTABLE_UNIT_CONST_NAME,
            "value": 1.0,
            "const": true,
        }));
    }
    let gobs_params: Vec<Value> = model
        .names
        .iter()
        .enumerate()
        .map(|(k, pname)| {
            json!({
                "name": format!("{pname}_obs"),
                "value": model.gobs[k],
                "const": true,
            })
        })
        .collect();

    let poi_names: Vec<String> = model
        .pois
        .iter()
        .filter_map(|&k| model.names.get(k).cloned())
        .collect();
    let likelihood_name = format!("{name}_likelihood");

    let mut doc = json!({
        "metadata": {
            "hs3_version": HS3_VERSION,
            "generator": "hep-combine",
            "name": name,
        },
        "distributions": distributions,
        "functions": funcs.functions,
        "data": data_entries,
        "likelihoods": [{
            "name": likelihood_name,
            "distributions": dist_names,
            "data": data_names,
            "aux_distributions": aux_dist_names,
        }],
        "domains": [{
            "name": "default_domain",
            "type": "product_domain",
            "axes": domain_axes,
        }],
        "parameter_points": [
            {
                "name": "default_values",
                "parameters": init_params,
            },
            {
                "name": "global_observables",
                "parameters": gobs_params,
            }
        ],
        "analyses": [{
            "name": name,
            "likelihood": likelihood_name,
            "domains": ["default_domain"],
            "parameters_of_interest": poi_names,
            "init": "default_values",
        }],
    });

    // Stabilize normative JSON through `serde_json` text round-trip so its serialized float
    // representations are a strict fixed point of `to_string_pretty` -> `from_str`, guaranteeing
    // identical `normative_sha256` across export and self-import even when `serde_json` parses
    // 17-digit decimals to their 1-ULP 16-digit neighbor.
    let mut prev_norm = serde_json::to_string(&doc).map_err(|e| {
        format!("export_model_to_hs3_json: failed to serialize normative JSON: {e}")
    })?;
    for _ in 0..4 {
        doc = serde_json::from_str(&prev_norm).map_err(|e| {
            format!("export_model_to_hs3_json: failed to normalize normative JSON: {e}")
        })?;
        let next_norm = serde_json::to_string(&doc).map_err(|e| {
            format!("export_model_to_hs3_json: failed to serialize normative JSON: {e}")
        })?;
        if next_norm == prev_norm {
            break;
        }
        prev_norm = next_norm;
    }

    let normative_sha256 = hs3_normative_sha256(&doc)?;
    let misc_json = export_hs3_combine_misc_snapshot(model, profile, &normative_sha256);
    if let Some(obj) = doc.as_object_mut() {
        obj.insert("misc".to_string(), misc_json);
    }

    let json_str = serde_json::to_string_pretty(&doc)
        .map_err(|e| format!("export_model_to_hs3_json: failed to serialize JSON: {e}"))?;
    Ok(Hs3Export {
        json: json_str,
        warnings,
    })
}

fn export_hs3_combine_misc(model: &Model, channel_bin_meta: Vec<Value>) -> Value {
    let groups_json: Vec<Value> = model
        .groups
        .iter()
        .map(|(g, members)| json!({ "name": g, "members": members }))
        .collect();
    let cell_order_json: Vec<Value> = model.cells.iter().map(|(b, p)| json!([b, p])).collect();
    let ignored_names: Vec<String> = model
        .ignored_constraints
        .iter()
        .filter_map(|&k| model.names.get(k).cloned())
        .collect();

    json!({
        "hep_combine": {
            "n_lnn": model.n_lnn,
            "n_rp": model.n_rp,
            "lnn_names": model.lnn_names,
            "rp_names": model.rp_names,
            "param_names": model.names,
            "cell_order": cell_order_json,
            "bin_meta": channel_bin_meta,
            "bb_range": model.bb_range,
            "r_max": model.r_max,
            "groups": groups_json,
            "flat_param_prior": model.flat_param_prior,
            "param_attributes": model.param_attributes,
            "ignored_constraints": ignored_names,
        }
    })
}

fn export_model_to_hs3_legacy(model: &Model, name: &str) -> Result<Hs3Export, String> {
    if model.bins.is_empty() {
        return Err("export_model_to_hs3_json: model has no bins".into());
    }
    let channels = group_channels(model);
    let (nom_shapes, cell_template) = nominal_template_shapes(model);
    let lnn_maps: Vec<HashMap<usize, (f64, f64)>> = model
        .lnn
        .iter()
        .map(|col| {
            col.cells
                .iter()
                .enumerate()
                .map(|(i, &c)| (c as usize, (col.log_hi[i], col.log_lo[i])))
                .collect()
        })
        .collect();

    let ctx = Hs3ExportContext {
        model,
        nom_shapes,
        cell_template,
        poisson_set: model.poisson.iter().copied().collect(),
        ignored_set: model.ignored_constraints.iter().copied().collect(),
        const_set: model.constant.iter().copied().collect(),
        lnn_maps,
    };

    let mut distributions: Vec<Value> = Vec::new();
    let mut functions: Vec<Value> = Vec::new();
    let mut data_entries: Vec<Value> = Vec::new();
    let mut dist_names: Vec<String> = Vec::new();
    let mut data_names: Vec<String> = Vec::new();
    let mut aux_dist_names: Vec<String> = Vec::new();
    let mut channel_bin_meta: Vec<Value> = Vec::new();
    let mut hf_gauss_params: HashSet<usize> = HashSet::new();

    export_hs3_formula_functions(model, &mut functions);

    for (ch_name, ch_bins) in &channels {
        let ch = export_histfactory_channel(&ctx, ch_name, ch_bins, &mut hf_gauss_params);
        distributions.push(ch.dist_json);
        data_entries.push(ch.data_json);
        dist_names.push(ch.dist_name);
        data_names.push(ch.data_name);
        channel_bin_meta.extend(ch.bin_meta);
    }

    let emitted_aux_obs = export_hs3_constraints(
        &ctx,
        &hf_gauss_params,
        &mut distributions,
        &mut functions,
        &mut aux_dist_names,
    );
    let (domain_axes, init_params, gobs_params) =
        export_hs3_domains_and_params(&ctx, &emitted_aux_obs);

    let poi_names: Vec<String> = model
        .pois
        .iter()
        .filter_map(|&k| model.names.get(k).cloned())
        .collect();
    let likelihood_name = format!("{name}_likelihood");
    let misc_json = export_hs3_combine_misc(model, channel_bin_meta);

    let doc = json!({
        "metadata": {
            "hs3_version": HS3_VERSION,
            "generator": "hep-combine",
            "name": name,
        },
        "distributions": distributions,
        "functions": functions,
        "data": data_entries,
        "likelihoods": [{
            "name": likelihood_name,
            "distributions": dist_names,
            "data": data_names,
            "aux_distributions": aux_dist_names,
        }],
        "domains": [{
            "name": "default_domain",
            "type": "product_domain",
            "axes": domain_axes,
        }],
        "parameter_points": [
            {
                "name": "default_values",
                "parameters": init_params,
            },
            {
                "name": "global_observables",
                "parameters": gobs_params,
            }
        ],
        "analyses": [{
            "name": name,
            "likelihood": likelihood_name,
            "domains": ["default_domain"],
            "parameters_of_interest": poi_names,
            "init": "default_values",
        }],
        "misc": misc_json,
    });

    let json_str = serde_json::to_string_pretty(&doc)
        .map_err(|e| format!("export_model_to_hs3_json: failed to serialize JSON: {e}"))?;
    Ok(Hs3Export {
        json: json_str,
        warnings: Vec::new(),
    })
}

/// Export a binned [`Model`] to an official HS3 `v0.2` JSON string using the selected
/// [`Hs3ExportProfile`], returning both the JSON payload and any diagnostic/approximation warnings.
pub fn export_model_to_hs3_json_with_profile(
    model: &Model,
    name: &str,
    profile: Hs3ExportProfile,
) -> Result<Hs3Export, String> {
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
// HS3 v0.2 Import (Modularized per Distribution / Modifier / Constraint)
// ============================================================================

/// Helper to read a `Vec<f64>` from a JSON array.
fn parse_f64_vec(val: &Value, ctx: &str) -> Result<Vec<f64>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx}: expected JSON array of numbers"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let v = item
            .as_f64()
            .ok_or_else(|| format!("{ctx}[{i}]: expected number"))?;
        if !v.is_finite() {
            return Err(format!("{ctx}[{i}]: non-finite number"));
        }
        out.push(v);
    }
    Ok(out)
}

struct SampleParsed<'a> {
    ch_idx: usize,
    proc_name: String,
    contents: Vec<f64>,
    errors: Vec<f64>,
    raw_rates: Option<Vec<f64>>,
    rel_err: Option<Vec<f64>>,
    is_signal: Option<Vec<bool>>,
    present: Vec<bool>,
    template_meta: Option<&'a Value>,
    modifiers: Vec<Value>,
}

struct Hs3ParamPointsParsed {
    init_values: HashMap<String, f64>,
    const_names: HashSet<String>,
    gobs_values: HashMap<String, f64>,
    gobs_bounds_map: HashMap<String, (f64, f64)>,
    aux_pp_values: HashMap<String, f64>,
    gobs_entry_names: HashSet<String>,
    default_param_order: Vec<String>,
}

struct Hs3BinsLayout {
    bins: Vec<String>,
    channel_of: Vec<String>,
    n_obs: Vec<f64>,
    channel_mask: Vec<bool>,
    bb: Vec<bool>,
    bb_names: Vec<String>,
    bb_gobs: Vec<f64>,
    bb_initial: Vec<f64>,
    bb_bounds: Vec<Option<(f64, f64)>>,
    bb_frozen: Vec<Option<f64>>,
    ch_bin_indices: Vec<(String, Vec<usize>)>,
}

struct Hs3DiscoveredParams {
    lnn_names: Vec<String>,
    rp_names: Vec<String>,
    names: Vec<String>,
    n_lnn: usize,
    n_rp: usize,
    param_index: HashMap<String, usize>,
    lnn_flat_names: HashSet<String>,
}

struct Hs3ConstraintsParsed {
    constraints: Vec<Constraint>,
    poisson: Vec<usize>,
    formula_constraints: Vec<FormulaConstraint>,
    ignored_constraints: Vec<usize>,
}

struct Hs3FunctionsParsed {
    formulas: Vec<Formula>,
    formula_name_to_indices: HashMap<String, Vec<usize>>,
    yield_exprs: Vec<YieldExpr>,
    ye_name_to_idx: HashMap<String, usize>,
}

fn select_hs3_channel_distributions<'a>(
    root: &Value,
    distributions: &'a [Value],
    dist_by_name: &HashMap<String, &'a Value>,
    data_by_name: &HashMap<String, &'a Value>,
    analyses_arr: &[Value],
    likelihoods_arr: &[Value],
) -> Result<Vec<(&'a Value, Option<&'a Value>)>, String> {
    let mut channel_dists: Vec<(&'a Value, Option<&'a Value>)> = Vec::new();
    let selected_lh: Option<&serde_json::Map<String, Value>> = if let Some(lh_name) = analyses_arr
        .first()
        .and_then(|a| a.get("likelihood"))
        .and_then(Value::as_str)
    {
        let found = likelihoods_arr
            .iter()
            .find(|l| l.get("name").and_then(Value::as_str) == Some(lh_name))
            .and_then(Value::as_object)
            .ok_or_else(|| {
                format!(
                    "import_model_from_hs3_json: analysis references unknown likelihood '{lh_name}'"
                )
            })?;
        Some(found)
    } else {
        likelihoods_arr.first().and_then(Value::as_object)
    };

    if let Some(lh) = selected_lh {
        let lh_name = lh
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("<unnamed>");
        let d_names = lh
            .get("distributions")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let dat_names = lh
            .get("data")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        for (i, dn) in d_names.iter().enumerate() {
            let dname = dn.as_str().ok_or_else(|| {
                format!(
                    "import_model_from_hs3_json: likelihood '{lh_name}' distributions[{i}] must be a string"
                )
            })?;
            let &dist = dist_by_name.get(dname).ok_or_else(|| {
                format!(
                    "import_model_from_hs3_json: likelihood '{lh_name}' references missing distribution '{dname}'"
                )
            })?;
            if is_histfactory_dist(dist) {
                let dat_key = dat_names.get(i).and_then(Value::as_str).ok_or_else(|| {
                    format!(
                        "import_model_from_hs3_json: likelihood '{lh_name}' missing data entry at index {i} for distribution '{dname}'"
                    )
                })?;
                let &dat = data_by_name.get(dat_key).ok_or_else(|| {
                    format!(
                        "import_model_from_hs3_json: likelihood '{lh_name}' references missing dataset '{dat_key}' for distribution '{dname}'"
                    )
                })?;
                channel_dists.push((dist, Some(dat)));
            }
        }
        if let Some(aux_names) = lh.get("aux_distributions").and_then(Value::as_array) {
            for (i, an) in aux_names.iter().enumerate() {
                let aname = an.as_str().ok_or_else(|| {
                    format!(
                        "import_model_from_hs3_json: likelihood '{lh_name}' aux_distributions[{i}] must be a string"
                    )
                })?;
                if !dist_by_name.contains_key(aname) {
                    return Err(format!(
                        "import_model_from_hs3_json: likelihood '{lh_name}' references missing aux_distribution '{aname}'"
                    ));
                }
            }
        }
    } else {
        for d in distributions {
            if is_histfactory_dist(d) {
                let dname = d.get("name").and_then(Value::as_str).unwrap_or("");
                let ch = d
                    .get("channel")
                    .and_then(Value::as_str)
                    .unwrap_or(dname.strip_prefix("model_").unwrap_or(dname));
                let dat = data_by_name
                    .get(&format!("data_{ch}"))
                    .or_else(|| data_by_name.get(ch))
                    .copied()
                    .ok_or_else(|| {
                        format!(
                            "import_model_from_hs3_json: missing observed dataset for histfactory_dist '{dname}' (channel '{ch}')"
                        )
                    })?;
                channel_dists.push((d, Some(dat)));
            }
        }
    }

    if channel_dists.is_empty() {
        if classify_hs3_dialect(root) == Hs3Dialect::ParametricWorkspace {
            let found_types: Vec<&str> = distributions
                .iter()
                .filter_map(|d| d.get("type").and_then(Value::as_str))
                .collect();
            return Err(format!(
                "import_model_from_hs3_json: no 'histfactory_dist' channel distributions found \
                 (detected parametric HS3 workspace distributions: [{}]; use crate::workspace::parse_hs3_json instead)",
                found_types.join(", ")
            ));
        }
        return Err(
            "import_model_from_hs3_json: no 'histfactory_dist' channel distributions found".into(),
        );
    }

    Ok(channel_dists)
}

fn parse_hs3_domains(domains_arr: &[Value]) -> Result<HashMap<String, (f64, f64)>, String> {
    let mut domain_bounds: HashMap<String, (f64, f64)> = HashMap::new();
    for dom in domains_arr {
        if let Some(axes) = dom.get("axes").and_then(Value::as_array) {
            for ax in axes {
                if let Some(pname) = ax.get("name").and_then(Value::as_str) {
                    let lo = parse_optional_bound(
                        ax.get("min"),
                        f64::NEG_INFINITY,
                        &format!("import_model_from_hs3_json: domain axis '{pname}'.min"),
                    )?;
                    let hi = parse_optional_bound(
                        ax.get("max"),
                        f64::INFINITY,
                        &format!("import_model_from_hs3_json: domain axis '{pname}'.max"),
                    )?;
                    let pair = validate_bound_pair(
                        lo,
                        hi,
                        &format!("import_model_from_hs3_json: domain axis '{pname}'"),
                    )?;
                    domain_bounds.insert(pname.to_string(), pair);
                }
            }
        }
    }
    Ok(domain_bounds)
}

fn parse_hs3_parameter_points(
    param_points_arr: &[Value],
    data_arr: &[Value],
    analyses_arr: &[Value],
) -> Result<Hs3ParamPointsParsed, String> {
    let init_point_name = analyses_arr
        .first()
        .and_then(|a| a.get("init"))
        .and_then(Value::as_str)
        .unwrap_or("default_values");
    let mut init_values: HashMap<String, f64> = HashMap::new();
    let mut const_names: HashSet<String> = HashSet::new();
    let mut gobs_values: HashMap<String, f64> = HashMap::new();
    let mut gobs_bounds_map: HashMap<String, (f64, f64)> = HashMap::new();
    let mut aux_pp_values: HashMap<String, f64> = HashMap::new();
    let mut gobs_entry_names: HashSet<String> = HashSet::new();
    let mut default_param_order: Vec<String> = Vec::new();

    for pp in param_points_arr {
        let pp_name = pp.get("name").and_then(Value::as_str).unwrap_or("");
        let params = pp
            .get("parameters")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if pp_name == init_point_name || pp_name == "default_values" {
            for p in params {
                if let Some(pname) = p.get("name").and_then(Value::as_str) {
                    if let Some(v) = p.get("value").and_then(Value::as_f64) {
                        init_values.insert(pname.to_string(), v);
                        aux_pp_values.insert(pname.to_string(), v);
                    }
                    if p.get("const").and_then(Value::as_bool).unwrap_or(false) {
                        const_names.insert(pname.to_string());
                    }
                    if !default_param_order.iter().any(|x| x == pname) {
                        default_param_order.push(pname.to_string());
                    }
                }
            }
        } else if pp_name == "global_observables" {
            for p in params {
                if let Some(raw_name) = p.get("name").and_then(Value::as_str) {
                    gobs_entry_names.insert(raw_name.to_string());
                    if let Some(v) = p.get("value").and_then(Value::as_f64) {
                        aux_pp_values.insert(raw_name.to_string(), v);
                    }
                }
                let pname = p.get("parameter").and_then(Value::as_str).or_else(|| {
                    p.get("name")
                        .and_then(Value::as_str)
                        .and_then(|s| s.strip_suffix("_obs"))
                });
                if let Some(pname) = pname {
                    if let Some(v) = p.get("value").and_then(Value::as_f64) {
                        gobs_values.insert(pname.to_string(), v);
                    }
                    if let Some(b_arr) = p.get("bounds").and_then(Value::as_array) {
                        let lo = parse_optional_bound(
                            b_arr.first(),
                            f64::NEG_INFINITY,
                            &format!(
                                "import_model_from_hs3_json: global_observables '{pname}'.bounds[0]"
                            ),
                        )?;
                        let hi = parse_optional_bound(
                            b_arr.get(1),
                            f64::INFINITY,
                            &format!(
                                "import_model_from_hs3_json: global_observables '{pname}'.bounds[1]"
                            ),
                        )?;
                        let pair = validate_bound_pair(
                            lo,
                            hi,
                            &format!("import_model_from_hs3_json: global_observables '{pname}'"),
                        )?;
                        gobs_bounds_map.insert(pname.to_string(), pair);
                    }
                }
            }
        }
    }

    for d in data_arr {
        if d.get("type").and_then(Value::as_str) == Some("point") {
            if let (Some(dname), Some(val)) = (
                d.get("name").and_then(Value::as_str),
                d.get("value").and_then(Value::as_f64),
            ) {
                aux_pp_values.entry(dname.to_string()).or_insert(val);
                if let Some(pname) = dname.strip_suffix("_obs") {
                    gobs_values.entry(pname.to_string()).or_insert(val);
                }
            }
        }
    }

    Ok(Hs3ParamPointsParsed {
        init_values,
        const_names,
        gobs_values,
        gobs_bounds_map,
        aux_pp_values,
        gobs_entry_names,
        default_param_order,
    })
}

fn import_histfactory_channel_bins(
    channel_dists: &[(&Value, Option<&Value>)],
    combine_meta: Option<&Map<String, Value>>,
) -> Result<Hs3BinsLayout, String> {
    let mut bins: Vec<String> = Vec::new();
    let mut channel_of: Vec<String> = Vec::new();
    let mut n_obs: Vec<f64> = Vec::new();
    let mut channel_mask: Vec<bool> = Vec::new();
    let mut bb: Vec<bool> = Vec::new();
    let mut bb_names: Vec<String> = Vec::new();
    let mut bb_gobs: Vec<f64> = Vec::new();
    let mut bb_initial: Vec<f64> = Vec::new();
    let mut bb_bounds: Vec<Option<(f64, f64)>> = Vec::new();
    let mut bb_frozen: Vec<Option<f64>> = Vec::new();

    let mut meta_by_ch: HashMap<String, Vec<&Value>> = HashMap::new();
    if let Some(cm) = combine_meta {
        if let Some(bm) = cm.get("bin_meta").and_then(Value::as_array) {
            for entry in bm {
                if let Some(ch) = entry.get("channel").and_then(Value::as_str) {
                    meta_by_ch.entry(ch.to_string()).or_default().push(entry);
                }
            }
        }
    }

    let mut ch_bin_indices: Vec<(String, Vec<usize>)> = Vec::with_capacity(channel_dists.len());
    for (dist, opt_dat) in channel_dists {
        let dname = dist.get("name").and_then(Value::as_str).unwrap_or("ch");
        let ch_name = dist
            .get("channel")
            .and_then(Value::as_str)
            .unwrap_or_else(|| dname.strip_prefix("model_").unwrap_or(dname))
            .to_string();

        let obs_vec = if let Some(dat) = opt_dat {
            if let Some(c) = dat.get("contents") {
                Some(parse_f64_vec(c, &format!("data[{ch_name}].contents"))?)
            } else {
                None
            }
        } else {
            None
        };
        let nb = if let Some(ref ov) = obs_vec {
            ov.len()
        } else if let Some(ax0) = dist
            .get("axes")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
        {
            ax0.get("nbins")
                .and_then(Value::as_u64)
                .map(|n| n as usize)
                .or_else(|| {
                    ax0.get("edges")
                        .and_then(Value::as_array)
                        .map(|e| e.len().saturating_sub(1))
                })
                .unwrap_or(1)
        } else {
            dist.get("samples")
                .and_then(Value::as_array)
                .and_then(|s| s.first())
                .and_then(|s| s.get("data"))
                .and_then(|d| d.get("contents"))
                .and_then(Value::as_array)
                .map(Vec::len)
                .unwrap_or(1)
        };
        if nb == 0 {
            return Err(format!(
                "import_model_from_hs3_json: channel '{ch_name}' has 0 bins"
            ));
        }
        let obs_vals = obs_vec.ok_or_else(|| {
            format!(
                "import_model_from_hs3_json: channel '{ch_name}' is missing observed binned data 'contents'"
            )
        })?;
        if obs_vals.len() != nb {
            return Err(format!(
                "import_model_from_hs3_json: channel '{ch_name}' observation length {} != {nb}",
                obs_vals.len()
            ));
        }

        let ch_meta = meta_by_ch.get(&ch_name);
        let mut this_ch_bins = Vec::with_capacity(nb);
        for (loc, &obs_v) in obs_vals.iter().enumerate() {
            let b_idx = bins.len();
            this_ch_bins.push(b_idx);
            let bm = ch_meta.and_then(|v| v.get(loc)).copied();
            let bname = bm
                .and_then(|m| m.get("bin").and_then(Value::as_str))
                .map(ToString::to_string)
                .unwrap_or_else(|| {
                    if nb == 1 {
                        ch_name.clone()
                    } else {
                        format!("{ch_name}__b{}", loc + 1)
                    }
                });
            let masked = bm
                .and_then(|m| m.get("masked").and_then(Value::as_bool))
                .unwrap_or(false);
            let is_bb = bm
                .and_then(|m| m.get("bb").and_then(Value::as_bool))
                .unwrap_or(false);
            let bb_name = bm
                .and_then(|m| m.get("bb_name").and_then(Value::as_str))
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("prop_bin{ch_name}_bin{loc}"));
            let bgobs = bm
                .and_then(|m| m.get("bb_gobs").and_then(Value::as_f64))
                .unwrap_or(0.0);
            let binit = bm
                .and_then(|m| m.get("bb_initial").and_then(Value::as_f64))
                .unwrap_or(0.0);
            let bbounds = match bm
                .and_then(|m| m.get("bb_bounds"))
                .and_then(Value::as_array)
            {
                Some(arr) => {
                    let lo = parse_optional_bound(
                        arr.first(),
                        f64::NEG_INFINITY,
                        &format!("import_model_from_hs3_json: bin '{bname}'.bb_bounds[0]"),
                    )?;
                    let hi = parse_optional_bound(
                        arr.get(1),
                        f64::INFINITY,
                        &format!("import_model_from_hs3_json: bin '{bname}'.bb_bounds[1]"),
                    )?;
                    Some(validate_bound_pair(
                        lo,
                        hi,
                        &format!("import_model_from_hs3_json: bin '{bname}'.bb_bounds"),
                    )?)
                }
                None => None,
            };
            let bfrozen = bm.and_then(|m| m.get("bb_frozen").and_then(Value::as_f64));

            bins.push(bname);
            channel_of.push(ch_name.clone());
            n_obs.push(obs_v);
            channel_mask.push(masked);
            bb.push(is_bb);
            bb_names.push(bb_name);
            bb_gobs.push(bgobs);
            bb_initial.push(binit);
            bb_bounds.push(bbounds);
            bb_frozen.push(bfrozen);
        }
        ch_bin_indices.push((ch_name, this_ch_bins));
    }

    Ok(Hs3BinsLayout {
        bins,
        channel_of,
        n_obs,
        channel_mask,
        bb,
        bb_names,
        bb_gobs,
        bb_initial,
        bb_bounds,
        bb_frozen,
        ch_bin_indices,
    })
}

fn parse_histfactory_samples<'a>(
    channel_dists: &[(&'a Value, Option<&'a Value>)],
    ch_bin_indices: &[(String, Vec<usize>)],
    merge_zero_nominal_twins: bool,
) -> Result<Vec<SampleParsed<'a>>, String> {
    let mut parsed_samples: Vec<SampleParsed<'a>> = Vec::new();
    for (ch_idx, (dist, _)) in channel_dists.iter().enumerate() {
        let nb = ch_bin_indices[ch_idx].1.len();
        let samples = dist
            .get("samples")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                format!(
                    "import_model_from_hs3_json: channel '{}' missing 'samples' array",
                    ch_bin_indices[ch_idx].0
                )
            })?;
        let mut ch_samples: Vec<SampleParsed<'a>> = Vec::with_capacity(samples.len());
        for s in samples {
            let proc_name = s
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| "import_model_from_hs3_json: sample missing 'name'".to_string())?
                .to_string();
            let sdata = s.get("data").ok_or_else(|| {
                format!("import_model_from_hs3_json: sample '{proc_name}' missing 'data'")
            })?;
            let contents = parse_f64_vec(
                sdata.get("contents").ok_or_else(|| {
                    format!(
                        "import_model_from_hs3_json: sample '{proc_name}' missing 'data.contents'"
                    )
                })?,
                &format!("sample[{proc_name}].contents"),
            )?;
            if contents.len() != nb {
                return Err(format!(
                    "import_model_from_hs3_json: sample '{proc_name}' has {} bins, expected {nb}",
                    contents.len()
                ));
            }
            let errors = match sdata.get("errors") {
                Some(ev) => parse_f64_vec(ev, &format!("sample[{proc_name}].errors"))?,
                None => vec![0.0; nb],
            };
            let cs = s.get("combine_sample").and_then(Value::as_object);
            let present: Vec<bool> = cs
                .and_then(|m| m.get("present").and_then(Value::as_array))
                .map(|arr| {
                    arr.iter()
                        .map(|v| v.as_bool().unwrap_or(true))
                        .collect::<Vec<_>>()
                })
                .filter(|v| v.len() == nb)
                .unwrap_or_else(|| vec![true; nb]);
            let raw_rates = cs
                .and_then(|m| m.get("raw_rates"))
                .and_then(|v| parse_f64_vec(v, "combine_sample.raw_rates").ok());
            let rel_err = cs
                .and_then(|m| m.get("rel_err"))
                .and_then(|v| parse_f64_vec(v, "combine_sample.rel_err").ok());
            let is_signal = cs
                .and_then(|m| m.get("is_signal").and_then(Value::as_array))
                .map(|arr| {
                    arr.iter()
                        .map(|v| v.as_bool().unwrap_or(false))
                        .collect::<Vec<_>>()
                });
            let template_meta = cs.and_then(|m| m.get("template")).filter(|v| !v.is_null());
            let modifiers: Vec<Value> = s
                .get("modifiers")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            ch_samples.push(SampleParsed {
                ch_idx,
                proc_name,
                contents,
                errors,
                raw_rates,
                rel_err,
                is_signal,
                present,
                template_meta,
                modifiers,
            });
        }

        // Normative-only fallback: merge zero-nominal `{base}__shape` twin samples back into
        // `{base}` so `Template` morphing preserves exact negative deltas without hitting
        // `Template`'s 1e-9 positive floor on zero-nominal standalone templates.
        if merge_zero_nominal_twins {
            let mut merged_indices: HashSet<usize> = HashSet::new();
            for ti in 0..ch_samples.len() {
                let Some(base_name) = ch_samples[ti].proc_name.strip_suffix("__shape") else {
                    continue;
                };
                let is_zero_nom = ch_samples[ti].contents.iter().all(|&v| v == 0.0)
                    && ch_samples[ti].errors.iter().all(|&v| v == 0.0);
                let has_histosys = ch_samples[ti]
                    .modifiers
                    .iter()
                    .any(|m| m.get("type").and_then(Value::as_str) == Some("histosys"));
                if !is_zero_nom || !has_histosys {
                    continue;
                }
                let base_name = base_name.to_string();
                let base_idx = ch_samples.iter().position(|b| {
                    b.proc_name == base_name
                        && !b
                            .modifiers
                            .iter()
                            .any(|m| m.get("type").and_then(Value::as_str) == Some("histosys"))
                });
                let Some(bi) = base_idx else {
                    continue;
                };
                let base_contents = ch_samples[bi].contents.clone();
                let mut shifted_mods: Vec<Value> = Vec::new();
                for m in &ch_samples[ti].modifiers {
                    if m.get("type").and_then(Value::as_str) == Some("histosys") {
                        let mut shifted = m.clone();
                        if let Some(dobj) = shifted.get_mut("data").and_then(Value::as_object_mut) {
                            for side in ["hi", "lo"] {
                                if let Some(arr) = dobj
                                    .get_mut(side)
                                    .and_then(|s| s.get_mut("contents"))
                                    .and_then(Value::as_array_mut)
                                {
                                    for (loc, item) in arr.iter_mut().enumerate() {
                                        if let Some(dv) = item.as_f64() {
                                            let nom =
                                                base_contents.get(loc).copied().unwrap_or(0.0);
                                            *item = json!(nom + dv);
                                        }
                                    }
                                }
                            }
                        }
                        shifted_mods.push(shifted);
                    }
                }
                ch_samples[bi].modifiers.extend(shifted_mods);
                merged_indices.insert(ti);
            }
            for (idx, sp) in ch_samples.into_iter().enumerate() {
                if !merged_indices.contains(&idx) {
                    parsed_samples.push(sp);
                }
            }
        } else {
            parsed_samples.extend(ch_samples);
        }
    }
    Ok(parsed_samples)
}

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

/// Collect candidate variable identifiers referenced by a single HS3 `functions` entry (excluding
/// other function names and known math calls) so normative parameter discovery recognizes every
/// parameter used only inside functions (even without an explicit `"parameters"` array).
fn collect_function_referenced_names(
    f: &Value,
    func_by_name: &HashMap<String, &Value>,
    out: &mut Vec<String>,
) {
    let mut push_var = |s: &str| {
        if !s.is_empty()
            && !func_by_name.contains_key(s)
            && !matches!(s, "pi" | "e" | "inf" | "nan")
            && !out.iter().any(|x| x == s)
        {
            out.push(s.to_string());
        }
    };
    if let Some(params) = f.get("parameters").and_then(Value::as_array) {
        for p in params {
            if let Some(s) = p.as_str() {
                push_var(s);
            }
        }
    }
    if let Some(expr_raw) = f
        .get("expression")
        .or_else(|| f.get("formula"))
        .and_then(Value::as_str)
    {
        let _ = visit_expr_idents(expr_raw, |ident, is_call, _| {
            if !is_call {
                push_var(ident);
            }
        });
    }
    for key in [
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
    ] {
        if let Some(arr) = f.get(key).and_then(Value::as_array) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    push_var(s);
                }
            }
        }
    }
    for key in ["sym_log_kappas", "asym_log_kappas"] {
        if let Some(arr) = f.get(key).and_then(Value::as_array) {
            for item in arr {
                if let Some(s) = item
                    .as_array()
                    .and_then(|a| a.first())
                    .and_then(Value::as_str)
                {
                    push_var(s);
                }
            }
        }
    }
    for key in [
        "nom",
        "kappaLow",
        "kappaHigh",
        "kappa_low",
        "kappa_high",
        "theta",
    ] {
        if let Some(s) = f.get(key).and_then(Value::as_str) {
            push_var(s);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[deny(clippy::wildcard_enum_match_arm)]
fn discover_hs3_parameters(
    combine_meta: Option<&Map<String, Value>>,
    parsed_samples: &[SampleParsed<'_>],
    distributions: &[Value],
    functions_arr: &[Value],
    func_by_name: &HashMap<String, &Value>,
    poi_names: &[String],
    pp: &Hs3ParamPointsParsed,
) -> Result<Hs3DiscoveredParams, String> {
    let mut lnn_names: Vec<String> = Vec::new();
    let mut rp_names: Vec<String> = Vec::new();
    let mut extra_names: Vec<String> = Vec::new();

    if let Some(cm) = combine_meta {
        if let Some(arr) = cm.get("lnn_names").and_then(Value::as_array) {
            for v in arr {
                if let Some(s) = v.as_str() {
                    lnn_names.push(s.to_string());
                }
            }
        }
        if let Some(arr) = cm.get("rp_names").and_then(Value::as_array) {
            for v in arr {
                if let Some(s) = v.as_str() {
                    rp_names.push(s.to_string());
                }
            }
        }
        if let Some(arr) = cm.get("param_names").and_then(Value::as_array) {
            for v in arr {
                if let Some(s) = v.as_str() {
                    let s = s.to_string();
                    if !lnn_names.contains(&s)
                        && !rp_names.contains(&s)
                        && !extra_names.contains(&s)
                    {
                        extra_names.push(s);
                    }
                }
            }
        }
    }

    let mut lnn_flat_names: HashSet<String> = HashSet::new();
    let mut staterror_gamma_names: HashSet<String> = HashSet::new();
    for sp in parsed_samples {
        let nb = sp.contents.len();
        for m in &sp.modifiers {
            let raw_mtype = m.get("type").and_then(Value::as_str).unwrap_or("");
            let mname = m
                .get("parameter")
                .and_then(Value::as_str)
                .or_else(|| m.get("name").and_then(Value::as_str))
                .unwrap_or("");
            let kind = Hs3ModifierKind::parse(raw_mtype, mname, &sp.proc_name)?;
            match kind {
                Hs3ModifierKind::NormSys | Hs3ModifierKind::HistoSys => {
                    if !mname.is_empty() && !lnn_names.iter().any(|x| x == mname) {
                        lnn_names.push(mname.to_string());
                    }
                    if m.get("constraint").and_then(Value::as_str) == Some("Uniform") {
                        lnn_flat_names.insert(mname.to_string());
                    }
                }
                Hs3ModifierKind::NormFactor => {
                    let role = m.get("combine_role").and_then(Value::as_str).unwrap_or("");
                    if role == "formula"
                        || role == "yield_scale_expr"
                        || func_by_name.contains_key(mname)
                    {
                        continue;
                    }
                    if !mname.is_empty()
                        && mname != PORTABLE_UNIT_CONST_NAME
                        && !lnn_names.iter().any(|x| x == mname)
                        && !rp_names.iter().any(|x| x == mname)
                        && !extra_names.iter().any(|x| x == mname)
                    {
                        if role == "yield_scale_param" || poi_names.iter().any(|x| x == mname) {
                            extra_names.push(mname.to_string());
                        } else {
                            rp_names.push(mname.to_string());
                        }
                    }
                }
                Hs3ModifierKind::ShapeFactor => {
                    if let Some(parr) = m.get("parameters").and_then(Value::as_array) {
                        for item in parr {
                            if let Some(pname) = item.as_str() {
                                if pname.is_empty()
                                    || pname == PORTABLE_UNIT_CONST_NAME
                                    || func_by_name.contains_key(pname)
                                {
                                    continue;
                                }
                                if !lnn_names.iter().any(|x| x == pname)
                                    && !rp_names.iter().any(|x| x == pname)
                                    && !extra_names.iter().any(|x| x == pname)
                                {
                                    if poi_names.iter().any(|x| x == pname) {
                                        extra_names.push(pname.to_string());
                                    } else {
                                        rp_names.push(pname.to_string());
                                    }
                                }
                            }
                        }
                    } else {
                        for loc in 0..nb {
                            let pname = format!("{mname}_bin{loc}");
                            if !lnn_names.contains(&pname)
                                && !rp_names.contains(&pname)
                                && !extra_names.contains(&pname)
                            {
                                rp_names.push(pname);
                            }
                        }
                    }
                }
                Hs3ModifierKind::ShapeSys => {
                    if m.get("combine_gmn").is_some() {
                        if !mname.is_empty()
                            && !lnn_names.iter().any(|x| x == mname)
                            && !rp_names.iter().any(|x| x == mname)
                        {
                            rp_names.push(mname.to_string());
                        }
                    } else if m.get("combine_cell_stat").is_some() {
                        if !mname.is_empty()
                            && !lnn_names.iter().any(|x| x == mname)
                            && !rp_names.iter().any(|x| x == mname)
                            && !extra_names.iter().any(|x| x == mname)
                        {
                            extra_names.push(mname.to_string());
                        }
                    } else if let Some(vals) = m
                        .get("data")
                        .and_then(|d| d.get("vals"))
                        .and_then(|v| parse_f64_vec(v, "shapesys.vals").ok())
                    {
                        for (loc, &dv) in vals.iter().enumerate() {
                            if dv > 0.0 && sp.contents[loc] > 0.0 {
                                let pname = format!("{mname}_bin{loc}");
                                if !lnn_names.contains(&pname)
                                    && !rp_names.contains(&pname)
                                    && !extra_names.contains(&pname)
                                {
                                    extra_names.push(pname);
                                }
                            }
                        }
                    }
                }
                Hs3ModifierKind::Lumi => {
                    if !mname.is_empty()
                        && !lnn_names.iter().any(|x| x == mname)
                        && !rp_names.iter().any(|x| x == mname)
                        && !extra_names.iter().any(|x| x == mname)
                    {
                        rp_names.push(mname.to_string());
                    }
                }
                Hs3ModifierKind::StatError => {
                    if m.get("combine_cell_stat").is_some()
                        && !mname.is_empty()
                        && !lnn_names.iter().any(|x| x == mname)
                        && !rp_names.iter().any(|x| x == mname)
                        && !extra_names.iter().any(|x| x == mname)
                    {
                        extra_names.push(mname.to_string());
                    } else if let Some(parr) = m.get("parameters").and_then(Value::as_array) {
                        for p in parr {
                            if let Some(gs) = p.as_str() {
                                staterror_gamma_names.insert(gs.to_string());
                            }
                        }
                    }
                }
            }
        }
    }

    for pname in poi_names {
        if !lnn_names.contains(pname) && !rp_names.contains(pname) && !extra_names.contains(pname) {
            extra_names.push(pname.clone());
        }
    }
    let mut fn_ref_names: Vec<String> = Vec::new();
    for f in functions_arr {
        collect_function_referenced_names(f, func_by_name, &mut fn_ref_names);
    }
    for s in fn_ref_names {
        if s == PORTABLE_UNIT_CONST_NAME || staterror_gamma_names.contains(&s) {
            continue;
        }
        if !lnn_names.contains(&s) && !rp_names.contains(&s) && !extra_names.contains(&s) {
            extra_names.push(s);
        }
    }

    // Identify auxiliary observable names declared in `parameter_points` for ROOT/HS3 auxiliary
    // distributions so they are NOT imported as phantom model parameters (`PHYS-02`).
    let active_model_names: HashSet<String> = lnn_names
        .iter()
        .chain(&rp_names)
        .chain(&extra_names)
        .cloned()
        .collect();
    let mut aux_obs_names: HashSet<String> = HashSet::new();
    for gname in &pp.gobs_entry_names {
        if !active_model_names.contains(gname) {
            aux_obs_names.insert(gname.clone());
        }
    }
    for d in distributions {
        let dtype = d.get("type").and_then(Value::as_str).unwrap_or("");
        match classify_binned_dist_role(dtype) {
            Hs3BinnedDistRole::GaussianConstraint
            | Hs3BinnedDistRole::BifurGaussConstraint
            | Hs3BinnedDistRole::PoissonConstraint
            | Hs3BinnedDistRole::LogNormalConstraint => {
                let x_s = d.get("x").and_then(Value::as_str);
                let m_s = d
                    .get("mean")
                    .or_else(|| d.get("mu"))
                    .or_else(|| d.get("m0"))
                    .and_then(Value::as_str);
                if let (Some(xs), Some(ms)) = (x_s, m_s) {
                    if func_by_name.contains_key(xs) || func_by_name.contains_key(ms) {
                        continue;
                    }
                    let aux_side = if active_model_names.contains(xs)
                        && !active_model_names.contains(ms)
                    {
                        ms
                    } else if (active_model_names.contains(ms) && !active_model_names.contains(xs))
                        || (pp.const_names.contains(xs) && !pp.const_names.contains(ms))
                    {
                        xs
                    } else if pp.const_names.contains(ms) && !pp.const_names.contains(xs) {
                        ms
                    } else if xs.ends_with("_obs")
                        || xs.starts_with("nom_")
                        || xs.starts_with("nominal")
                        || pp.gobs_entry_names.contains(xs)
                    {
                        xs
                    } else if ms.ends_with("_obs")
                        || ms.starts_with("nom_")
                        || ms.starts_with("nominal")
                        || pp.gobs_entry_names.contains(ms)
                    {
                        ms
                    } else {
                        xs
                    };
                    if !active_model_names.contains(aux_side) {
                        aux_obs_names.insert(aux_side.to_string());
                    }
                }
            }
            Hs3BinnedDistRole::GenericConstraint => {
                if let Some(expr_raw) = d.get("expression").and_then(Value::as_str) {
                    if let Some((_, obs_name, _, _)) = parse_bifur_generic_dist_expr(expr_raw) {
                        if !active_model_names.contains(&obs_name) {
                            aux_obs_names.insert(obs_name);
                        }
                    }
                }
            }
            Hs3BinnedDistRole::HistFactoryChannel | Hs3BinnedDistRole::Unsupported => {}
        }
    }

    for pname in &pp.default_param_order {
        if aux_obs_names.contains(pname)
            || staterror_gamma_names.contains(pname)
            || (pname == PORTABLE_UNIT_CONST_NAME && pp.const_names.contains(pname))
        {
            continue;
        }
        if !lnn_names.contains(pname) && !rp_names.contains(pname) && !extra_names.contains(pname) {
            extra_names.push(pname.clone());
        }
    }

    if poi_names.is_empty() {
        return Err(
            "import_model_from_hs3_json: no 'parameters_of_interest' declared in 'analyses'".into(),
        );
    }

    let n_lnn = lnn_names.len();
    let n_rp = rp_names.len();
    let mut names: Vec<String> = Vec::with_capacity(n_lnn + n_rp + extra_names.len());
    names.extend(lnn_names.iter().cloned());
    names.extend(rp_names.iter().cloned());
    names.extend(extra_names.iter().cloned());
    let param_index: HashMap<String, usize> = names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.clone(), i))
        .collect();

    Ok(Hs3DiscoveredParams {
        lnn_names,
        rp_names,
        names,
        n_lnn,
        n_rp,
        param_index,
        lnn_flat_names,
    })
}

fn resolve_aux_constraint_pair(
    d: &Value,
    param_index: &HashMap<String, usize>,
    pp: &Hs3ParamPointsParsed,
) -> Option<(String, Option<f64>)> {
    let x_val = d.get("x");
    let m_val = d.get("mean").or_else(|| d.get("mu"));
    match (x_val, m_val) {
        (Some(Value::String(xs)), Some(Value::String(ms))) => {
            let x_in = param_index.contains_key(xs.as_str());
            let m_in = param_index.contains_key(ms.as_str());
            let (p_side, aux_side) = if x_in && !m_in {
                (xs.as_str(), ms.as_str())
            } else if m_in && !x_in {
                (ms.as_str(), xs.as_str())
            } else if x_in && m_in {
                if pp.const_names.contains(xs.as_str()) && !pp.const_names.contains(ms.as_str()) {
                    (ms.as_str(), xs.as_str())
                } else if pp.const_names.contains(ms.as_str())
                    && !pp.const_names.contains(xs.as_str())
                {
                    (xs.as_str(), ms.as_str())
                } else {
                    (ms.as_str(), xs.as_str())
                }
            } else {
                return None;
            };
            let aux_center = pp
                .aux_pp_values
                .get(aux_side)
                .copied()
                .or_else(|| pp.gobs_values.get(p_side).copied());
            Some((p_side.to_string(), aux_center))
        }
        (Some(Value::String(xs)), Some(Value::Number(mn))) => {
            if param_index.contains_key(xs.as_str()) {
                Some((xs.clone(), mn.as_f64()))
            } else {
                None
            }
        }
        (Some(Value::Number(xn)), Some(Value::String(ms))) => {
            if param_index.contains_key(ms.as_str()) {
                Some((ms.clone(), xn.as_f64()))
            } else {
                None
            }
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
#[deny(clippy::wildcard_enum_match_arm)]
fn import_hs3_constraint(
    d: &Value,
    func_by_name: &HashMap<String, &Value>,
    disc: &Hs3DiscoveredParams,
    pp: &Hs3ParamPointsParsed,
    initial: &[f64],
    gobs: &mut [f64],
    out: &mut Hs3ConstraintsParsed,
) -> Result<(), String> {
    let dtype = d.get("type").and_then(Value::as_str).unwrap_or("");
    let dname = d.get("name").and_then(Value::as_str).unwrap_or("<unnamed>");

    match classify_binned_dist_role(dtype) {
        Hs3BinnedDistRole::HistFactoryChannel => Ok(()),
        role @ (Hs3BinnedDistRole::GaussianConstraint | Hs3BinnedDistRole::BifurGaussConstraint) => {
            let is_bifur = role == Hs3BinnedDistRole::BifurGaussConstraint;
            let fn_side = d
                .get("mean")
                .or_else(|| d.get("mu"))
                .and_then(Value::as_str)
                .filter(|s| func_by_name.contains_key(*s))
                .or_else(|| {
                    d.get("x")
                        .and_then(Value::as_str)
                        .filter(|s| func_by_name.contains_key(*s))
                });
            if let Some(fn_key) = fn_side {
                let fval = func_by_name[fn_key];
                let sigma = d.get("sigma").and_then(Value::as_f64).unwrap_or(1.0);
                let expr_raw = fval
                    .get("expression")
                    .or_else(|| fval.get("formula"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        format!(
                            "import_model_from_hs3_json: formula constraint function '{fn_key}' missing 'expression'"
                        )
                    })?;
                let pnames: Vec<String> = match fval.get("parameters").and_then(Value::as_array) {
                    Some(arr) => arr
                        .iter()
                        .filter_map(|v| v.as_str().map(ToString::to_string))
                        .collect(),
                    None => infer_expression_params(expr_raw, &disc.param_index),
                };
                let rewritten = rewrite_named_to_positional(expr_raw, &pnames);
                let expr = crate::formula::parse(&rewritten).map_err(|e| {
                    format!("import_model_from_hs3_json: formula constraint '{fn_key}': {e}")
                })?;
                let mut args = Vec::with_capacity(pnames.len());
                for pn in &pnames {
                    let idx = *disc.param_index.get(pn).ok_or_else(|| {
                        format!(
                            "import_model_from_hs3_json: formula constraint unknown param '{pn}'"
                        )
                    })?;
                    args.push(idx);
                }
                let fc_name = d
                    .get("combine_formula_constraint_name")
                    .and_then(Value::as_str)
                    .or_else(|| d.get("name").and_then(Value::as_str))
                    .unwrap_or(fn_key)
                    .to_string();
                out.formula_constraints.push(FormulaConstraint {
                    name: fc_name,
                    expr,
                    args,
                    sigma,
                });
            } else if let Some((param_name, aux_center)) =
                resolve_aux_constraint_pair(d, &disc.param_index, pp)
            {
                let idx = disc.param_index[&param_name];
                let resolve_num = |v: Option<&Value>| -> Option<f64> {
                    match v? {
                        Value::Number(n) => n.as_f64(),
                        Value::String(s) => pp.aux_pp_values.get(s).copied(),
                        Value::Null | Value::Bool(_) | Value::Array(_) | Value::Object(_) => None,
                    }
                };
                let (sd, su) = if is_bifur {
                    let sd = resolve_num(
                        d.get("sigma_down")
                            .or_else(|| d.get("sigma_l"))
                            .or_else(|| d.get("sigma_L"))
                            .or_else(|| d.get("sigmaL")),
                    )
                    .unwrap_or(1.0);
                    let su = resolve_num(
                        d.get("sigma_up")
                            .or_else(|| d.get("sigma_r"))
                            .or_else(|| d.get("sigma_R"))
                            .or_else(|| d.get("sigmaR")),
                    )
                    .unwrap_or(1.0);
                    (sd, su)
                } else {
                    let s = resolve_num(d.get("sigma")).unwrap_or(1.0);
                    (s, s)
                };
                if !(sd.is_finite() && sd > 0.0 && su.is_finite() && su > 0.0) {
                    return Err(format!(
                        "import_model_from_hs3_json: constraint '{dname}' has non-positive sigma ({sd}, {su})"
                    ));
                }
                let nom_mean = d
                    .get("nominal_mean")
                    .and_then(Value::as_f64)
                    .or(aux_center)
                    .unwrap_or_else(|| {
                        if pp.gobs_values.contains_key(&param_name) {
                            gobs[idx]
                        } else if idx < disc.n_lnn {
                            0.0
                        } else {
                            initial[idx]
                        }
                    });
                if !pp.gobs_values.contains_key(&param_name) {
                    gobs[idx] = aux_center.unwrap_or(nom_mean);
                }
                let c = Constraint {
                    index: idx,
                    mean: nom_mean,
                    sigma_down: sd,
                    sigma_up: su,
                };
                match out.constraints.iter_mut().find(|x| x.index == idx) {
                    Some(existing) => *existing = c,
                    None => out.constraints.push(c),
                }
                if d.get("ignored").and_then(Value::as_bool).unwrap_or(false)
                    && !out.ignored_constraints.contains(&idx)
                {
                    out.ignored_constraints.push(idx);
                }
            } else {
                return Err(format!(
                    "import_model_from_hs3_json: auxiliary distribution '{dname}' ({dtype}) does not reference a known model parameter in 'x' or 'mean'"
                ));
            }
            Ok(())
        }
        Hs3BinnedDistRole::PoissonConstraint => {
            if let Some((param_name, aux_center)) =
                resolve_aux_constraint_pair(d, &disc.param_index, pp)
            {
                let idx = disc.param_index[&param_name];
                if !out.poisson.contains(&idx) {
                    out.poisson.push(idx);
                }
                if !pp.gobs_values.contains_key(&param_name) {
                    if let Some(ac) = aux_center {
                        gobs[idx] = ac;
                    }
                }
                if d.get("ignored").and_then(Value::as_bool).unwrap_or(false)
                    && !out.ignored_constraints.contains(&idx)
                {
                    out.ignored_constraints.push(idx);
                }
                Ok(())
            } else {
                Err(format!(
                    "import_model_from_hs3_json: auxiliary distribution '{dname}' ({HS3_DIST_POISSON}) does not reference a known model parameter in 'x' or 'mean'"
                ))
            }
        }
        Hs3BinnedDistRole::LogNormalConstraint => {
            // Support both standard HS3/pyhs3 `lognormal_dist(x, mu, sigma)` and RooFit
            // `roolognormal_dist(x, m0, k)`.
            let x_val = d.get("x");
            let m_val = d.get("mu").or_else(|| d.get("mean")).or_else(|| d.get("m0"));
            let is_roo_param = d.get("m0").is_some() || d.get("k").is_some();
            let resolve_num = |v: Option<&Value>| -> Option<f64> {
                match v? {
                    Value::Number(n) => n.as_f64(),
                    Value::String(s) => pp.aux_pp_values.get(s).copied(),
                    Value::Null | Value::Bool(_) | Value::Array(_) | Value::Object(_) => None,
                }
            };
            let sigma = if is_roo_param {
                let k_val = resolve_num(d.get("k").or_else(|| d.get("sigma"))).ok_or_else(|| {
                    format!(
                        "import_model_from_hs3_json: lognormal constraint '{dname}' missing numeric 'k'/'sigma'"
                    )
                })?;
                if !(k_val.is_finite() && k_val > 0.0 && (k_val - 1.0).abs() > 1e-15) {
                    return Err(format!(
                        "import_model_from_hs3_json: lognormal constraint '{dname}' has invalid k={k_val}"
                    ));
                }
                k_val.ln().abs()
            } else {
                let s = resolve_num(d.get("sigma")).unwrap_or(1.0);
                if !(s.is_finite() && s > 0.0) {
                    return Err(format!(
                        "import_model_from_hs3_json: lognormal constraint '{dname}' has non-positive sigma={s}"
                    ));
                }
                s
            };

            let x_param = x_val
                .and_then(Value::as_str)
                .filter(|s| disc.param_index.contains_key(*s));
            let m_param = m_val
                .and_then(Value::as_str)
                .filter(|s| disc.param_index.contains_key(*s));

            let x_is_const_obs = x_val
                .and_then(Value::as_str)
                .is_some_and(|xs| pp.const_names.contains(xs));
            match (x_param, m_param) {
                // `mu`/`m0` is the model parameter, `x` is the constant auxiliary observable `x_obs > 0`
                (None, Some(pname)) => {
                    let idx = disc.param_index[pname];
                    let x_obs = resolve_num(x_val)
                        .or_else(|| pp.gobs_values.get(pname).copied())
                        .unwrap_or(1.0);
                    if !(x_obs.is_finite() && x_obs > 0.0) {
                        return Err(format!(
                            "import_model_from_hs3_json: lognormal constraint '{dname}' requires positive x_obs, got {x_obs}"
                        ));
                    }
                    let ln_x = x_obs.ln();
                    if is_roo_param {
                        let expr = crate::formula::parse(&format!(
                            "log(@0) - ({})",
                            fmt_portable_f64(ln_x)
                        ))
                        .map_err(|e| {
                            format!("import_model_from_hs3_json: lognormal constraint '{dname}': {e}")
                        })?;
                        out.formula_constraints.push(FormulaConstraint {
                            name: dname.to_string(),
                            expr,
                            args: vec![idx],
                            sigma,
                        });
                    } else {
                        if !pp.gobs_values.contains_key(pname) {
                            gobs[idx] = ln_x;
                        }
                        let c = Constraint {
                            index: idx,
                            mean: ln_x,
                            sigma_down: sigma,
                            sigma_up: sigma,
                        };
                        match out.constraints.iter_mut().find(|x| x.index == idx) {
                            Some(existing) => *existing = c,
                            None => out.constraints.push(c),
                        }
                    }
                    Ok(())
                }
                (Some(_), Some(pname)) if x_is_const_obs => {
                    let idx = disc.param_index[pname];
                    let x_obs = resolve_num(x_val)
                        .or_else(|| pp.gobs_values.get(pname).copied())
                        .unwrap_or(1.0);
                    if !(x_obs.is_finite() && x_obs > 0.0) {
                        return Err(format!(
                            "import_model_from_hs3_json: lognormal constraint '{dname}' requires positive x_obs, got {x_obs}"
                        ));
                    }
                    let ln_x = x_obs.ln();
                    if is_roo_param {
                        let expr = crate::formula::parse(&format!(
                            "log(@0) - ({})",
                            fmt_portable_f64(ln_x)
                        ))
                        .map_err(|e| {
                            format!("import_model_from_hs3_json: lognormal constraint '{dname}': {e}")
                        })?;
                        out.formula_constraints.push(FormulaConstraint {
                            name: dname.to_string(),
                            expr,
                            args: vec![idx],
                            sigma,
                        });
                    } else {
                        if !pp.gobs_values.contains_key(pname) {
                            gobs[idx] = ln_x;
                        }
                        let c = Constraint {
                            index: idx,
                            mean: ln_x,
                            sigma_down: sigma,
                            sigma_up: sigma,
                        };
                        match out.constraints.iter_mut().find(|x| x.index == idx) {
                            Some(existing) => *existing = c,
                            None => out.constraints.push(c),
                        }
                    }
                    Ok(())
                }
                // `x` is the positive model parameter, `mu`/`m0` is the constant log-location
                (Some(pname), _) => {
                    let idx = disc.param_index[pname];
                    let mu_val = resolve_num(m_val)
                        .map(|v| if is_roo_param && v > 0.0 { v.ln() } else { v })
                        .unwrap_or(0.0);
                    let expr = crate::formula::parse(&format!(
                        "log(@0) - ({})",
                        fmt_portable_f64(mu_val)
                    ))
                    .map_err(|e| {
                        format!("import_model_from_hs3_json: lognormal constraint '{dname}': {e}")
                    })?;
                    out.formula_constraints.push(FormulaConstraint {
                        name: dname.to_string(),
                        expr,
                        args: vec![idx],
                        sigma,
                    });
                    Ok(())
                }
                (None, None) => Err(format!(
                    "import_model_from_hs3_json: auxiliary distribution '{dname}' ({dtype}) does not reference a known model parameter in 'x' or 'mu'/'m0'"
                )),
            }
        }
        Hs3BinnedDistRole::GenericConstraint => {
            let expr_raw = d
                .get("expression")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    format!(
                        "import_model_from_hs3_json: generic_dist auxiliary distribution '{dname}' missing 'expression'"
                    )
                })?;
            let Some((param_name, obs_name, sd, su)) = parse_bifur_generic_dist_expr(expr_raw) else {
                return Err(format!(
                    "import_model_from_hs3_json: unsupported generic_dist auxiliary distribution '{dname}' (only bifurcated-Gaussian generic_dist constraints are supported in binned HistFactory models)"
                ));
            };
            let idx = *disc.param_index.get(&param_name).ok_or_else(|| {
                format!(
                    "import_model_from_hs3_json: generic_dist '{dname}' references unknown parameter '{param_name}'"
                )
            })?;
            let aux_center = pp
                .aux_pp_values
                .get(&obs_name)
                .copied()
                .or_else(|| pp.gobs_values.get(&param_name).copied());
            let nom_mean = aux_center.unwrap_or_else(|| {
                if pp.gobs_values.contains_key(&param_name) {
                    gobs[idx]
                } else {
                    initial[idx]
                }
            });
            if !pp.gobs_values.contains_key(&param_name) {
                gobs[idx] = nom_mean;
            }
            let c = Constraint {
                index: idx,
                mean: nom_mean,
                sigma_down: sd,
                sigma_up: su,
            };
            match out.constraints.iter_mut().find(|x| x.index == idx) {
                Some(existing) => *existing = c,
                None => out.constraints.push(c),
            }
            Ok(())
        }
        Hs3BinnedDistRole::Unsupported => Err(format!(
            "import_model_from_hs3_json: unsupported auxiliary distribution '{dname}' of type '{dtype}' \
             (supported: {HS3_DIST_HISTFACTORY}, {HS3_DIST_GAUSSIAN}, {HS3_DIST_BIFURCATED_GAUSSIAN}, {HS3_DIST_POISSON}, {HS3_DIST_LOGNORMAL}, {HS3_DIST_GENERIC})"
        )),
    }
}

fn import_hs3_constraints(
    distributions: &[Value],
    combine_meta: Option<&Map<String, Value>>,
    func_by_name: &HashMap<String, &Value>,
    disc: &Hs3DiscoveredParams,
    pp: &Hs3ParamPointsParsed,
    initial: &[f64],
    gobs: &mut [f64],
) -> Result<Hs3ConstraintsParsed, String> {
    let mut out = Hs3ConstraintsParsed {
        constraints: Vec::new(),
        poisson: Vec::new(),
        formula_constraints: Vec::new(),
        ignored_constraints: Vec::new(),
    };

    if let Some(cm) = combine_meta {
        if let Some(ic_arr) = cm.get("ignored_constraints").and_then(Value::as_array) {
            for v in ic_arr {
                if let Some(s) = v.as_str() {
                    if let Some(&k) = disc.param_index.get(s) {
                        if !out.ignored_constraints.contains(&k) {
                            out.ignored_constraints.push(k);
                        }
                    }
                }
            }
        }
    }

    for d in distributions {
        import_hs3_constraint(d, func_by_name, disc, pp, initial, gobs, &mut out)?;
    }

    // Track constraints per parameter (`PHYS-02`): keep the default N(0,1) constraint for EVERY
    // non-flat normsys/histosys modifier not already covered by an explicit auxiliary distribution.
    for (k, pname) in disc.lnn_names.iter().enumerate() {
        if !disc.lnn_flat_names.contains(pname)
            && !out.constraints.iter().any(|c| c.index == k)
            && !out.poisson.contains(&k)
        {
            out.constraints.push(Constraint {
                index: k,
                mean: 0.0,
                sigma_down: 1.0,
                sigma_up: 1.0,
            });
        }
    }

    Ok(out)
}

/// Substitute already-expanded helper function names inside an expression string with
/// parenthesized definitions, skipping function calls (`ident(...)`) and non-function variables.
fn inline_func_refs_in_expr(expr_text: &str, expanded_funcs: &HashMap<String, String>) -> String {
    if expanded_funcs.is_empty() {
        return expr_text.to_string();
    }
    visit_expr_idents(expr_text, |ident, is_call, out| {
        if !is_call {
            if let Some(body) = expanded_funcs.get(ident) {
                out.push('(');
                out.push_str(body);
                out.push(')');
                return;
            }
        }
        out.push_str(ident);
    })
}

/// If `s` is `exp(<inner>)` where `<inner>` is a top-level sum `t1 + t2 + ...` of >= 2 additive
/// terms (at parenthesis depth 0, ignoring scientific-notation exponents like `1e+5`), return
/// `Some(vec![t1, t2, ...])` so `exp(t1 + t2 + ...)` can be compiled as a product of compact
/// `Formula` factors `[exp(t1), exp(t2), ...]` without ever hitting `MAX_FORMULA_NODES`.
fn split_top_level_exp_sum(s: &str) -> Option<Vec<String>> {
    let trimmed = s.trim();
    let rest = trimmed.strip_prefix("exp(")?;
    let bytes = rest.as_bytes();
    let mut depth = 1i32;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth -= 1;
            if depth == 0 {
                if i + 1 != bytes.len() {
                    return None;
                }
                let inner = &rest[..i];
                let ib = inner.as_bytes();
                let mut terms = Vec::new();
                let mut start = 0usize;
                let mut d = 0i32;
                for (j, &c) in ib.iter().enumerate() {
                    if c == b'(' {
                        d += 1;
                    } else if c == b')' {
                        d -= 1;
                    } else if c == b'+' && d == 0 && j > start {
                        let prev = ib[j - 1];
                        let is_sci = matches!(prev, b'e' | b'E')
                            && j >= 2
                            && (ib[j - 2].is_ascii_digit() || ib[j - 2] == b'.');
                        if !is_sci {
                            terms.push(inner[start..j].trim().to_string());
                            start = j + 1;
                        }
                    }
                }
                terms.push(inner[start..].trim().to_string());
                return (terms.len() >= 2 && terms.iter().all(|t| !t.is_empty())).then_some(terms);
            }
        }
    }
    None
}

fn value_to_hs3_expr_atom(v: &Value, ctx: &str) -> Result<String, String> {
    match v {
        Value::Number(n) => {
            let x = n
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("{ctx}: non-finite number"))?;
            Ok(fmt_portable_f64(x))
        }
        Value::String(s) if !s.trim().is_empty() => Ok(s.trim().to_string()),
        other => Err(format!(
            "{ctx}: expected number or parameter/function name, got {other}"
        )),
    }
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

/// Lower any supported HS3 `v0.2` function JSON node into an expression string (still referencing
/// parameter or upstream function names), returning a hard `Err` on missing required fields or
/// unsupported function types (NEVER silently defaulting to `"1"`!).
fn lower_hs3_function_to_expr(f: &Value) -> Result<(String, String), String> {
    let fn_name = f
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            "import_model_from_hs3_json: function entry missing non-empty 'name'".to_string()
        })?
        .to_string();
    let raw_type = f
        .get("type")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            format!("import_model_from_hs3_json: function '{fn_name}' missing non-empty 'type'")
        })?;
    let ftype_lower = raw_type.to_ascii_lowercase();

    let expr_str = match ftype_lower.as_str() {
        "generic_function" | "formula" => f
            .get("expression")
            .or_else(|| f.get("formula"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                format!(
                    "import_model_from_hs3_json: generic_function '{fn_name}' missing required non-empty 'expression'"
                )
            })?
            .to_string(),
        "constant" | "const" => {
            let val = f
                .get("value")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite())
                .ok_or_else(|| {
                    format!("import_model_from_hs3_json: constant function '{fn_name}' missing finite 'value'")
                })?;
            fmt_portable_f64(val)
        }
        "product" => {
            let factors = f
                .get("factors")
                .or_else(|| f.get("args"))
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    format!("import_model_from_hs3_json: product function '{fn_name}' missing 'factors' array")
                })?;
            if factors.is_empty() {
                "1.0".to_string()
            } else {
                let mut parts = Vec::with_capacity(factors.len());
                for (i, fv) in factors.iter().enumerate() {
                    let atom = value_to_hs3_expr_atom(
                        fv,
                        &format!("import_model_from_hs3_json: product '{fn_name}'.factors[{i}]"),
                    )?;
                    parts.push(format!("({atom})"));
                }
                parts.join(" * ")
            }
        }
        "sum" | "addition" => {
            let summands = f
                .get("summands")
                .or_else(|| f.get("terms"))
                .or_else(|| f.get("args"))
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    format!("import_model_from_hs3_json: sum function '{fn_name}' missing 'summands' array")
                })?;
            if summands.is_empty() {
                "0.0".to_string()
            } else {
                let mut parts = Vec::with_capacity(summands.len());
                for (i, sv) in summands.iter().enumerate() {
                    let atom = value_to_hs3_expr_atom(
                        sv,
                        &format!("import_model_from_hs3_json: sum '{fn_name}'.summands[{i}]"),
                    )?;
                    parts.push(format!("({atom})"));
                }
                parts.join(" + ")
            }
        }
        "interpolation" => {
            let nom = value_to_hs3_expr_atom(
                f.get("nom").ok_or_else(|| {
                    format!("import_model_from_hs3_json: interpolation function '{fn_name}' missing 'nom'")
                })?,
                &format!("import_model_from_hs3_json: interpolation '{fn_name}'.nom"),
            )?;
            let highs = f
                .get("high")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    format!("import_model_from_hs3_json: interpolation function '{fn_name}' missing 'high' array")
                })?;
            let lows = f
                .get("low")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    format!("import_model_from_hs3_json: interpolation function '{fn_name}' missing 'low' array")
                })?;
            let vars = f
                .get("vars")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    format!("import_model_from_hs3_json: interpolation function '{fn_name}' missing 'vars' array")
                })?;
            let codes = f
                .get("interpolationCodes")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    format!("import_model_from_hs3_json: interpolation function '{fn_name}' missing 'interpolationCodes' array")
                })?;
            let n = vars.len();
            if highs.len() != n || lows.len() != n || codes.len() != n {
                return Err(format!(
                    "import_model_from_hs3_json: interpolation function '{fn_name}' array length mismatch (vars={n}, high={}, low={}, codes={})",
                    highs.len(),
                    lows.len(),
                    codes.len()
                ));
            }
            let pos_def = f
                .get("positiveDefinite")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let mut add_terms: Vec<String> = Vec::new();
            let mut mult_terms: Vec<String> = Vec::new();
            for i in 0..n {
                let v = value_to_hs3_expr_atom(
                    &vars[i],
                    &format!("import_model_from_hs3_json: interpolation '{fn_name}'.vars[{i}]"),
                )?;
                let hi = value_to_hs3_expr_atom(
                    &highs[i],
                    &format!("import_model_from_hs3_json: interpolation '{fn_name}'.high[{i}]"),
                )?;
                let lo = value_to_hs3_expr_atom(
                    &lows[i],
                    &format!("import_model_from_hs3_json: interpolation '{fn_name}'.low[{i}]"),
                )?;
                let code_i64: Option<i64> = codes[i].as_i64().or_else(|| match codes[i].as_str() {
                    Some("code0") => Some(0),
                    Some("code1") => Some(1),
                    Some("code2") => Some(2),
                    Some("code4") => Some(4),
                    Some("code4p") => Some(6),
                    _ => None,
                });
                match code_i64 {
                    Some(0) => {
                        // Piecewise linear additive
                        add_terms.push(format!(
                            "(({v} >= 0) ? (({v})*(({hi}) - ({nom}))) : (({v})*(({nom}) - ({lo}))))"
                        ));
                    }
                    Some(1) => {
                        // Piecewise exponential multiplicative
                        mult_terms.push(format!(
                            "(({v} >= 0) ? pow(({hi})/({nom}), {v}) : pow(({lo})/({nom}), -({v})))"
                        ));
                    }
                    Some(2) => {
                        // Quadratic interpolation for |v| < 1, linear outside
                        add_terms.push(format!(
                            "(({v} >= 1) ? (({v})*(({hi}) - ({nom}))) : \
                             (({v} <= -1) ? ((-({v}))*(({lo}) - ({nom}))) : \
                             (0.5*({v})*(({hi}) - ({lo})) + 0.5*({v})*({v})*(({hi}) + ({lo}) - 2.0*({nom})))))"
                        ));
                    }
                    Some(4) => {
                        // Poly6 log-interpolation in |v| < 1, exponential outside (multiplicative)
                        mult_terms.push(format!(
                            "(({v} >= 1) ? pow(({hi})/({nom}), {v}) : \
                             (({v} <= -1) ? pow(({lo})/({nom}), -({v})) : \
                             exp(({v})*(0.5*(log(({hi})/({nom})) - log(({lo})/({nom}))) + \
                             0.0625*({v})*(log(({hi})/({nom})) + log(({lo})/({nom})))*(15 + ({v})*({v})*(3*({v})*({v}) - 10))))))"
                        ));
                    }
                    Some(6) => {
                        // Poly6 linear-extrapolated additive (code4p / code6)
                        add_terms.push(format!(
                            "(({v} >= 1) ? (({v})*(({hi}) - ({nom}))) : \
                             (({v} <= -1) ? ((-({v}))*(({lo}) - ({nom}))) : \
                             (({v})*(0.5*(({hi}) - ({lo})) + 0.0625*({v})*(({hi}) + ({lo}) - 2.0*({nom}))*(15 + ({v})*({v})*(3*({v})*({v}) - 10))))))"
                        ));
                    }
                    _ => {
                        return Err(format!(
                            "import_model_from_hs3_json: interpolation function '{fn_name}' has unsupported interpolation code {}",
                            codes[i]
                        ));
                    }
                }
            }
            let mut acc = format!("({nom})");
            if !add_terms.is_empty() {
                acc = format!("({acc} + {})", add_terms.join(" + "));
            }
            if !mult_terms.is_empty() {
                acc = format!("({acc} * {})", mult_terms.join(" * "));
            }
            if pos_def {
                acc = format!("max({acc}, 0.0)");
            }
            acc
        }
        "cms::process_normalization" | "process_normalization" | "process_norm" => {
            let nominal = f
                .get("nominalValue")
                .or_else(|| f.get("nominal"))
                .and_then(Value::as_f64)
                .unwrap_or(1.0);
            if !nominal.is_finite() {
                return Err(format!(
                    "import_model_from_hs3_json: process_normalization '{fn_name}' has non-finite nominal"
                ));
            }
            let mut exp_terms: Vec<String> = Vec::new();
            if let Some(thetas) = f.get("thetaList").and_then(Value::as_array) {
                let lks = f
                    .get("logKappa")
                    .and_then(Value::as_array)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                if !lks.is_empty() && lks.len() != thetas.len() {
                    return Err(format!(
                        "import_model_from_hs3_json: process_normalization '{fn_name}' thetaList/logKappa length mismatch"
                    ));
                }
                for (i, th_v) in thetas.iter().enumerate() {
                    let th = th_v.as_str().ok_or_else(|| {
                        format!("import_model_from_hs3_json: process_normalization '{fn_name}'.thetaList[{i}] must be a string")
                    })?;
                    let lk = lks.get(i).and_then(Value::as_f64).unwrap_or(0.0);
                    exp_terms.push(format!("(({th})*{})", fmt_portable_f64(lk)));
                }
            }
            if let Some(syms) = f.get("sym_log_kappas").and_then(Value::as_array) {
                for (i, item) in syms.iter().enumerate() {
                    let pair = item.as_array().ok_or_else(|| {
                        format!("import_model_from_hs3_json: process_normalization '{fn_name}'.sym_log_kappas[{i}] must be [param, log_kappa]")
                    })?;
                    let th = pair.first().and_then(Value::as_str).ok_or_else(|| {
                        format!("import_model_from_hs3_json: process_normalization '{fn_name}'.sym_log_kappas[{i}][0] must be string")
                    })?;
                    let lk = pair.get(1).and_then(Value::as_f64).ok_or_else(|| {
                        format!("import_model_from_hs3_json: process_normalization '{fn_name}'.sym_log_kappas[{i}][1] must be number")
                    })?;
                    exp_terms.push(format!("(({th})*{})", fmt_portable_f64(lk)));
                }
            }
            if let Some(athetas) = f.get("asymmThetaList").and_then(Value::as_array) {
                let alks = f
                    .get("logAsymmKappa")
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        format!("import_model_from_hs3_json: process_normalization '{fn_name}' missing 'logAsymmKappa'")
                    })?;
                if alks.len() != athetas.len() {
                    return Err(format!(
                        "import_model_from_hs3_json: process_normalization '{fn_name}' asymmThetaList/logAsymmKappa length mismatch"
                    ));
                }
                for (i, th_v) in athetas.iter().enumerate() {
                    let th = th_v.as_str().ok_or_else(|| {
                        format!("import_model_from_hs3_json: process_normalization '{fn_name}'.asymmThetaList[{i}] must be string")
                    })?;
                    let pair = alks[i].as_array().ok_or_else(|| {
                        format!("import_model_from_hs3_json: process_normalization '{fn_name}'.logAsymmKappa[{i}] must be [log_lo, log_hi]")
                    })?;
                    let llo = pair.first().and_then(Value::as_f64).ok_or_else(|| {
                        format!("import_model_from_hs3_json: process_normalization '{fn_name}'.logAsymmKappa[{i}][0] must be number")
                    })?;
                    let lhi = pair.get(1).and_then(Value::as_f64).ok_or_else(|| {
                        format!("import_model_from_hs3_json: process_normalization '{fn_name}'.logAsymmKappa[{i}][1] must be number")
                    })?;
                    exp_terms.push(build_combine_smoothstep_expr(th, lhi, -llo));
                }
            }
            if let Some(asyms) = f.get("asym_log_kappas").and_then(Value::as_array) {
                for (i, item) in asyms.iter().enumerate() {
                    let trip = item.as_array().ok_or_else(|| {
                        format!("import_model_from_hs3_json: process_normalization '{fn_name}'.asym_log_kappas[{i}] must be [param, log_lo, log_hi]")
                    })?;
                    let th = trip.first().and_then(Value::as_str).ok_or_else(|| {
                        format!("import_model_from_hs3_json: process_normalization '{fn_name}'.asym_log_kappas[{i}][0] must be string")
                    })?;
                    let llo = trip.get(1).and_then(Value::as_f64).ok_or_else(|| {
                        format!("import_model_from_hs3_json: process_normalization '{fn_name}'.asym_log_kappas[{i}][1] must be number")
                    })?;
                    let lhi = trip.get(2).and_then(Value::as_f64).ok_or_else(|| {
                        format!("import_model_from_hs3_json: process_normalization '{fn_name}'.asym_log_kappas[{i}][2] must be number")
                    })?;
                    exp_terms.push(build_combine_smoothstep_expr(th, lhi, -llo));
                }
            }
            let mut factors: Vec<String> = vec![fmt_portable_f64(nominal)];
            if !exp_terms.is_empty() {
                factors.push(format!("exp({})", exp_terms.join(" + ")));
            }
            if let Some(others) = f
                .get("otherFactorList")
                .or_else(|| f.get("other_factors"))
                .and_then(Value::as_array)
            {
                for (i, ov) in others.iter().enumerate() {
                    let atom = value_to_hs3_expr_atom(
                        ov,
                        &format!("import_model_from_hs3_json: process_normalization '{fn_name}'.otherFactorList[{i}]"),
                    )?;
                    factors.push(format!("({atom})"));
                }
            }
            factors.join(" * ")
        }
        "cms::asympow" | "asym_pow" => {
            let klo = value_to_hs3_expr_atom(
                f.get("kappaLow")
                    .or_else(|| f.get("kappa_low"))
                    .ok_or_else(|| {
                        format!("import_model_from_hs3_json: asympow function '{fn_name}' missing 'kappaLow'/'kappa_low'")
                    })?,
                &format!("import_model_from_hs3_json: asympow '{fn_name}'.kappaLow"),
            )?;
            let khi = value_to_hs3_expr_atom(
                f.get("kappaHigh")
                    .or_else(|| f.get("kappa_high"))
                    .ok_or_else(|| {
                        format!("import_model_from_hs3_json: asympow function '{fn_name}' missing 'kappaHigh'/'kappa_high'")
                    })?,
                &format!("import_model_from_hs3_json: asympow '{fn_name}'.kappaHigh"),
            )?;
            let th = value_to_hs3_expr_atom(
                f.get("theta").ok_or_else(|| {
                    format!("import_model_from_hs3_json: asympow function '{fn_name}' missing 'theta'")
                })?,
                &format!("import_model_from_hs3_json: asympow '{fn_name}'.theta"),
            )?;
            format!("((({th}) < 0) ? pow(({klo}), -({th})) : pow(({khi}), ({th})))")
        }
        other => {
            return Err(format!(
                "import_model_from_hs3_json: function '{fn_name}' has unsupported type '{other}' \
                 (supported: generic_function, constant, product, sum, interpolation, \
                 CMS::process_normalization, CMS::asympow)"
            ));
        }
    };

    Ok((fn_name, expr_str))
}

fn compile_hs3_expr_to_ast(
    fn_name: &str,
    expr_text: &str,
    explicit_params: Option<&[String]>,
    param_index: &HashMap<String, usize>,
) -> Result<(Expr, Vec<usize>), String> {
    let pnames: Vec<String> = match explicit_params {
        Some(arr) => arr.to_vec(),
        None => infer_expression_params(expr_text, param_index),
    };
    let rewritten = rewrite_named_to_positional(expr_text, &pnames);
    let expr = crate::formula::parse(&rewritten)
        .map_err(|e| format!("import_model_from_hs3_json: function '{fn_name}': {e}"))?;
    let mut args = Vec::with_capacity(pnames.len());
    for pn in &pnames {
        let idx = *param_index.get(pn).ok_or_else(|| {
            format!("import_model_from_hs3_json: function '{fn_name}' unknown param '{pn}'")
        })?;
        args.push(idx);
    }
    Ok((expr, args))
}

fn import_hs3_generic_functions(
    functions_arr: &[Value],
    param_index: &HashMap<String, usize>,
) -> Result<Hs3FunctionsParsed, String> {
    let mut formulas: Vec<Formula> = Vec::new();
    let mut formula_name_to_indices: HashMap<String, Vec<usize>> = HashMap::new();
    let mut yield_exprs: Vec<YieldExpr> = Vec::new();
    let mut ye_name_to_idx: HashMap<String, usize> = HashMap::new();

    // 1. Validate & lower every function entry (P0 fix: NEVER default missing expression or
    //    unknown type to `"1"`!).
    let mut raw_entries: Vec<(String, String, &Value)> = Vec::with_capacity(functions_arr.len());
    let mut name_to_pos: HashMap<String, usize> = HashMap::with_capacity(functions_arr.len());
    for f in functions_arr {
        if f.get("combine_formula_constraint").is_some() {
            continue;
        }
        let (fn_name, raw_expr) = lower_hs3_function_to_expr(f)?;
        if name_to_pos.contains_key(&fn_name) {
            return Err(format!(
                "import_model_from_hs3_json: duplicate function name '{fn_name}'"
            ));
        }
        name_to_pos.insert(fn_name.clone(), raw_entries.len());
        raw_entries.push((fn_name, raw_expr, f));
    }

    // 2. Topologically order functions so helper references (e.g. clamp2_* -> smooth_* -> lnn_grp_*)
    //    expand cleanly and cycles produce a hard Err.
    let n_fns = raw_entries.len();
    let mut deps: Vec<Vec<usize>> = vec![Vec::new(); n_fns];
    for (i, (_, raw_expr, _)) in raw_entries.iter().enumerate() {
        let _ = visit_expr_idents(raw_expr, |ident, is_call, _| {
            if !is_call {
                if let Some(&dep_idx) = name_to_pos.get(ident) {
                    if !deps[i].contains(&dep_idx) {
                        deps[i].push(dep_idx);
                    }
                }
            }
        });
    }
    let mut state = vec![0u8; n_fns]; // 0 = unvisited, 1 = visiting, 2 = done
    let mut topo: Vec<usize> = Vec::with_capacity(n_fns);
    for start in 0..n_fns {
        if state[start] != 0 {
            continue;
        }
        let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
        state[start] = 1;
        while let Some((u, next_di)) = stack.pop() {
            if next_di < deps[u].len() {
                stack.push((u, next_di + 1));
                let v = deps[u][next_di];
                if state[v] == 1 {
                    return Err(format!(
                        "import_model_from_hs3_json: cyclic function dependency involving '{}'",
                        raw_entries[v].0
                    ));
                }
                if state[v] == 0 {
                    state[v] = 1;
                    stack.push((v, 0));
                }
            } else {
                state[u] = 2;
                topo.push(u);
            }
        }
    }

    // 3. Expand and compile in topological order
    let mut expanded_exprs: HashMap<String, String> = HashMap::with_capacity(n_fns);
    for idx in topo {
        let (ref fn_name, ref raw_expr, f) = raw_entries[idx];
        let explicit_params: Option<Vec<String>> =
            f.get("parameters").and_then(Value::as_array).map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(ToString::to_string))
                    .collect()
            });

        // If `raw_expr` is `exp(t1 + t2 + ...)` referencing helper functions (e.g. our grouped
        // smoothstep `lnN` functions), compile each `exp(t_j)` as an independent `Formula` factor
        // so `exp(t1) * exp(t2) * ...` stays compact and never hits `MAX_FORMULA_NODES`.
        let split_terms = if f.get("combine_yield_expr_name").is_none()
            && !deps[idx].is_empty()
            && explicit_params.is_none()
        {
            split_top_level_exp_sum(raw_expr)
        } else {
            None
        };

        let inlined_full = inline_func_refs_in_expr(raw_expr, &expanded_exprs);
        expanded_exprs.insert(fn_name.clone(), inlined_full.clone());

        if let Some(terms) = split_terms {
            let mut idxs = Vec::with_capacity(terms.len());
            for (ti, term) in terms.iter().enumerate() {
                let single_expr_str =
                    format!("exp({})", inline_func_refs_in_expr(term, &expanded_exprs));
                let (expr, args) = compile_hs3_expr_to_ast(
                    &format!("{fn_name}#{ti}"),
                    &single_expr_str,
                    None,
                    param_index,
                )?;
                let fi = formulas.len();
                formulas.push(Formula {
                    name: format!("{fn_name}_{ti}"),
                    expr,
                    args,
                    cells: Vec::new(),
                });
                idxs.push(fi);
            }
            formula_name_to_indices.insert(fn_name.clone(), idxs);
            continue;
        }

        let (expr, args) = compile_hs3_expr_to_ast(
            fn_name,
            &inlined_full,
            explicit_params.as_deref(),
            param_index,
        )?;
        if let Some(ye_orig) = f.get("combine_yield_expr_name").and_then(Value::as_str) {
            let e_idx = yield_exprs.len();
            yield_exprs.push(YieldExpr {
                name: ye_orig.to_string(),
                expr,
                args,
            });
            ye_name_to_idx.insert(fn_name.clone(), e_idx);
        } else {
            let fm_orig = f
                .get("combine_formula_name")
                .and_then(Value::as_str)
                .unwrap_or(fn_name.as_str());
            let fi = formulas.len();
            formulas.push(Formula {
                name: fm_orig.to_string(),
                expr,
                args,
                cells: Vec::new(),
            });
            formula_name_to_indices.insert(fn_name.clone(), vec![fi]);
        }
    }

    Ok(Hs3FunctionsParsed {
        formulas,
        formula_name_to_indices,
        yield_exprs,
        ye_name_to_idx,
    })
}

struct Hs3ModifierState<'a> {
    disc: &'a Hs3DiscoveredParams,
    poi_names: &'a [String],
    rate: &'a [f64],
    rel_err: &'a mut [f64],
    is_signal: &'a mut [bool],
    bb: &'a mut [bool],
    initial: &'a mut [f64],
    gobs: &'a mut [f64],
    bounds: &'a mut [(f64, f64)],
    poisson: &'a mut Vec<usize>,
    lnn_entries: &'a mut [Vec<(u32, f64, f64)>],
    cell_rate_params: &'a mut [Vec<usize>],
    rate_param_cells: &'a mut [Vec<usize>],
    cell_yield_scale: &'a mut [YieldScale],
    cell_stats: &'a mut Vec<CellStat>,
    fns: &'a mut Hs3FunctionsParsed,
}

#[deny(clippy::wildcard_enum_match_arm)]
fn import_hs3_modifier<'a>(
    m: &'a Value,
    sp: &SampleParsed<'_>,
    ch_bins: &[usize],
    slots: &[Option<usize>],
    histosys_mods: &mut Vec<&'a Value>,
    st: &mut Hs3ModifierState<'_>,
) -> Result<(), String> {
    let nb = ch_bins.len();
    let raw_mtype = m.get("type").and_then(Value::as_str).unwrap_or("");
    let mname = m
        .get("parameter")
        .and_then(Value::as_str)
        .or_else(|| m.get("name").and_then(Value::as_str))
        .unwrap_or("");
    let kind = Hs3ModifierKind::parse(raw_mtype, mname, &sp.proc_name)?;
    let explicit_bins: Option<Vec<usize>> = m.get("bins").and_then(Value::as_array).map(|arr| {
        arr.iter()
            .filter_map(|v| v.as_u64().map(|u| u as usize))
            .collect()
    });
    let active_locs = |loc: usize| -> bool {
        match &explicit_bins {
            Some(v) => v.contains(&loc),
            None => true,
        }
    };

    match kind {
        Hs3ModifierKind::NormSys => {
            let Some(&k) = st.disc.param_index.get(mname) else {
                return Ok(());
            };
            if k >= st.disc.n_lnn {
                return Ok(());
            }
            let mdata = m.get("data").and_then(Value::as_object);
            let scalar_hi = mdata
                .and_then(|d| d.get("hi").and_then(Value::as_f64))
                .unwrap_or(1.0);
            let scalar_lo = mdata
                .and_then(|d| d.get("lo").and_then(Value::as_f64))
                .unwrap_or(1.0);
            let scalar_log_hi = mdata.and_then(|d| d.get("log_hi").and_then(Value::as_f64));
            let scalar_log_lo = mdata.and_then(|d| d.get("log_lo").and_then(Value::as_f64));
            let log_hi_bins = mdata.and_then(|d| d.get("log_hi_bins").and_then(Value::as_array));
            let log_lo_bins = mdata.and_then(|d| d.get("log_lo_bins").and_then(Value::as_array));
            let hi_bins = mdata.and_then(|d| d.get("hi_bins").and_then(Value::as_array));
            let lo_bins = mdata.and_then(|d| d.get("lo_bins").and_then(Value::as_array));

            for (loc, &opt_c) in slots.iter().enumerate() {
                let Some(c) = opt_c else { continue };
                if !active_locs(loc) {
                    continue;
                }
                let pair = if let (Some(lha), Some(lla)) = (log_hi_bins, log_lo_bins) {
                    match (
                        lha.get(loc).and_then(Value::as_f64),
                        lla.get(loc).and_then(Value::as_f64),
                    ) {
                        (Some(lhi), Some(llo)) => Some((lhi, llo)),
                        _ => None,
                    }
                } else if let (Some(ha), Some(la)) = (hi_bins, lo_bins) {
                    match (
                        ha.get(loc).and_then(Value::as_f64),
                        la.get(loc).and_then(Value::as_f64),
                    ) {
                        (Some(hi), Some(lo)) if hi > 0.0 && lo > 0.0 => Some((hi.ln(), -lo.ln())),
                        _ => None,
                    }
                } else if let (Some(lhi), Some(llo)) = (scalar_log_hi, scalar_log_lo) {
                    Some((lhi, llo))
                } else if scalar_hi > 0.0 && scalar_lo > 0.0 {
                    Some((scalar_hi.ln(), -scalar_lo.ln()))
                } else {
                    None
                };
                if let Some((lhi, llo)) = pair {
                    st.lnn_entries[k].push((c as u32, lhi, llo));
                }
            }
        }
        Hs3ModifierKind::HistoSys => {
            histosys_mods.push(m);
        }
        Hs3ModifierKind::NormFactor => {
            let role = m.get("combine_role").and_then(Value::as_str).unwrap_or("");
            if role == "yield_scale_expr" {
                if let Some(&e_idx) = st.fns.ye_name_to_idx.get(mname) {
                    for (loc, &opt_c) in slots.iter().enumerate() {
                        if let Some(c) = opt_c {
                            if active_locs(loc) {
                                st.cell_yield_scale[c] = YieldScale::Expr(e_idx);
                            }
                        }
                    }
                }
            } else if role == "formula" || st.fns.formula_name_to_indices.contains_key(mname) {
                if let Some(fis) = st.fns.formula_name_to_indices.get(mname) {
                    for &fi in fis {
                        for (loc, &opt_c) in slots.iter().enumerate() {
                            if let Some(c) = opt_c {
                                if active_locs(loc) && !st.fns.formulas[fi].cells.contains(&c) {
                                    st.fns.formulas[fi].cells.push(c);
                                }
                            }
                        }
                    }
                }
            } else if let Some(&p_idx) = st.disc.param_index.get(mname) {
                let is_ys_param = role == "yield_scale_param"
                    || (role.is_empty() && st.poi_names.iter().any(|x| x == mname));
                if is_ys_param {
                    for (loc, &opt_c) in slots.iter().enumerate() {
                        if let Some(c) = opt_c {
                            if active_locs(loc) {
                                st.cell_yield_scale[c] = YieldScale::Param(p_idx);
                                if sp.is_signal.is_none() {
                                    st.is_signal[c] = true;
                                }
                            }
                        }
                    }
                } else if p_idx >= st.disc.n_lnn && p_idx < st.disc.n_lnn + st.disc.n_rp {
                    let rp_j = p_idx - st.disc.n_lnn;
                    for (loc, &opt_c) in slots.iter().enumerate() {
                        if let Some(c) = opt_c {
                            if active_locs(loc) && !st.cell_rate_params[c].contains(&rp_j) {
                                st.cell_rate_params[c].push(rp_j);
                                st.rate_param_cells[rp_j].push(c);
                            }
                        }
                    }
                }
            }
        }
        Hs3ModifierKind::ShapeFactor => {
            if let Some(parr) = m.get("parameters").and_then(Value::as_array) {
                for (loc, &opt_c) in slots.iter().enumerate() {
                    let Some(c) = opt_c else { continue };
                    let Some(pname) = parr.get(loc).and_then(Value::as_str) else {
                        continue;
                    };
                    if pname.is_empty() || pname == PORTABLE_UNIT_CONST_NAME {
                        continue;
                    }
                    if let Some(&e_idx) = st.fns.ye_name_to_idx.get(pname) {
                        st.cell_yield_scale[c] = YieldScale::Expr(e_idx);
                    } else if let Some(fis) = st.fns.formula_name_to_indices.get(pname) {
                        for &fi in fis {
                            if !st.fns.formulas[fi].cells.contains(&c) {
                                st.fns.formulas[fi].cells.push(c);
                            }
                        }
                    } else if let Some(&p_idx) = st.disc.param_index.get(pname) {
                        if st.poi_names.iter().any(|x| x == pname) {
                            st.cell_yield_scale[c] = YieldScale::Param(p_idx);
                            if sp.is_signal.is_none() {
                                st.is_signal[c] = true;
                            }
                        } else if p_idx >= st.disc.n_lnn && p_idx < st.disc.n_lnn + st.disc.n_rp {
                            let rp_j = p_idx - st.disc.n_lnn;
                            if !st.cell_rate_params[c].contains(&rp_j) {
                                st.cell_rate_params[c].push(rp_j);
                                st.rate_param_cells[rp_j].push(c);
                            }
                        }
                    }
                }
            } else {
                for (loc, &opt_c) in slots.iter().enumerate() {
                    let Some(c) = opt_c else { continue };
                    let pname = format!("{mname}_bin{loc}");
                    if let Some(&p_idx) = st.disc.param_index.get(&pname) {
                        if p_idx >= st.disc.n_lnn && p_idx < st.disc.n_lnn + st.disc.n_rp {
                            let rp_j = p_idx - st.disc.n_lnn;
                            if !st.cell_rate_params[c].contains(&rp_j) {
                                st.cell_rate_params[c].push(rp_j);
                                st.rate_param_cells[rp_j].push(c);
                            }
                        }
                    }
                }
            }
        }
        Hs3ModifierKind::ShapeSys => {
            if let Some(gmn) = m.get("combine_gmn").and_then(Value::as_object) {
                if let Some(&p_idx) = st.disc.param_index.get(mname) {
                    if p_idx >= st.disc.n_lnn && p_idx < st.disc.n_lnn + st.disc.n_rp {
                        let rp_j = p_idx - st.disc.n_lnn;
                        let hit_bins: Vec<usize> = gmn
                            .get("bins")
                            .and_then(Value::as_array)
                            .map(|a| {
                                a.iter()
                                    .filter_map(|v| v.as_u64().map(|u| u as usize))
                                    .collect()
                            })
                            .unwrap_or_else(|| (0..nb).collect());
                        for loc in hit_bins {
                            if let Some(c) = slots.get(loc).copied().flatten() {
                                if !st.cell_rate_params[c].contains(&rp_j) {
                                    st.cell_rate_params[c].push(rp_j);
                                    st.rate_param_cells[rp_j].push(c);
                                }
                            }
                        }
                    }
                }
            } else if let Some(ccs) = m.get("combine_cell_stat").and_then(Value::as_object) {
                let loc = ccs.get("bin").and_then(Value::as_u64).unwrap_or(0) as usize;
                let pois_n = ccs.get("poisson").and_then(Value::as_f64);
                if let (Some(c), Some(&p_idx)) = (
                    slots.get(loc).copied().flatten(),
                    st.disc.param_index.get(mname),
                ) {
                    st.cell_stats.push(CellStat {
                        param: p_idx,
                        cell: c,
                        poisson: pois_n,
                    });
                }
            } else if let Some(vals) = m
                .get("data")
                .and_then(|d| d.get("vals"))
                .and_then(|v| parse_f64_vec(v, "shapesys.vals").ok())
            {
                for (loc, &dv) in vals.iter().enumerate() {
                    if dv > 0.0 && sp.contents[loc] > 0.0 {
                        let n_eff = (sp.contents[loc] / dv).powi(2);
                        let pname = format!("{mname}_bin{loc}");
                        if let (Some(c), Some(&p_idx)) = (
                            slots.get(loc).copied().flatten(),
                            st.disc.param_index.get(&pname),
                        ) {
                            st.initial[p_idx] = n_eff;
                            st.gobs[p_idx] = n_eff;
                            st.bounds[p_idx] = (0.0, f64::INFINITY);
                            if !st.poisson.contains(&p_idx) {
                                st.poisson.push(p_idx);
                            }
                            st.cell_stats.push(CellStat {
                                param: p_idx,
                                cell: c,
                                poisson: Some(n_eff),
                            });
                        }
                    }
                }
            }
        }
        Hs3ModifierKind::Lumi => {
            if let Some(&p_idx) = st.disc.param_index.get(mname) {
                if p_idx >= st.disc.n_lnn && p_idx < st.disc.n_lnn + st.disc.n_rp {
                    let rp_j = p_idx - st.disc.n_lnn;
                    for (loc, &opt_c) in slots.iter().enumerate() {
                        if let Some(c) = opt_c {
                            if active_locs(loc) && !st.cell_rate_params[c].contains(&rp_j) {
                                st.cell_rate_params[c].push(rp_j);
                                st.rate_param_cells[rp_j].push(c);
                            }
                        }
                    }
                }
            }
        }
        Hs3ModifierKind::StatError => {
            if let Some(ccs) = m.get("combine_cell_stat").and_then(Value::as_object) {
                let loc = ccs.get("bin").and_then(Value::as_u64).unwrap_or(0) as usize;
                if let (Some(c), Some(&p_idx)) = (
                    slots.get(loc).copied().flatten(),
                    st.disc.param_index.get(mname),
                ) {
                    st.cell_stats.push(CellStat {
                        param: p_idx,
                        cell: c,
                        poisson: None,
                    });
                }
            } else {
                let unc: Vec<f64> =
                    if let Some(uv) = m.get("data").and_then(|d| d.get("uncertainties")) {
                        parse_f64_vec(uv, "staterror.uncertainties")?
                    } else {
                        sp.errors.clone()
                    };
                if unc.len() != nb {
                    return Err(format!(
                        "import_model_from_hs3_json: staterror '{mname}' has {} bins, expected {nb}",
                        unc.len()
                    ));
                }
                for (loc, &u) in unc.iter().enumerate() {
                    if u > 0.0 {
                        let b_idx = ch_bins[loc];
                        st.bb[b_idx] = true;
                        if sp.rel_err.is_none() {
                            if let Some(c) = slots[loc] {
                                if st.rate[c] > 0.0 {
                                    st.rel_err[c] = u / st.rate[c];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

fn import_histfactory_template(
    sp: &SampleParsed<'_>,
    slots: &[Option<usize>],
    histosys_mods: &[&Value],
    param_index: &HashMap<String, usize>,
    rate: &mut [f64],
    rel_err: &mut [f64],
) -> Result<Template, String> {
    let t_cells: Vec<usize> = slots.iter().filter_map(|&c| c).collect();
    let t_len = t_cells.len();
    let (mode, log_morph, h0, integral, t_err) = if let Some(tm) = sp.template_meta {
        let mode = parse_template_mode(tm.get("mode").and_then(Value::as_str).unwrap_or("Events"));
        let log_m = tm.get("log").and_then(Value::as_bool).unwrap_or(false);
        let h0 = match tm.get("h0") {
            Some(v) => parse_f64_vec(v, "template.h0")?,
            None => sp.contents.clone(),
        };
        let integral = tm
            .get("integral")
            .and_then(Value::as_f64)
            .unwrap_or_else(|| h0.iter().sum());
        let t_err = match tm.get("err") {
            Some(v) => parse_f64_vec(v, "template.err")?,
            None => vec![0.0; t_len],
        };
        (mode, log_m, h0, integral, t_err)
    } else {
        let h0: Vec<f64> = slots
            .iter()
            .enumerate()
            .filter_map(|(loc, oc)| oc.map(|_| sp.contents[loc]))
            .collect();
        let raw_int: f64 = h0.iter().sum();
        let integral = if raw_int > 0.0 { raw_int } else { 1.0 };
        for &c in &t_cells {
            rate[c] = integral;
        }
        for (loc, &opt_c) in slots.iter().enumerate() {
            if let Some(c) = opt_c {
                if sp.errors[loc] > 0.0 && integral > 0.0 {
                    rel_err[c] = sp.errors[loc] / integral;
                }
            }
        }
        let t_err: Vec<f64> = slots
            .iter()
            .enumerate()
            .filter_map(|(loc, oc)| {
                oc.map(|_| {
                    if integral > 0.0 {
                        sp.errors[loc] / integral
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        (TemplateMode::Unnormalized, false, h0, integral, t_err)
    };

    let mut morphs: Vec<Morph> = Vec::with_capacity(histosys_mods.len());
    for hm in histosys_mods {
        let pname = hm
            .get("parameter")
            .and_then(Value::as_str)
            .or_else(|| hm.get("name").and_then(Value::as_str))
            .unwrap_or("");
        let Some(&p_idx) = param_index.get(pname) else {
            continue;
        };
        let mname = hm
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or(pname)
            .to_string();
        if let Some(cm) = hm.get("combine_morph").and_then(Value::as_object) {
            let scale = cm.get("scale").and_then(Value::as_f64).unwrap_or(1.0);
            let region = cm.get("region").and_then(Value::as_f64).unwrap_or(1.0);
            let diff = match cm.get("diff") {
                Some(v) => parse_f64_vec(v, "combine_morph.diff")?,
                None => vec![0.0; t_len],
            };
            let sum = match cm.get("sum") {
                Some(v) => parse_f64_vec(v, "combine_morph.sum")?,
                None => vec![0.0; t_len],
            };
            morphs.push(Morph {
                name: mname,
                param: p_idx,
                scale,
                region,
                diff,
                sum,
            });
        } else {
            let hi_v = hm
                .get("data")
                .and_then(|d| d.get("hi"))
                .and_then(|h| h.get("contents").or(Some(h)))
                .ok_or_else(|| {
                    format!("import_model_from_hs3_json: histosys '{mname}' missing hi contents")
                })?;
            let lo_v = hm
                .get("data")
                .and_then(|d| d.get("lo"))
                .and_then(|l| l.get("contents").or(Some(l)))
                .ok_or_else(|| {
                    format!("import_model_from_hs3_json: histosys '{mname}' missing lo contents")
                })?;
            let hi = parse_f64_vec(hi_v, &format!("histosys[{mname}].hi"))?;
            let lo = parse_f64_vec(lo_v, &format!("histosys[{mname}].lo"))?;
            if hi.len() != h0.len() || lo.len() != h0.len() {
                return Err(format!(
                    "import_model_from_hs3_json: histosys '{mname}' length mismatch"
                ));
            }
            let mut diff = vec![0.0; h0.len()];
            let mut sum = vec![0.0; h0.len()];
            for b in 0..h0.len() {
                let hd = hi[b] - h0[b];
                let ld = lo[b] - h0[b];
                diff[b] = hd - ld;
                sum[b] = hd + ld;
            }
            morphs.push(Morph {
                name: mname,
                param: p_idx,
                scale: 1.0,
                region: 1.0,
                diff,
                sum,
            });
        }
    }

    Ok(Template {
        cells: t_cells,
        h0,
        morphs,
        mode,
        log: log_morph,
        integral,
        err: t_err,
    })
}

fn finalize_hs3_lnn_columns(lnn_entries: &mut [Vec<(u32, f64, f64)>]) -> Vec<LnNColumn> {
    let mut lnn: Vec<LnNColumn> = Vec::with_capacity(lnn_entries.len());
    for entries in lnn_entries {
        entries.sort_by_key(|&(c, _, _)| c);
        entries.dedup_by_key(|e| e.0);
        let mut col = LnNColumn::default();
        for &(c, lhi, llo) in entries.iter() {
            col.cells.push(c);
            col.log_hi.push(lhi);
            col.log_lo.push(llo);
            col.avg.push(0.5 * (lhi + llo));
            col.halfdiff.push(0.5 * (lhi - llo));
        }
        lnn.push(col);
    }
    lnn
}

fn parse_usize_vec(val: &Value, ctx: &str) -> Result<Vec<usize>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx}: expected JSON array of integers"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let v = item
            .as_u64()
            .ok_or_else(|| format!("{ctx}[{i}]: expected non-negative integer"))?;
        out.push(v as usize);
    }
    Ok(out)
}

fn parse_string_vec_req(val: &Value, ctx: &str) -> Result<Vec<String>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx}: expected JSON array of strings"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let s = item
            .as_str()
            .ok_or_else(|| format!("{ctx}[{i}]: expected string"))?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn parse_bound_pair_json(val: &Value, ctx: &str) -> Result<(f64, f64), String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx}: expected [min, max] array"))?;
    let lo = parse_optional_bound(arr.first(), f64::NEG_INFINITY, &format!("{ctx}[0]"))?;
    let hi = parse_optional_bound(arr.get(1), f64::INFINITY, &format!("{ctx}[1]"))?;
    validate_bound_pair(lo, hi, ctx)
}

/// Losslessly reconstruct a [`Model`] from a SHA-256-verified `misc.hep_combine` snapshot.
fn import_model_from_combine_snapshot(
    cm: &Map<String, Value>,
    poi_override: Option<&str>,
) -> Result<Model, String> {
    let req = |k: &str| -> Result<&Value, String> {
        cm.get(k).ok_or_else(|| {
            format!("import_model_from_hs3_json: misc.hep_combine snapshot missing '{k}'")
        })
    };

    let n_lnn = req("n_lnn")?
        .as_u64()
        .ok_or_else(|| "misc.hep_combine.n_lnn must be integer".to_string())?
        as usize;
    let n_rp = req("n_rp")?
        .as_u64()
        .ok_or_else(|| "misc.hep_combine.n_rp must be integer".to_string())?
        as usize;
    let lnn_names = parse_string_vec_req(req("lnn_names")?, "misc.hep_combine.lnn_names")?;
    let rp_names = parse_string_vec_req(req("rp_names")?, "misc.hep_combine.rp_names")?;
    let names = parse_string_vec_req(req("param_names")?, "misc.hep_combine.param_names")?;
    let n_params = names.len();

    let mut pois = parse_usize_vec(req("pois")?, "misc.hep_combine.pois")?;
    let mut poi = req("poi")?
        .as_str()
        .ok_or_else(|| "misc.hep_combine.poi must be string".to_string())?
        .to_string();
    if let Some(ov) = poi_override {
        let idx = names.iter().position(|n| n == ov).ok_or_else(|| {
            format!("import_model_from_hs3_json: requested --poi '{ov}' not found in model")
        })?;
        poi = ov.to_string();
        pois = vec![idx];
    }

    let initial = parse_f64_vec(req("initial")?, "misc.hep_combine.initial")?;
    let gobs = parse_f64_vec(req("gobs")?, "misc.hep_combine.gobs")?;
    let constant = parse_usize_vec(req("constant")?, "misc.hep_combine.constant")?;
    let bounds_arr = req("bounds")?
        .as_array()
        .ok_or_else(|| "misc.hep_combine.bounds must be array".to_string())?;
    let mut bounds = Vec::with_capacity(bounds_arr.len());
    for (i, item) in bounds_arr.iter().enumerate() {
        bounds.push(parse_bound_pair_json(
            item,
            &format!("misc.hep_combine.bounds[{i}]"),
        )?);
    }
    let gobs_bounds_arr = req("gobs_bounds")?
        .as_array()
        .ok_or_else(|| "misc.hep_combine.gobs_bounds must be array".to_string())?;
    let mut gobs_bounds = Vec::with_capacity(gobs_bounds_arr.len());
    for (i, item) in gobs_bounds_arr.iter().enumerate() {
        gobs_bounds.push(parse_bound_pair_json(
            item,
            &format!("misc.hep_combine.gobs_bounds[{i}]"),
        )?);
    }

    let bin_meta_arr = req("bin_meta")?
        .as_array()
        .ok_or_else(|| "misc.hep_combine.bin_meta must be array".to_string())?;
    let nb = bin_meta_arr.len();
    let mut bins = Vec::with_capacity(nb);
    let mut channel_of = Vec::with_capacity(nb);
    let mut n_obs = Vec::with_capacity(nb);
    let mut channel_mask = Vec::with_capacity(nb);
    let mut bb = Vec::with_capacity(nb);
    let mut bb_names = Vec::with_capacity(nb);
    let mut bb_gobs = Vec::with_capacity(nb);
    let mut bb_initial = Vec::with_capacity(nb);
    let mut bb_bounds = Vec::with_capacity(nb);
    let mut bb_frozen = Vec::with_capacity(nb);
    for (bi, bm) in bin_meta_arr.iter().enumerate() {
        let obj = bm
            .as_object()
            .ok_or_else(|| format!("misc.hep_combine.bin_meta[{bi}] must be object"))?;
        bins.push(
            obj.get("bin")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("misc.hep_combine.bin_meta[{bi}].bin missing"))?
                .to_string(),
        );
        channel_of.push(
            obj.get("channel")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("misc.hep_combine.bin_meta[{bi}].channel missing"))?
                .to_string(),
        );
        n_obs.push(
            obj.get("n_obs")
                .and_then(Value::as_f64)
                .ok_or_else(|| format!("misc.hep_combine.bin_meta[{bi}].n_obs missing"))?,
        );
        channel_mask.push(obj.get("masked").and_then(Value::as_bool).unwrap_or(false));
        bb.push(obj.get("bb").and_then(Value::as_bool).unwrap_or(false));
        bb_names.push(
            obj.get("bb_name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
        );
        bb_gobs.push(obj.get("bb_gobs").and_then(Value::as_f64).unwrap_or(0.0));
        bb_initial.push(obj.get("bb_initial").and_then(Value::as_f64).unwrap_or(0.0));
        bb_bounds.push(match obj.get("bb_bounds") {
            Some(v) if !v.is_null() => Some(parse_bound_pair_json(
                v,
                &format!("misc.hep_combine.bin_meta[{bi}].bb_bounds"),
            )?),
            _ => None,
        });
        bb_frozen.push(obj.get("bb_frozen").and_then(Value::as_f64));
    }

    let cell_order_arr = req("cell_order")?
        .as_array()
        .ok_or_else(|| "misc.hep_combine.cell_order must be array".to_string())?;
    let mut cells = Vec::with_capacity(cell_order_arr.len());
    for (ci, item) in cell_order_arr.iter().enumerate() {
        let pair = item
            .as_array()
            .ok_or_else(|| format!("misc.hep_combine.cell_order[{ci}] must be [bin, proc]"))?;
        let bname = pair
            .first()
            .and_then(Value::as_str)
            .ok_or_else(|| format!("misc.hep_combine.cell_order[{ci}][0] missing"))?;
        let pname = pair
            .get(1)
            .and_then(Value::as_str)
            .ok_or_else(|| format!("misc.hep_combine.cell_order[{ci}][1] missing"))?;
        cells.push((bname.to_string(), pname.to_string()));
    }
    let cell_bin = parse_usize_vec(req("cell_bin")?, "misc.hep_combine.cell_bin")?;
    let rate = parse_f64_vec(req("rate")?, "misc.hep_combine.rate")?;
    let rel_err = parse_f64_vec(req("rel_err")?, "misc.hep_combine.rel_err")?;
    let is_signal: Vec<bool> = req("is_signal")?
        .as_array()
        .ok_or_else(|| "misc.hep_combine.is_signal must be array".to_string())?
        .iter()
        .map(|v| v.as_bool().unwrap_or(false))
        .collect();

    let lnn_arr = req("lnn")?
        .as_array()
        .ok_or_else(|| "misc.hep_combine.lnn must be array".to_string())?;
    let mut lnn = Vec::with_capacity(lnn_arr.len());
    for (ki, col_v) in lnn_arr.iter().enumerate() {
        let col_obj = col_v
            .as_object()
            .ok_or_else(|| format!("misc.hep_combine.lnn[{ki}] must be object"))?;
        let c_cells: Vec<u32> = col_obj
            .get("cells")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("misc.hep_combine.lnn[{ki}].cells missing"))?
            .iter()
            .map(|v| {
                v.as_u64()
                    .map(|u| u as u32)
                    .ok_or_else(|| format!("misc.hep_combine.lnn[{ki}].cells element invalid"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let log_hi = parse_f64_vec(
            col_obj
                .get("log_hi")
                .ok_or_else(|| format!("misc.hep_combine.lnn[{ki}].log_hi missing"))?,
            &format!("misc.hep_combine.lnn[{ki}].log_hi"),
        )?;
        let log_lo = parse_f64_vec(
            col_obj
                .get("log_lo")
                .ok_or_else(|| format!("misc.hep_combine.lnn[{ki}].log_lo missing"))?,
            &format!("misc.hep_combine.lnn[{ki}].log_lo"),
        )?;
        let avg: Vec<f64> = log_hi
            .iter()
            .zip(&log_lo)
            .map(|(&h, &l)| 0.5 * (h + l))
            .collect();
        let halfdiff: Vec<f64> = log_hi
            .iter()
            .zip(&log_lo)
            .map(|(&h, &l)| 0.5 * (h - l))
            .collect();
        lnn.push(LnNColumn {
            cells: c_cells,
            log_hi,
            log_lo,
            avg,
            halfdiff,
        });
    }

    let crp_arr = req("cell_rate_params")?
        .as_array()
        .ok_or_else(|| "misc.hep_combine.cell_rate_params must be array".to_string())?;
    let mut cell_rate_params = Vec::with_capacity(crp_arr.len());
    let mut rate_param_cells: Vec<Vec<usize>> = vec![Vec::new(); n_rp];
    for (ci, v) in crp_arr.iter().enumerate() {
        let js = parse_usize_vec(v, &format!("misc.hep_combine.cell_rate_params[{ci}]"))?;
        for &j in &js {
            if j < n_rp {
                rate_param_cells[j].push(ci);
            }
        }
        cell_rate_params.push(js);
    }

    let formulas_arr = req("formulas")?
        .as_array()
        .ok_or_else(|| "misc.hep_combine.formulas must be array".to_string())?;
    let mut formulas = Vec::with_capacity(formulas_arr.len());
    for (fi, fv) in formulas_arr.iter().enumerate() {
        let fobj = fv
            .as_object()
            .ok_or_else(|| format!("misc.hep_combine.formulas[{fi}] must be object"))?;
        let fname = fobj
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("misc.hep_combine.formulas[{fi}].name missing"))?
            .to_string();
        let expr_s = fobj
            .get("expr")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("misc.hep_combine.formulas[{fi}].expr missing"))?;
        let expr = crate::formula::parse(expr_s)
            .map_err(|e| format!("misc.hep_combine.formulas[{fi}]: {e}"))?;
        let args = parse_usize_vec(
            fobj.get("args")
                .ok_or_else(|| format!("misc.hep_combine.formulas[{fi}].args missing"))?,
            &format!("misc.hep_combine.formulas[{fi}].args"),
        )?;
        let fcells = parse_usize_vec(
            fobj.get("cells")
                .ok_or_else(|| format!("misc.hep_combine.formulas[{fi}].cells missing"))?,
            &format!("misc.hep_combine.formulas[{fi}].cells"),
        )?;
        formulas.push(Formula {
            name: fname,
            expr,
            args,
            cells: fcells,
        });
    }

    let ye_arr = req("yield_exprs")?
        .as_array()
        .ok_or_else(|| "misc.hep_combine.yield_exprs must be array".to_string())?;
    let mut yield_exprs = Vec::with_capacity(ye_arr.len());
    for (ei, ev) in ye_arr.iter().enumerate() {
        let eobj = ev
            .as_object()
            .ok_or_else(|| format!("misc.hep_combine.yield_exprs[{ei}] must be object"))?;
        let ename = eobj
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("misc.hep_combine.yield_exprs[{ei}].name missing"))?
            .to_string();
        let expr_s = eobj
            .get("expr")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("misc.hep_combine.yield_exprs[{ei}].expr missing"))?;
        let expr = crate::formula::parse(expr_s)
            .map_err(|e| format!("misc.hep_combine.yield_exprs[{ei}]: {e}"))?;
        let args = parse_usize_vec(
            eobj.get("args")
                .ok_or_else(|| format!("misc.hep_combine.yield_exprs[{ei}].args missing"))?,
            &format!("misc.hep_combine.yield_exprs[{ei}].args"),
        )?;
        yield_exprs.push(YieldExpr {
            name: ename,
            expr,
            args,
        });
    }

    let cys_arr = req("cell_yield_scale")?
        .as_array()
        .ok_or_else(|| "misc.hep_combine.cell_yield_scale must be array".to_string())?;
    let mut cell_yield_scale = Vec::with_capacity(cys_arr.len());
    for (ci, yv) in cys_arr.iter().enumerate() {
        if yv.as_str() == Some("one") {
            cell_yield_scale.push(YieldScale::One);
        } else if let Some(p) = yv.get("param").and_then(Value::as_u64) {
            cell_yield_scale.push(YieldScale::Param(p as usize));
        } else if let Some(e) = yv.get("expr").and_then(Value::as_u64) {
            cell_yield_scale.push(YieldScale::Expr(e as usize));
        } else {
            return Err(format!(
                "misc.hep_combine.cell_yield_scale[{ci}] invalid entry"
            ));
        }
    }

    let tmpl_arr = req("templates")?
        .as_array()
        .ok_or_else(|| "misc.hep_combine.templates must be array".to_string())?;
    let mut templates = Vec::with_capacity(tmpl_arr.len());
    for (ti, tv) in tmpl_arr.iter().enumerate() {
        let tobj = tv
            .as_object()
            .ok_or_else(|| format!("misc.hep_combine.templates[{ti}] must be object"))?;
        let tcells = parse_usize_vec(
            tobj.get("cells")
                .ok_or_else(|| format!("misc.hep_combine.templates[{ti}].cells missing"))?,
            &format!("misc.hep_combine.templates[{ti}].cells"),
        )?;
        let h0 = parse_f64_vec(
            tobj.get("h0")
                .ok_or_else(|| format!("misc.hep_combine.templates[{ti}].h0 missing"))?,
            &format!("misc.hep_combine.templates[{ti}].h0"),
        )?;
        let err = parse_f64_vec(
            tobj.get("err")
                .ok_or_else(|| format!("misc.hep_combine.templates[{ti}].err missing"))?,
            &format!("misc.hep_combine.templates[{ti}].err"),
        )?;
        let mode =
            parse_template_mode(tobj.get("mode").and_then(Value::as_str).unwrap_or("Events"));
        let log = tobj.get("log").and_then(Value::as_bool).unwrap_or(false);
        let integral = tobj
            .get("integral")
            .and_then(Value::as_f64)
            .unwrap_or_else(|| h0.iter().sum());
        let morphs_arr = tobj
            .get("morphs")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let mut morphs = Vec::with_capacity(morphs_arr.len());
        for (mi, mv) in morphs_arr.iter().enumerate() {
            let mobj = mv.as_object().ok_or_else(|| {
                format!("misc.hep_combine.templates[{ti}].morphs[{mi}] must be object")
            })?;
            morphs.push(Morph {
                name: mobj
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                param: mobj.get("param").and_then(Value::as_u64).ok_or_else(|| {
                    format!("misc.hep_combine.templates[{ti}].morphs[{mi}].param missing")
                })? as usize,
                scale: mobj.get("scale").and_then(Value::as_f64).unwrap_or(1.0),
                region: mobj.get("region").and_then(Value::as_f64).unwrap_or(1.0),
                diff: parse_f64_vec(
                    mobj.get("diff").ok_or_else(|| {
                        format!("misc.hep_combine.templates[{ti}].morphs[{mi}].diff missing")
                    })?,
                    &format!("misc.hep_combine.templates[{ti}].morphs[{mi}].diff"),
                )?,
                sum: parse_f64_vec(
                    mobj.get("sum").ok_or_else(|| {
                        format!("misc.hep_combine.templates[{ti}].morphs[{mi}].sum missing")
                    })?,
                    &format!("misc.hep_combine.templates[{ti}].morphs[{mi}].sum"),
                )?,
            });
        }
        templates.push(Template {
            cells: tcells,
            h0,
            morphs,
            mode,
            log,
            integral,
            err,
        });
    }

    let cs_arr = req("cell_stats")?
        .as_array()
        .ok_or_else(|| "misc.hep_combine.cell_stats must be array".to_string())?;
    let mut cell_stats = Vec::with_capacity(cs_arr.len());
    for (i, csv) in cs_arr.iter().enumerate() {
        let obj = csv
            .as_object()
            .ok_or_else(|| format!("misc.hep_combine.cell_stats[{i}] must be object"))?;
        cell_stats.push(CellStat {
            param: obj
                .get("param")
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("misc.hep_combine.cell_stats[{i}].param missing"))?
                as usize,
            cell: obj
                .get("cell")
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("misc.hep_combine.cell_stats[{i}].cell missing"))?
                as usize,
            poisson: obj.get("poisson").and_then(Value::as_f64),
        });
    }

    let c_arr = req("constraints")?
        .as_array()
        .ok_or_else(|| "misc.hep_combine.constraints must be array".to_string())?;
    let mut constraints = Vec::with_capacity(c_arr.len());
    for (i, cv) in c_arr.iter().enumerate() {
        let obj = cv
            .as_object()
            .ok_or_else(|| format!("misc.hep_combine.constraints[{i}] must be object"))?;
        constraints.push(Constraint {
            index: obj
                .get("index")
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("misc.hep_combine.constraints[{i}].index missing"))?
                as usize,
            mean: obj.get("mean").and_then(Value::as_f64).unwrap_or(0.0),
            sigma_down: obj.get("sigma_down").and_then(Value::as_f64).unwrap_or(1.0),
            sigma_up: obj.get("sigma_up").and_then(Value::as_f64).unwrap_or(1.0),
        });
    }

    let poisson = parse_usize_vec(req("poisson")?, "misc.hep_combine.poisson")?;
    let fc_arr = req("formula_constraints")?
        .as_array()
        .ok_or_else(|| "misc.hep_combine.formula_constraints must be array".to_string())?;
    let mut formula_constraints = Vec::with_capacity(fc_arr.len());
    for (i, fcv) in fc_arr.iter().enumerate() {
        let obj = fcv
            .as_object()
            .ok_or_else(|| format!("misc.hep_combine.formula_constraints[{i}] must be object"))?;
        let expr_s = obj
            .get("expr")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("misc.hep_combine.formula_constraints[{i}].expr missing"))?;
        formula_constraints.push(FormulaConstraint {
            name: obj
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            expr: crate::formula::parse(expr_s)
                .map_err(|e| format!("misc.hep_combine.formula_constraints[{i}]: {e}"))?,
            args: parse_usize_vec(
                obj.get("args").ok_or_else(|| {
                    format!("misc.hep_combine.formula_constraints[{i}].args missing")
                })?,
                &format!("misc.hep_combine.formula_constraints[{i}].args"),
            )?,
            sigma: obj.get("sigma").and_then(Value::as_f64).unwrap_or(1.0),
        });
    }

    let bb_range = cm.get("bb_range").and_then(Value::as_f64);
    let r_max = cm.get("r_max").and_then(Value::as_f64);
    let flat_param_prior = cm
        .get("flat_param_prior")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let groups: Vec<(String, Vec<String>)> = cm
        .get("groups")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|g| {
                    let gname = g.get("name").and_then(Value::as_str)?.to_string();
                    let members = g
                        .get("members")
                        .and_then(Value::as_array)?
                        .iter()
                        .filter_map(|x| x.as_str().map(ToString::to_string))
                        .collect();
                    Some((gname, members))
                })
                .collect()
        })
        .unwrap_or_default();
    let param_attributes: Vec<Vec<String>> = cm
        .get("param_attributes")
        .and_then(Value::as_array)
        .filter(|arr| arr.len() == n_params)
        .map(|arr| {
            arr.iter()
                .map(|a| {
                    a.as_array()
                        .map(|xs| {
                            xs.iter()
                                .filter_map(|x| x.as_str().map(ToString::to_string))
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .collect()
        })
        .unwrap_or_else(|| vec![Vec::new(); n_params]);
    let name_to_idx: HashMap<&str, usize> = names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    let ignored_constraints: Vec<usize> = cm
        .get("ignored_constraints")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().and_then(|s| name_to_idx.get(s).copied()))
                .collect()
        })
        .unwrap_or_default();
    let mc_stat_model = match cm.get("mc_stat_model").and_then(Value::as_str) {
        Some("GammaBbLite") => crate::model::McStatModel::GammaBbLite,
        _ => crate::model::McStatModel::GaussianBbLite,
    };

    Ok(Model::from_parts(
        crate::model::ModelStructure {
            bins,
            cells,
            cell_bin,
            rate,
            is_signal,
            lnn_names,
            lnn,
            rp_names,
            cell_rate_params,
            rate_param_cells,
            n_lnn,
            n_rp,
            rel_err,
            groups,
            templates,
            cell_stats,
            formulas,
            channel_of,
            cell_yield_scale,
            yield_exprs,
            bb_names,
            formula_constraints,
            exotic_constraints: Vec::new(),
            param_attributes,
        },
        crate::model::ModelOverlay {
            n_obs,
            poi,
            names,
            initial,
            bounds,
            constraints,
            poisson,
            gobs,
            gobs_bounds,
            bb,
            bb_range,
            bb_gobs,
            constant,
            r_max,
            pois,
            channel_mask,
            bb_initial,
            bb_bounds,
            bb_frozen,
            ignored_constraints,
            flat_param_prior,
            mc_stat_model,
        },
    ))
}

/// Import a binned [`Model`] from an HS3 `v0.2` JSON string, with an optional explicit POI
/// override (e.g. from CLI `--poi`) when `analyses` is omitted or overridden (`PROP-05`).
pub fn import_model_from_hs3_json_with_poi(
    json_str: &str,
    poi_override: Option<&str>,
) -> Result<Model, String> {
    let root: Value = serde_json::from_str(json_str)
        .map_err(|e| format!("import_model_from_hs3_json: invalid JSON: {e}"))?;
    let obj = root.as_object().ok_or_else(|| {
        "import_model_from_hs3_json: top-level JSON must be an object".to_string()
    })?;

    if let Some(meta) = obj.get("metadata").and_then(Value::as_object) {
        if let Some(ver) = meta.get("hs3_version").and_then(Value::as_str) {
            if !ver.starts_with(HS3_VERSION) {
                return Err(format!(
                    "import_model_from_hs3_json: unsupported hs3_version '{ver}' (expected '{HS3_VERSION}')"
                ));
            }
        }
    }

    // Check `misc.hep_combine`: if a `normative_sha256` digest is present, verify it against
    // the canonical normative JSON (excluding `misc`). Only trust `misc.hep_combine` when the
    // digest matches; on ANY mismatch, ignore `misc.hep_combine` and parse strictly from the
    // normative HS3 nodes!
    let raw_combine_meta = obj
        .get("misc")
        .and_then(|m| m.get("hep_combine").or_else(|| m.get("combine_fit")))
        .and_then(Value::as_object);
    let combine_meta: Option<&Map<String, Value>> = if let Some(cm) = raw_combine_meta {
        if let Some(expected_sha) = cm.get("normative_sha256").and_then(Value::as_str) {
            let actual_sha = hs3_normative_sha256(&root)?;
            if actual_sha.eq_ignore_ascii_case(expected_sha) {
                return import_model_from_combine_snapshot(cm, poi_override);
            }
            // Tampered or stale hash: fall back strictly to normative HS3 nodes!
            None
        } else {
            // Legacy v2.0.1 / LegacyInline file without `normative_sha256`
            Some(cm)
        }
    } else {
        None
    };

    let distributions = obj
        .get("distributions")
        .and_then(Value::as_array)
        .ok_or_else(|| "import_model_from_hs3_json: missing 'distributions' array".to_string())?;
    let functions_arr = obj
        .get("functions")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let data_arr = obj
        .get("data")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let domains_arr = obj
        .get("domains")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let param_points_arr = obj
        .get("parameter_points")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let analyses_arr = obj
        .get("analyses")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let likelihoods_arr = obj
        .get("likelihoods")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let func_by_name: HashMap<String, &Value> = functions_arr
        .iter()
        .filter_map(|f| {
            f.get("name")
                .and_then(Value::as_str)
                .map(|n| (n.to_string(), f))
        })
        .collect();
    let data_by_name: HashMap<String, &Value> = data_arr
        .iter()
        .filter_map(|d| {
            d.get("name")
                .and_then(Value::as_str)
                .map(|n| (n.to_string(), d))
        })
        .collect();
    let dist_by_name: HashMap<String, &Value> = distributions
        .iter()
        .filter_map(|d| {
            d.get("name")
                .and_then(Value::as_str)
                .map(|n| (n.to_string(), d))
        })
        .collect();

    let channel_dists = select_hs3_channel_distributions(
        &root,
        distributions,
        &dist_by_name,
        &data_by_name,
        analyses_arr,
        likelihoods_arr,
    )?;
    let domain_bounds = parse_hs3_domains(domains_arr)?;
    let pp = parse_hs3_parameter_points(param_points_arr, data_arr, analyses_arr)?;

    let mut layout = import_histfactory_channel_bins(&channel_dists, combine_meta)?;
    let bin_name_to_idx: HashMap<String, usize> = layout
        .bins
        .iter()
        .enumerate()
        .map(|(i, b)| (b.clone(), i))
        .collect();
    let parsed_samples = parse_histfactory_samples(
        &channel_dists,
        &layout.ch_bin_indices,
        combine_meta.is_none(),
    )?;

    let mut poi_names: Vec<String> = Vec::new();
    if let Some(ov) = poi_override {
        poi_names.push(ov.to_string());
    } else if let Some(a0) = analyses_arr.first() {
        if let Some(arr) = a0.get("parameters_of_interest").and_then(Value::as_array) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    poi_names.push(s.to_string());
                }
            }
        }
    } else {
        // Optional `analyses` omitted: fall back to the first scalar `normfactor` parameter
        // (skipping function references and synthetic unit constant).
        'find_nf: for sp in &parsed_samples {
            for m in &sp.modifiers {
                if m.get("type").and_then(Value::as_str) == Some("normfactor") {
                    let pname = m
                        .get("parameter")
                        .and_then(Value::as_str)
                        .or_else(|| m.get("name").and_then(Value::as_str))
                        .unwrap_or("");
                    if !pname.is_empty()
                        && pname != PORTABLE_UNIT_CONST_NAME
                        && !func_by_name.contains_key(pname)
                    {
                        poi_names.push(pname.to_string());
                        break 'find_nf;
                    }
                }
            }
        }
    }

    // Build cell list (preserving exact hep_combine cell_order when present)
    let mut cells: Vec<(String, String)> = Vec::new();
    let mut cell_lookup: HashMap<(usize, String), usize> = HashMap::new();
    if let Some(order_arr) =
        combine_meta.and_then(|m| m.get("cell_order").and_then(Value::as_array))
    {
        for item in order_arr {
            if let Some(pair) = item.as_array() {
                if let (Some(bname), Some(pname)) = (
                    pair.first().and_then(Value::as_str),
                    pair.get(1).and_then(Value::as_str),
                ) {
                    if let Some(&b_idx) = bin_name_to_idx.get(bname) {
                        let c_idx = cells.len();
                        cells.push((bname.to_string(), pname.to_string()));
                        cell_lookup.insert((b_idx, pname.to_string()), c_idx);
                    }
                }
            }
        }
    }
    for sp in &parsed_samples {
        let ch_bins = &layout.ch_bin_indices[sp.ch_idx].1;
        for (loc, &b_idx) in ch_bins.iter().enumerate() {
            if !sp.present[loc] {
                continue;
            }
            let key = (b_idx, sp.proc_name.clone());
            cell_lookup.entry(key).or_insert_with(|| {
                let c_idx = cells.len();
                cells.push((layout.bins[b_idx].clone(), sp.proc_name.clone()));
                c_idx
            });
        }
    }

    let n_cells = cells.len();
    let cell_bin: Vec<usize> = cells
        .iter()
        .map(|(b, _)| bin_name_to_idx.get(b).copied().unwrap_or(0))
        .collect();
    let mut rate = vec![0.0; n_cells];
    let mut rel_err = vec![0.0; n_cells];
    let mut is_signal = vec![false; n_cells];

    let disc = discover_hs3_parameters(
        combine_meta,
        &parsed_samples,
        distributions,
        functions_arr,
        &func_by_name,
        &poi_names,
        &pp,
    )?;
    let n_params = disc.names.len();

    let mut initial = vec![0.0; n_params];
    let mut bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); n_params];
    let mut gobs = vec![0.0; n_params];
    let mut gobs_bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); n_params];
    let mut constant: Vec<usize> = Vec::new();
    for (k, pname) in disc.names.iter().enumerate() {
        let default_init = if k < disc.n_lnn { 0.0 } else { 1.0 };
        initial[k] = pp.init_values.get(pname).copied().unwrap_or(default_init);
        if let Some(&b) = domain_bounds.get(pname) {
            bounds[k] = b;
        } else if k < disc.n_lnn && disc.lnn_flat_names.contains(pname) {
            bounds[k] = (-1.0, 1.0);
        } else if poi_names.contains(pname) {
            bounds[k] = (0.0, f64::INFINITY);
        }
        if let Some(&g) = pp.gobs_values.get(pname) {
            gobs[k] = g;
        }
        if let Some(&gb) = pp.gobs_bounds_map.get(pname) {
            gobs_bounds[k] = gb;
        }
        if pp.const_names.contains(pname) {
            constant.push(k);
        }
    }

    let mut constr = import_hs3_constraints(
        distributions,
        combine_meta,
        &func_by_name,
        &disc,
        &pp,
        &initial,
        &mut gobs,
    )?;
    let mut fns = import_hs3_generic_functions(functions_arr, &disc.param_index)?;

    let mut lnn_entries: Vec<Vec<(u32, f64, f64)>> = vec![Vec::new(); disc.n_lnn];
    let mut cell_rate_params: Vec<Vec<usize>> = vec![Vec::new(); n_cells];
    let mut rate_param_cells: Vec<Vec<usize>> = vec![Vec::new(); disc.n_rp];
    let mut cell_yield_scale: Vec<YieldScale> = vec![YieldScale::One; n_cells];
    let mut templates: Vec<Template> = Vec::new();
    let mut cell_stats: Vec<CellStat> = Vec::new();

    for sp in &parsed_samples {
        let ch_bins = &layout.ch_bin_indices[sp.ch_idx].1;
        let nb = ch_bins.len();
        let mut slots: Vec<Option<usize>> = vec![None; nb];
        for (loc, &b_idx) in ch_bins.iter().enumerate() {
            if sp.present[loc] {
                if let Some(&c_idx) = cell_lookup.get(&(b_idx, sp.proc_name.clone())) {
                    slots[loc] = Some(c_idx);
                    rate[c_idx] = sp
                        .raw_rates
                        .as_ref()
                        .and_then(|v| v.get(loc).copied())
                        .unwrap_or(sp.contents[loc]);
                    rel_err[c_idx] = sp
                        .rel_err
                        .as_ref()
                        .and_then(|v| v.get(loc).copied())
                        .unwrap_or_else(|| {
                            if sp.contents[loc] > 0.0 {
                                sp.errors[loc] / sp.contents[loc]
                            } else {
                                0.0
                            }
                        });
                    if let Some(sig_v) = sp.is_signal.as_ref().and_then(|v| v.get(loc).copied()) {
                        is_signal[c_idx] = sig_v;
                    }
                }
            }
        }

        let mut histosys_mods: Vec<&Value> = Vec::new();
        {
            let mut mod_state = Hs3ModifierState {
                disc: &disc,
                poi_names: &poi_names,
                rate: &rate,
                rel_err: &mut rel_err,
                is_signal: &mut is_signal,
                bb: &mut layout.bb,
                initial: &mut initial,
                gobs: &mut gobs,
                bounds: &mut bounds,
                poisson: &mut constr.poisson,
                lnn_entries: &mut lnn_entries,
                cell_rate_params: &mut cell_rate_params,
                rate_param_cells: &mut rate_param_cells,
                cell_yield_scale: &mut cell_yield_scale,
                cell_stats: &mut cell_stats,
                fns: &mut fns,
            };
            for m in &sp.modifiers {
                import_hs3_modifier(m, sp, ch_bins, &slots, &mut histosys_mods, &mut mod_state)?;
            }
        }

        if sp.template_meta.is_some() || !histosys_mods.is_empty() {
            let tmpl = import_histfactory_template(
                sp,
                &slots,
                &histosys_mods,
                &disc.param_index,
                &mut rate,
                &mut rel_err,
            )?;
            templates.push(tmpl);
        }
    }

    let lnn = finalize_hs3_lnn_columns(&mut lnn_entries);
    for v in &mut cell_rate_params {
        v.sort_unstable();
        v.dedup();
    }
    for v in &mut rate_param_cells {
        v.sort_unstable();
        v.dedup();
    }
    for fm in &mut fns.formulas {
        fm.cells.sort_unstable();
        fm.cells.dedup();
    }

    let pois: Vec<usize> = poi_names
        .iter()
        .filter_map(|pn| disc.param_index.get(pn).copied())
        .collect();
    if pois.is_empty() {
        return Err("import_model_from_hs3_json: failed to resolve any POI".into());
    }
    let poi = disc.names[pois[0]].clone();

    let bb_range = combine_meta.and_then(|m| m.get("bb_range").and_then(Value::as_f64));
    let r_max = combine_meta.and_then(|m| m.get("r_max").and_then(Value::as_f64));
    let flat_param_prior = combine_meta
        .and_then(|m| m.get("flat_param_prior").and_then(Value::as_bool))
        .unwrap_or(false);
    let groups: Vec<(String, Vec<String>)> = combine_meta
        .and_then(|m| m.get("groups").and_then(Value::as_array))
        .map(|arr| {
            arr.iter()
                .filter_map(|g| {
                    let gname = g.get("name").and_then(Value::as_str)?.to_string();
                    let members = g
                        .get("members")
                        .and_then(Value::as_array)?
                        .iter()
                        .filter_map(|x| x.as_str().map(ToString::to_string))
                        .collect();
                    Some((gname, members))
                })
                .collect()
        })
        .unwrap_or_default();
    let param_attributes: Vec<Vec<String>> = combine_meta
        .and_then(|m| m.get("param_attributes").and_then(Value::as_array))
        .filter(|arr| arr.len() == n_params)
        .map(|arr| {
            arr.iter()
                .map(|a| {
                    a.as_array()
                        .map(|xs| {
                            xs.iter()
                                .filter_map(|x| x.as_str().map(ToString::to_string))
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .collect()
        })
        .unwrap_or_else(|| vec![Vec::new(); n_params]);

    Ok(Model::from_parts(
        crate::model::ModelStructure {
            bins: layout.bins,
            cells,
            cell_bin,
            rate,
            is_signal,
            lnn_names: disc.lnn_names,
            lnn,
            rp_names: disc.rp_names,
            cell_rate_params,
            rate_param_cells,
            n_lnn: disc.n_lnn,
            n_rp: disc.n_rp,
            rel_err,
            groups,
            templates,
            cell_stats,
            formulas: fns.formulas,
            channel_of: layout.channel_of,
            cell_yield_scale,
            yield_exprs: fns.yield_exprs,
            bb_names: layout.bb_names,
            formula_constraints: constr.formula_constraints,
            exotic_constraints: Vec::new(),
            param_attributes,
        },
        crate::model::ModelOverlay {
            n_obs: layout.n_obs,
            poi,
            names: disc.names,
            initial,
            bounds,
            constraints: constr.constraints,
            poisson: constr.poisson,
            gobs,
            gobs_bounds,
            bb: layout.bb,
            bb_range,
            bb_gobs: layout.bb_gobs,
            constant,
            r_max,
            pois,
            channel_mask: layout.channel_mask,
            bb_initial: layout.bb_initial,
            bb_bounds: layout.bb_bounds,
            bb_frozen: layout.bb_frozen,
            ignored_constraints: constr.ignored_constraints,
            flat_param_prior,
            mc_stat_model: Default::default(),
        },
    ))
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
// pyhf JSON Import, Export & Patchset Application
// ============================================================================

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
    let obj = root
        .as_object()
        .ok_or_else(|| "import_pyhf_json: top-level JSON must be an object".to_string())?;

    let channels = obj
        .get("channels")
        .and_then(Value::as_array)
        .ok_or_else(|| "import_pyhf_json: missing 'channels' array".to_string())?;
    if channels.is_empty() {
        return Err("import_pyhf_json: 'channels' array is empty".into());
    }
    let observations = obj
        .get("observations")
        .and_then(Value::as_array)
        .ok_or_else(|| "import_pyhf_json: missing 'observations' array".to_string())?;

    let mut obs_by_ch: HashMap<String, Vec<f64>> = HashMap::new();
    for obs in observations {
        let cname = obs
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| "import_pyhf_json: observation missing 'name'".to_string())?;
        let data = parse_f64_vec(
            obs.get("data")
                .ok_or_else(|| format!("import_pyhf_json: observation '{cname}' missing 'data'"))?,
            &format!("observations[{cname}].data"),
        )?;
        obs_by_ch.insert(cname.to_string(), data);
    }

    // Parse measurements[0].config (poi & parameter configs)
    #[derive(Default, Clone)]
    struct PyhfParamCfg {
        inits: Option<Vec<f64>>,
        bounds: Option<Vec<(f64, f64)>>,
        fixed: Option<bool>,
        auxdata: Option<Vec<f64>>,
        sigmas: Option<Vec<f64>>,
    }

    let mut param_cfgs: HashMap<String, PyhfParamCfg> = HashMap::new();
    let measurements = obj
        .get("measurements")
        .and_then(Value::as_array)
        .ok_or_else(|| "import_pyhf_json: missing 'measurements' array".to_string())?;
    let meas0 = measurements
        .first()
        .ok_or_else(|| "import_pyhf_json: 'measurements' array is empty".to_string())?;
    let cfg = meas0
        .get("config")
        .and_then(Value::as_object)
        .ok_or_else(|| "import_pyhf_json: measurements[0] missing 'config' object".to_string())?;
    let poi_name = match cfg.get("poi") {
        Some(Value::String(p)) if !p.trim().is_empty() => p.clone(),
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
    if let Some(plist_val) = cfg.get("parameters") {
        let plist = plist_val.as_array().ok_or_else(|| {
            "import_pyhf_json: measurements[0].config.parameters must be an array".to_string()
        })?;
        for (pi, p) in plist.iter().enumerate() {
            let pobj = p.as_object().ok_or_else(|| {
                format!(
                    "import_pyhf_json: measurements[0].config.parameters[{pi}] must be an object"
                )
            })?;
            let pname = pobj
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    format!(
                        "import_pyhf_json: measurements[0].config.parameters[{pi}] missing non-empty string 'name'"
                    )
                })?;
            let mut pc = PyhfParamCfg::default();
            if let Some(v) = pobj.get("inits") {
                pc.inits = Some(parse_f64_vec(
                    v,
                    &format!("import_pyhf_json: parameter '{pname}'.inits"),
                )?);
            }
            if let Some(b_val) = pobj.get("bounds") {
                let arr = b_val.as_array().ok_or_else(|| {
                    format!("import_pyhf_json: parameter '{pname}'.bounds must be an array of [lo, hi] pairs")
                })?;
                let mut bs = Vec::with_capacity(arr.len());
                for (bi, pair) in arr.iter().enumerate() {
                    let pa = pair.as_array().ok_or_else(|| {
                        format!(
                            "import_pyhf_json: parameter '{pname}'.bounds[{bi}] must be a [lo, hi] array"
                        )
                    })?;
                    if pa.len() != 2 {
                        return Err(format!(
                            "import_pyhf_json: parameter '{pname}'.bounds[{bi}] must have length 2, got {}",
                            pa.len()
                        ));
                    }
                    let lo = pa[0].as_f64().filter(|x| x.is_finite()).ok_or_else(|| {
                        format!(
                            "import_pyhf_json: parameter '{pname}'.bounds[{bi}][0] must be a finite number"
                        )
                    })?;
                    let hi = pa[1].as_f64().filter(|x| x.is_finite()).ok_or_else(|| {
                        format!(
                            "import_pyhf_json: parameter '{pname}'.bounds[{bi}][1] must be a finite number"
                        )
                    })?;
                    bs.push(validate_bound_pair(
                        lo,
                        hi,
                        &format!("import_pyhf_json: parameter '{pname}'.bounds[{bi}]"),
                    )?);
                }
                if !bs.is_empty() {
                    pc.bounds = Some(bs);
                }
            }
            if let Some(f_val) = pobj.get("fixed") {
                let fixed_bool = f_val.as_bool().ok_or_else(|| {
                    format!("import_pyhf_json: parameter '{pname}'.fixed must be a boolean")
                })?;
                pc.fixed = Some(fixed_bool);
            }
            if let Some(v) = pobj.get("auxdata") {
                pc.auxdata = Some(parse_f64_vec(
                    v,
                    &format!("import_pyhf_json: parameter '{pname}'.auxdata"),
                )?);
            }
            if let Some(v) = pobj.get("sigmas") {
                let sigs =
                    parse_f64_vec(v, &format!("import_pyhf_json: parameter '{pname}'.sigmas"))?;
                for (si, &sv) in sigs.iter().enumerate() {
                    if !(sv.is_finite() && sv > 0.0) {
                        return Err(format!(
                            "import_pyhf_json: parameter '{pname}'.sigmas[{si}] must be finite and > 0, got {sv}"
                        ));
                    }
                }
                pc.sigmas = Some(sigs);
            }
            param_cfgs.insert(pname.to_string(), pc);
        }
    }

    // Pass 1: build bins, observations, cells, and discover all parameters
    let mut bins: Vec<String> = Vec::new();
    let mut channel_of: Vec<String> = Vec::new();
    let mut n_obs: Vec<f64> = Vec::new();
    let mut cells: Vec<(String, String)> = Vec::new();
    let mut cell_bin: Vec<usize> = Vec::new();
    let mut rate: Vec<f64> = Vec::new();
    let mut is_signal: Vec<bool> = Vec::new();

    let mut lnn_names: Vec<String> = Vec::new();
    let mut rp_names: Vec<String> = Vec::new();
    let mut shapesys_names: Vec<String> = Vec::new();
    // Track per-modifier constraint categories (`PHYS-09`):
    // - `lumi_names`: Gaussian-constrained multiplicative scalar (default auxdata = 1.0)
    // - `unconstrained_names`: `normfactor` / `shapefactor` (NEVER receive a Gaussian constraint)
    let mut lumi_names: HashSet<String> = HashSet::new();
    let mut unconstrained_names: HashSet<String> = HashSet::new();
    unconstrained_names.insert(poi_name.clone());

    struct PyhfSampleRec<'a> {
        ch_name: String,
        ch_bins: Vec<usize>,
        cell_indices: Vec<usize>,
        data: Vec<f64>,
        modifiers: &'a [Value],
    }

    let mut sample_recs: Vec<PyhfSampleRec<'_>> = Vec::new();

    for ch in channels {
        let ch_name = ch
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| "import_pyhf_json: channel missing 'name'".to_string())?
            .to_string();
        let samples = ch
            .get("samples")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("import_pyhf_json: channel '{ch_name}' missing 'samples'"))?;
        let obs = obs_by_ch.get(&ch_name).ok_or_else(|| {
            format!("import_pyhf_json: missing observation for channel '{ch_name}'")
        })?;
        let nb = obs.len();
        if nb == 0 {
            return Err(format!("import_pyhf_json: channel '{ch_name}' has 0 bins"));
        }

        let mut ch_bins = Vec::with_capacity(nb);
        for (loc, &obs_v) in obs.iter().enumerate() {
            let b_idx = bins.len();
            ch_bins.push(b_idx);
            let bname = if nb == 1 {
                ch_name.clone()
            } else {
                format!("{ch_name}__b{}", loc + 1)
            };
            bins.push(bname);
            channel_of.push(ch_name.clone());
            n_obs.push(obs_v);
        }

        for s in samples {
            let sname = s
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("import_pyhf_json: sample in '{ch_name}' missing 'name'"))?
                .to_string();
            let sdata = parse_f64_vec(
                s.get("data").ok_or_else(|| {
                    format!("import_pyhf_json: sample '{sname}' in '{ch_name}' missing 'data'")
                })?,
                &format!("channels[{ch_name}].samples[{sname}].data"),
            )?;
            if sdata.len() != nb {
                return Err(format!(
                    "import_pyhf_json: sample '{sname}' in '{ch_name}' has {} bins, observation has {nb}",
                    sdata.len()
                ));
            }
            let modifiers: &[Value] = match s.get("modifiers") {
                None => &[],
                Some(v) => v.as_array().map(Vec::as_slice).ok_or_else(|| {
                    format!(
                        "import_pyhf_json: sample '{sname}' in '{ch_name}' field 'modifiers' must be an array"
                    )
                })?,
            };

            // Check if sample is scaled by the POI
            let mut sample_has_poi = false;
            for (mi, m) in modifiers.iter().enumerate() {
                let mobj = m.as_object().ok_or_else(|| {
                    format!(
                        "import_pyhf_json: modifier[{mi}] on sample '{sname}' in '{ch_name}' must be an object"
                    )
                })?;
                let mtype = mobj
                    .get("type")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        format!(
                            "import_pyhf_json: modifier[{mi}] on sample '{sname}' in '{ch_name}' missing string 'type'"
                        )
                    })?;
                let mname = mobj
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        format!(
                            "import_pyhf_json: modifier[{mi}] ('{mtype}') on sample '{sname}' in '{ch_name}' missing non-empty string 'name'"
                        )
                    })?;
                match mtype {
                    "normsys" | "histosys" => {
                        if !lnn_names.contains(&mname.to_string()) {
                            lnn_names.push(mname.to_string());
                        }
                    }
                    "normfactor" => {
                        unconstrained_names.insert(mname.to_string());
                        if mname == poi_name {
                            sample_has_poi = true;
                        } else if !lnn_names.contains(&mname.to_string())
                            && !rp_names.contains(&mname.to_string())
                        {
                            rp_names.push(mname.to_string());
                        }
                    }
                    "lumi" => {
                        lumi_names.insert(mname.to_string());
                        if !lnn_names.contains(&mname.to_string())
                            && !rp_names.contains(&mname.to_string())
                        {
                            rp_names.push(mname.to_string());
                        }
                    }
                    "shapefactor" => {
                        for loc in 0..nb {
                            let pname = format!("{mname}_bin{loc}");
                            unconstrained_names.insert(pname.clone());
                            if !rp_names.contains(&pname) && !lnn_names.contains(&pname) {
                                rp_names.push(pname);
                            }
                        }
                    }
                    "shapesys" => {
                        let dv = parse_f64_vec(
                            mobj.get("data").ok_or_else(|| {
                                format!("import_pyhf_json: shapesys '{mname}' missing 'data'")
                            })?,
                            &format!("shapesys[{mname}].data"),
                        )?;
                        for (loc, &delta) in dv.iter().enumerate() {
                            if delta > 0.0 && sdata.get(loc).copied().unwrap_or(0.0) > 0.0 {
                                let pname = format!("{mname}_bin{loc}");
                                if !shapesys_names.contains(&pname) {
                                    shapesys_names.push(pname);
                                }
                            }
                        }
                    }
                    "staterror" => {}
                    other => {
                        return Err(format!(
                            "import_pyhf_json: unsupported modifier type '{other}' on '{sname}'"
                        ));
                    }
                }
            }

            let mut cell_indices = Vec::with_capacity(nb);
            for (loc, &b_idx) in ch_bins.iter().enumerate() {
                let c_idx = cells.len();
                cell_indices.push(c_idx);
                cells.push((bins[b_idx].clone(), sname.clone()));
                cell_bin.push(b_idx);
                rate.push(sdata[loc]);
                is_signal.push(sample_has_poi);
            }

            sample_recs.push(PyhfSampleRec {
                ch_name: ch_name.clone(),
                ch_bins: ch_bins.clone(),
                cell_indices,
                data: sdata,
                modifiers,
            });
        }
    }

    let poi_in_model = is_signal.iter().any(|&s| s);
    if !poi_in_model {
        return Err(format!(
            "import_pyhf_json: POI '{poi_name}' is not referenced as a 'normfactor' modifier on any sample in the workspace"
        ));
    }
    // Ensure poi_name is not duplicated in rp_names or lnn_names
    rp_names.retain(|n| n != &poi_name);

    let n_lnn = lnn_names.len();
    let n_rp = rp_names.len();
    let mut names: Vec<String> = Vec::with_capacity(n_lnn + n_rp + shapesys_names.len() + 1);
    names.extend(lnn_names.iter().cloned());
    names.extend(rp_names.iter().cloned());
    names.extend(shapesys_names.iter().cloned());
    let poi_idx = names.len();
    names.push(poi_name.clone());

    let n_params = names.len();
    let n_bins = bins.len();
    let n_cells = cells.len();
    let param_index: HashMap<String, usize> = names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.clone(), i))
        .collect();

    let mut initial = vec![0.0; n_params];
    let mut bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); n_params];
    let mut gobs = vec![0.0; n_params];
    let gobs_bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); n_params];
    let mut constant: Vec<usize> = Vec::new();
    let mut constraints: Vec<Constraint> = Vec::new();
    let mut poisson: Vec<usize> = Vec::new();

    // Standard Gaussian constraints for all normsys/histosys nuisances
    for k in 0..n_lnn {
        initial[k] = 0.0;
        gobs[k] = 0.0;
        constraints.push(Constraint {
            index: k,
            mean: 0.0,
            sigma_down: 1.0,
            sigma_up: 1.0,
        });
    }
    // rateParams default initial = 1.0
    for k in n_lnn..n_lnn + n_rp {
        initial[k] = 1.0;
        bounds[k] = (0.0, f64::INFINITY);
    }
    // POI default initial = 1.0, bounds = [0, inf)
    initial[poi_idx] = 1.0;
    bounds[poi_idx] = (0.0, f64::INFINITY);

    // Apply measurement parameter configurations in deterministic `names` order (REV-ARCH-15).
    // Supports both scalar parameter names and per-bin vector configs (`<base>_bin<loc>`).
    let mut ignored_unconstrained_cfg: Vec<String> = Vec::new();
    for (k, pname) in names.iter().enumerate() {
        let (pc, slot) = if let Some(pc) = param_cfgs.get(pname) {
            (pc, 0usize)
        } else if let Some((base, suffix)) = pname.rsplit_once("_bin") {
            if let (Ok(loc), Some(pc)) = (suffix.parse::<usize>(), param_cfgs.get(base)) {
                (pc, loc)
            } else {
                continue;
            }
        } else {
            continue;
        };
        if let Some(inits) = &pc.inits {
            if let Some(&v) = inits.get(slot).or_else(|| inits.first()) {
                initial[k] = v;
            }
        }
        if let Some(bs) = &pc.bounds {
            if let Some(&b) = bs.get(slot).or_else(|| bs.first()) {
                bounds[k] = validate_bound_pair(
                    b.0,
                    b.1,
                    &format!("import_pyhf_json: parameter '{pname}'"),
                )?;
            }
        }
        if pc.fixed == Some(true) && !constant.contains(&k) {
            constant.push(k);
        }

        // `PHYS-09`: Never attach a Gaussian constraint to unconstrained `normfactor`/`shapefactor`
        // modifiers (pyhf's unconstrained paramset ignores `auxdata`/`sigmas`), and default missing
        // `auxdata` per modifier type (0.0 for normsys/histosys, 1.0 for lumi/shapesys).
        let is_lumi = lumi_names.contains(pname);
        let is_unconstrained = !is_lumi && unconstrained_names.contains(pname);
        if is_unconstrained {
            if (pc.sigmas.is_some() || pc.auxdata.is_some())
                && !ignored_unconstrained_cfg.contains(pname)
            {
                ignored_unconstrained_cfg.push(pname.clone());
            }
            continue;
        }

        let is_norm_or_histo = k < n_lnn;
        let is_shapesys = k >= n_lnn + n_rp && k != poi_idx;
        let default_aux = if is_norm_or_histo { 0.0 } else { 1.0 };

        if let Some(aux) = &pc.auxdata {
            if let Some(&a0) = aux.get(slot).or_else(|| aux.first()) {
                gobs[k] = a0;
                if let Some(existing) = constraints.iter_mut().find(|c| c.index == k) {
                    existing.mean = a0;
                }
            }
        }
        if !is_shapesys {
            if let Some(sigs) = &pc.sigmas {
                if let Some(&sig0) = sigs.get(slot).or_else(|| sigs.first()) {
                    if sig0 > 0.0 {
                        let mean = pc
                            .auxdata
                            .as_ref()
                            .and_then(|a| a.get(slot).or_else(|| a.first()).copied())
                            .unwrap_or(default_aux);
                        gobs[k] = mean;
                        let c = Constraint {
                            index: k,
                            mean,
                            sigma_down: sig0,
                            sigma_up: sig0,
                        };
                        match constraints.iter_mut().find(|x| x.index == k) {
                            Some(existing) => *existing = c,
                            None => constraints.push(c),
                        }
                    }
                }
            }
        }
    }

    // Pass 2: build LnN columns, rate_param maps, templates, BB-lite staterror, and shapesys CellStats
    let mut lnn_entries: Vec<Vec<(u32, f64, f64)>> = vec![Vec::new(); n_lnn];
    let mut cell_rate_params: Vec<Vec<usize>> = vec![Vec::new(); n_cells];
    let mut rate_param_cells: Vec<Vec<usize>> = vec![Vec::new(); n_rp];
    let mut cell_yield_scale: Vec<YieldScale> = vec![YieldScale::One; n_cells];
    let mut templates: Vec<Template> = Vec::new();
    let mut cell_stats: Vec<CellStat> = Vec::new();
    let mut bb = vec![false; n_bins];
    let mut rel_err = vec![0.0; n_cells];
    let mut shapesys_n_set: HashMap<usize, f64> = HashMap::new();
    let mut asym_normsys_warned: Vec<String> = Vec::new();
    let mut staterror_channels_warned: Vec<String> = Vec::new();

    for rec in &sample_recs {
        let nb = rec.data.len();
        let mut histosys_mods: Vec<(&str, Vec<f64>, Vec<f64>)> = Vec::new();
        let mut staterror_vals: Option<Vec<f64>> = None;

        for m in rec.modifiers {
            let mtype = m.get("type").and_then(Value::as_str).unwrap_or("");
            let mname = m.get("name").and_then(Value::as_str).unwrap_or("");
            match mtype {
                "normfactor" => {
                    if mname == poi_name {
                        for &c in &rec.cell_indices {
                            cell_yield_scale[c] = YieldScale::Param(poi_idx);
                        }
                    } else if let Some(&p_idx) = param_index.get(mname) {
                        if p_idx >= n_lnn && p_idx < n_lnn + n_rp {
                            let rp_j = p_idx - n_lnn;
                            for &c in &rec.cell_indices {
                                if !cell_rate_params[c].contains(&rp_j) {
                                    cell_rate_params[c].push(rp_j);
                                    rate_param_cells[rp_j].push(c);
                                }
                            }
                        }
                    }
                }
                "lumi" => {
                    if let Some(&p_idx) = param_index.get(mname) {
                        if p_idx >= n_lnn && p_idx < n_lnn + n_rp {
                            let rp_j = p_idx - n_lnn;
                            for &c in &rec.cell_indices {
                                if !cell_rate_params[c].contains(&rp_j) {
                                    cell_rate_params[c].push(rp_j);
                                    rate_param_cells[rp_j].push(c);
                                }
                            }
                            // Require explicit lumi constraint configuration (sigmas & auxdata) in measurements;
                            // never silently invent a default 0.017 uncertainty (EXT-37).
                            let has_lumi_cfg = param_cfgs.get(mname).is_some_and(|pc| {
                                pc.sigmas.as_ref().is_some_and(|s| !s.is_empty())
                                    && pc.auxdata.as_ref().is_some_and(|a| !a.is_empty())
                            });
                            if !has_lumi_cfg || !constraints.iter().any(|c| c.index == p_idx) {
                                return Err(format!(
                                    "import_pyhf_json: 'lumi' modifier '{mname}' requires explicit 'sigmas' and 'auxdata' in measurements[0].config.parameters"
                                ));
                            }
                        }
                    }
                }
                "shapefactor" => {
                    for (loc, &c) in rec.cell_indices.iter().enumerate() {
                        let pname = format!("{mname}_bin{loc}");
                        if let Some(&p_idx) = param_index.get(&pname) {
                            if p_idx >= n_lnn && p_idx < n_lnn + n_rp {
                                let rp_j = p_idx - n_lnn;
                                if !cell_rate_params[c].contains(&rp_j) {
                                    cell_rate_params[c].push(rp_j);
                                    rate_param_cells[rp_j].push(c);
                                }
                            }
                        }
                    }
                }
                "normsys" => {
                    let Some(&k) = param_index.get(mname) else {
                        continue;
                    };
                    if k >= n_lnn {
                        continue;
                    }
                    let d = m.get("data").and_then(Value::as_object).ok_or_else(|| {
                        format!("import_pyhf_json: normsys '{mname}' missing 'data'")
                    })?;
                    let hi = d.get("hi").and_then(Value::as_f64).ok_or_else(|| {
                        format!("import_pyhf_json: normsys '{mname}' missing 'hi'")
                    })?;
                    let lo = d.get("lo").and_then(Value::as_f64).ok_or_else(|| {
                        format!("import_pyhf_json: normsys '{mname}' missing 'lo'")
                    })?;
                    if !(hi > 0.0 && lo > 0.0) {
                        return Err(format!(
                            "import_pyhf_json: normsys '{mname}' requires hi > 0 and lo > 0"
                        ));
                    }
                    let (lhi, llo) = (hi.ln(), -lo.ln());
                    if (lhi - llo).abs() > 1e-9 && !asym_normsys_warned.iter().any(|s| s == mname) {
                        asym_normsys_warned.push(mname.to_string());
                    }
                    for &c in &rec.cell_indices {
                        lnn_entries[k].push((c as u32, lhi, llo));
                    }
                }
                "histosys" => {
                    let d = m.get("data").and_then(Value::as_object).ok_or_else(|| {
                        format!("import_pyhf_json: histosys '{mname}' missing 'data'")
                    })?;
                    let hi = parse_f64_vec(
                        d.get("hi_data").ok_or_else(|| {
                            format!("import_pyhf_json: histosys '{mname}' missing 'hi_data'")
                        })?,
                        &format!("histosys[{mname}].hi_data"),
                    )?;
                    let lo = parse_f64_vec(
                        d.get("lo_data").ok_or_else(|| {
                            format!("import_pyhf_json: histosys '{mname}' missing 'lo_data'")
                        })?,
                        &format!("histosys[{mname}].lo_data"),
                    )?;
                    if hi.len() != nb || lo.len() != nb {
                        return Err(format!(
                            "import_pyhf_json: histosys '{mname}' length mismatch (got {}/{}, expected {nb})",
                            hi.len(),
                            lo.len()
                        ));
                    }
                    histosys_mods.push((mname, hi, lo));
                }
                "staterror" => {
                    let unc = parse_f64_vec(
                        m.get("data").ok_or_else(|| {
                            format!("import_pyhf_json: staterror '{mname}' missing 'data'")
                        })?,
                        &format!("staterror[{mname}].data"),
                    )?;
                    if unc.len() != nb {
                        return Err(format!(
                            "import_pyhf_json: staterror '{mname}' has {} bins, expected {nb}",
                            unc.len()
                        ));
                    }
                    if unc.iter().any(|&u| u > 0.0)
                        && !staterror_channels_warned.contains(&rec.ch_name)
                    {
                        staterror_channels_warned.push(rec.ch_name.clone());
                    }
                    staterror_vals = Some(unc);
                }
                "shapesys" => {
                    let dv = parse_f64_vec(
                        m.get("data").ok_or_else(|| {
                            format!("import_pyhf_json: shapesys '{mname}' missing 'data'")
                        })?,
                        &format!("shapesys[{mname}].data"),
                    )?;
                    if dv.len() != nb {
                        return Err(format!(
                            "import_pyhf_json: shapesys '{mname}' has {} bins, expected {nb}",
                            dv.len()
                        ));
                    }
                    for (loc, &delta) in dv.iter().enumerate() {
                        if delta > 0.0 && rec.data[loc] > 0.0 {
                            let pname = format!("{mname}_bin{loc}");
                            if let Some(&p_idx) = param_index.get(&pname) {
                                let n_eff = (rec.data[loc] / delta).powi(2);
                                let n_use = *shapesys_n_set.entry(p_idx).or_insert(n_eff);
                                initial[p_idx] = n_use;
                                gobs[p_idx] = n_use;
                                bounds[p_idx] = (0.0, f64::INFINITY);
                                if !poisson.contains(&p_idx) {
                                    poisson.push(p_idx);
                                }
                                cell_stats.push(CellStat {
                                    param: p_idx,
                                    cell: rec.cell_indices[loc],
                                    poisson: Some(n_use),
                                });
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // Handle histosys template and staterror relative errors
        if !histosys_mods.is_empty() {
            let raw_int: f64 = rec.data.iter().sum();
            let integral = if raw_int > 0.0 { raw_int } else { 1.0 };
            for &c in &rec.cell_indices {
                rate[c] = integral;
            }
            let mut t_err = vec![0.0; nb];
            if let Some(ref unc) = staterror_vals {
                for (loc, &u) in unc.iter().enumerate() {
                    if u > 0.0 {
                        bb[rec.ch_bins[loc]] = true;
                        let r_e = u / integral;
                        rel_err[rec.cell_indices[loc]] = r_e;
                        t_err[loc] = r_e;
                    }
                }
            }
            let mut morphs = Vec::with_capacity(histosys_mods.len());
            for (mname, hi, lo) in histosys_mods {
                let Some(&p_idx) = param_index.get(mname) else {
                    continue;
                };
                let mut diff = vec![0.0; nb];
                let mut sum = vec![0.0; nb];
                for b in 0..nb {
                    let hd = hi[b] - rec.data[b];
                    let ld = lo[b] - rec.data[b];
                    diff[b] = hd - ld;
                    sum[b] = hd + ld;
                }
                morphs.push(Morph {
                    name: mname.to_string(),
                    param: p_idx,
                    scale: 1.0,
                    region: 1.0,
                    diff,
                    sum,
                });
            }
            templates.push(Template {
                cells: rec.cell_indices.clone(),
                h0: rec.data.clone(),
                morphs,
                mode: TemplateMode::Unnormalized,
                log: false,
                integral,
                err: t_err,
            });
        } else if let Some(ref unc) = staterror_vals {
            let needs_zero_bin_template = unc
                .iter()
                .enumerate()
                .any(|(loc, &u)| u > 0.0 && rec.data[loc] <= 0.0);
            let raw_int: f64 = rec.data.iter().sum();
            if needs_zero_bin_template && raw_int > 0.0 {
                // Preserve MC error on zero-yield bins via an unmorphed Template carrying total integral
                for &c in &rec.cell_indices {
                    rate[c] = raw_int;
                }
                let mut t_err = vec![0.0; nb];
                for (loc, &u) in unc.iter().enumerate() {
                    if u > 0.0 {
                        bb[rec.ch_bins[loc]] = true;
                        let r_e = u / raw_int;
                        rel_err[rec.cell_indices[loc]] = r_e;
                        t_err[loc] = r_e;
                    }
                }
                templates.push(Template {
                    cells: rec.cell_indices.clone(),
                    h0: rec.data.clone(),
                    morphs: Vec::new(),
                    mode: TemplateMode::Unnormalized,
                    log: false,
                    integral: raw_int,
                    err: t_err,
                });
            } else {
                for (loc, &u) in unc.iter().enumerate() {
                    if u > 0.0 {
                        bb[rec.ch_bins[loc]] = true;
                        let c = rec.cell_indices[loc];
                        if rate[c] > 0.0 {
                            rel_err[c] = u / rate[c];
                        }
                    }
                }
            }
        }
    }

    // Finalize LnNColumns
    let mut lnn: Vec<LnNColumn> = Vec::with_capacity(n_lnn);
    for entries in &mut lnn_entries {
        entries.sort_by_key(|&(c, _, _)| c);
        entries.dedup_by_key(|e| e.0);
        let mut col = LnNColumn::default();
        for &(c, lhi, llo) in entries.iter() {
            col.cells.push(c);
            col.log_hi.push(lhi);
            col.log_lo.push(llo);
            col.avg.push(0.5 * (lhi + llo));
            col.halfdiff.push(0.5 * (lhi - llo));
        }
        lnn.push(col);
    }
    for v in &mut cell_rate_params {
        v.sort_unstable();
        v.dedup();
    }
    for v in &mut rate_param_cells {
        v.sort_unstable();
        v.dedup();
    }

    let bb_names: Vec<String> = bins
        .iter()
        .zip(&channel_of)
        .map(|(b, ch)| {
            let k = if b == ch {
                0
            } else {
                b.rsplit("__b")
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(1)
                    .saturating_sub(1)
            };
            format!("prop_bin{ch}_bin{k}")
        })
        .collect();

    let mut warnings: Vec<String> = Vec::new();
    if !asym_normsys_warned.is_empty() {
        warnings.push(format!(
            "pyhf import approximation: asymmetric normsys systematic(s) [{}] imported as Combine AsymPow lnN \
             (Combine uses log-normal smoothstep in |theta|<0.5 vs pyhf's code4 polynomial interpolation in |alpha|<1)",
            asym_normsys_warned.join(", ")
        ));
    }
    if !staterror_channels_warned.is_empty() {
        warnings.push(format!(
            "pyhf import approximation: staterror in channel(s) [{}] imported as Combine Barlow-Beeston-lite autoMCStats \
             (Combine recomputes relative MC error dynamically as yields scale with mu vs pyhf's fixed nominal relative error; \
             per-sample staterror modifiers in the same channel are merged per bin)",
            staterror_channels_warned.join(", ")
        ));
    }
    if !ignored_unconstrained_cfg.is_empty() {
        warnings.push(format!(
            "pyhf import: ignored 'sigmas'/'auxdata' on unconstrained modifier(s) [{}] \
             (normfactor/shapefactor parameters are unconstrained in pyhf)",
            ignored_unconstrained_cfg.join(", ")
        ));
    }

    Ok((
        Model::from_parts(
            crate::model::ModelStructure {
                bins,
                cells,
                cell_bin,
                rate,
                is_signal,
                lnn_names,
                lnn,
                rp_names,
                cell_rate_params,
                rate_param_cells,
                n_lnn,
                n_rp,
                rel_err,
                groups: Vec::new(),
                templates,
                cell_stats,
                formulas: Vec::new(),
                channel_of,
                cell_yield_scale,
                yield_exprs: Vec::new(),
                bb_names,
                formula_constraints: Vec::new(),
                exotic_constraints: Vec::new(),
                param_attributes: vec![Vec::new(); n_params],
            },
            crate::model::ModelOverlay {
                n_obs,
                poi: poi_name,
                names,
                initial,
                bounds,
                constraints,
                poisson,
                gobs,
                gobs_bounds,
                bb,
                bb_range: None,
                bb_gobs: vec![0.0; n_bins],
                constant,
                r_max: None,
                pois: vec![poi_idx],
                channel_mask: vec![false; n_bins],
                bb_initial: vec![0.0; n_bins],
                bb_bounds: vec![None; n_bins],
                bb_frozen: vec![None; n_bins],
                ignored_constraints: Vec::new(),
                flat_param_prior: false,
                mc_stat_model: Default::default(),
            },
        ),
        warnings,
    ))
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
    let channels = group_channels(model);
    let (nom_shapes, cell_template) = nominal_template_shapes(model);
    let poisson_set: HashSet<usize> = model.poisson.iter().copied().collect();
    let const_set: HashSet<usize> = model.constant.iter().copied().collect();

    // -------------------------------------------------------------------------
    // Pre-flight exactness validation (`EXT-21`): refuse constructs pyhf cannot represent
    // -------------------------------------------------------------------------
    if let Some(ye) = model.yield_exprs.first() {
        return Err(EngineError::unsupported(
            "pyhf_yield_formula",
            format!(
                "export_pyhf_json: cannot represent yield formula '{}' ({}) in pyhf v1.0.0 (pyhf has no formula modifier); use HS3 v0.2 (--to-hs3) for exact export",
                ye.name,
                expr_to_string(&ye.expr)
            ),
        ));
    }
    if let Some(fc) = model.formula_constraints.first() {
        return Err(EngineError::unsupported(
            "pyhf_formula_constraint",
            format!(
                "export_pyhf_json: cannot represent formula constraint '{}' ({}) in pyhf v1.0.0 (pyhf has no formula constraint); use HS3 v0.2 (--to-hs3) for exact export",
                fc.name,
                expr_to_string(&fc.expr)
            ),
        ));
    }
    if let Some(ex) = model.exotic_constraints.first() {
        return Err(EngineError::unsupported(
            "pyhf_exotic_constraint",
            format!(
                "export_pyhf_json: cannot represent exotic constraint '{}' in pyhf v1.0.0; use HS3 v0.2 (--to-hs3) for exact export",
                ex.name()
            ),
        ));
    }
    if model.channel_mask.iter().any(|&m| m) {
        let masked_chs: Vec<String> = channels
            .iter()
            .filter(|(_, bins)| bins.iter().any(|&b| model.channel_mask[b]))
            .map(|(ch, _)| ch.clone())
            .collect();
        return Err(EngineError::unsupported(
            "pyhf_masked_channel",
            format!(
                "export_pyhf_json: cannot represent masked channel(s) [{}] in pyhf v1.0.0; use HS3 v0.2 (--to-hs3) for exact export",
                masked_chs.join(", ")
            ),
        ));
    }
    for c in &model.constraints {
        if c.is_asymmetric() {
            let pname = model
                .names
                .get(c.index)
                .map(String::as_str)
                .unwrap_or("<unknown>");
            return Err(EngineError::unsupported(
                "pyhf_asymmetric_constraint",
                format!(
                    "export_pyhf_json: cannot represent asymmetric bifurcated Gaussian constraint on parameter '{pname}' (sigma_down={}, sigma_up={}) in pyhf v1.0.0; use HS3 v0.2 (--to-hs3) for exact export",
                    c.sigma_down, c.sigma_up
                ),
            ));
        }
    }
    if !model.ignored_constraints.is_empty() {
        let ignored_names: Vec<&str> = model
            .ignored_constraints
            .iter()
            .filter_map(|&k| model.names.get(k).map(String::as_str))
            .collect();
        return Err(EngineError::unsupported(
            "pyhf_ignored_constraint",
            format!(
                "export_pyhf_json: cannot represent ignored constraint(s) [{}] in pyhf v1.0.0; use HS3 v0.2 (--to-hs3) for exact export",
                ignored_names.join(", ")
            ),
        ));
    }
    // Refuse Combine `gmN` systematics (`rateParam` with Poisson constraint)
    for rp_j in 0..model.n_rp {
        let p_idx = model.n_lnn + rp_j;
        if poisson_set.contains(&p_idx) {
            let rp_name = model
                .rp_names
                .get(rp_j)
                .map(String::as_str)
                .unwrap_or("<gmN>");
            let n_gmn = model.gobs.get(p_idx).copied().unwrap_or(0.0);
            return Err(EngineError::unsupported(
                "pyhf_gmn",
                format!(
                    "export_pyhf_json: cannot faithfully represent Combine 'gmN' systematic '{rp_name}' (N={n_gmn}) in pyhf v1.0.0 (pyhf has no exact equivalent for Combine gmN event-count/cross-channel Poisson systematics); use HS3 v0.2 (--to-hs3) for exact export"
                ),
            ));
        }
        // `PHYS-10`: Refuse Gaussian-constrained non-`lumi` `rateParam`s rather than silently
        // exporting them as unconstrained `normfactor`s (pyhf ignores `auxdata`/`sigmas` on `normfactor`).
        if let Some(c) = model.constraints.iter().find(|c| c.index == p_idx) {
            let rp_name = model
                .rp_names
                .get(rp_j)
                .map(String::as_str)
                .unwrap_or("<rateParam>");
            let rp_active = !model.rate_param_cells[rp_j].is_empty()
                || model
                    .formulas
                    .iter()
                    .any(|f| !f.cells.is_empty() && f.args.contains(&p_idx));
            if rp_active && rp_name != "lumi" {
                return Err(EngineError::unsupported(
                    "pyhf_constrained_rate_param",
                    format!(
                        "export_pyhf_json: cannot faithfully represent Gaussian-constrained rateParam '{rp_name}' \
                         (mean={}, sigma={}) in pyhf v1.0.0 (pyhf 'normfactor' is unconstrained and ignores \
                         auxdata/sigmas; only 'lumi' supports a Gaussian constraint); use HS3 v0.2 (--to-hs3) for exact export",
                        c.mean, c.sigma_up
                    ),
                ));
            }
        }
    }
    // Also refuse Gaussian-constrained non-`lumi` POIs exported as `normfactor` (`PHYS-10`).
    for &poi_idx in &model.pois {
        if let Some(c) = model.constraints.iter().find(|c| c.index == poi_idx) {
            let pname = model
                .names
                .get(poi_idx)
                .map(String::as_str)
                .unwrap_or("<poi>");
            if pname != "lumi" {
                return Err(EngineError::unsupported(
                    "pyhf_constrained_poi",
                    format!(
                        "export_pyhf_json: cannot faithfully represent Gaussian-constrained POI '{pname}' \
                         (mean={}, sigma={}) in pyhf v1.0.0 (pyhf 'normfactor' is unconstrained); \
                         use HS3 v0.2 (--to-hs3) for exact export",
                        c.mean, c.sigma_up
                    ),
                ));
            }
        }
    }
    // Refuse Combine per-process `autoMCStats` (`CellStat` Gaussian below-threshold OR Combine `prop_bin*` Poisson)
    for cs in &model.cell_stats {
        let pname = model
            .names
            .get(cs.param)
            .map(String::as_str)
            .unwrap_or("<cell_stat>");
        if cs.poisson.is_none() {
            return Err(EngineError::unsupported(
                "pyhf_per_process_mc_stats",
                format!(
                    "export_pyhf_json: cannot faithfully represent Combine per-process Gaussian autoMCStats parameter '{pname}' in pyhf v1.0.0; use HS3 v0.2 (--to-hs3) for exact export"
                ),
            ));
        }
        if pname.starts_with("prop_bin") {
            return Err(EngineError::unsupported(
                "pyhf_per_process_mc_stats",
                format!(
                    "export_pyhf_json: cannot faithfully represent Combine Poisson-regime per-process autoMCStats parameter '{pname}' in pyhf v1.0.0 (pyhf shapesys semantics differ and collide across processes); use HS3 v0.2 (--to-hs3) for exact export"
                ),
            ));
        }
    }

    let lnn_maps: Vec<HashMap<usize, (f64, f64)>> = model
        .lnn
        .iter()
        .map(|col| {
            col.cells
                .iter()
                .enumerate()
                .map(|(i, &c)| (c as usize, (col.log_hi[i], col.log_lo[i])))
                .collect()
        })
        .collect();

    // Parameters referenced by any Template morph (cannot be promoted to a flat normfactor)
    let morph_params: HashSet<usize> = model
        .templates
        .iter()
        .flat_map(|t| t.morphs.iter().map(|m| m.param))
        .collect();

    // Detect uniform flat `lnU` nuisances that map EXACTLY to a bounded `pyhf` `normfactor`
    // (`inits = [1.0]`, `bounds = [[lo, hi]]`) with zero likelihood distortion.
    // Refuse any non-uniform/morphed flat `lnU` rather than silently adding a Gaussian constraint!
    let mut flat_lnu_bounds: HashMap<usize, (f64, f64)> = HashMap::new();
    for k in 0..model.n_lnn {
        if !model.is_flat(k) {
            continue;
        }
        let col = &model.lnn[k];
        if col.cells.is_empty() {
            continue;
        }
        let lnn_name = model
            .lnn_names
            .get(k)
            .map(String::as_str)
            .unwrap_or("<lnU>");
        if morph_params.contains(&k) {
            return Err(EngineError::unsupported(
                "pyhf_flat_shape",
                format!(
                    "export_pyhf_json: cannot faithfully represent flat shape nuisance '{lnn_name}' (`shapeU`) in pyhf v1.0.0 (pyhf histosys always adds a unit Gaussian constraint); use HS3 v0.2 (--to-hs3) for exact export"
                ),
            ));
        }
        let (lhi0, llo0) = (col.log_hi[0], col.log_lo[0]);
        if lhi0.abs() < 1e-15 && llo0.abs() < 1e-15 {
            continue;
        }
        let uniform_globally = col
            .log_hi
            .iter()
            .zip(&col.log_lo)
            .all(|(&a, &b)| (a - lhi0).abs() < 1e-14 && (b - llo0).abs() < 1e-14);
        if uniform_globally {
            let hi_val = lhi0.exp();
            let lo_val = (-llo0).exp();
            let (lo, hi) = if lo_val <= hi_val {
                (lo_val, hi_val)
            } else {
                (hi_val, lo_val)
            };
            flat_lnu_bounds.insert(k, (lo, hi));
        } else {
            return Err(EngineError::unsupported(
                "pyhf_nonuniform_lnu",
                format!(
                    "export_pyhf_json: cannot faithfully represent non-uniform flat 'lnU' systematic '{lnn_name}' in pyhf v1.0.0 (pyhf normsys adds a unit Gaussian constraint); use HS3 v0.2 (--to-hs3) for exact export"
                ),
            ));
        }
    }

    // Validate `rateParam` formulas: allow ONLY exact pure constant / linear single-parameter scaling
    // (`c` or `c * @0` with `c > 0`, non-Poisson), refusing all general/nonlinear formulas (`EXT-21`).
    let mut formula_linear: Vec<Option<(f64, Option<usize>)>> =
        Vec::with_capacity(model.formulas.len());
    for fm in &model.formulas {
        if fm.cells.is_empty() {
            formula_linear.push(None);
            continue;
        }
        let Some((cscale, param_opt)) = extract_linear_single_param_formula(&fm.expr, &fm.args)
        else {
            let arg_names: Vec<&str> = fm
                .args
                .iter()
                .filter_map(|&k| model.names.get(k).map(String::as_str))
                .collect();
            return Err(EngineError::unsupported(
                "pyhf_rate_param_formula",
                format!(
                    "export_pyhf_json: cannot represent rateParam formula '{}' = '{}' (args: [{}]) in pyhf v1.0.0 (pyhf has no formula modifier); use HS3 v0.2 (--to-hs3) for exact export",
                    fm.name,
                    expr_to_string(&fm.expr),
                    arg_names.join(", ")
                ),
            ));
        };
        if !(cscale.is_finite() && cscale > 0.0) {
            return Err(EngineError::unsupported(
                "pyhf_rate_param_formula",
                format!(
                    "export_pyhf_json: cannot represent rateParam formula '{}' = '{}' with non-positive scale {cscale} in pyhf v1.0.0; use HS3 v0.2 (--to-hs3) for exact export",
                    fm.name,
                    expr_to_string(&fm.expr)
                ),
            ));
        }
        if let Some(pk) = param_opt {
            if poisson_set.contains(&pk) {
                let pname = model.names.get(pk).map(String::as_str).unwrap_or("<param>");
                return Err(EngineError::unsupported(
                    "pyhf_rate_param_formula",
                    format!(
                        "export_pyhf_json: cannot represent rateParam formula '{}' referencing Poisson parameter '{pname}' in pyhf v1.0.0; use HS3 v0.2 (--to-hs3) for exact export",
                        fm.name
                    ),
                ));
            }
        }
        formula_linear.push(Some((cscale, param_opt)));
    }

    let mut ch_json: Vec<Value> = Vec::with_capacity(channels.len());
    let mut obs_json: Vec<Value> = Vec::with_capacity(channels.len());
    let mut emitted_params: HashSet<String> = HashSet::new();
    emitted_params.insert(model.poi.clone());
    // Track shapesys modifier names globally so collisions across channels/samples fail loudly
    let mut shapesys_owner: HashMap<String, (String, String)> = HashMap::new();
    // Collect explicit approximation warnings deterministically
    let mut asym_lnn_warned: Vec<String> = Vec::new();
    let mut staterror_channels_warned: Vec<String> = Vec::new();
    let mut shape_interp_warned: Vec<String> = Vec::new();

    for (ch_name, ch_bins) in &channels {
        let nb = ch_bins.len();
        let bin_to_loc: HashMap<usize, usize> = ch_bins
            .iter()
            .enumerate()
            .map(|(loc, &b)| (b, loc))
            .collect();

        let mut proc_order: Vec<String> = Vec::new();
        let mut proc_cells: HashMap<String, Vec<Option<usize>>> = HashMap::new();
        for (c, (_, proc_name)) in model.cells.iter().enumerate() {
            if let Some(&loc) = bin_to_loc.get(&model.cell_bin[c]) {
                let slots = proc_cells.entry(proc_name.clone()).or_insert_with(|| {
                    proc_order.push(proc_name.clone());
                    vec![None; nb]
                });
                slots[loc] = Some(c);
            }
        }

        let mut samples_out: Vec<Value> = Vec::new();
        for proc_name in &proc_order {
            let slots = proc_cells
                .get(proc_name)
                .cloned()
                .unwrap_or_else(|| vec![None; nb]);
            let present_cells: Vec<usize> = slots.iter().filter_map(|&oc| oc).collect();

            // Validate linear formula uniformity & non-duplication across this sample's cells
            let mut formula_const_scales = vec![1.0; nb];
            let mut formula_nf_params: Vec<usize> = Vec::new();
            for (fi, fm) in model.formulas.iter().enumerate() {
                let Some((cscale, param_opt)) = formula_linear[fi] else {
                    continue;
                };
                let touched = present_cells
                    .iter()
                    .filter(|c| fm.cells.contains(c))
                    .count();
                if touched == 0 {
                    continue;
                }
                if param_opt.is_some() && touched != present_cells.len() {
                    return Err(EngineError::unsupported(
                        "pyhf_partial_bin_formula",
                        format!(
                            "export_pyhf_json: rateParam formula '{}' applies to only {touched}/{} bins of sample '{proc_name}' in channel '{ch_name}' (pyhf normfactor scales all bins equally); use HS3 v0.2 (--to-hs3) for exact export",
                            fm.name,
                            present_cells.len()
                        ),
                    ));
                }
                for (loc, &opt_c) in slots.iter().enumerate() {
                    if let Some(c) = opt_c {
                        if fm.cells.contains(&c) {
                            formula_const_scales[loc] *= cscale;
                        }
                    }
                }
                if let Some(pk) = param_opt {
                    let already_on_sample = formula_nf_params.contains(&pk)
                        || present_cells.iter().any(|&c| {
                            matches!(model.cell_yield_scale[c], YieldScale::Param(k) if k == pk)
                                || model.cell_rate_params[c]
                                    .iter()
                                    .any(|&rp_j| model.n_lnn + rp_j == pk)
                        });
                    if already_on_sample {
                        let pname = model.names.get(pk).map(String::as_str).unwrap_or("<param>");
                        return Err(EngineError::unsupported(
                            "pyhf_quadratic_formula",
                            format!(
                                "export_pyhf_json: rateParam formula '{}' multiplies sample '{proc_name}' in '{ch_name}' by parameter '{pname}' which already scales that sample (quadratic scaling is not representable in pyhf v1.0.0); use HS3 v0.2 (--to-hs3) for exact export",
                                fm.name
                            ),
                        ));
                    }
                    formula_nf_params.push(pk);
                }
            }

            let mut data = vec![0.0; nb];
            let mut errors = vec![0.0; nb];
            for (loc, &opt_c) in slots.iter().enumerate() {
                if let Some(c) = opt_c {
                    let scale_loc = formula_const_scales[loc];
                    data[loc] = model.rate[c] * nom_shapes[c] * scale_loc;
                    errors[loc] = model.rel_err[c] * model.rate[c] * scale_loc;
                }
            }

            let mut modifiers: Vec<Value> = Vec::new();

            // 1. YieldScale::Param (POI) -> normfactor (deterministic parameter-index order)
            let mut ys_params: Vec<usize> = Vec::new();
            for &opt_c in &slots {
                if let Some(c) = opt_c {
                    if let YieldScale::Param(k) = model.cell_yield_scale[c] {
                        if !ys_params.contains(&k) {
                            ys_params.push(k);
                        }
                    }
                }
            }
            ys_params.sort_unstable();
            let mut emitted_nf_for_sample: HashSet<String> = HashSet::new();
            for k in ys_params {
                if let Some(pname) = model.names.get(k) {
                    emitted_params.insert(pname.clone());
                    if emitted_nf_for_sample.insert(pname.clone()) {
                        modifiers.push(json!({
                            "name": pname,
                            "type": "normfactor",
                            "data": null,
                        }));
                    }
                }
            }

            // 2. Non-gmN rateParams + linear single-param formula params -> normfactor (or lumi)
            let mut seen_rps: Vec<usize> = Vec::new();
            for &opt_c in &slots {
                if let Some(c) = opt_c {
                    for &rp_j in &model.cell_rate_params[c] {
                        if !seen_rps.contains(&rp_j) {
                            seen_rps.push(rp_j);
                        }
                    }
                }
            }
            seen_rps.sort_unstable();

            let mut nf_param_indices: Vec<usize> =
                seen_rps.iter().map(|&rp_j| model.n_lnn + rp_j).collect();
            for pk in formula_nf_params {
                if !nf_param_indices.contains(&pk) {
                    nf_param_indices.push(pk);
                }
            }
            nf_param_indices.sort_unstable();

            for p_idx in nf_param_indices {
                let Some(pname) = model.names.get(p_idx) else {
                    continue;
                };
                if !emitted_nf_for_sample.insert(pname.clone()) {
                    continue;
                }
                emitted_params.insert(pname.clone());
                let is_lumi_constrained =
                    pname == "lumi" && model.constraints.iter().any(|c| c.index == p_idx);
                let mtype = if is_lumi_constrained {
                    "lumi"
                } else {
                    "normfactor"
                };
                modifiers.push(json!({
                    "name": pname,
                    "type": mtype,
                    "data": null,
                }));
            }

            // 3. Promoted uniform flat `lnU` -> bounded `normfactor` (exact likelihood parity)
            for (k, lnn_name) in model.lnn_names.iter().enumerate() {
                if !flat_lnu_bounds.contains_key(&k) {
                    continue;
                }
                let lmap = &lnn_maps[k];
                let touches = slots
                    .iter()
                    .filter_map(|&oc| oc)
                    .any(|c| lmap.contains_key(&c));
                if touches && emitted_nf_for_sample.insert(lnn_name.clone()) {
                    emitted_params.insert(lnn_name.clone());
                    modifiers.push(json!({
                        "name": lnn_name,
                        "type": "normfactor",
                        "data": null,
                    }));
                }
            }

            // Track sample template (if any) and which nuisance names already have Template morphs
            let mut sample_ti: Option<usize> = None;
            for &opt_c in &slots {
                if let Some(c) = opt_c {
                    if let Some(ti) = cell_template[c] {
                        sample_ti = Some(ti);
                        break;
                    }
                }
            }
            let template_morph_param_set: HashSet<usize> = sample_ti
                .map(|ti| model.templates[ti].morphs.iter().map(|m| m.param).collect())
                .unwrap_or_default();

            // 4. lnN -> normsys (uniform across present bins) or normsys + histosys (bin-varying)
            let mut extra_histosys: Vec<(usize, String, Vec<f64>, Vec<f64>)> = Vec::new();
            for (k, lnn_name) in model.lnn_names.iter().enumerate() {
                if flat_lnu_bounds.contains_key(&k) {
                    continue;
                }
                let lmap = &lnn_maps[k];
                let mut per_bin: Vec<Option<(f64, f64)>> = vec![None; nb];
                let mut any_nonzero = false;
                let mut first_present: Option<(f64, f64)> = None;
                let mut uniform = true;

                for (loc, &opt_c) in slots.iter().enumerate() {
                    let Some(c) = opt_c else { continue };
                    let pair = lmap.get(&c).copied().unwrap_or((0.0, 0.0));
                    per_bin[loc] = Some(pair);
                    if pair.0.abs() > 1e-15 || pair.1.abs() > 1e-15 {
                        any_nonzero = true;
                    }
                    match first_present {
                        None => first_present = Some(pair),
                        Some((r0, r1)) => {
                            if (pair.0 - r0).abs() > 1e-14 || (pair.1 - r1).abs() > 1e-14 {
                                uniform = false;
                            }
                        }
                    }
                }
                if !any_nonzero {
                    continue;
                }

                if uniform {
                    let (lhi, llo) = first_present.unwrap_or((0.0, 0.0));
                    let hi = lhi.exp();
                    let lo = (-llo).exp();
                    if (hi - 1.0).abs() > 1e-14 || (lo - 1.0).abs() > 1e-14 {
                        if (lhi - llo).abs() > 1e-9 && !asym_lnn_warned.contains(lnn_name) {
                            asym_lnn_warned.push(lnn_name.clone());
                        }
                        emitted_params.insert(lnn_name.clone());
                        modifiers.push(json!({
                            "name": lnn_name,
                            "type": "normsys",
                            "data": { "hi": hi, "lo": lo },
                        }));
                    }
                } else {
                    let nom_sum: f64 = data.iter().sum();
                    let mut hi_b = vec![0.0; nb];
                    let mut lo_b = vec![0.0; nb];
                    for loc in 0..nb {
                        let (lhi, llo) = per_bin[loc].unwrap_or((0.0, 0.0));
                        hi_b[loc] = data[loc] * lhi.exp();
                        lo_b[loc] = data[loc] * (-llo).exp();
                    }
                    let hi_sum: f64 = hi_b.iter().sum();
                    let lo_sum: f64 = lo_b.iter().sum();
                    if nom_sum > 0.0 && hi_sum > 0.0 && lo_sum > 0.0 {
                        let hi_norm = hi_sum / nom_sum;
                        let lo_norm = lo_sum / nom_sum;
                        if (hi_norm - 1.0).abs() > 1e-14 || (lo_norm - 1.0).abs() > 1e-14 {
                            if (hi_norm.ln() + lo_norm.ln()).abs() > 1e-9
                                && !asym_lnn_warned.contains(lnn_name)
                            {
                                asym_lnn_warned.push(lnn_name.clone());
                            }
                            emitted_params.insert(lnn_name.clone());
                            modifiers.push(json!({
                                "name": lnn_name,
                                "type": "normsys",
                                "data": { "hi": hi_norm, "lo": lo_norm },
                            }));
                        }
                        if !template_morph_param_set.contains(&k) {
                            let hi_shape: Vec<f64> = hi_b.iter().map(|&v| v / hi_norm).collect();
                            let lo_shape: Vec<f64> = lo_b.iter().map(|&v| v / lo_norm).collect();
                            let has_shape = (0..nb).any(|loc| {
                                (hi_shape[loc] - data[loc]).abs() > 1e-12
                                    || (lo_shape[loc] - data[loc]).abs() > 1e-12
                            });
                            if has_shape {
                                emitted_params.insert(lnn_name.clone());
                                extra_histosys.push((k, lnn_name.clone(), hi_shape, lo_shape));
                            }
                        }
                    } else if let Some((lhi, llo)) = per_bin
                        .iter()
                        .flatten()
                        .find(|&&(a, b)| a.abs() > 1e-15 || b.abs() > 1e-15)
                        .copied()
                    {
                        if (lhi - llo).abs() > 1e-9 && !asym_lnn_warned.contains(lnn_name) {
                            asym_lnn_warned.push(lnn_name.clone());
                        }
                        emitted_params.insert(lnn_name.clone());
                        modifiers.push(json!({
                            "name": lnn_name,
                            "type": "normsys",
                            "data": { "hi": lhi.exp(), "lo": (-llo).exp() },
                        }));
                    }
                }
            }

            // 5. Template morphs -> histosys
            let mut histosys_entries: Vec<(usize, String, Vec<f64>, Vec<f64>)> = Vec::new();
            if let Some(ti) = sample_ti {
                let t = &model.templates[ti];
                let cell_to_tb: HashMap<usize, usize> =
                    t.cells.iter().enumerate().map(|(tb, &c)| (c, tb)).collect();
                let renormalise = t.mode == TemplateMode::Density
                    || (t.log && t.mode != TemplateMode::Unnormalized);
                let h0_denom = if renormalise {
                    let s: f64 = t.h0.iter().sum();
                    if s > 0.0 {
                        s
                    } else {
                        1.0
                    }
                } else if t.integral > 0.0 {
                    t.integral
                } else {
                    1.0
                };

                for m in &t.morphs {
                    let m_len = t.h0.len();
                    let mut hi_raw = vec![0.0; m_len];
                    let mut lo_raw = vec![0.0; m_len];
                    for tb in 0..m_len {
                        let hd = m.scale * 0.5 * (m.sum[tb] + m.diff[tb]);
                        let ld = m.scale * 0.5 * (m.sum[tb] - m.diff[tb]);
                        if t.log {
                            hi_raw[tb] = if t.h0[tb] > 0.0 {
                                t.h0[tb] * hd.exp()
                            } else {
                                0.0
                            };
                            lo_raw[tb] = if t.h0[tb] > 0.0 {
                                t.h0[tb] * ld.exp()
                            } else {
                                0.0
                            };
                        } else {
                            hi_raw[tb] = (t.h0[tb] + hd).max(0.0);
                            lo_raw[tb] = (t.h0[tb] + ld).max(0.0);
                        }
                    }
                    let hi_denom = if renormalise {
                        let s: f64 = hi_raw.iter().sum();
                        if s > 0.0 {
                            s
                        } else {
                            h0_denom
                        }
                    } else {
                        h0_denom
                    };
                    let lo_denom = if renormalise {
                        let s: f64 = lo_raw.iter().sum();
                        if s > 0.0 {
                            s
                        } else {
                            h0_denom
                        }
                    } else {
                        h0_denom
                    };

                    let mut hi_d = vec![0.0; nb];
                    let mut lo_d = vec![0.0; nb];
                    for (loc, &opt_c) in slots.iter().enumerate() {
                        if let Some(c) = opt_c {
                            if let Some(&tb) = cell_to_tb.get(&c) {
                                let coeff = model.rate[c] * formula_const_scales[loc];
                                hi_d[loc] = hi_raw[tb] * coeff / hi_denom;
                                lo_d[loc] = lo_raw[tb] * coeff / lo_denom;
                            }
                        }
                    }
                    let mname = model
                        .names
                        .get(m.param)
                        .cloned()
                        .unwrap_or_else(|| m.name.clone());
                    if ((m.scale - 1.0).abs() > 1e-9 || t.log)
                        && !shape_interp_warned.contains(&mname)
                    {
                        shape_interp_warned.push(mname.clone());
                    }
                    emitted_params.insert(mname.clone());
                    histosys_entries.push((m.param, mname, hi_d, lo_d));
                }
            }
            histosys_entries.extend(extra_histosys);

            histosys_entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for (_, mname, hi_d, lo_d) in histosys_entries {
                modifiers.push(json!({
                    "name": mname,
                    "type": "histosys",
                    "data": { "hi_data": hi_d, "lo_data": lo_d },
                }));
            }

            // 6. shapesys: imported pyhf shapesys `CellStat`s (non-Combine, checked for name collisions)
            let mut cs_groups: BTreeMap<String, Vec<f64>> = BTreeMap::new();
            for cs in &model.cell_stats {
                if let Some(n_eff) = cs.poisson {
                    if let Some(loc) = slots.iter().position(|&oc| oc == Some(cs.cell)) {
                        if n_eff > 0.0 && data[loc] > 0.0 {
                            let full = model.names.get(cs.param).map(String::as_str).unwrap_or("");
                            let base_name = pyhf_shapesys_base_name(full, ch_name, proc_name);
                            let entry = cs_groups.entry(base_name).or_insert_with(|| vec![0.0; nb]);
                            entry[loc] = data[loc] / n_eff.sqrt();
                        }
                    }
                }
            }
            for (base_name, cs_vals) in cs_groups {
                if let Some((prev_ch, prev_proc)) = shapesys_owner.get(&base_name) {
                    return Err(EngineError::unsupported(
                        "pyhf_duplicate_shapesys",
                        format!(
                            "export_pyhf_json: shapesys modifier '{base_name}' collides between ({prev_ch}, {prev_proc}) and ({ch_name}, {proc_name}); pyhf forbids duplicate shapesys names"
                        ),
                    ));
                }
                shapesys_owner.insert(base_name.clone(), (ch_name.clone(), proc_name.clone()));
                emitted_params.insert(base_name.clone());
                modifiers.push(json!({
                    "name": base_name,
                    "type": "shapesys",
                    "data": cs_vals,
                }));
            }

            // 7. staterror: merged BB-lite (`autoMCStats` Gaussian regime — approximate in pyhf)
            let has_bb = ch_bins
                .iter()
                .enumerate()
                .any(|(loc, &b)| model.bb[b] && errors[loc] > 0.0);
            if has_bb {
                if !staterror_channels_warned.contains(ch_name) {
                    staterror_channels_warned.push(ch_name.clone());
                }
                let unc: Vec<f64> = ch_bins
                    .iter()
                    .enumerate()
                    .map(|(loc, &b)| if model.bb[b] { errors[loc] } else { 0.0 })
                    .collect();
                let st_name = format!("staterror_{ch_name}");
                emitted_params.insert(st_name.clone());
                modifiers.push(json!({
                    "name": st_name,
                    "type": "staterror",
                    "data": unc,
                }));
            }

            samples_out.push(json!({
                "name": proc_name,
                "data": data,
                "modifiers": modifiers,
            }));
        }

        ch_json.push(json!({
            "name": ch_name,
            "samples": samples_out,
        }));
        let obs_data: Vec<f64> = ch_bins.iter().map(|&b| model.n_obs[b]).collect();
        obs_json.push(json!({
            "name": ch_name,
            "data": obs_data,
        }));
    }

    // Assemble explicit approximation warnings in deterministic order
    let mut warnings: Vec<String> = Vec::new();
    if !asym_lnn_warned.is_empty() {
        warnings.push(format!(
            "pyhf approximation: asymmetric lnN systematic(s) [{}] exported as 'normsys' (pyhf uses code4 polynomial interpolation in |alpha|<1 vs Combine's AsymPow log-normal smoothstep in |theta|<0.5)",
            asym_lnn_warned.join(", ")
        ));
    }
    if !staterror_channels_warned.is_empty() {
        warnings.push(format!(
            "pyhf approximation: Gaussian autoMCStats (Barlow-Beeston-lite) in channel(s) [{}] exported as 'staterror' (pyhf fixes relative MC error at nominal yields whereas Combine recomputes T_b(r) dynamically)",
            staterror_channels_warned.join(", ")
        ));
    }
    if !shape_interp_warned.is_empty() {
        warnings.push(format!(
            "pyhf approximation: shape systematic(s) [{}] with non-unit morph scale or log-morphing exported as standard 'histosys' (pyhf uses fixed interpcode region 1.0 and additive morphing)",
            shape_interp_warned.join(", ")
        ));
    }

    // Measurement parameter overrides in deterministic `model.names` order:
    // ONLY parameters present in the exported pyhf model, NEVER Poisson/shapesys params,
    // and ALWAYS strictly finite JSON bounds.
    let mut meas_params: Vec<Value> = Vec::new();
    for (k, pname) in model.names.iter().enumerate() {
        if !emitted_params.contains(pname) || poisson_set.contains(&k) {
            continue;
        }
        let is_poi = model.pois.contains(&k);
        let is_rp = k >= model.n_lnn && k < model.n_lnn + model.n_rp;
        let is_const = const_set.contains(&k);
        let flat_bounds = flat_lnu_bounds.get(&k).copied();
        let has_model_bounds = model.bounds[k].0.is_finite() || model.bounds[k].1.is_finite();
        let rp_constr = if is_rp {
            model.constraints.iter().find(|c| c.index == k)
        } else {
            None
        };
        let lnn_gobs_nonzero =
            k < model.n_lnn && flat_bounds.is_none() && model.gobs[k].abs() > 0.0;
        let lnn_init_nonzero =
            k < model.n_lnn && flat_bounds.is_none() && model.initial[k].abs() > 0.0;

        if is_poi
            || is_rp
            || is_const
            || flat_bounds.is_some()
            || has_model_bounds
            || rp_constr.is_some()
            || lnn_gobs_nonzero
            || lnn_init_nonzero
        {
            let mut p_obj = Map::new();
            p_obj.insert("name".into(), json!(pname));
            if let Some((flo, fhi)) = flat_bounds {
                let init = if is_const {
                    let (lhi, llo) = (model.lnn[k].log_hi[0], model.lnn[k].log_lo[0]);
                    let t = model.initial[k];
                    if t >= 0.0 {
                        (t * lhi).exp()
                    } else {
                        (t * llo).exp()
                    }
                } else {
                    1.0
                };
                let (blo, bhi) = finite_json_bounds(flo, fhi, init);
                p_obj.insert("inits".into(), json!([init]));
                p_obj.insert("bounds".into(), json!([[blo, bhi]]));
            } else {
                let init = model.initial[k];
                p_obj.insert("inits".into(), json!([init]));
                if is_poi || is_rp || has_model_bounds {
                    let (blo, bhi) = finite_json_bounds(model.bounds[k].0, model.bounds[k].1, init);
                    p_obj.insert("bounds".into(), json!([[blo, bhi]]));
                }
            }
            if is_const {
                p_obj.insert("fixed".into(), json!(true));
            }
            if let Some(c) = rp_constr {
                if pname == "lumi" {
                    p_obj.insert("auxdata".into(), json!([model.gobs[k]]));
                    p_obj.insert("sigmas".into(), json!([0.5 * (c.sigma_down + c.sigma_up)]));
                }
            } else if lnn_gobs_nonzero {
                p_obj.insert("auxdata".into(), json!([model.gobs[k]]));
            }
            meas_params.push(Value::Object(p_obj));
        }
    }

    let doc = json!({
        "channels": ch_json,
        "observations": obs_json,
        "measurements": [{
            "name": "Measurement",
            "config": {
                "poi": model.poi,
                "parameters": meas_params,
            }
        }],
        "version": PYHF_VERSION,
    });

    let json_str = serde_json::to_string_pretty(&doc).map_err(|e| {
        EngineError::internal(format!("export_pyhf_json: failed to serialize JSON: {e}"))
    })?;
    Ok(PyhfExport {
        json: json_str,
        warnings,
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
