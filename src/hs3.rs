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

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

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
            let unbounded = (f64::NEG_INFINITY, f64::INFINITY);
            let (lo, hi) = model.gobs_bounds.get(k).copied().unwrap_or(unbounded);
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
                    subtract_nominal(&mut shifted, &contents);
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

/// Turn the `hi` and `lo` contents of a `histosys` modifier into shifts from the nominal ones.
fn subtract_nominal(histosys: &mut Value, nominal: &[f64]) {
    for side in ["hi", "lo"] {
        let Some(contents) = histosys["data"][side]["contents"].as_array_mut() else {
            continue;
        };
        for (item, nominal) in contents.iter_mut().zip(nominal) {
            if let Some(v) = item.as_f64() {
                *item = json!(v - nominal);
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

/// An [`EngineError::Unsupported`] that points to the HS3 export.
fn not_in_pyhf(code: &'static str, message: std::fmt::Arguments<'_>) -> EngineError {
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
