//! Built-in CMS Combine `PhysicsModel`s and declarative TOML/JSON physics models (`G2.03`).
//!
//! Replaces Combine's Python `text2workspace.py -P <module>:<instance> --PO <opt>` workflow with
//! native Rust transformations directly on [`Model`], using exact reverse-mode differentiable
//! [`YieldScale::Expr`](crate::model::YieldScale::Expr) expressions and [`FormulaConstraint`](crate::model::FormulaConstraint)s.
//!
//! Supported built-in models (via both full Combine dotted paths like
//! `HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel` and short aliases):
//! - `default` / `defaultModel`: standard single-POI `r`
//! - `multiSignalModel`: regex `(channel, process)` mapping to arbitrary POIs, constants (`0`/`1`), or expressions
//! - `interferenceModel`: quadratic `CMSInterferenceFunc`-grade JSON scaling, 3-template $HH$ / Lagrange basis, and S/B/SBI interference
//! - SM Higgs $\kappa$-framework & XS/BR models: `cVcF`/`kVkF`/`K3`/`K3Inv`, `c5`/`K1`, `c7`/`K2`/`K2Inv`/`K2Undet`, `L1`/`lambda7`, `floatingHiggsMass`, `floatingXSHiggs`, `floatingBRHiggs`, `floatingXSBRHiggs`, `doubleRatioHiggs`/`doublesRatioHiggs`, `ratioBRSMHiggs`, `rVFBRHiggs`, `thetaVFBRHiggs`, `rVrF`/`rVrFXSHiggs`, `rWZrZ`/`rWZ` (with YR4 mass-dependent `[120, 130]` GeV cubic Hermite splines and YR4 `BRU` partial-width nuisances)
//! - STXS signal-strength & EFT/SMEFT models: `STXSModels:stage0`, `STXSModels:stage0ZZ`, `STXSModels:stage1_2`, `stxs_eft` / `STXStoEFTModel` / `STXStoSMEFTModel`
//! - Higgs width, trilinear self-coupling & di-Higgs models: `HiggsWidth:higgswidth`, `FloatingHiggsWidth:floatingHiggsWidth`, `TrilinearCouplingModels:trilinearHiggskVkF`, `HHModel` (ggF + VBF `(r, kl, kt, C2V, CV)`)
//! - BSM Higgs models: `twoHiggs`/`twohdm`, `HiggsPlusBSM`/`bsm_higgs`, `twoHiggsUnconstrained`, `singletMixing`
//! - Declarative zero-Python TOML/JSON specs: [`declarative::DeclarativeModel`] (also invocable via `-P path/to/model.toml`)

mod builder;
pub mod builtin;
pub mod declarative;
pub(crate) mod spec_file;

pub use builtin::{
    sm_higgs_br, sm_higgs_br_and_deriv, sm_higgs_br_expr, sm_higgs_total_width, sm_higgs_xs,
    sm_higgs_xs_and_deriv, sm_higgs_xs_expr, MonotoneCubicSpline, YR4_BRU_PARAM_NAMES,
    YR4_BRU_THU_GROUPS,
};

use std::collections::HashMap;
use std::path::Path;

use crate::formula::Expr;
use crate::model::{Constraint, Model, YieldScale};

/// Specification of a physics model (`-P <name>` and repeatable `--PO <opt>`).
#[derive(Debug, Clone, PartialEq)]
pub struct PhysicsModelSpec {
    /// Model name: a Combine `module:object` path, a built-in short alias, or a `.toml`/`.json` path.
    pub name: String,
    /// Repeatable physics options (`--PO ...`).
    pub options: Vec<String>,
    /// Optional Higgs mass hypothesis (`-m <mass>`), used by SM Higgs coupling models when `--PO mass=` is omitted.
    pub mass: Option<f64>,
}

impl PhysicsModelSpec {
    /// Construct a new physics model specification.
    pub fn new(name: impl Into<String>, options: Vec<String>) -> Self {
        Self {
            name: name.into(),
            options,
            mass: None,
        }
    }

    /// Attach a Higgs mass hypothesis (from `-m <mass>`) to this specification.
    pub fn with_mass(mut self, m: f64) -> Self {
        self.mass = Some(m);
        self
    }

    /// Return the short model identifier after stripping any Combine dotted module prefix (`module:name` -> `name`).
    pub fn short_name(&self) -> &str {
        let trimmed = self.name.trim();
        if let Some(rest) = trimmed.strip_prefix("declarative:") {
            return rest;
        }
        if Path::new(trimmed)
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("toml") || e.eq_ignore_ascii_case("json"))
        {
            return trimmed;
        }
        trimmed.rsplit(':').next().unwrap_or(trimmed)
    }
}

/// Summary of the transformations applied to a [`Model`] by a physics model.
#[derive(Debug, Clone, PartialEq)]
pub struct PhysicsModelSummary {
    /// Canonical name of the model applied.
    pub model_name: String,
    /// Active POIs (`Model::pois` names) after application.
    pub pois: Vec<String>,
    /// Parameters added to `Model::names` during application.
    pub added_params: Vec<String>,
    /// Number of cells scaled by a POI or yield expression.
    pub scaled_cells: usize,
    /// Number of cells fixed to unity (`YieldScale::One`).
    pub unity_cells: usize,
    /// Number of cells turned off (zero yield).
    pub zero_cells: usize,
    /// Number of new yield expressions registered in `Model::yield_exprs`.
    pub yield_exprs_added: usize,
    /// Number of new formula constraints registered in `Model::formula_constraints`.
    pub formula_constraints_added: usize,
    /// Diagnostic / `--PO verbose` lines describing mappings and created objects.
    pub notes: Vec<String>,
}

/// Apply a built-in CMS `PhysicsModel` or declarative TOML/JSON model to `model`.
///
/// Accepts:
/// - Combine dotted paths (e.g. `HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel`,
///   `HiggsAnalysis.CombinedLimit.HiggsCouplings:cVcF`, `HiggsAnalysis.CombinedLimit.LHCHCGModels:K1`)
/// - Short aliases (`default`, `multiSignalModel`, `interferenceModel`, `cVcF`, `kVkF`, `c5`, `c7`,
///   `floatingXSHiggs`, `rVrF`, `rWZrZ`, `stxs_eft`, `STXStoEFTModel`, `STXStoSMEFTModel`,
///   `twoHiggs`, `twohdm`, `HiggsPlusBSM`, `bsm_higgs`, `singletMixing`, `twoHiggsUnconstrained`)
/// - Path to a declarative `.toml` or `.json` physics model file (or `declarative:<path>`).
pub fn apply_physics_model(
    model: &mut Model,
    spec: &PhysicsModelSpec,
) -> Result<PhysicsModelSummary, String> {
    let raw = spec.name.trim();
    if let Some(path_str) = raw.strip_prefix("declarative:") {
        let decl = declarative::DeclarativeModel::load(Path::new(path_str))?;
        return decl.apply(model);
    }
    if Path::new(raw)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("toml") || e.eq_ignore_ascii_case("json"))
    {
        let decl = declarative::DeclarativeModel::load(Path::new(raw))?;
        return decl.apply(model);
    }
    builtin::apply_builtin(model, spec)
}

// ---------------------------------------------------------------------------
// Shared internal helpers used by builtin, declarative, unfolding, transfer
// ---------------------------------------------------------------------------

/// Ensure parameter `name` exists in `model`, returning `(index, was_added)`.
///
/// If the parameter already exists and `update_existing` is true, updates its initial value and bounds.
/// If `is_constant` is true, adds `index` to `model.constant`; otherwise ensures it is floating.
pub(crate) fn ensure_parameter(
    model: &mut Model,
    name: &str,
    initial: f64,
    bounds: (f64, f64),
    is_constant: bool,
    update_existing: bool,
) -> Result<(usize, bool), String> {
    if bounds.0.is_nan() || bounds.1.is_nan() || bounds.0 > bounds.1 {
        return Err(format!(
            "invalid bounds [{}, {}] for parameter '{name}'",
            bounds.0, bounds.1
        ));
    }
    if let Some(idx) = model.names.iter().position(|n| n == name) {
        if update_existing {
            model.initial[idx] = initial.clamp(bounds.0, bounds.1);
            model.bounds[idx] = bounds;
        }
        if is_constant {
            if !model.constant.contains(&idx) {
                model.constant.push(idx);
            }
        } else {
            model.constant.retain(|&c| c != idx);
        }
        Ok((idx, false))
    } else {
        let clamped = initial.clamp(bounds.0, bounds.1);
        let idx = model.add_parameter(name, clamped, bounds)?;
        if is_constant && !model.constant.contains(&idx) {
            model.constant.push(idx);
        }
        Ok((idx, true))
    }
}

/// Ensure parameter `name` exists in `model` as a floating Gaussian-constrained nuisance
/// `N(mean, sigma^2)` (e.g. YR4 `BRU` partial-width nuisances).
///
/// If the parameter already exists with a constraint (from the datacard), its existing
/// bounds and constraint are preserved; otherwise a Gaussian constraint centered at `mean`
/// with width `sigma` is attached and `model.gobs[idx]` is set to `mean`.
pub(crate) fn ensure_constrained_nuisance(
    model: &mut Model,
    name: &str,
    initial: f64,
    bounds: (f64, f64),
    mean: f64,
    sigma: f64,
) -> Result<(usize, bool), String> {
    if !(sigma > 0.0 && sigma.is_finite()) {
        return Err(format!(
            "invalid Gaussian constraint sigma {sigma} for nuisance '{name}'"
        ));
    }
    let (idx, added) = ensure_parameter(model, name, initial, bounds, false, false)?;
    if !model.is_constrained(idx) {
        model.gobs[idx] = mean;
        model.constraints.push(Constraint {
            index: idx,
            mean,
            sigma_down: sigma,
            sigma_up: sigma,
        });
    }
    Ok((idx, added))
}

/// The value, range and constness of a `name[...]` specification, see [`parse_var_spec`].
pub(crate) type VarSpec = Option<(f64, (f64, f64), bool)>;

/// Parse a Combine/RooFit variable spec:
/// - `name` -> `(name, None)` (caller supplies default init/bounds)
/// - `name[val]` -> `(name, Some((val, (val, val), true)))` (constant!)
/// - `name[lo,hi]` -> `(name, Some((mid, (lo, hi), false)))`
/// - `name[init,lo,hi]` -> `(name, Some((init, (lo, hi), false)))`
pub(crate) fn parse_var_spec(raw: &str) -> Result<(String, VarSpec), String> {
    let s = raw.trim();
    let Some((name, rest)) = s.split_once('[') else {
        if s.is_empty() {
            return Err("empty parameter specification".into());
        }
        return Ok((s.to_string(), None));
    };
    let Some((inside, trailing)) = rest.rsplit_once(']') else {
        return Err(format!("missing closing ']' in parameter spec '{raw}'"));
    };
    if !trailing.is_empty() {
        return Err(format!("trailing characters after ']' in '{raw}'"));
    }
    let name = name.trim();
    if name.is_empty() {
        return Err(format!("empty parameter name in '{raw}'"));
    }
    let number = |text: &str, what: &str| {
        parse_f64_or_inf(text).map_err(|e| format!("bad {what} in '{raw}': {e}"))
    };
    let range = |lo: &str, hi: &str| {
        let (lo, hi) = (number(lo, "lower bound")?, number(hi, "upper bound")?);
        if lo > hi {
            return Err(format!("inverted bounds [{lo},{hi}] in '{raw}'"));
        }
        Ok((lo, hi))
    };
    let parts: Vec<&str> = inside.split(',').collect();
    let var = match parts.as_slice() {
        [value] => {
            let value = number(value, "value")?;
            (value, (value, value), true)
        }
        [lo, hi] => {
            let (lo, hi) = range(lo, hi)?;
            let init = if lo.is_finite() && hi.is_finite() {
                0.5 * (lo + hi)
            } else if lo <= 1.0 && 1.0 <= hi {
                1.0
            } else if lo.is_finite() {
                lo
            } else if hi.is_finite() {
                hi
            } else {
                0.0
            };
            (init, (lo, hi), false)
        }
        [init, lo, hi] => (number(init, "initial value")?, range(lo, hi)?, false),
        _ => {
            return Err(format!(
                "parameter spec '{raw}' must have 1, 2, or 3 comma-separated numbers inside [...]"
            ))
        }
    };
    Ok((name.to_string(), Some(var)))
}

/// Parse a float accepting `inf`, `+inf`, `-inf`, `infinity`, `-infinity`, but not NaN: no value, bound or
/// coefficient of a physics model can be one.
pub(crate) fn parse_f64_or_inf(s: &str) -> Result<f64, String> {
    let t = s.trim();
    match t.parse::<f64>() {
        Ok(v) if !v.is_nan() => Ok(v),
        _ => Err(format!("cannot parse '{t}' as float")),
    }
}

/// Parse a two-number range string separated by `,` or `:`.
pub(crate) fn parse_range_pair(raw: &str) -> Result<(f64, f64), String> {
    let cleaned = raw.trim().trim_start_matches('[').trim_end_matches(']');
    let sep = if cleaned.contains(':') { ':' } else { ',' };
    let parts: Vec<&str> = cleaned.split(sep).collect();
    let [lo, hi] = parts.as_slice() else {
        return Err(format!(
            "expected 2-value range 'lo,hi' or 'lo:hi', got '{raw}'"
        ));
    };
    let (lo, hi) = (parse_f64_or_inf(lo)?, parse_f64_or_inf(hi)?);
    if lo >= hi {
        return Err(format!("range must have lo < hi, got [{lo}, {hi}]"));
    }
    Ok((lo, hi))
}

/// Register a `YieldExpr`, or find the identical `(expr, args)` pair already present on `model`.
fn add_yield_expr_dedup(
    model: &mut Model,
    name: impl Into<String>,
    expr: Expr,
    args: Vec<usize>,
) -> Result<usize, String> {
    let known = model
        .yield_exprs
        .iter()
        .position(|ye| ye.expr == expr && ye.args == args);
    match known {
        Some(index) => Ok(index),
        None => model.add_yield_expr(name, expr, args),
    }
}

/// Obtain (or register once) a constant `0.0` `YieldScale::Expr` for disabling a cell.
pub(crate) fn zero_yield_scale(model: &mut Model) -> Result<YieldScale, String> {
    add_yield_expr_dedup(model, "__zero__", Expr::Number(0.0), Vec::new()).map(YieldScale::Expr)
}

/// Whether a cell scale, formula, `rateParam`, `lnN` or active constraint depends on parameter `k`.
pub(crate) fn is_parameter_used(model: &Model, k: usize) -> bool {
    let scales_a_cell = |scale: &YieldScale| match *scale {
        YieldScale::One => false,
        YieldScale::Param(idx) => idx == k,
        YieldScale::Expr(e) => model.yield_exprs[e].args.contains(&k),
    };
    let rate_param = k.checked_sub(model.n_lnn).filter(|&j| j < model.n_rp);
    model.cell_yield_scale.iter().any(scales_a_cell)
        || model
            .formulas
            .iter()
            .any(|f| !f.cells.is_empty() && f.args.contains(&k))
        || rate_param.is_some_and(|j| !model.rate_param_cells[j].is_empty())
        || model
            .formula_constraints
            .iter()
            .any(|fc| fc.args.contains(&k))
        || model.is_constrained(k)
        || (k < model.n_lnn && !model.lnn[k].cells.is_empty())
}

/// Freeze any non-POI parameter index in `candidates` that is no longer referenced by the model.
pub(crate) fn freeze_unused_params(model: &mut Model, candidates: &[usize]) {
    for &k in candidates {
        if !model.pois.contains(&k) && !is_parameter_used(model, k) && !model.constant.contains(&k)
        {
            model.constant.push(k);
        }
    }
}

/// Count `(scaled_cells, unity_cells, zero_cells)` across `model.cell_yield_scale`.
pub(crate) fn count_cell_scales(model: &Model) -> (usize, usize, usize) {
    let mut scaled = 0;
    let mut unity = 0;
    let mut zero = 0;
    for scale in &model.cell_yield_scale {
        match *scale {
            YieldScale::One => unity += 1,
            YieldScale::Param(_) => scaled += 1,
            YieldScale::Expr(e) => {
                if model.yield_exprs[e].expr == Expr::Number(0.0) {
                    zero += 1;
                } else if model.yield_exprs[e].expr == Expr::Number(1.0) {
                    unity += 1;
                } else {
                    scaled += 1;
                }
            }
        }
    }
    (scaled, unity, zero)
}

/// Compile a named expression string (which may reference parameter names in `model.names` and
/// helper expressions in `helpers`) into a parsed [`Expr`] plus `args: Vec<usize>` indices into `model.names`.
///
/// Supports arbitrary nested helper expressions (with cycle detection), scientific notation (`1.5e-3`),
/// math functions (`sin`, `cos`, `exp`, `sqrt`, `TMath::Sqrt`, `pow`, `min`, `max`, `erf`, `tanh`, etc.),
/// bare constant `pi`, ternary `cond ? a : b`, and comparisons.
pub(crate) fn compile_named_expr(
    formula_text: &str,
    helpers: &HashMap<String, String>,
    model: &Model,
) -> Result<(Expr, Vec<usize>), String> {
    let empty_ast = HashMap::new();
    compile_named_expr_with_ast(formula_text, helpers, &empty_ast, model)
}

/// Compile a named expression string with both text `helpers` and pre-built differentiable AST
/// helpers `ast_helpers` (mapping symbolic identifier -> `(expr, param_idx)` where `@0` inside
/// `expr` refers to `param_idx` in `model.names`, e.g. `MonotoneCubicSpline::to_expr(0)` in `MH`).
///
/// Substituting pre-built ASTs after parsing avoids `MAX_FORMULA_NODES` limits on piecewise splines
/// while preserving exact lazy reverse-mode AD through `Expr::eval_grad`.
pub(crate) fn compile_named_expr_with_ast(
    formula_text: &str,
    helpers: &HashMap<String, String>,
    ast_helpers: &HashMap<String, (Expr, usize)>,
    model: &Model,
) -> Result<(Expr, Vec<usize>), String> {
    // `@i` from here on stands for the prebuilt expression `i - PREBUILT`
    const PREBUILT: usize = 100_000;
    let text = expand_helpers(formula_text, helpers, &mut Vec::new())?;
    let before_positional = text.split('@').next().unwrap_or_default();
    let mut args = Vec::new();
    let mut prebuilt: Vec<String> = Vec::new();
    let rewritten = replace_names(before_positional, |name| {
        let slot = if ast_helpers.contains_key(name) {
            PREBUILT + slot_of(&mut prebuilt, name.to_string())
        } else if let Some(param) = model.names.iter().position(|n| n == name) {
            slot_of(&mut args, param)
        } else if name.eq_ignore_ascii_case("pi") {
            return Ok(Some("pi()".into()));
        } else {
            return Err(format!("unknown parameter '{name}' in expression '{text}'"));
        };
        Ok(Some(format!("@{slot}")))
    })?;
    if before_positional.len() != text.len() {
        return Err(format!(
            "positional '@i' syntax is not allowed in named expression '{text}'; reference parameter names directly"
        ));
    }
    let mut expr = crate::formula::parse(&rewritten).map_err(|e| {
        format!("failed to parse expression '{formula_text}' (rewritten '{rewritten}'): {e}")
    })?;
    if !prebuilt.is_empty() {
        let mut in_place = Vec::with_capacity(prebuilt.len());
        for name in &prebuilt {
            let (helper, param) = &ast_helpers[name];
            let slot = slot_of(&mut args, *param);
            in_place.push(map_args(helper, &|i| {
                Expr::Arg(if i == 0 { slot } else { i })
            }));
        }
        expr = map_args(&expr, &|i| match i.checked_sub(PREBUILT) {
            Some(helper) => in_place[helper].clone(),
            None => Expr::Arg(i),
        });
    }
    expr.check()
        .map_err(|e| format!("invalid function in expression '{formula_text}': {e}"))?;
    Ok((expr, args))
}

/// The position of `item` in `slots`, where it is appended if missing.
fn slot_of<T: PartialEq>(slots: &mut Vec<T>, item: T) -> usize {
    let known = slots.iter().position(|slot| *slot == item);
    known.unwrap_or_else(|| {
        slots.push(item);
        slots.len() - 1
    })
}

/// `expr` with `replacement(i)` in the place of every `@i`.
fn map_args(expr: &Expr, replacement: &dyn Fn(usize) -> Expr) -> Expr {
    let map = |e: &Expr| Box::new(map_args(e, replacement));
    match expr {
        Expr::Number(v) => Expr::Number(*v),
        Expr::Arg(i) => replacement(*i),
        Expr::Neg(e) => Expr::Neg(map(e)),
        Expr::Not(e) => Expr::Not(map(e)),
        Expr::Binary(op, a, b) => Expr::Binary(*op, map(a), map(b)),
        Expr::Compare(op, a, b) => Expr::Compare(*op, map(a), map(b)),
        Expr::Logic(op, a, b) => Expr::Logic(*op, map(a), map(b)),
        Expr::Ternary(c, t, f) => Expr::Ternary(map(c), map(t), map(f)),
        Expr::Call(name, list) => Expr::Call(
            name.clone(),
            list.iter().map(|e| map_args(e, replacement)).collect(),
        ),
    }
}

fn expand_helpers(
    text: &str,
    helpers: &HashMap<String, String>,
    visiting: &mut Vec<String>,
) -> Result<String, String> {
    replace_names(text, |name| {
        let Some(body) = helpers.get(name) else {
            return Ok(None);
        };
        if visiting.iter().any(|v| v == name) {
            return Err(format!(
                "cyclic helper expression reference involving '{name}'"
            ));
        }
        visiting.push(name.to_string());
        let inner = expand_helpers(body, helpers, visiting)?;
        visiting.pop();
        Ok(Some(format!("({inner})")))
    })
}

/// Copy formula `text`, substituting `replacement(name)` for each non-call identifier when it
/// returns `Some`.
pub(crate) fn replace_names(
    text: &str,
    mut replacement: impl FnMut(&str) -> Result<Option<String>, String>,
) -> Result<String, String> {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        let is_name = c.is_ascii_alphabetic() || c == '_';
        let length = if is_name {
            crate::workspace::declarative::schema::scan_formula_ident(rest.as_bytes(), 0).0
        } else {
            number_length(rest).max(c.len_utf8())
        };
        let (token, after) = rest.split_at(length);
        let is_call = after.trim_start().starts_with('(');
        let replaced = if is_name && !is_call {
            replacement(token)?
        } else {
            None
        };
        out.push_str(replaced.as_deref().unwrap_or(token));
        rest = after;
    }
    Ok(out)
}

/// Length of a numeric literal prefix (e.g., `1.5e-3`, whose `e` is not an identifier), or 0 if
/// `text` does not start with a number.
fn number_length(text: &str) -> usize {
    let bytes = text.as_bytes();
    let digits_from = usize::from(bytes.first() == Some(&b'.'));
    if !bytes.get(digits_from).is_some_and(u8::is_ascii_digit) {
        return 0;
    }
    let in_number = |i: usize| match bytes[i] {
        b'0'..=b'9' | b'.' | b'e' | b'E' => true,
        b'+' | b'-' => matches!(bytes[i - 1], b'e' | b'E'),
        _ => false,
    };
    (1..bytes.len())
        .find(|&i| !in_number(i))
        .unwrap_or(bytes.len())
}

/// Convert a compiled `(Expr, args)` into the most compact [`YieldScale`]:
/// `One` for constant `1.0`, `Param(k)` for bare `@0`, or a deduplicated `Expr(idx)`.
pub(crate) fn expr_to_yield_scale(
    model: &mut Model,
    name: impl Into<String>,
    expr: Expr,
    args: Vec<usize>,
) -> Result<YieldScale, String> {
    if expr == Expr::Number(1.0) {
        return Ok(YieldScale::One);
    }
    if expr == Expr::Arg(0) && args.len() == 1 {
        return Ok(YieldScale::Param(args[0]));
    }
    add_yield_expr_dedup(model, name, expr, args).map(YieldScale::Expr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replace_names_handles_unspaced_ternary_and_cpp_namespaces() {
        let out = replace_names("r>0 ? a:b + TMath::Power(a, 2)", |name| {
            Ok(match name {
                "r" => Some("@0".into()),
                "a" => Some("@1".into()),
                "b" => Some("@2".into()),
                _ => None,
            })
        })
        .unwrap();
        assert_eq!(out, "@0>0 ? @1:@2 + TMath::Power(@1, 2)");
    }
}
