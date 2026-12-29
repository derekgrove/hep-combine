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

/// Parse a Combine/RooFit variable spec:
/// - `name` -> `(name, None)` (caller supplies default init/bounds)
/// - `name[val]` -> `(name, Some((val, (val, val), true)))` (constant!)
/// - `name[lo,hi]` -> `(name, Some((mid, (lo, hi), false)))`
/// - `name[init,lo,hi]` -> `(name, Some((init, (lo, hi), false)))`
#[allow(clippy::type_complexity)]
pub(crate) fn parse_var_spec(
    raw: &str,
) -> Result<(String, Option<(f64, (f64, f64), bool)>), String> {
    let s = raw.trim();
    let Some(open) = s.find('[') else {
        if s.is_empty() {
            return Err("empty parameter specification".into());
        }
        return Ok((s.to_string(), None));
    };
    let Some(close) = s.rfind(']') else {
        return Err(format!("missing closing ']' in parameter spec '{raw}'"));
    };
    if close + 1 != s.len() {
        return Err(format!("trailing characters after ']' in '{raw}'"));
    }
    let name = s[..open].trim();
    if name.is_empty() {
        return Err(format!("empty parameter name in '{raw}'"));
    }
    let inside = s[open + 1..close].trim();
    let parts: Vec<&str> = inside.split(',').map(str::trim).collect();
    match parts.as_slice() {
        [val_s] => {
            let v = parse_f64_or_inf(val_s).map_err(|e| format!("bad value in '{raw}': {e}"))?;
            Ok((name.to_string(), Some((v, (v, v), true))))
        }
        [lo_s, hi_s] => {
            let lo =
                parse_f64_or_inf(lo_s).map_err(|e| format!("bad lower bound in '{raw}': {e}"))?;
            let hi =
                parse_f64_or_inf(hi_s).map_err(|e| format!("bad upper bound in '{raw}': {e}"))?;
            if lo > hi {
                return Err(format!("inverted bounds [{lo},{hi}] in '{raw}'"));
            }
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
            Ok((name.to_string(), Some((init, (lo, hi), false))))
        }
        [init_s, lo_s, hi_s] => {
            let init = parse_f64_or_inf(init_s)
                .map_err(|e| format!("bad initial value in '{raw}': {e}"))?;
            let lo =
                parse_f64_or_inf(lo_s).map_err(|e| format!("bad lower bound in '{raw}': {e}"))?;
            let hi =
                parse_f64_or_inf(hi_s).map_err(|e| format!("bad upper bound in '{raw}': {e}"))?;
            if lo > hi {
                return Err(format!("inverted bounds [{lo},{hi}] in '{raw}'"));
            }
            Ok((name.to_string(), Some((init, (lo, hi), false))))
        }
        _ => Err(format!(
            "parameter spec '{raw}' must have 1, 2, or 3 comma-separated numbers inside [...]"
        )),
    }
}

/// Parse a float accepting `inf`, `+inf`, `-inf`, `infinity`, `-infinity`.
pub(crate) fn parse_f64_or_inf(s: &str) -> Result<f64, String> {
    let t = s.trim();
    match t.to_ascii_lowercase().as_str() {
        "inf" | "+inf" | "infinity" | "+infinity" => Ok(f64::INFINITY),
        "-inf" | "-infinity" => Ok(f64::NEG_INFINITY),
        _ => t
            .parse::<f64>()
            .map_err(|_| format!("cannot parse '{t}' as float")),
    }
}

/// Parse a two-number range string separated by `,` or `:`.
pub(crate) fn parse_range_pair(raw: &str) -> Result<(f64, f64), String> {
    let cleaned = raw.trim().trim_start_matches('[').trim_end_matches(']');
    let sep = if cleaned.contains(':') { ':' } else { ',' };
    let parts: Vec<&str> = cleaned.split(sep).map(str::trim).collect();
    if parts.len() != 2 {
        return Err(format!(
            "expected 2-value range 'lo,hi' or 'lo:hi', got '{raw}'"
        ));
    }
    let lo = parse_f64_or_inf(parts[0])?;
    let hi = parse_f64_or_inf(parts[1])?;
    if lo >= hi {
        return Err(format!("range must have lo < hi, got [{lo}, {hi}]"));
    }
    Ok((lo, hi))
}

/// Register a `YieldExpr` deduplicating identical `(expr, args)` pairs already present on `model`.
pub(crate) fn add_yield_expr_dedup(
    model: &mut Model,
    name: impl Into<String>,
    expr: Expr,
    args: Vec<usize>,
) -> Result<(usize, bool), String> {
    if let Some(pos) = model
        .yield_exprs
        .iter()
        .position(|ye| ye.expr == expr && ye.args == args)
    {
        return Ok((pos, false));
    }
    let idx = model.add_yield_expr(name, expr, args)?;
    Ok((idx, true))
}

/// Obtain (or register once) a constant `0.0` `YieldScale::Expr` for disabling a cell.
pub(crate) fn zero_yield_scale(model: &mut Model) -> Result<(YieldScale, bool), String> {
    let (idx, added) = add_yield_expr_dedup(model, "__zero__", Expr::Number(0.0), Vec::new())?;
    Ok((YieldScale::Expr(idx), added))
}

/// Freeze any parameter index in `candidates` that is no longer referenced by POIs, cell scales,
/// yield expressions, formula rateParams, formula constraints, active Gaussian constraints, or Poisson constraints.
pub(crate) fn freeze_unused_params(model: &mut Model, candidates: &[usize]) {
    for &k in candidates {
        if model.pois.contains(&k) {
            continue;
        }
        let used_by_scale = model
            .cell_yield_scale
            .iter()
            .any(|s| matches!(s, YieldScale::Param(idx) if *idx == k));
        let used_by_ye = model.yield_exprs.iter().enumerate().any(|(e_idx, ye)| {
            ye.args.contains(&k)
                && model
                    .cell_yield_scale
                    .iter()
                    .any(|s| matches!(s, YieldScale::Expr(idx) if *idx == e_idx))
        });
        let used_by_formula = model
            .formulas
            .iter()
            .any(|f| !f.cells.is_empty() && f.args.contains(&k));
        let used_by_rp = k >= model.n_lnn
            && k < model.n_lnn + model.n_rp
            && !model.rate_param_cells[k - model.n_lnn].is_empty();
        let used_by_fc = model
            .formula_constraints
            .iter()
            .any(|fc| fc.args.contains(&k));
        let used_by_constraint = model.is_constrained(k);
        let used_by_lnn = k < model.n_lnn && !model.lnn[k].cells.is_empty();
        let used = used_by_scale
            || used_by_ye
            || used_by_formula
            || used_by_rp
            || used_by_fc
            || used_by_constraint
            || used_by_lnn;
        if !used && !model.constant.contains(&k) {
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
    let mut visiting = Vec::new();
    let expanded = expand_helpers(formula_text, helpers, &mut visiting)?;
    let mut args = Vec::new();
    let mut ast_slots: Vec<(usize, String)> = Vec::new();
    let rewritten = rewrite_params_to_positional(
        &expanded,
        &model.names,
        ast_helpers,
        &mut args,
        &mut ast_slots,
    )?;
    let parsed = crate::formula::parse(&rewritten).map_err(|e| {
        format!("failed to parse expression '{formula_text}' (rewritten '{rewritten}'): {e}")
    })?;
    let expr = if ast_slots.is_empty() {
        parsed
    } else {
        let mut slot_repl: HashMap<usize, Expr> = HashMap::with_capacity(ast_slots.len());
        for (synth_slot, key) in ast_slots {
            let (ast, param_idx) = ast_helpers.get(&key).ok_or_else(|| {
                format!("internal error: missing AST helper '{key}' during substitution")
            })?;
            let real_slot = match args.iter().position(|&idx| idx == *param_idx) {
                Some(existing) => existing,
                None => {
                    let s = args.len();
                    args.push(*param_idx);
                    s
                }
            };
            slot_repl.insert(synth_slot, remap_arg_zero(ast, real_slot));
        }
        substitute_synth_args(parsed, &slot_repl)
    };
    expr.check()
        .map_err(|e| format!("invalid function in expression '{formula_text}': {e}"))?;
    Ok((expr, args))
}

fn remap_arg_zero(expr: &Expr, target_slot: usize) -> Expr {
    match expr {
        Expr::Number(v) => Expr::Number(*v),
        Expr::Arg(0) => Expr::Arg(target_slot),
        Expr::Arg(i) => Expr::Arg(*i),
        Expr::Neg(e) => Expr::Neg(Box::new(remap_arg_zero(e, target_slot))),
        Expr::Not(e) => Expr::Not(Box::new(remap_arg_zero(e, target_slot))),
        Expr::Binary(op, a, b) => Expr::Binary(
            *op,
            Box::new(remap_arg_zero(a, target_slot)),
            Box::new(remap_arg_zero(b, target_slot)),
        ),
        Expr::Compare(op, a, b) => Expr::Compare(
            *op,
            Box::new(remap_arg_zero(a, target_slot)),
            Box::new(remap_arg_zero(b, target_slot)),
        ),
        Expr::Logic(op, a, b) => Expr::Logic(
            *op,
            Box::new(remap_arg_zero(a, target_slot)),
            Box::new(remap_arg_zero(b, target_slot)),
        ),
        Expr::Ternary(c, t, f) => Expr::Ternary(
            Box::new(remap_arg_zero(c, target_slot)),
            Box::new(remap_arg_zero(t, target_slot)),
            Box::new(remap_arg_zero(f, target_slot)),
        ),
        Expr::Call(name, list) => Expr::Call(
            name.clone(),
            list.iter()
                .map(|e| remap_arg_zero(e, target_slot))
                .collect(),
        ),
    }
}

fn substitute_synth_args(expr: Expr, repl: &HashMap<usize, Expr>) -> Expr {
    match expr {
        Expr::Arg(i) => repl.get(&i).cloned().unwrap_or(Expr::Arg(i)),
        Expr::Number(v) => Expr::Number(v),
        Expr::Neg(e) => Expr::Neg(Box::new(substitute_synth_args(*e, repl))),
        Expr::Not(e) => Expr::Not(Box::new(substitute_synth_args(*e, repl))),
        Expr::Binary(op, a, b) => Expr::Binary(
            op,
            Box::new(substitute_synth_args(*a, repl)),
            Box::new(substitute_synth_args(*b, repl)),
        ),
        Expr::Compare(op, a, b) => Expr::Compare(
            op,
            Box::new(substitute_synth_args(*a, repl)),
            Box::new(substitute_synth_args(*b, repl)),
        ),
        Expr::Logic(op, a, b) => Expr::Logic(
            op,
            Box::new(substitute_synth_args(*a, repl)),
            Box::new(substitute_synth_args(*b, repl)),
        ),
        Expr::Ternary(c, t, f) => Expr::Ternary(
            Box::new(substitute_synth_args(*c, repl)),
            Box::new(substitute_synth_args(*t, repl)),
            Box::new(substitute_synth_args(*f, repl)),
        ),
        Expr::Call(name, list) => Expr::Call(
            name,
            list.into_iter()
                .map(|e| substitute_synth_args(e, repl))
                .collect(),
        ),
    }
}

fn expand_helpers(
    text: &str,
    helpers: &HashMap<String, String>,
    visiting: &mut Vec<String>,
) -> Result<String, String> {
    if helpers.is_empty() {
        return Ok(text.to_string());
    }
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        // Skip numeric literals (including scientific notation like 1.2e-3)
        if c.is_ascii_digit() || (c == b'.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit())
        {
            let start = i;
            i = scan_number(bytes, i);
            out.push_str(&text[start..i]);
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b':')
            {
                i += 1;
            }
            let ident = &text[start..i];
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let is_call = j < bytes.len() && bytes[j] == b'(';
            if !is_call {
                if let Some(body) = helpers.get(ident) {
                    if visiting.iter().any(|v| v == ident) {
                        return Err(format!(
                            "cyclic helper expression reference involving '{ident}'"
                        ));
                    }
                    visiting.push(ident.to_string());
                    let inner = expand_helpers(body, helpers, visiting)?;
                    visiting.pop();
                    out.push('(');
                    out.push_str(&inner);
                    out.push(')');
                    continue;
                }
            }
            out.push_str(ident);
        } else {
            out.push(c as char);
            i += 1;
        }
    }
    Ok(out)
}

fn rewrite_params_to_positional(
    text: &str,
    param_names: &[String],
    ast_helpers: &HashMap<String, (Expr, usize)>,
    args: &mut Vec<usize>,
    ast_slots: &mut Vec<(usize, String)>,
) -> Result<String, String> {
    const SYNTH_BASE: usize = 100_000;
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_digit() || (c == b'.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit())
        {
            let start = i;
            i = scan_number(bytes, i);
            out.push_str(&text[start..i]);
        } else if c == b'@' {
            return Err(format!(
                "positional '@i' syntax is not allowed in named expression '{text}'; reference parameter names directly"
            ));
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b':')
            {
                i += 1;
            }
            let ident = &text[start..i];
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let is_call = j < bytes.len() && bytes[j] == b'(';
            if is_call {
                out.push_str(ident);
            } else if ast_helpers.contains_key(ident) {
                let synth_slot = match ast_slots.iter().find(|(_, k)| k == ident) {
                    Some((slot, _)) => *slot,
                    None => {
                        let s = SYNTH_BASE + ast_slots.len();
                        ast_slots.push((s, ident.to_string()));
                        s
                    }
                };
                out.push('@');
                out.push_str(&synth_slot.to_string());
            } else if let Some(param_idx) = param_names.iter().position(|n| n == ident) {
                let slot = match args.iter().position(|&idx| idx == param_idx) {
                    Some(existing) => existing,
                    None => {
                        let s = args.len();
                        args.push(param_idx);
                        s
                    }
                };
                out.push('@');
                out.push_str(&slot.to_string());
            } else if ident.eq_ignore_ascii_case("pi") {
                out.push_str("pi()");
            } else {
                return Err(format!(
                    "unknown parameter '{ident}' in expression '{text}'"
                ));
            }
        } else {
            out.push(c as char);
            i += 1;
        }
    }
    Ok(out)
}

fn scan_number(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    while i < bytes.len() {
        let d = bytes[i];
        let exp_sign = (d == b'+' || d == b'-') && i > start && matches!(bytes[i - 1], b'e' | b'E');
        if d.is_ascii_digit() || d == b'.' || d == b'e' || d == b'E' || exp_sign {
            i += 1;
        } else {
            break;
        }
    }
    i
}

/// Convert a compiled `(Expr, args)` into the most compact [`YieldScale`]:
/// `One` for constant `1.0`, `Param(k)` for bare `@0`, or a deduplicated `Expr(idx)`.
pub(crate) fn expr_to_yield_scale(
    model: &mut Model,
    name: impl Into<String>,
    expr: Expr,
    args: Vec<usize>,
) -> Result<(YieldScale, bool), String> {
    if expr == Expr::Number(1.0) {
        return Ok((YieldScale::One, false));
    }
    if expr == Expr::Arg(0) && args.len() == 1 {
        return Ok((YieldScale::Param(args[0]), false));
    }
    let (idx, added) = add_yield_expr_dedup(model, name, expr, args)?;
    Ok((YieldScale::Expr(idx), added))
}

/// Convert a `toml::Value` into a `serde_json::Value` so TOML and JSON parsers share one validated loader.
pub(crate) fn toml_to_json(val: &toml::Value) -> Result<serde_json::Value, String> {
    use serde_json::{Map, Number, Value as J};
    match val {
        toml::Value::String(s) => Ok(J::String(s.clone())),
        toml::Value::Integer(n) => Ok(J::Number(Number::from(*n))),
        toml::Value::Float(f) => Number::from_f64(*f)
            .map(J::Number)
            .ok_or_else(|| format!("non-finite float {f} in TOML")),
        toml::Value::Boolean(b) => Ok(J::Bool(*b)),
        toml::Value::Datetime(dt) => Ok(J::String(dt.to_string())),
        toml::Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(toml_to_json(item)?);
            }
            Ok(J::Array(out))
        }
        toml::Value::Table(tbl) => {
            let mut map = Map::new();
            for (k, v) in tbl {
                map.insert(k.clone(), toml_to_json(v)?);
            }
            Ok(J::Object(map))
        }
    }
}
