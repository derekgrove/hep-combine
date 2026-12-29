//! Zero-Python declarative TOML/JSON `PhysicsModel` frontend (`G2.03`).
//!
//! Example TOML specification:
//! ```toml
//! name = "my_eft_model"
//! mask_channels = ["CR_unused"]
//!
//! [[poi]]
//! name = "cHW"
//! initial = 0.0
//! bounds = [-5.0, 5.0]
//!
//! [[param]]
//! name = "cHG"
//! initial = 0.0
//! bounds = [-2.0, 2.0]
//!
//! [[expr]]
//! name = "mu_ggH"
//! formula = "1.0 + 12.0 * cHG + 36.0 * cHG^2"
//!
//! [[scale]]
//! channel = "*"
//! process = "ggH*"
//! expr = "mu_ggH"
//!
//! [[constraint]]
//! name = "reg_cHW"
//! formula = "cHW"
//! sigma = 2.0
//! ```

use std::collections::HashMap;
use std::path::Path;

use regex::Regex;
use serde_json::Value;

use crate::model::{Model, YieldScale};
use crate::physics_model::{
    compile_named_expr, count_cell_scales, ensure_parameter, expr_to_yield_scale,
    freeze_unused_params, parse_f64_or_inf, toml_to_json, PhysicsModelSummary,
};

/// Declaration of a POI or auxiliary parameter in a [`DeclarativeModel`].
#[derive(Debug, Clone, PartialEq)]
pub struct ParamDecl {
    pub name: String,
    pub initial: f64,
    pub bounds: (f64, f64),
    /// Whether this parameter is held constant (`const = true`). Ignored for POIs.
    pub constant: bool,
}

/// Named helper expression usable inside later `[[expr]]`, `[[scale]]`, or `[[constraint]]` formulas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExprDecl {
    pub name: String,
    pub formula: String,
}

/// Mapping from `(channel_glob, process_glob)` to a yield-scaling expression.
///
/// Patterns default to shell-style globs (`*`, `?`, `[...]`); wrapping a pattern in `rgx{...}`
/// switches to a full-string regular expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScaleDecl {
    pub channel: String,
    pub process: String,
    pub expr: String,
}

/// Optional formula-based Gaussian constraint penalty `0.5 * (formula / sigma)^2`.
#[derive(Debug, Clone, PartialEq)]
pub struct ConstraintDecl {
    pub name: String,
    pub formula: String,
    pub sigma: f64,
}

/// Declarative zero-Python physics model parsed from TOML or JSON.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DeclarativeModel {
    pub name: Option<String>,
    pub description: Option<String>,
    pub pois: Vec<ParamDecl>,
    pub params: Vec<ParamDecl>,
    pub exprs: Vec<ExprDecl>,
    pub scales: Vec<ScaleDecl>,
    pub constraints: Vec<ConstraintDecl>,
    pub mask_channels: Vec<String>,
    /// Behavior for signal cells not matched by any `[[scale]]` rule:
    /// `"1"` (default, Combine `multiSignalModel` semantics), `"0"`, or `"keep"`.
    pub unmapped_signals: Option<String>,
}

impl DeclarativeModel {
    /// Parse a declarative model from TOML text.
    pub fn from_toml(text: &str) -> Result<Self, String> {
        let tbl: toml::Table = text
            .parse()
            .map_err(|e| format!("failed to parse declarative model TOML: {e}"))?;
        let json = toml_to_json(&toml::Value::Table(tbl))?;
        Self::from_json_value(&json)
    }

    /// Parse a declarative model from JSON text.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let json: Value = serde_json::from_str(text)
            .map_err(|e| format!("failed to parse declarative model JSON: {e}"))?;
        Self::from_json_value(&json)
    }

    /// Load a declarative model from a `.toml` or `.json` file on disk.
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase());
        match ext.as_deref() {
            Some("json") => Self::from_json(&text),
            Some("toml") => Self::from_toml(&text),
            _ => {
                if text.trim_start().starts_with('{') {
                    Self::from_json(&text)
                } else {
                    Self::from_toml(&text)
                }
            }
        }
    }

    /// Parse from a `serde_json::Value` object.
    pub fn from_json_value(root: &Value) -> Result<Self, String> {
        let obj = root
            .as_object()
            .ok_or_else(|| "declarative model must be a TOML table / JSON object".to_string())?;

        let name = obj.get("name").and_then(Value::as_str).map(str::to_string);
        let description = obj
            .get("description")
            .and_then(Value::as_str)
            .map(str::to_string);
        let unmapped_signals = obj
            .get("unmapped_signals")
            .or_else(|| obj.get("default_unmapped_signals"))
            .and_then(Value::as_str)
            .map(str::to_string);

        let pois = parse_param_list(obj, &["poi", "pois"], true)?;
        let params = parse_param_list(obj, &["param", "params"], false)?;
        let exprs = parse_expr_list(obj, &["expr", "exprs"])?;
        let scales = parse_scale_list(obj, &["scale", "scales"])?;
        let constraints = parse_constraint_list(obj, &["constraint", "constraints"])?;
        let mask_channels = parse_string_list(obj, &["mask_channels", "mask_channel"])?;

        Ok(Self {
            name,
            description,
            pois,
            params,
            exprs,
            scales,
            constraints,
            mask_channels,
            unmapped_signals,
        })
    }

    /// Apply this declarative model onto `model`, registering POIs, auxiliary parameters,
    /// yield scaling expressions, formula constraints, and channel masks.
    pub fn apply(&self, model: &mut Model) -> Result<PhysicsModelSummary, String> {
        let old_pois = model.pois.clone();
        let ye_before = model.yield_exprs.len();
        let fc_before = model.formula_constraints.len();
        let mut added_params = Vec::new();
        let mut notes = Vec::new();

        // 1. Register extra parameters first (POIs may override/promote if also listed)
        for p in &self.params {
            let (_idx, added) =
                ensure_parameter(model, &p.name, p.initial, p.bounds, p.constant, true)?;
            if added {
                added_params.push(p.name.clone());
            }
        }

        // 2. Register POIs
        let mut poi_indices = Vec::with_capacity(self.pois.len());
        for p in &self.pois {
            let (idx, added) = ensure_parameter(model, &p.name, p.initial, p.bounds, false, true)?;
            if added {
                added_params.push(p.name.clone());
            }
            poi_indices.push(idx);
        }

        // 3. Build helper expression dictionary
        let mut helpers = HashMap::with_capacity(self.exprs.len());
        for e in &self.exprs {
            if e.name.trim().is_empty() {
                return Err("declarative [[expr]] has empty name".into());
            }
            helpers.insert(e.name.clone(), e.formula.clone());
        }

        // Validate all helper expressions eagerly (including cycle detection)
        for e in &self.exprs {
            let _ = compile_named_expr(&e.name, &helpers, model)?;
        }

        // 4. Pre-compile each [[scale]] rule
        struct CompiledRule {
            ch_pat: PatternMatcher,
            proc_pat: PatternMatcher,
            scale: YieldScale,
            expr_text: String,
        }
        let mut compiled_rules = Vec::with_capacity(self.scales.len());
        for (rule_idx, s) in self.scales.iter().enumerate() {
            let ch_pat = PatternMatcher::parse(&s.channel)?;
            let proc_pat = PatternMatcher::parse(&s.process)?;
            let (expr, args) = compile_named_expr(&s.expr, &helpers, model)?;
            let label = format!("decl_scale_{rule_idx}");
            let (scale, _) = expr_to_yield_scale(model, label, expr, args)?;
            compiled_rules.push(CompiledRule {
                ch_pat,
                proc_pat,
                scale,
                expr_text: s.expr.clone(),
            });
        }

        // 5. Apply scaling rules to cells (last matching rule wins)
        let unmapped_mode = self.unmapped_signals.as_deref().unwrap_or("1");
        let zero_scale = if unmapped_mode == "0" {
            Some(crate::physics_model::zero_yield_scale(model)?.0)
        } else {
            None
        };
        let n_cells = model.cells.len();
        for i in 0..n_cells {
            let bin_name = model.cells[i].0.clone();
            let proc_name = model.cells[i].1.clone();
            let ch_name = model.channel_of[model.cell_bin[i]].clone();
            let mut matched: Option<(YieldScale, &str)> = None;
            for rule in &compiled_rules {
                let ch_ok = rule.ch_pat.is_match(&ch_name)
                    || (bin_name != ch_name && rule.ch_pat.is_match(&bin_name));
                if ch_ok && rule.proc_pat.is_match(&proc_name) {
                    matched = Some((rule.scale, rule.expr_text.as_str()));
                }
            }
            if let Some((scale, expr_text)) = matched {
                model.structure_mut().cell_yield_scale[i] = scale;
                notes.push(format!("{ch_name}/{proc_name} -> {expr_text}"));
            } else if !self.scales.is_empty() {
                match unmapped_mode {
                    "1" => model.structure_mut().cell_yield_scale[i] = YieldScale::One,
                    "0" => {
                        if model.is_signal[i] {
                            let zs = zero_scale.ok_or_else(|| {
                                "declarative model: internal error resolving zero yield scale"
                                    .to_string()
                            })?;
                            model.structure_mut().cell_yield_scale[i] = zs;
                        } else {
                            model.structure_mut().cell_yield_scale[i] = YieldScale::One;
                        }
                    }
                    "keep" => {}
                    other => {
                        return Err(format!(
                            "declarative model: unknown unmapped_signals mode '{other}' (expected '1', '0', or 'keep')"
                        ));
                    }
                }
            }
        }

        // 6. Register optional formula constraints
        for c in &self.constraints {
            let (expr, args) = compile_named_expr(&c.formula, &helpers, model)?;
            model.add_formula_constraint(&c.name, expr, args, c.sigma)?;
            notes.push(format!(
                "constraint {}: ({}) / {}",
                c.name, c.formula, c.sigma
            ));
        }

        // 7. Apply optional channel masks
        for ch in &self.mask_channels {
            let clean = ch.strip_prefix("mask_").unwrap_or(ch);
            let mut matched_any = false;
            for j in 0..model.bins.len() {
                if model.channel_of[j] == ch.as_str()
                    || model.bins[j] == ch.as_str()
                    || model.channel_of[j] == clean
                    || model.bins[j] == clean
                    || crate::datacard::matches(clean, &model.channel_of[j])
                {
                    model.channel_mask[j] = true;
                    matched_any = true;
                }
            }
            if !matched_any {
                return Err(format!(
                    "declarative model mask_channels: '{ch}' matched no channel or bin"
                ));
            }
            notes.push(format!("masked channel {ch}"));
        }

        // 8. Redefine POIs & freeze any old unused default POI (`r`)
        if !poi_indices.is_empty() {
            model.redefine_pois(poi_indices)?;
        }
        freeze_unused_params(model, &old_pois);

        let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
        let pois = model.pois.iter().map(|&k| model.names[k].clone()).collect();
        Ok(PhysicsModelSummary {
            model_name: self
                .name
                .clone()
                .unwrap_or_else(|| "declarative".to_string()),
            pois,
            added_params,
            scaled_cells,
            unity_cells,
            zero_cells,
            yield_exprs_added: model.yield_exprs.len() - ye_before,
            formula_constraints_added: model.formula_constraints.len() - fc_before,
            notes,
        })
    }
}

enum PatternMatcher {
    Glob(String),
    Regex(Regex),
}

impl PatternMatcher {
    fn parse(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        if let Some(inner) = s.strip_prefix("rgx{").and_then(|t| t.strip_suffix('}')) {
            let re = Regex::new(&format!("^(?:{inner})$"))
                .map_err(|e| format!("invalid regex '{inner}' in declarative scale rule: {e}"))?;
            Ok(PatternMatcher::Regex(re))
        } else {
            Ok(PatternMatcher::Glob(s.to_string()))
        }
    }

    fn is_match(&self, text: &str) -> bool {
        match self {
            PatternMatcher::Glob(pat) => crate::datacard::matches(pat, text),
            PatternMatcher::Regex(re) => re.is_match(text),
        }
    }
}

fn get_array<'a>(
    obj: &'a serde_json::Map<String, Value>,
    keys: &[&str],
) -> Result<Option<&'a [Value]>, String> {
    for &k in keys {
        if let Some(v) = obj.get(k) {
            let arr = v
                .as_array()
                .ok_or_else(|| format!("field '{k}' must be an array"))?;
            return Ok(Some(arr.as_slice()));
        }
    }
    Ok(None)
}

fn value_to_f64(v: &Value, ctx: &str) -> Result<f64, String> {
    if let Some(x) = v.as_f64() {
        return Ok(x);
    }
    if let Some(s) = v.as_str() {
        return parse_f64_or_inf(s).map_err(|e| format!("{ctx}: {e}"));
    }
    Err(format!("{ctx}: expected number or 'inf'/'-inf' string"))
}

fn parse_bounds(
    item: &serde_json::Map<String, Value>,
    default_bounds: (f64, f64),
    ctx: &str,
) -> Result<(f64, f64), String> {
    let Some(v) = item.get("bounds").or_else(|| item.get("range")) else {
        return Ok(default_bounds);
    };
    let arr = v
        .as_array()
        .ok_or_else(|| format!("{ctx}: bounds must be a 2-element array [lo, hi]"))?;
    if arr.len() != 2 {
        return Err(format!("{ctx}: bounds must have exactly 2 elements"));
    }
    let lo = value_to_f64(&arr[0], ctx)?;
    let hi = value_to_f64(&arr[1], ctx)?;
    if lo > hi {
        return Err(format!("{ctx}: bounds [{lo}, {hi}] have lo > hi"));
    }
    Ok((lo, hi))
}

fn parse_param_list(
    obj: &serde_json::Map<String, Value>,
    keys: &[&str],
    is_poi: bool,
) -> Result<Vec<ParamDecl>, String> {
    let Some(arr) = get_array(obj, keys)? else {
        return Ok(Vec::new());
    };
    let default_bounds = (f64::NEG_INFINITY, f64::INFINITY);
    let mut out = Vec::with_capacity(arr.len());
    for (idx, v) in arr.iter().enumerate() {
        let ctx = format!("{}[{idx}]", keys[0]);
        let item = v
            .as_object()
            .ok_or_else(|| format!("{ctx}: expected table/object"))?;
        let name = item
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{ctx}: missing string field 'name'"))?
            .to_string();
        let initial = match item.get("initial").or_else(|| item.get("value")) {
            Some(iv) => value_to_f64(iv, &ctx)?,
            None => {
                if is_poi {
                    1.0
                } else {
                    0.0
                }
            }
        };
        let bounds = parse_bounds(item, default_bounds, &ctx)?;
        let constant = item
            .get("const")
            .or_else(|| item.get("constant"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        out.push(ParamDecl {
            name,
            initial,
            bounds,
            constant,
        });
    }
    Ok(out)
}

fn parse_expr_list(
    obj: &serde_json::Map<String, Value>,
    keys: &[&str],
) -> Result<Vec<ExprDecl>, String> {
    let Some(arr) = get_array(obj, keys)? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, v) in arr.iter().enumerate() {
        let ctx = format!("{}[{idx}]", keys[0]);
        let item = v
            .as_object()
            .ok_or_else(|| format!("{ctx}: expected table/object"))?;
        let name = item
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{ctx}: missing string field 'name'"))?
            .to_string();
        let formula = item
            .get("formula")
            .or_else(|| item.get("expr"))
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{ctx}: missing string field 'formula'"))?
            .to_string();
        out.push(ExprDecl { name, formula });
    }
    Ok(out)
}

fn parse_scale_list(
    obj: &serde_json::Map<String, Value>,
    keys: &[&str],
) -> Result<Vec<ScaleDecl>, String> {
    let Some(arr) = get_array(obj, keys)? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, v) in arr.iter().enumerate() {
        let ctx = format!("{}[{idx}]", keys[0]);
        let item = v
            .as_object()
            .ok_or_else(|| format!("{ctx}: expected table/object"))?;
        let channel = item
            .get("channel")
            .or_else(|| item.get("channel_glob"))
            .or_else(|| item.get("bin"))
            .and_then(Value::as_str)
            .unwrap_or("*")
            .to_string();
        let process = item
            .get("process")
            .or_else(|| item.get("process_glob"))
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{ctx}: missing string field 'process' / 'process_glob'"))?
            .to_string();
        let expr = item
            .get("expr")
            .or_else(|| item.get("expr_text"))
            .or_else(|| item.get("scale"))
            .or_else(|| item.get("formula"))
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{ctx}: missing string field 'expr' / 'expr_text'"))?
            .to_string();
        out.push(ScaleDecl {
            channel,
            process,
            expr,
        });
    }
    Ok(out)
}

fn parse_constraint_list(
    obj: &serde_json::Map<String, Value>,
    keys: &[&str],
) -> Result<Vec<ConstraintDecl>, String> {
    let Some(arr) = get_array(obj, keys)? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, v) in arr.iter().enumerate() {
        let ctx = format!("{}[{idx}]", keys[0]);
        let item = v
            .as_object()
            .ok_or_else(|| format!("{ctx}: expected table/object"))?;
        let name = item
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("constr")
            .to_string();
        let formula = item
            .get("formula")
            .or_else(|| item.get("expr"))
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{ctx}: missing string field 'formula'"))?
            .to_string();
        let sigma_val = item
            .get("sigma")
            .or_else(|| item.get("delta"))
            .ok_or_else(|| format!("{ctx}: missing numeric field 'sigma' / 'delta'"))?;
        let sigma = value_to_f64(sigma_val, &ctx)?;
        if !(sigma > 0.0 && sigma.is_finite()) {
            return Err(format!("{ctx}: sigma must be finite and > 0, got {sigma}"));
        }
        out.push(ConstraintDecl {
            name,
            formula,
            sigma,
        });
    }
    Ok(out)
}

fn parse_string_list(
    obj: &serde_json::Map<String, Value>,
    keys: &[&str],
) -> Result<Vec<String>, String> {
    let Some(arr) = get_array(obj, keys)? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, v) in arr.iter().enumerate() {
        let s = v
            .as_str()
            .ok_or_else(|| format!("{}[{idx}]: expected string", keys[0]))?;
        out.push(s.to_string());
    }
    Ok(out)
}
