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
use crate::physics_model::builder::{full_match, Cell, ModelBuilder};
use crate::physics_model::spec_file::{self, first_of, text_of, Table};
use crate::physics_model::{compile_named_expr, parse_f64_or_inf, PhysicsModelSummary};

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
        Self::from_json_value(&spec_file::parse_toml(text, "declarative model")?)
    }

    /// Parse a declarative model from JSON text.
    pub fn from_json(text: &str) -> Result<Self, String> {
        Self::from_json_value(&spec_file::parse_json(text, "declarative model")?)
    }

    /// Load a declarative model from a `.toml` or `.json` file on disk.
    pub fn load(path: &Path) -> Result<Self, String> {
        Self::from_json_value(&spec_file::load(path, "declarative model")?)
    }

    /// Parse from a `serde_json::Value` object.
    pub fn from_json_value(root: &Value) -> Result<Self, String> {
        let table = root
            .as_object()
            .ok_or("declarative model must be a TOML table / JSON object")?;
        Ok(Self {
            name: text_of(table, &["name"]),
            description: text_of(table, &["description"]),
            unmapped_signals: text_of(table, &["unmapped_signals", "default_unmapped_signals"]),
            pois: parse_tables(table, &["poi", "pois"], |t, ctx| parse_param(t, ctx, 1.0))?,
            params: parse_tables(table, &["param", "params"], |t, ctx| {
                parse_param(t, ctx, 0.0)
            })?,
            exprs: parse_tables(table, &["expr", "exprs"], parse_expr)?,
            scales: parse_tables(table, &["scale", "scales"], parse_scale)?,
            constraints: parse_tables(table, &["constraint", "constraints"], parse_constraint)?,
            mask_channels: parse_list(table, &["mask_channels", "mask_channel"], |v, ctx| {
                let name = v.as_str().map(str::to_string);
                name.ok_or_else(|| format!("{ctx}: expected string"))
            })?,
        })
    }

    /// Apply this declarative model onto `model`, registering POIs, auxiliary parameters,
    /// yield scaling expressions, formula constraints, and channel masks.
    pub fn apply(&self, model: &mut Model) -> Result<PhysicsModelSummary, String> {
        let mut b = ModelBuilder::new(model, self.name.as_deref().unwrap_or("declarative"));

        // 1. Register extra parameters first (POIs may override/promote if also listed)
        for p in &self.params {
            b.param(&p.name, p.initial, p.bounds, p.constant, true)?;
        }
        for p in &self.pois {
            let idx = b.floating(&p.name, p.initial, p.bounds)?;
            b.pois.push(idx);
        }

        // 2. Build helper expression dictionary
        let mut helpers = HashMap::with_capacity(self.exprs.len());
        for e in &self.exprs {
            if e.name.trim().is_empty() {
                return Err("declarative [[expr]] has empty name".into());
            }
            helpers.insert(e.name.clone(), e.formula.clone());
        }
        // Validate all helper expressions eagerly (including cycle detection)
        for e in &self.exprs {
            compile_named_expr(&e.name, &helpers, b.model)?;
        }

        // 3. Compile the scaling rules and apply them to the cells (last matching rule wins)
        let mut rules = Vec::with_capacity(self.scales.len());
        for (rule_idx, s) in self.scales.iter().enumerate() {
            let channel = PatternMatcher::parse(&s.channel)?;
            let process = PatternMatcher::parse(&s.process)?;
            let label = format!("decl_scale_{rule_idx}");
            let scale = b.scale_with(label, &s.expr, &helpers, &HashMap::new())?;
            rules.push((channel, process, scale, &s.expr));
        }
        let unmapped = self.unmapped_signals.as_deref().unwrap_or("1");
        let zero = match unmapped {
            "0" => b.zero()?,
            _ => YieldScale::One,
        };
        for index in 0..b.model.cells.len() {
            let cell = Cell::of(b.model, index);
            let matched = rules.iter().rev().find(|(channel, process, ..)| {
                (channel.is_match(&cell.channel) || channel.is_match(&cell.bin))
                    && process.is_match(&cell.process)
            });
            let scale = if let Some((_, _, scale, expr_text)) = matched {
                b.notes.push(format!("{cell} -> {expr_text}"));
                *scale
            } else {
                match unmapped {
                    _ if rules.is_empty() => continue,
                    "keep" => continue,
                    "0" if cell.is_signal => zero,
                    "0" | "1" => YieldScale::One,
                    other => {
                        return Err(format!(
                            "declarative model: unknown unmapped_signals mode '{other}' (expected '1', '0', or 'keep')"
                        ))
                    }
                }
            };
            b.model.structure_mut().cell_yield_scale[index] = scale;
        }

        // 4. Register optional formula constraints
        for c in &self.constraints {
            let (expr, args) = compile_named_expr(&c.formula, &helpers, b.model)?;
            b.model
                .add_formula_constraint(&c.name, expr, args, c.sigma)?;
            b.notes.push(format!(
                "constraint {}: ({}) / {}",
                c.name, c.formula, c.sigma
            ));
        }

        // 5. Apply optional channel masks
        for name in &self.mask_channels {
            let clean = name.strip_prefix("mask_").unwrap_or(name);
            let mut matched_any = false;
            for j in 0..b.model.bins.len() {
                let (channel, bin) = (&b.model.channel_of[j], &b.model.bins[j]);
                let is_named = [name.as_str(), clean]
                    .iter()
                    .any(|n| channel == n || bin == n);
                if is_named || crate::datacard::matches(clean, channel) {
                    b.model.channel_mask[j] = true;
                    matched_any = true;
                }
            }
            if !matched_any {
                return Err(format!(
                    "declarative model mask_channels: '{name}' matched no channel or bin"
                ));
            }
            b.notes.push(format!("masked channel {name}"));
        }

        // A model without POIs of its own keeps the datacard's
        b.finish_or_keep_pois()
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
            let re = full_match(inner)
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

/// Parse every entry of the array at the first of `keys` that is there; `parse` gets the entry and its place, such
/// as `poi[0]`, for errors.
fn parse_list<T>(
    table: &Table,
    keys: &[&str],
    parse: impl Fn(&Value, &str) -> Result<T, String>,
) -> Result<Vec<T>, String> {
    let Some(key) = keys.iter().find(|&&key| table.contains_key(key)) else {
        return Ok(Vec::new());
    };
    let entries = table[*key]
        .as_array()
        .ok_or_else(|| format!("field '{key}' must be an array"))?;
    let entries = entries.iter().enumerate();
    entries
        .map(|(idx, entry)| parse(entry, &format!("{}[{idx}]", keys[0])))
        .collect()
}

/// [`parse_list`] for an array of tables.
fn parse_tables<T>(
    table: &Table,
    keys: &[&str],
    parse: impl Fn(&Table, &str) -> Result<T, String>,
) -> Result<Vec<T>, String> {
    parse_list(table, keys, |entry, ctx| {
        let entry = entry.as_object();
        parse(
            entry.ok_or_else(|| format!("{ctx}: expected table/object"))?,
            ctx,
        )
    })
}

/// The string at the first of `keys` that is there; `field` names it in the error.
fn required_text(table: &Table, ctx: &str, keys: &[&str], field: &str) -> Result<String, String> {
    text_of(table, keys).ok_or_else(|| format!("{ctx}: missing string field {field}"))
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

fn parse_bounds(item: &Table, ctx: &str) -> Result<(f64, f64), String> {
    let Some(v) = first_of(item, &["bounds", "range"]) else {
        return Ok((f64::NEG_INFINITY, f64::INFINITY));
    };
    let bounds = v
        .as_array()
        .ok_or_else(|| format!("{ctx}: bounds must be a 2-element array [lo, hi]"))?;
    let [lo, hi] = bounds.as_slice() else {
        return Err(format!("{ctx}: bounds must have exactly 2 elements"));
    };
    let (lo, hi) = (value_to_f64(lo, ctx)?, value_to_f64(hi, ctx)?);
    if lo > hi {
        return Err(format!("{ctx}: bounds [{lo}, {hi}] have lo > hi"));
    }
    Ok((lo, hi))
}

fn parse_param(item: &Table, ctx: &str, default_initial: f64) -> Result<ParamDecl, String> {
    let name = required_text(item, ctx, &["name"], "'name'")?;
    let initial = match first_of(item, &["initial", "value"]) {
        Some(initial) => value_to_f64(initial, ctx)?,
        None => default_initial,
    };
    let bounds = parse_bounds(item, ctx)?;
    let constant = first_of(item, &["const", "constant"]).and_then(Value::as_bool);
    Ok(ParamDecl {
        name,
        initial,
        bounds,
        constant: constant.unwrap_or(false),
    })
}

fn parse_expr(item: &Table, ctx: &str) -> Result<ExprDecl, String> {
    Ok(ExprDecl {
        name: required_text(item, ctx, &["name"], "'name'")?,
        formula: required_text(item, ctx, &["formula", "expr"], "'formula'")?,
    })
}

fn parse_scale(item: &Table, ctx: &str) -> Result<ScaleDecl, String> {
    Ok(ScaleDecl {
        channel: text_of(item, &["channel", "channel_glob", "bin"]).unwrap_or_else(|| "*".into()),
        process: required_text(
            item,
            ctx,
            &["process", "process_glob"],
            "'process' / 'process_glob'",
        )?,
        expr: required_text(
            item,
            ctx,
            &["expr", "expr_text", "scale", "formula"],
            "'expr' / 'expr_text'",
        )?,
    })
}

fn parse_constraint(item: &Table, ctx: &str) -> Result<ConstraintDecl, String> {
    let name = text_of(item, &["name"]).unwrap_or_else(|| "constr".into());
    let formula = required_text(item, ctx, &["formula", "expr"], "'formula'")?;
    let sigma = first_of(item, &["sigma", "delta"])
        .ok_or_else(|| format!("{ctx}: missing numeric field 'sigma' / 'delta'"))?;
    let sigma = value_to_f64(sigma, ctx)?;
    if !(sigma > 0.0 && sigma.is_finite()) {
        return Err(format!("{ctx}: sigma must be finite and > 0, got {sigma}"));
    }
    Ok(ConstraintDecl {
        name,
        formula,
        sigma,
    })
}
