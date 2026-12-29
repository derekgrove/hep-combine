//! Declarative TOML / JSON / HS3 v0.2-subset parametric & `MultiPdf` workspace frontend (`G2.04`–`G2.06`).
//!
//! Organized around one canonical schema registry ([`schema`]) driving:
//! - `toml_io`: physicist-friendly declarative TOML/JSON parsing & export
//! - `hs3_io`: standard HS3 `v0.2` JSON import & lossless export
//! - `read_nodes`, `write_nodes`: function and PDF nodes of both
//! - `validate`: reference, domain, and PDF DAG acyclicity validation
//! - `inspect`: human-readable terminal workspace summary
//!
//! All existing public entry points are re-exported at the module root so external callers
//! compile unchanged.

pub mod schema;

mod hs3_io;
mod inspect;
mod node_args;
mod read_nodes;
mod toml_io;
mod validate;
mod write_nodes;

use std::collections::HashSet;
use std::fmt::{self, Write as _};
use std::path::Path;

use serde_json::{Map as JsonMap, Number as JsonNumber, Value as JsonValue};

use crate::workspace::graph::{RooCatDef, RooFuncDef, RooVarDef, RooWorkspaceGraph};
use crate::workspace::read_rooworkspace;

pub use hs3_io::{export_hs3_json, export_hs3_json_typed, parse_hs3_json};
pub use inspect::summarize_workspace;
pub use schema::{
    classify_hs3_dialect, resolve_hs3_dist_kind, FuncKind, FuncSchemaSpec, Hs3Dialect, Hs3DistKind,
    PdfCategory, PdfKind, PdfSchemaSpec, FUNC_SCHEMAS, HS3_VERSION, PDF_SCHEMAS,
};
pub use toml_io::{export_declarative_toml, parse_declarative_json, parse_declarative_toml};
pub use validate::validate_workspace;

/// Default lower bound for unbounded variables, matching [`crate::workspace::graph`].
pub(super) const UNBOUNDED_MIN: f64 = -1e30;
/// Default upper bound for unbounded variables, matching [`crate::workspace::graph`].
pub(super) const UNBOUNDED_MAX: f64 = 1e30;

// =============================================================================
// Auto-Detecting File Loaders
// =============================================================================

/// Load a declarative TOML, declarative JSON, or HS3 `v0.2` JSON workspace file from disk.
pub fn load_declarative_file(path: &Path) -> Result<RooWorkspaceGraph, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read workspace file {}: {e}", path.display()))?;
    if is_json(&text, lowercase_extension(path).as_deref()) {
        parse_json_auto(&text, path.parent())
    } else {
        parse_declarative_toml(&text, path.parent())
    }
}

/// Auto-detect and load any supported workspace format from disk:
/// - `.root` (or ROOT magic header `b"root"`) → [`crate::workspace::read_rooworkspace`]
/// - `.toml` → [`parse_declarative_toml`]
/// - `.json` / `.hs3` → sniffs HS3 `v0.2` (`metadata.hs3_version` / `distributions` / `domains` /
///   `likelihoods` / `analyses`) → [`parse_hs3_json`], otherwise [`parse_declarative_json`].
pub fn load_workspace_any(path: &Path, ws_name: Option<&str>) -> Result<RooWorkspaceGraph, String> {
    let file =
        WorkspaceFile::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    match file {
        WorkspaceFile::Root => read_rooworkspace(path, ws_name),
        WorkspaceFile::Toml(text) => parse_declarative_toml(&text, path.parent()),
        WorkspaceFile::Json(text) => parse_json_auto(&text, path.parent()),
        WorkspaceFile::Unknown(problem) => Err(problem),
    }
}

/// A workspace file of a format found from its extension or content.
pub(super) enum WorkspaceFile {
    Root,
    Toml(String),
    Json(String),
    /// With the text of the error.
    Unknown(String),
}

impl WorkspaceFile {
    pub(super) fn read(path: &Path) -> std::io::Result<Self> {
        let extension = lowercase_extension(path);
        let text = match extension.as_deref() {
            Some("root") => return Ok(Self::Root),
            Some("toml" | "json" | "hs3") => std::fs::read_to_string(path)?,
            _ => {
                // Look for the magic bytes of a binary ROOT file before reading as UTF-8 text.
                let raw = std::fs::read(path)?;
                if raw.starts_with(b"root") {
                    return Ok(Self::Root);
                }
                match String::from_utf8(raw) {
                    Ok(text) => text,
                    Err(e) => {
                        return Ok(Self::Unknown(format!(
                            "{} is neither a ROOT file nor valid UTF-8 text: {e}",
                            path.display()
                        )))
                    }
                }
            }
        };
        if is_json(&text, extension.as_deref()) {
            Ok(Self::Json(text))
        } else {
            Ok(Self::Toml(text))
        }
    }
}

fn lowercase_extension(path: &Path) -> Option<String> {
    path.extension()?.to_str().map(str::to_ascii_lowercase)
}

/// Whether the text is JSON, not TOML, by its first character if the extension says nothing.
fn is_json(text: &str, extension: Option<&str>) -> bool {
    match extension {
        Some("toml") => false,
        Some("json" | "hs3") => true,
        _ => text.trim_start().starts_with('{'),
    }
}

fn parse_json_auto(text: &str, base_dir: Option<&Path>) -> Result<RooWorkspaceGraph, String> {
    let val: JsonValue =
        serde_json::from_str(text).map_err(|e| format!("failed to parse workspace JSON: {e}"))?;
    parse_json_value(&val, base_dir)
}

pub(super) fn parse_json_value(
    val: &JsonValue,
    base_dir: Option<&Path>,
) -> Result<RooWorkspaceGraph, String> {
    if is_hs3_json(val) {
        hs3_io::parse_hs3_value(val, base_dir)
    } else {
        toml_io::parse_declarative_value(val, base_dir)
    }
}

pub(super) fn is_hs3_json(val: &JsonValue) -> bool {
    let Some(obj) = val.as_object() else {
        return false;
    };
    if obj
        .get("metadata")
        .and_then(JsonValue::as_object)
        .is_some_and(|m| m.contains_key("hs3_version"))
    {
        return true;
    }
    [
        "distributions",
        "domains",
        "parameter_points",
        "likelihoods",
        "analyses",
    ]
    .iter()
    .any(|key| obj.contains_key(*key))
}

// =============================================================================
// Shared Workspace Graph & Strict Key Helpers
// =============================================================================

/// A variable with nothing but a value and a range.
pub(super) fn plain_variable(name: &str, value: f64, min: f64, max: f64) -> RooVarDef {
    RooVarDef {
        name: name.to_string(),
        title: String::new(),
        value,
        min,
        max,
        error: 0.0,
        constant: false,
        bins: None,
    }
}

/// Whether both bounds are real ones, not the stand-ins for "unbounded".
pub(super) fn is_bounded(min: f64, max: f64) -> bool {
    min > UNBOUNDED_MIN * 0.5 && max < UNBOUNDED_MAX * 0.5
}

/// The index of the state called `label`.
pub(super) fn state_index(cat: &RooCatDef, label: &str) -> Option<i32> {
    let (_, index) = cat.states.iter().find(|(name, _)| name == label)?;
    Some(*index)
}

pub(super) fn has_state_index(states: &[(String, i32)], index: i32) -> bool {
    states.iter().any(|(_, known)| *known == index)
}

/// `base`, or `base_1`, `base_2`, ... if that is taken.
pub(super) fn unused_name(base: String, is_taken: impl Fn(&str) -> bool) -> String {
    let mut name = base.clone();
    let mut suffix = 1usize;
    while is_taken(&name) {
        name = format!("{base}_{suffix}");
        suffix += 1;
    }
    name
}

/// One named entry of a document. Error texts about it start with `kind 'name'`.
#[derive(Clone, Copy)]
pub(super) struct Section<'a> {
    pub kind: &'static str,
    pub name: &'a str,
    pub obj: &'a JsonMap<String, JsonValue>,
}

impl fmt::Display for Section<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} '{}'", self.kind, self.name)
    }
}

impl<'a> Section<'a> {
    pub fn check_keys(&self, allowed: &[&str]) -> Result<(), String> {
        check_allowed_keys(self.obj, allowed, format_args!("{self}"))
    }

    pub fn has(&self, key: &str) -> bool {
        self.obj.contains_key(key)
    }

    /// The value under the first of `keys` that is present.
    pub fn find(&self, keys: &[&str]) -> Option<&'a JsonValue> {
        first_of(self.obj, keys)
    }

    /// Parse the value under the first of `keys` that is present. Errors call the field `keys[0]`.
    pub fn read<T>(
        &self,
        keys: &[&str],
        parse: impl Fn(&JsonValue, fmt::Arguments<'_>) -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        self.find(keys)
            .map(|v| parse(v, format_args!("{self}.{}", keys[0])))
            .transpose()
    }

    /// Like [`Self::read`] for one key, with `null` standing for an absent field.
    pub fn read_non_null<T>(
        &self,
        key: &str,
        parse: impl Fn(&JsonValue, fmt::Arguments<'_>) -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        match self.obj.get(key) {
            Some(v) if !v.is_null() => self.read(&[key], parse),
            _ => Ok(None),
        }
    }

    pub fn flag(&self, keys: &[&str]) -> Result<bool, String> {
        Ok(self.read(keys, parse_bool)?.unwrap_or(false))
    }

    pub fn strings(&self, keys: &[&str]) -> Result<Vec<String>, String> {
        Ok(self.read(keys, parse_string_list)?.unwrap_or_default())
    }

    pub fn number(&self, key: &str) -> Result<f64, String> {
        req_f64_field(self.obj, key, format_args!("{self}"))
    }

    /// The uncertainty in the field `error`, 0 if absent.
    pub fn uncertainty(&self) -> Result<f64, String> {
        let error = self.read(&["error"], parse_finite_f64)?.unwrap_or(0.0);
        if error < 0.0 {
            return Err(format!("{self}: error must be >= 0"));
        }
        Ok(error)
    }
}

pub(super) fn check_allowed_keys(
    obj: &JsonMap<String, JsonValue>,
    allowed: &[&str],
    ctx: fmt::Arguments<'_>,
) -> Result<(), String> {
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "{ctx}: unknown key '{key}' (allowed keys: {})",
                allowed.join(", ")
            ));
        }
    }
    Ok(())
}

// =============================================================================
// Named-Variable Formula Rewriter & Inline Numeric Literal Shorthand
// =============================================================================

/// Rewrite a formula string supporting `@0`/`@1`, `x[0]`/`x[1]`, AND named variable identifiers
/// into canonical `@k` form with an ordered `dependents` vector.
///
/// Function calls (identifiers followed by `(`, including `TMath::Power(...)`, `exp(...)`, etc.)
/// and scientific-notation numbers (`1.5e-3`, `2E+4`) are preserved verbatim.
pub(super) fn rewrite_named_formula(
    owner: &str,
    expr: &str,
    explicit_deps: Option<Vec<String>>,
) -> Result<(String, Vec<String>), String> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return Err(format!("formula '{owner}': expression cannot be empty"));
    }

    let bytes = trimmed.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut out = String::with_capacity(len + 16);
    let mut deps: Vec<String> = explicit_deps.clone().unwrap_or_default();
    let has_explicit = explicit_deps.is_some();
    let check_positional = |open: &str, digits: &str, close: &str, n_deps: usize| {
        let idx: usize = digits.parse().map_err(|_| {
            format!("formula '{owner}': invalid positional index '{open}{digits}{close}'")
        })?;
        if !has_explicit {
            return Err(format!(
                "formula '{owner}': uses positional '{open}{idx}{close}' without declaring 'dependents'/'args'"
            ));
        }
        if idx >= n_deps {
            return Err(format!(
                "formula '{owner}': positional '{open}{idx}{close}' out of range for {n_deps} dependents"
            ));
        }
        Ok(())
    };

    while i < len {
        let b = bytes[i];

        // 1. Positional `@<idx>` token.
        if b == b'@' {
            let start = i + 1;
            let mut end = start;
            while end < len && bytes[end].is_ascii_digit() {
                end += 1;
            }
            if end == start {
                return Err(format!(
                    "formula '{owner}': '@' must be followed by a non-negative integer"
                ));
            }
            check_positional("@", &trimmed[start..end], "", deps.len())?;
            out.push_str(&trimmed[i..end]);
            i = end;
            continue;
        }

        // 2. Numeric literal (including decimals & scientific notation like `1.5e-3`).
        if b.is_ascii_digit() || (b == b'.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            let start = i;
            i += 1;
            while i < len {
                let c = bytes[i];
                let exp_sign =
                    (c == b'+' || c == b'-') && i > start && matches!(bytes[i - 1], b'e' | b'E');
                if c.is_ascii_digit() || c == b'.' || c == b'e' || c == b'E' || exp_sign {
                    i += 1;
                } else {
                    break;
                }
            }
            out.push_str(&trimmed[start..i]);
            continue;
        }

        // 3. Identifier (supports `::` for `TMath::Power`, never eats single ternary `:`).
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            let (end, is_call) = schema::scan_formula_ident(bytes, start);
            i = end;
            let ident = &trimmed[start..end];

            if is_call {
                out.push_str(ident);
                continue;
            }
            let mut look = i;
            while look < len && bytes[look].is_ascii_whitespace() {
                look += 1;
            }
            if ident == "x" && look < len && bytes[look] == b'[' {
                // Check for ROOT TFormula positional `x[digits]`.
                let mut k = look + 1;
                while k < len && bytes[k].is_ascii_whitespace() {
                    k += 1;
                }
                let d_start = k;
                while k < len && bytes[k].is_ascii_digit() {
                    k += 1;
                }
                let d_end = k;
                while k < len && bytes[k].is_ascii_whitespace() {
                    k += 1;
                }
                if d_end > d_start && k < len && bytes[k] == b']' {
                    check_positional("x[", &trimmed[d_start..d_end], "]", deps.len())?;
                    out.push_str(&trimmed[start..=k]);
                    i = k + 1;
                    continue;
                }
            }

            // Variable / parameter identifier: resolve or append to `deps`, rewrite as `@k`.
            let pos = if let Some(existing) = deps.iter().position(|d| d == ident) {
                existing
            } else if has_explicit {
                return Err(format!(
                    "formula '{owner}': references identifier '{ident}' not listed in dependents ({:?})",
                    deps
                ));
            } else {
                deps.push(ident.to_string());
                deps.len() - 1
            };
            let _ = write!(out, "@{pos}");
            continue;
        }

        // 4. Operators, punctuation, whitespace — copy verbatim (UTF-8 safe).
        if let Some(ch) = trimmed[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    Ok((out, deps))
}

/// The name of a constant node with this value: `__const_<hint>`, numbered if that name is taken.
pub(super) fn alloc_const_ref(
    val: f64,
    hint: fmt::Arguments<'_>,
    graph: &mut RooWorkspaceGraph,
) -> String {
    let is_same_const =
        |name: &str| matches!(graph.functions.get(name), Some(RooFuncDef::Const(v)) if *v == val);
    let name = unused_name(format!("__const_{hint}"), |name| {
        !is_same_const(name)
            && (graph.functions.contains_key(name) || graph.variables.contains_key(name))
    });
    if !is_same_const(&name) {
        graph.functions.insert(name.clone(), RooFuncDef::Const(val));
    }
    name
}

pub(super) fn resolve_real_ref(
    val: &JsonValue,
    hint: fmt::Arguments<'_>,
    graph: &mut RooWorkspaceGraph,
) -> Result<String, String> {
    if let Some(s) = val.as_str() {
        if s.is_empty() {
            return Err(format!("parameter reference '{hint}' cannot be empty"));
        }
        // ROOT 6.34's RooJSONFactoryWSTool emits stringified numeric literals such as `"1.0"`
        // inside distribution coefficient lists (e.g. `polynomial_dist` constant term).
        let trimmed = s.trim();
        let looks_numeric = trimmed
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.'));
        if looks_numeric
            && !graph.variables.contains_key(s)
            && !graph.functions.contains_key(s)
            && !graph.formulas.contains_key(s)
        {
            if let Ok(n) = trimmed.parse::<f64>() {
                if n.is_finite() {
                    return Ok(alloc_const_ref(n, format_args!("{hint}"), graph));
                }
            }
        }
        return Ok(s.to_string());
    }
    if let Some(n) = val.as_f64() {
        if !n.is_finite() {
            return Err(format!("inline numeric constant '{hint}' must be finite"));
        }
        return Ok(alloc_const_ref(n, format_args!("{hint}"), graph));
    }
    Err(format!(
        "parameter reference '{hint}' must be a variable/function name string or numeric literal"
    ))
}

pub(super) fn resolve_real_ref_list(
    val: &JsonValue,
    hint_prefix: fmt::Arguments<'_>,
    graph: &mut RooWorkspaceGraph,
) -> Result<Vec<String>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("'{hint_prefix}' must be an array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        out.push(resolve_real_ref(
            item,
            format_args!("{hint_prefix}_{i}"),
            graph,
        )?);
    }
    Ok(out)
}

// =============================================================================
// Low-Level JSON & Numeric Helpers
// =============================================================================

/// The value under the first of `keys` that is present.
pub(super) fn first_of<'a>(
    obj: &'a JsonMap<String, JsonValue>,
    keys: &[&str],
) -> Option<&'a JsonValue> {
    keys.iter().find_map(|key| obj.get(*key))
}

pub(super) fn req_nonempty_string(
    obj: &JsonMap<String, JsonValue>,
    key: &str,
    ctx: fmt::Arguments<'_>,
) -> Result<String, String> {
    let s = opt_string(obj, key)?
        .ok_or_else(|| format!("{ctx} missing required string field '{key}'"))?;
    if s.is_empty() {
        return Err(format!("{ctx}: field '{key}' cannot be empty"));
    }
    Ok(s)
}

pub(super) fn opt_string(
    obj: &JsonMap<String, JsonValue>,
    key: &str,
) -> Result<Option<String>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(format!("field '{key}' must be a string")),
    }
}

pub(super) fn parse_finite_f64(val: &JsonValue, ctx: fmt::Arguments<'_>) -> Result<f64, String> {
    let n = val
        .as_f64()
        .ok_or_else(|| format!("{ctx} must be a number"))?;
    if !n.is_finite() {
        return Err(format!("{ctx} must be finite (got {n})"));
    }
    Ok(n)
}

pub(super) fn parse_f64_bound(
    val: &JsonValue,
    default_inf: f64,
    ctx: fmt::Arguments<'_>,
) -> Result<f64, String> {
    if let Some(s) = val.as_str() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "inf" | "+inf" | "infinity" | "+infinity" => Ok(f64::INFINITY),
            "-inf" | "-infinity" => Ok(f64::NEG_INFINITY),
            _ => s
                .trim()
                .parse::<f64>()
                .map_err(|_| format!("{ctx}: invalid bound '{s}'")),
        };
    }
    if val.is_null() {
        return Ok(default_inf);
    }
    parse_finite_f64(val, format_args!("{ctx}"))
}

pub(super) fn req_f64_field(
    obj: &JsonMap<String, JsonValue>,
    key: &str,
    ctx: fmt::Arguments<'_>,
) -> Result<f64, String> {
    let v = obj
        .get(key)
        .ok_or_else(|| format!("{ctx} missing required numeric field '{key}'"))?;
    parse_finite_f64(v, format_args!("{ctx}.{key}"))
}

pub(super) fn parse_bool(val: &JsonValue, ctx: fmt::Arguments<'_>) -> Result<bool, String> {
    val.as_bool()
        .ok_or_else(|| format!("{ctx} must be a boolean"))
}

pub(super) fn parse_usize(val: &JsonValue, ctx: fmt::Arguments<'_>) -> Result<usize, String> {
    let u = val
        .as_u64()
        .ok_or_else(|| format!("{ctx} must be a non-negative integer"))?;
    usize::try_from(u).map_err(|_| format!("{ctx}: integer {u} out of range"))
}

pub(super) fn parse_i32(val: &JsonValue, ctx: fmt::Arguments<'_>) -> Result<i32, String> {
    let i = val
        .as_i64()
        .ok_or_else(|| format!("{ctx} must be an integer"))?;
    i32::try_from(i).map_err(|_| format!("{ctx}: integer {i} out of i32 range"))
}

fn bounds_pair<'v>(
    val: &'v JsonValue,
    ctx: fmt::Arguments<'_>,
) -> Result<(&'v JsonValue, &'v JsonValue), String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx} must be a 2-element [min, max] array"))?;
    let [min, max] = arr.as_slice() else {
        return Err(format!("{ctx} must have exactly 2 elements [min, max]"));
    };
    Ok((min, max))
}

pub(super) fn parse_bounds_pair(
    val: &JsonValue,
    ctx: fmt::Arguments<'_>,
) -> Result<(f64, f64), String> {
    let (min, max) = bounds_pair(val, ctx)?;
    Ok((
        parse_finite_f64(min, format_args!("{ctx}[0]"))?,
        parse_finite_f64(max, format_args!("{ctx}[1]"))?,
    ))
}

pub(super) fn parse_bounds_pair_unbounded(
    val: &JsonValue,
    ctx: fmt::Arguments<'_>,
) -> Result<(f64, f64), String> {
    let (min, max) = bounds_pair(val, ctx)?;
    Ok((
        parse_f64_bound(min, UNBOUNDED_MIN, format_args!("{ctx}[0]"))?,
        parse_f64_bound(max, UNBOUNDED_MAX, format_args!("{ctx}[1]"))?,
    ))
}

/// A finite, non-empty interval `[lo, hi]`.
pub(super) fn parse_range(val: &JsonValue, ctx: fmt::Arguments<'_>) -> Result<(f64, f64), String> {
    let (lo, hi) = parse_bounds_pair(val, ctx)?;
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return Err(format!("{ctx}: require finite lo < hi (got [{lo}, {hi}])"));
    }
    Ok((lo, hi))
}

pub(super) fn parse_bin_edges(
    val: &JsonValue,
    ctx: fmt::Arguments<'_>,
) -> Result<Vec<f64>, String> {
    let edges = parse_f64_list(val, ctx)?;
    validate_strictly_increasing(&edges, ctx)?;
    Ok(edges)
}

/// Parse every element of an array with `item`, which gets the element's `ctx[i]` for its errors.
/// `expected` says in an error what the value must be.
pub(super) fn parse_each<T>(
    val: &JsonValue,
    expected: &str,
    ctx: fmt::Arguments<'_>,
    item: impl Fn(&JsonValue, fmt::Arguments<'_>) -> Result<T, String>,
) -> Result<Vec<T>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx} must be {expected}"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, v) in arr.iter().enumerate() {
        out.push(item(v, format_args!("{ctx}[{i}]"))?);
    }
    Ok(out)
}

pub(super) fn parse_string_list(
    val: &JsonValue,
    ctx: fmt::Arguments<'_>,
) -> Result<Vec<String>, String> {
    parse_each(val, "an array of strings", ctx, |item, ctx| {
        let s = item
            .as_str()
            .ok_or_else(|| format!("{ctx} must be a string"))?;
        Ok(s.to_string())
    })
}

pub(super) fn parse_f64_list(val: &JsonValue, ctx: fmt::Arguments<'_>) -> Result<Vec<f64>, String> {
    parse_each(val, "an array of numbers", ctx, parse_finite_f64)
}

pub(super) fn parse_f64_rows(
    val: &JsonValue,
    ctx: fmt::Arguments<'_>,
) -> Result<Vec<Vec<f64>>, String> {
    parse_each(val, "an array of float arrays", ctx, parse_f64_list)
}

pub(super) fn parse_row_matrix(
    val: &JsonValue,
    ncols: usize,
    ctx: fmt::Arguments<'_>,
) -> Result<Vec<Vec<f64>>, String> {
    let rows = val
        .as_array()
        .ok_or_else(|| format!("{ctx} must be an array of event rows"))?;
    let mut cols: Vec<Vec<f64>> = (0..ncols).map(|_| Vec::with_capacity(rows.len())).collect();
    for (ri, row_val) in rows.iter().enumerate() {
        if let Some(row) = row_val.as_array() {
            if row.len() != ncols {
                return Err(format!(
                    "{ctx}[{ri}]: expected {ncols} columns, got {}",
                    row.len()
                ));
            }
            for (ci, item) in row.iter().enumerate() {
                cols[ci].push(parse_finite_f64(item, format_args!("{ctx}[{ri}][{ci}]"))?);
            }
        } else if ncols == 1 && row_val.is_number() {
            cols[0].push(parse_finite_f64(row_val, format_args!("{ctx}[{ri}]"))?);
        } else {
            return Err(format!("{ctx}[{ri}] must be an array of {ncols} numbers"));
        }
    }
    Ok(cols)
}

pub(super) fn validate_strictly_increasing(
    edges: &[f64],
    ctx: fmt::Arguments<'_>,
) -> Result<(), String> {
    if edges.len() < 2 {
        return Err(format!("{ctx}: require at least 2 bin edges"));
    }
    for (i, &e) in edges.iter().enumerate() {
        if !e.is_finite() {
            return Err(format!("{ctx}[{i}]: non-finite edge {e}"));
        }
        if i > 0 && e <= edges[i - 1] {
            return Err(format!(
                "{ctx}: edges must be strictly increasing (edges[{i}]={} <= edges[{}]={})",
                e,
                i - 1,
                edges[i - 1]
            ));
        }
    }
    Ok(())
}

pub(super) fn json_f64(v: f64) -> Result<JsonValue, String> {
    if v.is_finite() {
        JsonNumber::from_f64(v)
            .map(JsonValue::Number)
            .ok_or_else(|| format!("cannot encode float {v} as JSON number"))
    } else if v == f64::INFINITY {
        Ok(JsonValue::String("inf".to_string()))
    } else if v == f64::NEG_INFINITY {
        Ok(JsonValue::String("-inf".to_string()))
    } else {
        Err("cannot encode NaN as JSON".to_string())
    }
}

pub(super) fn push_unique(vec: &mut Vec<String>, item: String) {
    if !vec.iter().any(|x| x == &item) {
        vec.push(item);
    }
}

pub(super) fn dedup_in_place(vec: &mut Vec<String>) {
    let mut seen = HashSet::new();
    vec.retain(|x| seen.insert(x.clone()));
}

/// Compensated (Kahan) sum matching `ROOT::Math::KahanSum<double, 1>` and `graph.rs`.
pub(super) fn kahan_sum(xs: &[f64]) -> f64 {
    let (mut sum, mut carry) = (0.0f64, 0.0f64);
    for &x in xs {
        let y = x - carry;
        let t = sum + y;
        carry = (t - sum) - y;
        sum = t;
    }
    0.0 + sum
}
