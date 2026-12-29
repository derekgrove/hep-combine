//! Declarative TOML / JSON / HS3 v0.2-subset parametric & `MultiPdf` workspace frontend (`G2.04`–`G2.06`).
//!
//! Organized around one canonical schema registry ([`schema`]) driving:
//! - `toml_io`: physicist-friendly declarative TOML/JSON parsing & export
//! - `hs3_io`: standard HS3 `v0.2` JSON import & lossless export
//! - `validate`: reference, domain, and PDF DAG acyclicity validation
//! - `inspect`: human-readable terminal workspace summary
//!
//! All existing public entry points are re-exported at the module root so external callers
//! compile unchanged.

pub mod schema;

mod hs3_io;
mod inspect;
mod toml_io;
mod validate;

use std::collections::{BTreeMap, HashSet};
use std::fmt::{self, Write as _};
use std::path::Path;

use serde_json::{Map as JsonMap, Number as JsonNumber, Value as JsonValue};

use crate::workspace::graph::{RooFuncDef, RooWorkspaceGraph};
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
    let base_dir = path.parent();
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase());
    match ext.as_deref() {
        Some("toml") => parse_declarative_toml(&text, base_dir),
        Some("json") | Some("hs3") => parse_json_auto(&text, base_dir),
        _ => {
            if text.trim_start().starts_with('{') {
                parse_json_auto(&text, base_dir)
            } else {
                parse_declarative_toml(&text, base_dir)
            }
        }
    }
}

/// Auto-detect and load any supported workspace format from disk:
/// - `.root` (or ROOT magic header `b"root"`) → [`crate::workspace::read_rooworkspace`]
/// - `.toml` → [`parse_declarative_toml`]
/// - `.json` / `.hs3` → sniffs HS3 `v0.2` (`metadata.hs3_version` / `distributions` / `domains` /
///   `likelihoods` / `analyses`) → [`parse_hs3_json`], otherwise [`parse_declarative_json`].
pub fn load_workspace_any(path: &Path, ws_name: Option<&str>) -> Result<RooWorkspaceGraph, String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase());
    match ext.as_deref() {
        Some("root") => return read_rooworkspace(path, ws_name),
        Some("toml") => {
            let text = std::fs::read_to_string(path)
                .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
            return parse_declarative_toml(&text, path.parent());
        }
        Some("json") | Some("hs3") => {
            let text = std::fs::read_to_string(path)
                .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
            return parse_json_auto(&text, path.parent());
        }
        _ => {}
    }

    // Fallback: inspect leading magic bytes for binary ROOT files before reading as UTF-8 text.
    let raw = std::fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if raw.starts_with(b"root") {
        return read_rooworkspace(path, ws_name);
    }
    let text = String::from_utf8(raw).map_err(|e| {
        format!(
            "{} is neither a ROOT file nor valid UTF-8 text: {e}",
            path.display()
        )
    })?;
    if text.trim_start().starts_with('{') {
        parse_json_auto(&text, path.parent())
    } else {
        parse_declarative_toml(&text, path.parent())
    }
}

fn parse_json_auto(text: &str, base_dir: Option<&Path>) -> Result<RooWorkspaceGraph, String> {
    let val: JsonValue =
        serde_json::from_str(text).map_err(|e| format!("failed to parse workspace JSON: {e}"))?;
    if is_hs3_json(&val) {
        hs3_io::parse_hs3_value(&val, base_dir)
    } else {
        toml_io::parse_declarative_value(&val, base_dir)
    }
}

fn is_hs3_json(val: &JsonValue) -> bool {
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
    obj.contains_key("distributions")
        || obj.contains_key("domains")
        || obj.contains_key("parameter_points")
        || obj.contains_key("likelihoods")
        || obj.contains_key("analyses")
}

// =============================================================================
// Shared Workspace Graph & Strict Key Helpers
// =============================================================================

pub(super) fn empty_graph(name: String, title: String) -> RooWorkspaceGraph {
    RooWorkspaceGraph {
        name,
        title,
        variables: BTreeMap::new(),
        categories: BTreeMap::new(),
        formulas: BTreeMap::new(),
        pdfs: BTreeMap::new(),
        functions: BTreeMap::new(),
        datasets: BTreeMap::new(),
        data_hists: BTreeMap::new(),
        model_configs: Vec::new(),
        snapshots: BTreeMap::new(),
        snapshot_categories: BTreeMap::new(),
        named_sets: BTreeMap::new(),
        discrete_params: Vec::new(),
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
            let idx: usize = trimmed[start..end].parse().map_err(|_| {
                format!(
                    "formula '{owner}': invalid positional index '@{}'",
                    &trimmed[start..end]
                )
            })?;
            if !has_explicit {
                return Err(format!(
                    "formula '{owner}': uses positional '@{idx}' without declaring 'dependents'/'args'"
                ));
            }
            if idx >= deps.len() {
                return Err(format!(
                    "formula '{owner}': positional '@{idx}' out of range for {} dependents",
                    deps.len()
                ));
            }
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
                    let idx: usize = trimmed[d_start..d_end].parse().map_err(|_| {
                        format!(
                            "formula '{owner}': invalid positional index 'x[{}]'",
                            &trimmed[d_start..d_end]
                        )
                    })?;
                    if !has_explicit {
                        return Err(format!(
                            "formula '{owner}': uses positional 'x[{idx}]' without declaring 'dependents'/'args'"
                        ));
                    }
                    if idx >= deps.len() {
                        return Err(format!(
                            "formula '{owner}': positional 'x[{idx}]' out of range for {} dependents",
                            deps.len()
                        ));
                    }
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

pub(super) fn alloc_const_ref(
    val: f64,
    hint: fmt::Arguments<'_>,
    graph: &mut RooWorkspaceGraph,
) -> String {
    let base = format!("__const_{hint}");
    if let Some(RooFuncDef::Const(existing)) = graph.functions.get(&base) {
        if *existing == val {
            return base;
        }
    }
    if !graph.functions.contains_key(&base) && !graph.variables.contains_key(&base) {
        graph.functions.insert(base.clone(), RooFuncDef::Const(val));
        return base;
    }
    let mut suffix = 1usize;
    loop {
        let candidate = format!("{base}_{suffix}");
        if let Some(RooFuncDef::Const(existing)) = graph.functions.get(&candidate) {
            if *existing == val {
                return candidate;
            }
        }
        if !graph.functions.contains_key(&candidate) && !graph.variables.contains_key(&candidate) {
            graph
                .functions
                .insert(candidate.clone(), RooFuncDef::Const(val));
            return candidate;
        }
        suffix += 1;
    }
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

pub(super) fn req_arg_field(
    obj: &JsonMap<String, JsonValue>,
    keys: &[&str],
    owner: &str,
    canonical: &str,
    graph: &mut RooWorkspaceGraph,
) -> Result<String, String> {
    for k in keys {
        if let Some(v) = obj.get(*k) {
            return resolve_real_ref(v, format_args!("{owner}_{canonical}"), graph);
        }
    }
    Err(format!(
        "'{owner}' missing required field '{canonical}' (aliases: {})",
        keys.join("/")
    ))
}

// =============================================================================
// Low-Level JSON & Numeric Helpers
// =============================================================================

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

pub(super) fn parse_bounds_pair(
    val: &JsonValue,
    ctx: fmt::Arguments<'_>,
) -> Result<(f64, f64), String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx} must be a 2-element [min, max] array"))?;
    if arr.len() != 2 {
        return Err(format!("{ctx} must have exactly 2 elements [min, max]"));
    }
    Ok((
        parse_finite_f64(&arr[0], format_args!("{ctx}[0]"))?,
        parse_finite_f64(&arr[1], format_args!("{ctx}[1]"))?,
    ))
}

pub(super) fn parse_bounds_pair_unbounded(
    val: &JsonValue,
    ctx: fmt::Arguments<'_>,
) -> Result<(f64, f64), String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx} must be a 2-element [min, max] array"))?;
    if arr.len() != 2 {
        return Err(format!("{ctx} must have exactly 2 elements [min, max]"));
    }
    Ok((
        parse_f64_bound(&arr[0], UNBOUNDED_MIN, format_args!("{ctx}[0]"))?,
        parse_f64_bound(&arr[1], UNBOUNDED_MAX, format_args!("{ctx}[1]"))?,
    ))
}

pub(super) fn parse_string_list(
    val: &JsonValue,
    ctx: fmt::Arguments<'_>,
) -> Result<Vec<String>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx} must be an array of strings"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let s = item
            .as_str()
            .ok_or_else(|| format!("{ctx}[{i}] must be a string"))?;
        out.push(s.to_string());
    }
    Ok(out)
}

pub(super) fn parse_f64_list(val: &JsonValue, ctx: fmt::Arguments<'_>) -> Result<Vec<f64>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx} must be an array of numbers"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        out.push(parse_finite_f64(item, format_args!("{ctx}[{i}]"))?);
    }
    Ok(out)
}

pub(super) fn parse_nested_f64_list(
    obj: &JsonMap<String, JsonValue>,
    key: &str,
    ctx: fmt::Arguments<'_>,
) -> Result<Vec<Vec<f64>>, String> {
    match obj.get(key) {
        Some(JsonValue::Array(rows)) => {
            let mut out = Vec::with_capacity(rows.len());
            for (i, row) in rows.iter().enumerate() {
                out.push(parse_f64_list(row, format_args!("{ctx}.{key}[{i}]"))?);
            }
            Ok(out)
        }
        None => Ok(Vec::new()),
        _ => Err(format!("{ctx}.{key} must be an array of float arrays")),
    }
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

pub(super) fn json_f64_vec(xs: &[f64]) -> Result<JsonValue, String> {
    let mut arr = Vec::with_capacity(xs.len());
    for &x in xs {
        arr.push(json_f64(x)?);
    }
    Ok(JsonValue::Array(arr))
}

pub(super) fn json_string_vec(xs: &[String]) -> JsonValue {
    JsonValue::Array(xs.iter().map(|s| JsonValue::String(s.clone())).collect())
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
