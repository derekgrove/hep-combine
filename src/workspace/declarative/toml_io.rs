//! Declarative TOML / JSON workspace parser and writer driven by [`super::schema`].
//!
//! All `RooPdfDef` and `RooFuncDef` dispatch paths use `#[deny(clippy::wildcard_enum_match_arm)]`
//! and enforce strict unknown-key rejection against the canonical schema registry (`PAR-14`).

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::{self, Write as _};
use std::path::{Path, PathBuf};

use hep_root::bulk::Values;
use hep_root::columns::Kind;
use hep_root::file::RootFile;
use serde_json::{json, Map as JsonMap, Number as JsonNumber, Value as JsonValue};

use crate::workspace::graph::{
    RooBinning, RooCatDef, RooDataHistDef, RooDataSetDef, RooFuncDef, RooModelConfigDef, RooPdfDef,
    RooVarDef, RooWorkspaceGraph,
};

use super::read_nodes::{read_function, read_pdf};
use super::schema::{Dialect, FuncKind, PdfKind};
use super::validate::{checked_bin_count, reachable_pdfs, validate_workspace};
use super::write_nodes::{
    is_written_with_model, put_fit_ranges, put_named_ranges, write_functions, write_pdf,
    TableWriter,
};
use super::{
    alloc_const_ref, check_allowed_keys, dedup_in_place, empty_graph, first_of, has_state_index,
    is_bounded, json_f64, kahan_sum, opt_string, parse_bin_edges, parse_bool, parse_bounds_pair,
    parse_bounds_pair_unbounded, parse_each, parse_f64_bound, parse_f64_list, parse_finite_f64,
    parse_i32, parse_range, parse_row_matrix, parse_string_list, parse_usize, plain_variable,
    push_unique, req_f64_field, req_nonempty_string, resolve_real_ref, state_index, unused_name,
    Section, UNBOUNDED_MAX, UNBOUNDED_MIN,
};

// =============================================================================
// Public Entry Points
// =============================================================================

/// Parse a physicist-friendly declarative TOML workspace into a [`RooWorkspaceGraph`].
///
/// Relative paths in external CSV/TSV or ROOT `TTree` `[[dataset]]` entries are resolved against
/// `base_dir` (when provided).
pub fn parse_declarative_toml(
    text: &str,
    base_dir: Option<&Path>,
) -> Result<RooWorkspaceGraph, String> {
    let tbl: toml::Table = text
        .parse()
        .map_err(|e| format!("failed to parse declarative workspace TOML: {e}"))?;
    let json = toml_to_json(&toml::Value::Table(tbl))?;
    parse_declarative_value(&json, base_dir)
}

/// Parse a declarative JSON workspace into a [`RooWorkspaceGraph`].
///
/// Relative paths in external CSV/TSV or ROOT `TTree` dataset entries are resolved against
/// `base_dir` (when provided).
pub fn parse_declarative_json(
    text: &str,
    base_dir: Option<&Path>,
) -> Result<RooWorkspaceGraph, String> {
    let json: JsonValue = serde_json::from_str(text)
        .map_err(|e| format!("failed to parse declarative workspace JSON: {e}"))?;
    parse_declarative_value(&json, base_dir)
}

/// Export any [`RooWorkspaceGraph`] into a declarative TOML workspace string.
///
/// Uses the canonical TOML kind names from [`super::schema`] so every [`RooPdfDef`] and
/// [`RooFuncDef`] variant round-trips cleanly through [`parse_declarative_toml`].
pub fn export_declarative_toml(graph: &RooWorkspaceGraph) -> Result<String, String> {
    let mut root = new_table();

    let mut workspace = new_table();
    workspace.put("name", graph.name.as_str());
    if !graph.title.is_empty() {
        workspace.put("title", graph.title.as_str());
    }
    root.put("workspace", workspace.into_map());

    // Observables and POIs of the models and datasets decide in which section a variable goes.
    let models = &graph.model_configs;
    let pois: HashSet<&String> = models.iter().flat_map(|mc| &mc.pois).collect();
    let observables: HashSet<&String> = models
        .iter()
        .flat_map(|mc| &mc.observables)
        .chain(graph.datasets.values().flat_map(|ds| &ds.observables))
        .chain(graph.data_hists.values().flat_map(|dh| &dh.observables))
        .collect();
    let mut observable_tables = Vec::new();
    let mut parameter_tables = Vec::new();
    let mut written_observables: HashSet<&str> = HashSet::new();
    for var in graph.variables.values() {
        let is_observable = observables.contains(&var.name)
            && !var.constant
            && var.min.is_finite()
            && var.max.is_finite()
            && var.min < var.max
            && is_bounded(var.min, var.max)
            && !matches!(var.bins, Some(RooBinning::Unsupported(_)));
        if is_observable {
            written_observables.insert(&var.name);
            observable_tables.push(write_observable(var, graph)?);
        } else {
            parameter_tables.push(write_parameter(var, pois.contains(&var.name))?);
        }
    }
    put_tables(&mut root, "observable", observable_tables, Ok)?;
    put_tables(&mut root, "parameter", parameter_tables, Ok)?;
    put_tables(&mut root, "category", graph.categories.values(), |cat| {
        let mut table = new_table();
        table.put("name", cat.name.as_str());
        table.put("states", json!(cat.states));
        table.put("index", cat.index);
        if graph.discrete_params.contains(&cat.name) {
            table.put("discrete", true);
        }
        Ok(table)
    })?;

    let functions = write_functions(graph, Dialect::Toml)?;
    if !functions.is_empty() {
        root.put("function", functions);
    }
    if !graph.pdfs.is_empty() {
        let pdfs: Result<Vec<_>, _> = graph
            .pdfs
            .iter()
            .map(|(name, pdf)| write_pdf(name, pdf, Dialect::Toml))
            .collect();
        root.put("pdf", pdfs?);
    }

    put_tables(&mut root, "dataset", graph.datasets.values(), |ds| {
        let mut table = new_table();
        table.put("name", ds.name.as_str());
        table.put("observables", ds.observables.as_slice());
        let mut columns = new_table();
        for (obs, column) in ds.observables.iter().zip(&ds.columns) {
            columns.floats(obs, column)?;
        }
        table.put("columns", columns.into_map());
        if !ds.cat_columns.is_empty() {
            let mut cat_columns = new_table();
            for (cat, states) in &ds.cat_columns {
                cat_columns.put(cat, states.as_slice());
            }
            table.put("cat_columns", cat_columns.into_map());
        }
        if let Some(weights) = &ds.weights {
            table.floats("weights", weights)?;
        }
        Ok(table)
    })?;
    put_tables(&mut root, "data_hist", graph.data_hists.values(), |dh| {
        let mut table = new_table();
        table.put("name", dh.name.as_str());
        table.put("observables", dh.observables.as_slice());
        table.float_rows("bin_edges", &dh.bin_edges)?;
        table.floats("counts", &dh.weights)?;
        table.floats("sumw2", &dh.sumw2)?;
        Ok(table)
    })?;

    let mut named_sets = new_table();
    for (key, members) in &graph.named_sets {
        // Ranges of an observable are written with it, and fit ranges with the first model.
        let written_with_observable = key
            .strip_prefix(RooWorkspaceGraph::NAMED_RANGE_PREFIX)
            .and_then(|rest| rest.split_once(':'))
            .is_some_and(|(var, _)| written_observables.contains(var));
        if !written_with_observable && !is_written_with_model(key, graph) {
            named_sets.put(key, members.as_slice());
        }
    }
    let named_sets = named_sets.into_map();
    if !named_sets.is_empty() {
        root.put("named_sets", named_sets);
    }
    if !graph.discrete_params.is_empty() {
        root.put("discrete_params", graph.discrete_params.as_slice());
    }

    put_tables(&mut root, "snapshot", &graph.snapshots, |(name, vars)| {
        let mut values = new_table();
        for var in vars {
            let mut value = new_table();
            value.float("value", var.value)?;
            value.put("const", var.constant);
            values.put(&var.name, value.into_map());
        }
        for cat in graph.snapshot_categories.get(name).into_iter().flatten() {
            values.put(&cat.name, cat.index);
        }
        let mut table = new_table();
        table.put("name", name.as_str());
        table.put("values", values.into_map());
        Ok(table)
    })?;

    put_tables(&mut root, "models", models.iter().enumerate(), |(i, mc)| {
        let mut table = new_table();
        table.put("name", mc.name.as_str());
        table.optional_string("pdf", &mc.pdf);
        let data = graph.named_sets.get(&format!("{}_data", mc.name));
        if let Some(data) = data.and_then(|names| names.first()) {
            if graph.datasets.contains_key(data) || graph.data_hists.contains_key(data) {
                table.put("data", data.as_str());
            }
        }
        table.put("observables", mc.observables.as_slice());
        table.put("pois", mc.pois.as_slice());
        table.put("nuisances", mc.nuisances.as_slice());
        table.put("global_observables", mc.global_observables.as_slice());
        if i == 0 {
            put_fit_ranges(&mut table, graph)?;
        }
        Ok(table)
    })?;

    Ok(format_toml_document(&root.into_map()))
}

fn new_table() -> TableWriter {
    TableWriter::new(Dialect::Toml)
}

/// Add a `[[key]]` section with one table per item, unless there are no items.
fn put_tables<T>(
    root: &mut TableWriter,
    key: &str,
    items: impl IntoIterator<Item = T>,
    write: impl Fn(T) -> Result<TableWriter, String>,
) -> Result<(), String> {
    let tables: Result<Vec<_>, _> = items
        .into_iter()
        .map(|item| write(item).map(TableWriter::into_value))
        .collect();
    let tables = tables?;
    if !tables.is_empty() {
        root.put(key, tables);
    }
    Ok(())
}

fn write_observable(var: &RooVarDef, graph: &RooWorkspaceGraph) -> Result<TableWriter, String> {
    let mut table = new_table();
    table.put("name", var.name.as_str());
    if !var.title.is_empty() {
        table.put("title", var.title.as_str());
    }
    table.float("min", var.min)?;
    table.float("max", var.max)?;
    table.float("value", var.value)?;
    if var.error > 0.0 {
        table.float("error", var.error)?;
    }
    match &var.bins {
        Some(RooBinning::Uniform { nbins, .. }) => table.put("bins", *nbins),
        Some(RooBinning::Variable { edges }) => table.floats("edges", edges)?,
        Some(RooBinning::Unsupported(_)) | None => {}
    }
    put_named_ranges(&mut table, var, graph)?;
    Ok(table)
}

fn write_parameter(var: &RooVarDef, is_poi: bool) -> Result<TableWriter, String> {
    let mut table = new_table();
    table.put("name", var.name.as_str());
    if !var.title.is_empty() {
        table.put("title", var.title.as_str());
    }
    table.float("initial", var.value)?;
    if var.constant {
        table.put("const", true);
    }
    if is_poi {
        table.put("poi", true);
    }
    if var.min > UNBOUNDED_MIN * 0.5 || var.max < UNBOUNDED_MAX * 0.5 {
        let bound = |v: f64| {
            json_f64(v).map_err(|_| "cannot encode NaN bound in declarative TOML".to_string())
        };
        table.put("bounds", vec![bound(var.min)?, bound(var.max)?]);
    }
    if var.error > 0.0 {
        table.float("error", var.error)?;
    }
    Ok(table)
}

fn write_toml_key(out: &mut String, key: &str) {
    let is_bare = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-';
    if !key.is_empty() && key.bytes().all(is_bare) {
        out.push_str(key);
    } else {
        write_toml_string(out, key);
    }
}

fn write_toml_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_ascii_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// The entries of a table in alphabetical order.
fn sorted_entries(table: &JsonMap<String, JsonValue>) -> BTreeMap<&String, &JsonValue> {
    table.iter().collect()
}

fn write_toml_value(out: &mut String, value: &JsonValue) {
    match value {
        // Exported tables hold no null, for which TOML has no notation.
        JsonValue::Null => {}
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Number(n) => {
            let _ = match n.as_f64().filter(|_| n.is_f64()) {
                // `1.0` or `1e300`: without a point or an exponent it would be a (64-bit) integer.
                Some(f) if f.fract() == 0.0 => write!(out, "{f:?}"),
                Some(f) => write!(out, "{f}"),
                None => write!(out, "{n}"),
            };
        }
        JsonValue::String(s) => write_toml_string(out, s),
        JsonValue::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_toml_value(out, item);
            }
            out.push(']');
        }
        JsonValue::Object(table) => {
            out.push_str("{ ");
            for (i, (key, item)) in sorted_entries(table).into_iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_toml_entry(out, key, item);
            }
            out.push_str(" }");
        }
    }
}

fn write_toml_entry(out: &mut String, key: &str, value: &JsonValue) {
    write_toml_key(out, key);
    out.push_str(" = ");
    write_toml_value(out, value);
}

/// Write a `[key]` (`brackets` = `("[", "]")`) or `[[key]]` section.
fn write_toml_section(
    out: &mut String,
    key: &str,
    brackets: (&str, &str),
    table: &JsonMap<String, JsonValue>,
) {
    if !out.is_empty() {
        out.push('\n');
    }
    out.push_str(brackets.0);
    write_toml_key(out, key);
    out.push_str(brackets.1);
    out.push('\n');
    for (key, value) in sorted_entries(table) {
        write_toml_entry(out, key, value);
        out.push('\n');
    }
}

/// Plain values first, then `[table]` sections, then `[[array of tables]]` sections.
fn format_toml_document(root: &JsonMap<String, JsonValue>) -> String {
    let mut out = String::new();
    let root = sorted_entries(root);
    let is_table_array = |value: &JsonValue| {
        value
            .as_array()
            .is_some_and(|items| !items.is_empty() && items.iter().all(JsonValue::is_object))
    };
    for (key, value) in &root {
        if !value.is_object() && !is_table_array(value) {
            write_toml_entry(&mut out, key, value);
            out.push('\n');
        }
    }
    for (key, value) in &root {
        if let JsonValue::Object(table) = value {
            write_toml_section(&mut out, key, ("[", "]"), table);
        }
    }
    for (key, value) in &root {
        if is_table_array(value) {
            for table in value.as_array().into_iter().flatten() {
                if let JsonValue::Object(table) = table {
                    write_toml_section(&mut out, key, ("[[", "]]"), table);
                }
            }
        }
    }
    out
}

// =============================================================================
// TOML -> JSON Conversion
// =============================================================================

fn toml_to_json(val: &toml::Value) -> Result<JsonValue, String> {
    match val {
        toml::Value::String(s) => Ok(JsonValue::String(s.clone())),
        toml::Value::Integer(n) => Ok(JsonValue::Number(JsonNumber::from(*n))),
        toml::Value::Float(f) => {
            if f.is_finite() {
                JsonNumber::from_f64(*f)
                    .map(JsonValue::Number)
                    .ok_or_else(|| format!("invalid float {f} in TOML"))
            } else if *f == f64::INFINITY {
                Ok(JsonValue::String("inf".to_string()))
            } else if *f == f64::NEG_INFINITY {
                Ok(JsonValue::String("-inf".to_string()))
            } else {
                Err("NaN float is not allowed in workspace specification".to_string())
            }
        }
        toml::Value::Boolean(b) => Ok(JsonValue::Bool(*b)),
        toml::Value::Datetime(dt) => Ok(JsonValue::String(dt.to_string())),
        toml::Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(toml_to_json(item)?);
            }
            Ok(JsonValue::Array(out))
        }
        toml::Value::Table(tbl) => {
            let mut map = JsonMap::new();
            for (k, v) in tbl {
                map.insert(k.clone(), toml_to_json(v)?);
            }
            Ok(JsonValue::Object(map))
        }
    }
}

// =============================================================================
// Declarative TOML / JSON Lowering -> RooWorkspaceGraph
// =============================================================================

/// What the observable and parameter sections contribute to every model.
#[derive(Default)]
struct Declared {
    observables: Vec<String>,
    pois: Vec<String>,
    /// Parameters with an inline constraint, and the global observables and PDFs made for them.
    constrained: Vec<String>,
    global_observables: Vec<String>,
    constraint_pdfs: Vec<String>,
}

pub(super) fn parse_declarative_value(
    root: &JsonValue,
    base_dir: Option<&Path>,
) -> Result<RooWorkspaceGraph, String> {
    let obj = as_table(
        root,
        "declarative workspace must be a TOML table / JSON object",
    )?;

    // Reject unrecognized top-level keys so typos are caught loudly.
    const ALLOWED_TOP_KEYS: &[&str] = &[
        "workspace",
        "name",
        "title",
        "observable",
        "observables",
        "parameter",
        "parameters",
        "category",
        "categories",
        "function",
        "functions",
        "formula",
        "formulas",
        "pdf",
        "pdfs",
        "dataset",
        "datasets",
        "data_hist",
        "data_hists",
        "model",
        "models",
        "snapshot",
        "snapshots",
        "named_sets",
        "discrete_params",
    ];
    if let Some(key) = obj
        .keys()
        .find(|key| !ALLOWED_TOP_KEYS.contains(&key.as_str()))
    {
        return Err(format!(
            "unknown top-level declarative workspace key '{key}'"
        ));
    }

    // 1. Workspace metadata.
    let (name, title) = if let Some(ws_val) = obj.get("workspace") {
        let ws_obj = as_table(ws_val, "[workspace] must be a table / object")?;
        check_allowed_keys(ws_obj, &["name", "title"], format_args!("[workspace]"))?;
        let own_or_top_level = |key: &str| -> Result<Option<String>, String> {
            Ok(opt_string(ws_obj, key)?.or_else(|| opt_string(obj, key).ok().flatten()))
        };
        (own_or_top_level("name")?, own_or_top_level("title")?)
    } else {
        (opt_string(obj, "name")?, opt_string(obj, "title")?)
    };
    let mut graph = empty_graph(
        name.unwrap_or_else(|| "w".to_string()),
        title.unwrap_or_default(),
    );
    let mut declared = Declared::default();

    // 2. Observables.
    for item in collect_section_items(obj, "observable", "observables")? {
        let (var, named_ranges) = parse_decl_observable(item)?;
        let name = var.name.clone();
        if graph.variables.contains_key(&name) {
            return Err(format!("duplicate observable/variable '{name}'"));
        }
        declared.observables.push(name.clone());
        graph.variables.insert(name.clone(), var);
        for (rname, lo, hi) in named_ranges {
            graph.add_named_range(&name, &rname, lo, hi);
        }
    }

    // 3. Parameters (and inline nuisance constraints).
    for item in collect_section_items(obj, "parameter", "parameters")? {
        let p_obj = as_table(item, "[[parameter]] entry must be a table / object")?;
        let (var, is_poi) = parse_decl_parameter(p_obj, true)?;
        let pname = var.name.clone();
        if graph.variables.contains_key(&pname) {
            return Err(format!("duplicate parameter/variable '{pname}'"));
        }
        if is_poi {
            declared.pois.push(pname.clone());
        }
        graph.variables.insert(pname.clone(), var);

        if let Some(c_val) = p_obj.get("constraint") {
            let (gobs_name, cpdf_name) = parse_decl_constraint(&pname, c_val, &mut graph)?;
            push_unique(&mut declared.constrained, pname);
            push_unique(&mut declared.global_observables, gobs_name);
            push_unique(&mut declared.constraint_pdfs, cpdf_name);
        }
    }

    // 4. Categories.
    for item in collect_section_items(obj, "category", "categories")? {
        let (cat, is_discrete) = parse_decl_category(item)?;
        let cname = cat.name.clone();
        if graph.categories.contains_key(&cname) {
            return Err(format!("duplicate category '{cname}'"));
        }
        if is_discrete {
            push_unique(&mut graph.discrete_params, cname.clone());
        }
        graph.categories.insert(cname, cat);
    }

    // 5. Functions & Formulas.
    for item in collect_section_items(obj, "formula", "formulas")? {
        parse_decl_function(item, true, &mut graph)?;
    }
    for item in collect_section_items(obj, "function", "functions")? {
        parse_decl_function(item, false, &mut graph)?;
    }

    // 6. PDFs.
    for item in collect_section_items(obj, "pdf", "pdfs")? {
        parse_decl_pdf(item, &mut graph)?;
    }

    // 7. Datasets (unbinned: inline rows/columns, CSV/TSV, or ROOT TTree).
    for item in collect_section_items(obj, "dataset", "datasets")? {
        let ds = parse_decl_dataset(item, base_dir, &graph)?;
        if graph.datasets.contains_key(&ds.name) {
            return Err(format!("duplicate dataset '{}'", ds.name));
        }
        graph.datasets.insert(ds.name.clone(), ds);
    }

    // 8. DataHists (binned).
    for item in collect_section_items(obj, "data_hist", "data_hists")? {
        let dh = parse_decl_data_hist(item, &graph)?;
        if graph.data_hists.contains_key(&dh.name) {
            return Err(format!("duplicate data_hist '{}'", dh.name));
        }
        graph.data_hists.insert(dh.name.clone(), dh);
    }

    // 9. Optional named sets, snapshots, and explicit discrete_params.
    if let Some(ns_val) = obj.get("named_sets") {
        for (set_name, members_val) in as_table(ns_val, "named_sets must be a table / object")? {
            let members = parse_string_list(members_val, format_args!("named_sets.{set_name}"))?;
            graph.named_sets.insert(set_name.clone(), members);
        }
    }
    if let Some(dp_val) = obj.get("discrete_params") {
        for p in parse_string_list(dp_val, format_args!("discrete_params"))? {
            push_unique(&mut graph.discrete_params, p);
        }
    }
    for item in collect_section_items(obj, "snapshot", "snapshots")? {
        let (snap_name, snap_vars, snap_cats) = parse_decl_snapshot(item, &graph)?;
        if graph.snapshots.contains_key(&snap_name)
            || graph.snapshot_categories.contains_key(&snap_name)
        {
            return Err(format!("duplicate snapshot '{snap_name}'"));
        }
        graph.snapshots.insert(snap_name.clone(), snap_vars);
        if !snap_cats.is_empty() {
            graph.snapshot_categories.insert(snap_name, snap_cats);
        }
    }

    // 10. ModelConfig (`[model]` or `[[models]]`).
    let mut model_items: &[JsonValue] = &[];
    if let Some(m) = obj.get("model") {
        model_items = m
            .as_array()
            .map_or(std::slice::from_ref(m), |models| models.as_slice());
    }
    let mut more_model_items: &[JsonValue] = &[];
    if let Some(ms) = obj.get("models") {
        more_model_items = ms
            .as_array()
            .ok_or_else(|| "models must be an array of tables / objects".to_string())?;
    }
    for (idx, item) in model_items.iter().chain(more_model_items).enumerate() {
        let mc = parse_decl_model(item, idx, &declared, &mut graph)?;
        graph.model_configs.push(mc);
    }

    validate_workspace(&graph)?;
    Ok(graph)
}

fn as_table<'a>(
    val: &'a JsonValue,
    expected: &str,
) -> Result<&'a JsonMap<String, JsonValue>, String> {
    val.as_object().ok_or_else(|| expected.to_string())
}

fn collect_section_items<'a>(
    obj: &'a JsonMap<String, JsonValue>,
    singular: &str,
    plural: &str,
) -> Result<Vec<&'a JsonValue>, String> {
    let mut out = Vec::new();
    for key in [singular, plural] {
        if let Some(v) = obj.get(key) {
            let arr = v
                .as_array()
                .ok_or_else(|| format!("'{key}' must be an array of tables / objects"))?;
            out.extend(arr.iter());
        }
    }
    Ok(out)
}

type NamedRangeList = Vec<(String, f64, f64)>;

fn parse_decl_observable(val: &JsonValue) -> Result<(RooVarDef, NamedRangeList), String> {
    let obj = as_table(val, "[[observable]] entry must be a table / object")?;
    let name = req_nonempty_string(obj, "name", format_args!("[[observable]]"))?;
    let entry = Section {
        kind: "observable",
        name: &name,
        obj,
    };
    entry.check_keys(&[
        "name",
        "title",
        "min",
        "max",
        "bounds",
        "bins",
        "nbins",
        "edges",
        "value",
        "initial",
        "error",
        "ranges",
        "named_ranges",
    ])?;
    let title = opt_string(obj, "title")?.unwrap_or_default();

    let edges = entry.read(&["edges"], parse_bin_edges)?;
    let uniform_nbins = entry.read(&["bins", "nbins"], parse_usize)?;
    if uniform_nbins == Some(0) {
        return Err(format!("{entry}: bins must be >= 1"));
    }
    if edges.is_some() && uniform_nbins.is_some() {
        return Err(format!(
            "{entry}: specify either 'bins' or 'edges', not both"
        ));
    }

    let (min, max) = if let Some(bounds) = entry.read(&["bounds"], parse_bounds_pair)? {
        bounds
    } else if entry.has("min") || entry.has("max") {
        (entry.number("min")?, entry.number("max")?)
    } else if let Some([first, .., last]) = edges.as_deref() {
        (*first, *last)
    } else {
        return Err(format!(
            "{entry} requires 'min'/'max', 'bounds', or 'edges'"
        ));
    };
    if !min.is_finite() || !max.is_finite() || min >= max {
        return Err(format!(
            "{entry}: require finite min < max (got [{min}, {max}])"
        ));
    }

    let uniform_binning = uniform_nbins.map(|nbins| RooBinning::Uniform {
        nbins,
        lo: min,
        hi: max,
    });
    let value = entry
        .read(&["value", "initial"], parse_finite_f64)?
        .unwrap_or(0.5 * (min + max));
    let error = entry.uncertainty()?;
    let named_ranges = entry
        .read(&["ranges", "named_ranges"], parse_named_ranges_map)?
        .unwrap_or_default();
    let var = RooVarDef {
        title,
        error,
        bins: edges
            .map(|edges| RooBinning::Variable { edges })
            .or(uniform_binning),
        ..plain_variable(&name, value, min, max)
    };
    Ok((var, named_ranges))
}

fn parse_decl_parameter(
    obj: &JsonMap<String, JsonValue>,
    allow_constraint: bool,
) -> Result<(RooVarDef, bool), String> {
    const ALLOWED_KEYS: &[&str] = &[
        "name",
        "title",
        "initial",
        "value",
        "const",
        "constant",
        "poi",
        "bounds",
        "min",
        "max",
        "error",
        "constraint",
    ];
    let name = req_nonempty_string(obj, "name", format_args!("[[parameter]]"))?;
    let entry = Section {
        kind: "parameter",
        name: &name,
        obj,
    };
    let n_allowed = ALLOWED_KEYS.len() - usize::from(!allow_constraint);
    entry.check_keys(&ALLOWED_KEYS[..n_allowed])?;
    let title = opt_string(obj, "title")?.unwrap_or_default();
    let value = entry
        .read(&["initial", "value"], parse_finite_f64)?
        .ok_or_else(|| format!("{entry} missing required 'initial' (or 'value')"))?;
    let constant = entry.flag(&["const", "constant"])?;
    let is_poi = entry.flag(&["poi"])?;
    let bound = |key: &str, unbounded: f64| -> Result<f64, String> {
        let bound = entry.read(&[key], |v, ctx| parse_f64_bound(v, unbounded, ctx))?;
        Ok(bound.unwrap_or(unbounded))
    };
    let (min, max) = match entry.read(&["bounds"], parse_bounds_pair_unbounded)? {
        Some(bounds) => bounds,
        None => (bound("min", UNBOUNDED_MIN)?, bound("max", UNBOUNDED_MAX)?),
    };
    if min > max {
        return Err(format!(
            "{entry}: lower bound {min} exceeds upper bound {max}"
        ));
    }
    let var = RooVarDef {
        title,
        constant,
        error: entry.uncertainty()?,
        ..plain_variable(&name, value, min, max)
    };
    Ok((var, is_poi))
}

fn parse_decl_constraint(
    param_name: &str,
    val: &JsonValue,
    graph: &mut RooWorkspaceGraph,
) -> Result<(String, String), String> {
    let obj = val
        .as_object()
        .ok_or_else(|| format!("parameter '{param_name}': constraint must be a table / object"))?;
    let kind = req_nonempty_string(
        obj,
        "kind",
        format_args!("parameter '{param_name}'.constraint"),
    )?
    .to_ascii_lowercase();
    let gobs_name = opt_string(obj, "global_obs")?.unwrap_or_else(|| format!("{param_name}_In"));
    let pdf_name = opt_string(obj, "pdf_name")?.unwrap_or_else(|| format!("{param_name}_Pdf"));

    if graph.pdfs.contains_key(&pdf_name) {
        return Err(format!(
            "parameter '{param_name}': constraint PDF name '{pdf_name}' already exists"
        ));
    }

    let mean = || match obj.get("mean") {
        Some(v) => parse_finite_f64(v, format_args!("constraint({param_name}).mean")),
        None => Ok(0.0),
    };
    // The width that sets the range of the global observable: 1 for a reference to a parameter.
    let width = |key: &str, label: &str| match obj.get(key) {
        Some(v) if v.is_number() => {
            let s = parse_finite_f64(v, format_args!("constraint({param_name}).{key}"))?;
            if s <= 0.0 {
                return Err(format!(
                    "parameter '{param_name}': {label} must be > 0 (got {s})"
                ));
            }
            Ok(s)
        }
        _ => Ok(1.0),
    };
    let pdf = match kind.as_str() {
        "gauss" | "gaussian" => {
            check_allowed_keys(
                obj,
                &["kind", "global_obs", "pdf_name", "mean", "sigma"],
                format_args!("parameter '{param_name}'.constraint (gauss)"),
            )?;
            let mean = mean()?;
            let width = width("sigma", "Gaussian constraint sigma")?;
            let sigma_hint = format_args!("{param_name}_sigma");
            let sigma = match obj.get("sigma") {
                None => alloc_const_ref(1.0, sigma_hint, graph),
                Some(v) => resolve_real_ref(v, sigma_hint, graph)?,
            };
            let span = 10.0 * width.max(1.0);
            insert_global_obs(&gobs_name, mean, mean - span, mean + span, graph)?;
            RooPdfDef::Gaussian {
                x: param_name.to_string(),
                mean: gobs_name.clone(),
                sigma,
            }
        }
        "bifur_gauss" | "bifurcated_gaussian" => {
            check_allowed_keys(
                obj,
                &[
                    "kind",
                    "global_obs",
                    "pdf_name",
                    "mean",
                    "sigma_down",
                    "sigma_up",
                ],
                format_args!("parameter '{param_name}'.constraint (bifur_gauss)"),
            )?;
            let mean = mean()?;
            let sigma = |key: &str| {
                obj.get(key).ok_or_else(|| {
                    format!("parameter '{param_name}': bifur_gauss constraint missing '{key}'")
                })
            };
            let (down, up) = (sigma("sigma_down")?, sigma("sigma_up")?);
            let width_down = width("sigma_down", "bifur_gauss sigma_down")?;
            let width_up = width("sigma_up", "bifur_gauss sigma_up")?;
            let sigma_l = resolve_real_ref(down, format_args!("{param_name}_sigma_down"), graph)?;
            let sigma_r = resolve_real_ref(up, format_args!("{param_name}_sigma_up"), graph)?;
            let span = 10.0 * width_down.max(width_up).max(1.0);
            insert_global_obs(&gobs_name, mean, mean - span, mean + span, graph)?;
            RooPdfDef::BifurGauss {
                x: param_name.to_string(),
                mean: gobs_name.clone(),
                sigma_l,
                sigma_r,
            }
        }
        "poisson" => {
            check_allowed_keys(
                obj,
                &["kind", "global_obs", "pdf_name", "n", "scale", "tau"],
                format_args!("parameter '{param_name}'.constraint (poisson)"),
            )?;
            let n = req_f64_field(obj, "n", format_args!("constraint({param_name})"))?;
            if n < 0.0 {
                return Err(format!(
                    "parameter '{param_name}': Poisson constraint count 'n' must be >= 0 (got {n})"
                ));
            }
            insert_global_obs(&gobs_name, n, 0.0, (n * 10.0).max(100.0), graph)?;
            let mut mean = param_name.to_string();
            if let Some(scale) = first_of(obj, &["scale", "tau"]) {
                let scale = resolve_real_ref(scale, format_args!("{param_name}_scale"), graph)?;
                mean = unused_name(format!("{pdf_name}_mean"), |name| {
                    graph.functions.contains_key(name)
                        || graph.variables.contains_key(name)
                        || graph.pdfs.contains_key(name)
                });
                graph.functions.insert(
                    mean.clone(),
                    RooFuncDef::Product(vec![scale, param_name.to_string()]),
                );
            }
            RooPdfDef::Poisson {
                x: gobs_name.clone(),
                mean,
                no_rounding: true,
                protect_negative: false,
            }
        }
        other => {
            return Err(format!(
                "parameter '{param_name}': unsupported constraint kind '{other}' (expected 'gauss', 'bifur_gauss', or 'poisson')"
            ));
        }
    };
    graph.pdfs.insert(pdf_name.clone(), pdf);
    Ok((gobs_name, pdf_name))
}

fn insert_global_obs(
    name: &str,
    value: f64,
    min: f64,
    max: f64,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
    if graph.variables.contains_key(name) {
        return Err(format!(
            "constraint global observable '{name}' collides with an existing variable"
        ));
    }
    let var = RooVarDef {
        constant: true,
        ..plain_variable(name, value, min, max)
    };
    graph.variables.insert(name.to_string(), var);
    Ok(())
}

pub(super) fn parse_decl_category(val: &JsonValue) -> Result<(RooCatDef, bool), String> {
    let obj = as_table(val, "[[category]] entry must be a table / object")?;
    let name = req_nonempty_string(obj, "name", format_args!("[[category]]"))?;
    let entry = Section {
        kind: "category",
        name: &name,
        obj,
    };
    entry.check_keys(&["name", "states", "index", "state", "discrete"])?;
    let states_arr = obj
        .get("states")
        .ok_or_else(|| format!("{entry} missing required 'states'"))?
        .as_array()
        .ok_or_else(|| format!("{entry}.states must be an array"))?;
    if states_arr.is_empty() {
        return Err(format!("{entry}: states cannot be empty"));
    }

    let mut states = Vec::with_capacity(states_arr.len());
    for (i, item) in states_arr.iter().enumerate() {
        let position =
            || i32::try_from(i).map_err(|_| format!("category '{name}': too many states"));
        states.push(match item {
            JsonValue::String(label) => {
                if label.is_empty() {
                    return Err(format!("{entry}: empty state label at index {i}"));
                }
                (label.clone(), position()?)
            }
            JsonValue::Object(state) => {
                check_allowed_keys(
                    state,
                    &["label", "name", "index"],
                    format_args!("{entry}.states[{i}]"),
                )?;
                let label = opt_string(state, "label")?
                    .or_else(|| opt_string(state, "name").ok().flatten())
                    .ok_or_else(|| format!("{entry}.states[{i}] missing 'label' (or 'name')"))?;
                let index = match state.get("index") {
                    Some(v) => parse_i32(v, format_args!("{entry}.states[{i}].index"))?,
                    None => position()?,
                };
                (label, index)
            }
            JsonValue::Array(pair) => {
                let [label, index] = pair.as_slice() else {
                    return Err(format!("{entry}.states[{i}] tuple must be [label, index]"));
                };
                let label = label
                    .as_str()
                    .ok_or_else(|| format!("{entry}.states[{i}][0] must be a string label"))?;
                let index = parse_i32(index, format_args!("{entry}.states[{i}][1]"))?;
                (label.to_string(), index)
            }
            _ => {
                return Err(format!(
                    "{entry}.states[{i}] must be a string, [label, index], or {{ label, index }}"
                ));
            }
        });
    }

    let mut cat = RooCatDef {
        index: states[0].1,
        name: name.clone(),
        states,
    };
    if let Some(index) = entry.read(&["index"], parse_i32)? {
        if !has_state_index(&cat.states, index) {
            return Err(format!(
                "{entry}: initial index {index} does not match any declared state"
            ));
        }
        cat.index = index;
    } else if let Some(label) = opt_string(obj, "state")? {
        cat.index = state_index(&cat, &label)
            .ok_or_else(|| format!("{entry}: initial state '{label}' not found in states"))?;
    }
    Ok((cat, entry.flag(&["discrete"])?))
}

// =============================================================================
// Schema-Driven Declarative Function Parsing
// =============================================================================

fn parse_decl_function(
    val: &JsonValue,
    default_formula: bool,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
    let obj = as_table(
        val,
        "[[function]] / [[formula]] entry must be a table / object",
    )?;
    let name = req_nonempty_string(obj, "name", format_args!("[[function]]"))?;
    if graph.functions.contains_key(&name) || graph.variables.contains_key(&name) {
        return Err(format!("duplicate function/variable '{name}'"));
    }

    let is_formula = default_formula || first_of(obj, &["expr", "expression", "formula"]).is_some();
    let raw_kind = match opt_string(obj, "kind")? {
        Some(kind) => kind,
        None if is_formula => "formula".to_string(),
        None if obj.contains_key("value") => "const".to_string(),
        None => {
            return Err(format!(
                "function '{name}' missing 'kind' (expected const, formula, product, addition, linear, recursive_fraction, process_norm, or asym_pow)"
            ))
        }
    };

    let fkind = FuncKind::from_toml_kind(&raw_kind)
        .ok_or_else(|| format!("function '{name}': unsupported function kind '{raw_kind}'"))?;
    read_function(fkind, Dialect::Toml, name, obj, graph)
}

pub(super) fn parse_named_ranges_map(
    val: &JsonValue,
    ctx: fmt::Arguments<'_>,
) -> Result<NamedRangeList, String> {
    let map = val
        .as_object()
        .ok_or_else(|| format!("{ctx} must be a table/object mapping range_name -> [lo, hi]"))?;
    let mut out = Vec::with_capacity(map.len());
    for (rname, bounds) in map {
        if rname.trim().is_empty() {
            return Err(format!("{ctx}: empty range name"));
        }
        let (lo, hi) = parse_range(bounds, format_args!("{ctx}.{rname}"))?;
        out.push((rname.clone(), lo, hi));
    }
    Ok(out)
}

/// The fit ranges of a model or analysis, if it has any: names, one interval, or a list of them.
pub(super) fn read_fit_ranges(
    obj: &JsonMap<String, JsonValue>,
    section: fmt::Arguments<'_>,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
    let Some(val) = first_of(obj, &["fit_ranges", "fit_range", "range"]) else {
        return Ok(());
    };
    let ctx = format!("{section}.fit_ranges");
    if let Some(s) = val.as_str() {
        let names: Vec<String> = s
            .split(',')
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(ToString::to_string)
            .collect();
        if names.is_empty() {
            return Err(format!("{ctx}: empty fit range specification"));
        }
        graph.set_fit_range_names(names);
        return Ok(());
    }
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx}: expected range name(s) or [[lo, hi], ...]"))?;
    match arr.as_slice() {
        [] => {}
        items if items.iter().all(JsonValue::is_string) => {
            graph.set_fit_range_names(parse_string_list(val, format_args!("{ctx}"))?);
        }
        [lo, hi] if lo.is_number() && hi.is_number() => {
            graph.set_fit_ranges(&[parse_range(val, format_args!("{ctx}"))?]);
        }
        _ => graph.set_fit_ranges(&parse_each(
            val,
            "an array",
            format_args!("{ctx}"),
            parse_range,
        )?),
    }
    Ok(())
}

// =============================================================================
// Schema-Driven Declarative PDF Parsing (`#[deny(clippy::wildcard_enum_match_arm)]`)
// =============================================================================

fn parse_decl_pdf(val: &JsonValue, graph: &mut RooWorkspaceGraph) -> Result<(), String> {
    let obj = as_table(val, "[[pdf]] entry must be a table / object")?;
    let name = req_nonempty_string(obj, "name", format_args!("[[pdf]]"))?;
    if graph.pdfs.contains_key(&name) {
        return Err(format!("duplicate pdf '{name}'"));
    }
    let raw_kind = req_nonempty_string(obj, "kind", format_args!("pdf '{name}'"))?;
    let pdf_kind = PdfKind::from_toml_kind(&raw_kind)
        .ok_or_else(|| format!("pdf '{name}': unsupported pdf kind '{raw_kind}'"))?;
    read_pdf(pdf_kind, Dialect::Toml, name, obj, true, graph)
}

// =============================================================================
// Datasets (Inline, CSV/TSV, ROOT TTree), DataHists, Snapshots & ModelConfigs
// =============================================================================

/// Keys that name an external text file, with the column separator each implies.
pub(super) const TEXT_FILE_KEYS: [(&str, char); 2] = [("csv", ','), ("tsv", '\t')];

fn parse_decl_dataset(
    val: &JsonValue,
    base_dir: Option<&Path>,
    graph: &RooWorkspaceGraph,
) -> Result<RooDataSetDef, String> {
    let obj = as_table(val, "[[dataset]] entry must be a table / object")?;
    let name = req_nonempty_string(obj, "name", format_args!("[[dataset]]"))?;
    let entry = Section {
        kind: "dataset",
        name: &name,
        obj,
    };

    // Mode 1: External ROOT TTree
    if let Some(file) = opt_string(obj, "root_file")? {
        entry.check_keys(&[
            "name",
            "root_file",
            "tree",
            "branches",
            "observables",
            "category_branches",
            "cat_branches",
            "weight_branch",
        ])?;
        return load_root_tree_dataset(&name, &file, obj, base_dir);
    }

    // Mode 2: External CSV / TSV file
    for (key, delimiter) in TEXT_FILE_KEYS {
        if let Some(file) = opt_string(obj, key)? {
            entry.check_keys(&[
                "name",
                key,
                "delimiter",
                "columns",
                "observables",
                "category_columns",
                "cat_columns",
                "weight_column",
            ])?;
            return load_csv_dataset(&name, &file, delimiter, obj, base_dir, graph);
        }
    }

    // Mode 3: Inline rows or columnar columns (PAR-16: require explicit data source).
    entry.check_keys(&[
        "name",
        "observables",
        "rows",
        "columns",
        "category_columns",
        "cat_columns",
        "weights",
    ])?;
    let (observables, columns) = if let Some(rows) = obj.get("rows") {
        let names = first_of(obj, &["observables", "columns"])
            .ok_or_else(|| format!("{entry} with 'rows' requires 'observables' list"))?;
        let observables = parse_string_list(names, format_args!("{entry}.observables"))?;
        let columns = parse_row_matrix(rows, observables.len(), format_args!("{entry}.rows"))?;
        (observables, columns)
    } else if let Some(columns) = obj.get("columns") {
        let by_name = columns.as_object().ok_or_else(|| {
            format!("{entry}: inline 'columns' must be a table/map of column -> [f64]")
        })?;
        let observables = entry
            .read(&["observables"], parse_string_list)?
            .unwrap_or_else(|| by_name.keys().cloned().collect());
        let mut columns = Vec::with_capacity(observables.len());
        for obs in &observables {
            let column = by_name.get(obs).ok_or_else(|| {
                format!("{entry}: observable '{obs}' missing from inline 'columns'")
            })?;
            columns.push(parse_f64_list(
                column,
                format_args!("{entry}.columns.{obs}"),
            )?);
        }
        (observables, columns)
    } else {
        return Err(format!(
            "{entry}: missing data source (one of 'rows', 'columns', 'csv', 'tsv', or 'root_file' is required)"
        ));
    };
    let cat_columns = parse_inline_cat_columns(
        entry.find(&["category_columns", "cat_columns"]),
        &name,
        graph,
    )?;
    let weights = entry.read_non_null("weights", parse_f64_list)?;
    finalize_dataset(name, observables, columns, cat_columns, weights)
}

pub(super) fn finalize_dataset(
    name: String,
    observables: Vec<String>,
    columns: Vec<Vec<f64>>,
    cat_columns: Vec<(String, Vec<i32>)>,
    weights: Option<Vec<f64>>,
) -> Result<RooDataSetDef, String> {
    if observables.len() != columns.len() {
        return Err(format!(
            "dataset '{name}': observable count {} != column count {}",
            observables.len(),
            columns.len()
        ));
    }
    let num_entries = columns
        .first()
        .map(Vec::len)
        .or_else(|| cat_columns.first().map(|(_, c)| c.len()))
        .or_else(|| weights.as_ref().map(Vec::len))
        .unwrap_or(0);

    let check_length = |what: fmt::Arguments<'_>, len: usize| {
        if len != num_entries {
            return Err(format!(
                "dataset '{name}': {what} length {len} != expected {num_entries}"
            ));
        }
        Ok(())
    };
    for (obs, column) in observables.iter().zip(&columns) {
        check_length(format_args!("column '{obs}'"), column.len())?;
    }
    for (cat, column) in &cat_columns {
        check_length(format_args!("category column '{cat}'"), column.len())?;
    }
    if let Some(weights) = &weights {
        check_length(format_args!("weights"), weights.len())?;
    }

    let sum_weights = match &weights {
        Some(w) => kahan_sum(w),
        None => num_entries as f64,
    };

    Ok(RooDataSetDef {
        name,
        observables,
        columns,
        cat_columns,
        weights,
        sum_weights,
        num_entries,
    })
}

/// Category columns written in the document, as state labels or indices.
pub(super) fn parse_inline_cat_columns(
    val: Option<&JsonValue>,
    ds_name: &str,
    graph: &RooWorkspaceGraph,
) -> Result<Vec<(String, Vec<i32>)>, String> {
    let Some(val) = val else {
        return Ok(Vec::new());
    };
    let map = val.as_object().ok_or_else(|| {
        format!("dataset '{ds_name}': category_columns must be a map of category -> [...]")
    })?;
    let mut out = Vec::with_capacity(map.len());
    for (cat_name, arr_val) in map {
        let arr = arr_val.as_array().ok_or_else(|| {
            format!("dataset '{ds_name}': category_columns.{cat_name} must be an array")
        })?;
        let cat = graph.categories.get(cat_name);
        let mut indices = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let index = if let Some(label) = item.as_str() {
                cat.and_then(|cat| state_index(cat, label)).ok_or_else(|| {
                    format!(
                        "dataset '{ds_name}': category_columns.{cat_name}[{i}] unknown state label '{label}'"
                    )
                })?
            } else {
                parse_i32(
                    item,
                    format_args!("dataset '{ds_name}'.category_columns.{cat_name}[{i}]"),
                )?
            };
            if cat.is_some_and(|cat| !has_state_index(&cat.states, index)) {
                return Err(format!(
                    "dataset '{ds_name}': category_columns.{cat_name}[{i}] index {index} does not match any declared state of category '{cat_name}'"
                ));
            }
            indices.push(index);
        }
        out.push((cat_name.clone(), indices));
    }
    Ok(out)
}

fn parse_delimiter(
    obj: &JsonMap<String, JsonValue>,
    rel_path: &str,
    default: char,
) -> Result<char, String> {
    let Some(d) = opt_string(obj, "delimiter")? else {
        let is_tsv = rel_path.to_ascii_lowercase().ends_with(".tsv");
        return Ok(if is_tsv { '\t' } else { default });
    };
    if d == "\\t" || d.eq_ignore_ascii_case("tab") {
        return Ok('\t');
    }
    let mut chars = d.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => Ok(c),
        _ => Err(format!(
            "dataset delimiter must be a single character (got '{d}')"
        )),
    }
}

fn resolve_external_path(rel: &str, base_dir: Option<&Path>) -> PathBuf {
    // `join` returns an absolute `rel` as it is.
    base_dir.unwrap_or(Path::new("")).join(rel)
}

/// Pairs of (name in the workspace, name of the source column).
type SourceColumns = Vec<(String, String)>;

fn parse_column_mapping(val: &JsonValue, ctx: fmt::Arguments<'_>) -> Result<SourceColumns, String> {
    if val.is_array() {
        return parse_each(val, "an array", ctx, |item, ctx| {
            let name = item
                .as_str()
                .ok_or_else(|| format!("{ctx} must be a string"))?;
            if name.is_empty() {
                return Err(format!("{ctx} cannot be empty"));
            }
            Ok((name.to_string(), name.to_string()))
        });
    }
    let map = val
        .as_object()
        .ok_or_else(|| format!("{ctx} must be an array of strings or a map"))?;
    let mut out = Vec::with_capacity(map.len());
    for (ws_name, source) in map {
        let source = source
            .as_str()
            .ok_or_else(|| format!("{ctx}.{ws_name} must be a string column/branch name"))?;
        out.push((ws_name.clone(), source.to_string()));
    }
    Ok(out)
}

/// The columns of an external file to read as observables: those listed under `key`, renamed to
/// `observables` if that is given too, or else the `observables` themselves.
fn read_observable_sources(
    entry: &Section<'_>,
    key: &str,
) -> Result<Option<SourceColumns>, String> {
    let sources = entry.read(&[key], parse_column_mapping)?;
    let Some(names) = entry.read(&["observables"], parse_string_list)? else {
        return Ok(sources);
    };
    let Some(sources) = sources else {
        return Ok(Some(names.into_iter().map(|n| (n.clone(), n)).collect()));
    };
    if names.len() != sources.len() {
        return Err(format!(
            "{entry}: observables length {} != {key} length {}",
            names.len(),
            sources.len()
        ));
    }
    Ok(Some(
        names
            .into_iter()
            .zip(sources)
            .map(|(name, (_, source))| (name, source))
            .collect(),
    ))
}

pub(super) fn load_csv_dataset(
    ds_name: &str,
    rel_path: &str,
    default_delimiter: char,
    obj: &JsonMap<String, JsonValue>,
    base_dir: Option<&Path>,
    graph: &RooWorkspaceGraph,
) -> Result<RooDataSetDef, String> {
    let entry = Section {
        kind: "dataset",
        name: ds_name,
        obj,
    };
    let delim = parse_delimiter(obj, rel_path, default_delimiter)?;
    let path = resolve_external_path(rel_path, base_dir);
    let path_text = path.display();
    let content = std::fs::read_to_string(&path)
        .map_err(|e| format!("{entry}: failed to read CSV file {path_text}: {e}"))?;

    let mut lines = content.lines().enumerate().filter(|(_, line)| {
        let t = line.trim();
        !t.is_empty() && !t.starts_with('#')
    });

    let (_, header_line) = lines
        .next()
        .ok_or_else(|| format!("{entry}: CSV file {path_text} is empty"))?;
    let headers: Vec<String> = split_delimited_line(header_line, delim)
        .iter()
        .map(|s| s.trim().to_string())
        .collect();
    let header_idx: HashMap<&str, usize> = headers
        .iter()
        .enumerate()
        .map(|(i, h)| (h.as_str(), i))
        .collect();
    let find_column = |what: &str, name: &str| {
        header_idx
            .get(name)
            .copied()
            .ok_or_else(|| format!("{entry}: {what} '{name}' not found in {path_text}"))
    };

    let weight_col = opt_string(obj, "weight_column")?;
    let cat_sources = entry
        .read(&["category_columns", "cat_columns"], parse_column_mapping)?
        .unwrap_or_default();
    // Without a list of columns, every column with no other role is an observable.
    let obs_sources = read_observable_sources(&entry, "columns")?.unwrap_or_else(|| {
        headers
            .iter()
            .filter(|&h| {
                weight_col.as_ref() != Some(h) && cat_sources.iter().all(|(_, source)| source != h)
            })
            .map(|h| (h.clone(), h.clone()))
            .collect()
    });

    let mut observables = Vec::with_capacity(obs_sources.len());
    let mut obs_indices = Vec::with_capacity(obs_sources.len());
    for (obs, source) in obs_sources {
        let index =
            find_column("column", &source).map_err(|e| format!("{e} (available: {headers:?})"))?;
        observables.push(obs);
        obs_indices.push(index);
    }
    let mut cat_columns: Vec<(String, Vec<i32>)> = Vec::with_capacity(cat_sources.len());
    let mut cat_indices = Vec::with_capacity(cat_sources.len());
    for (cat, source) in cat_sources {
        cat_indices.push(find_column("category column", &source)?);
        cat_columns.push((cat, Vec::new()));
    }
    let weight_idx = match &weight_col {
        Some(source) => Some(find_column("weight column", source)?),
        None => None,
    };

    let mut columns: Vec<Vec<f64>> = vec![Vec::new(); observables.len()];
    let mut weights: Vec<f64> = Vec::new();
    for (line_idx, line) in lines {
        let fields = split_delimited_line(line, delim);
        let field = |index: usize| fields.get(index).map(|s| s.trim());
        let error =
            |what: fmt::Arguments<'_>| Err(format!("{entry}: {path_text}:{} {what}", line_idx + 1));
        for ((obs, &index), column) in observables.iter().zip(&obs_indices).zip(&mut columns) {
            let Some(raw) = field(index) else {
                return error(format_args!("missing column '{obs}' (index {index})"));
            };
            let Ok(value) = raw.parse::<f64>() else {
                return error(format_args!("invalid float '{raw}' in column '{obs}'"));
            };
            if !value.is_finite() {
                return error(format_args!("non-finite value '{raw}' in column '{obs}'"));
            }
            column.push(value);
        }
        for ((cat_name, column), &index) in cat_columns.iter_mut().zip(&cat_indices) {
            let Some(raw) = field(index) else {
                return error(format_args!("missing category column '{cat_name}'"));
            };
            let cat = graph.categories.get(cat_name);
            let state = raw.parse::<i32>().ok();
            if let (Some(cat), Some(state)) = (cat, state) {
                if !has_state_index(&cat.states, state) {
                    return error(format_args!(
                        "category index {state} does not match any declared state of '{cat_name}'"
                    ));
                }
            }
            let Some(state) = state.or_else(|| state_index(cat?, raw)) else {
                return error(format_args!(
                    "invalid category value '{raw}' for '{cat_name}'"
                ));
            };
            column.push(state);
        }
        if let Some(index) = weight_idx {
            let Some(raw) = field(index) else {
                return error(format_args!("missing weight column"));
            };
            let Ok(weight) = raw.parse::<f64>() else {
                return error(format_args!("invalid float weight '{raw}'"));
            };
            if !weight.is_finite() {
                return error(format_args!("non-finite weight '{raw}'"));
            }
            weights.push(weight);
        }
    }

    finalize_dataset(
        ds_name.to_string(),
        observables,
        columns,
        cat_columns,
        weight_idx.map(|_| weights),
    )
}

fn split_delimited_line(line: &str, delim: char) -> Vec<Cow<'_, str>> {
    if !line.contains('"') {
        return line.split(delim).map(Cow::Borrowed).collect();
    }
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(c);
            }
        } else if c == '"' && cur.trim().is_empty() {
            cur.clear();
            in_quotes = true;
        } else if c == delim {
            fields.push(Cow::Owned(std::mem::take(&mut cur)));
        } else {
            cur.push(c);
        }
    }
    fields.push(Cow::Owned(cur));
    fields
}

pub(super) fn load_root_tree_dataset(
    ds_name: &str,
    rel_path: &str,
    obj: &JsonMap<String, JsonValue>,
    base_dir: Option<&Path>,
) -> Result<RooDataSetDef, String> {
    let entry = Section {
        kind: "dataset",
        name: ds_name,
        obj,
    };
    let path = resolve_external_path(rel_path, base_dir);
    let tree_path = req_nonempty_string(obj, "tree", format_args!("{entry}"))?;
    let obs_sources = read_observable_sources(&entry, "branches")?.ok_or_else(|| {
        format!("{entry}: ROOT TTree dataset requires 'branches' (or 'observables')")
    })?;
    let cat_sources = entry
        .read(&["category_branches", "cat_branches"], parse_column_mapping)?
        .unwrap_or_default();
    let weight_branch = opt_string(obj, "weight_branch")?;

    let source = crate::workspace::streamer::BoundedFile::open(&path)
        .map_err(|e| format!("{entry}: {e}"))?;
    let root_file = RootFile::open(source)
        .map_err(|e| format!("{entry}: failed to parse ROOT file {}: {e}", path.display()))?;
    let tree = root_file.tree_at(&tree_path).map_err(|e| {
        format!(
            "{entry}: failed to open TTree '{tree_path}' in {}: {e}",
            path.display()
        )
    })?;
    if tree.entries < 0 {
        return Err(format!(
            "{entry}: negative TTree entry count {}",
            tree.entries
        ));
    }
    // `what` tells the role of the branch in error texts. No values if the tree is empty.
    let read_branch = |what: &str, name: &str| -> Result<Option<Values>, String> {
        let branch = tree
            .branch(name)
            .ok_or_else(|| format!("{entry}: missing {what} '{name}' in TTree '{tree_path}'"))?;
        if tree.entries == 0 {
            return Ok(None);
        }
        root_file
            .read_range(branch, 0, tree.entries)
            .map(Some)
            .map_err(|e| format!("{entry}: reading {what} '{name}': {e}"))
    };
    let read_f64 = |what: &str, name: &str| match read_branch(what, name)? {
        Some(values) => values_to_f64(&values),
        None => Ok(Vec::new()),
    };

    let mut observables = Vec::with_capacity(obs_sources.len());
    let mut columns = Vec::with_capacity(obs_sources.len());
    for (obs, branch) in obs_sources {
        columns.push(read_f64("branch", &branch)?);
        observables.push(obs);
    }
    let mut cat_columns = Vec::with_capacity(cat_sources.len());
    for (cat, branch) in cat_sources {
        let states = match read_branch("category branch", &branch)? {
            Some(values) => values_to_i32(&values)?,
            None => Vec::new(),
        };
        cat_columns.push((cat, states));
    }
    let weights = match weight_branch {
        Some(branch) => Some(read_f64("weight branch", &branch)?),
        None => None,
    };

    finalize_dataset(
        ds_name.to_string(),
        observables,
        columns,
        cat_columns,
        weights,
    )
}

fn parse_decl_data_hist(
    val: &JsonValue,
    graph: &RooWorkspaceGraph,
) -> Result<RooDataHistDef, String> {
    let obj = as_table(val, "[[data_hist]] entry must be a table / object")?;
    let name = req_nonempty_string(obj, "name", format_args!("[[data_hist]]"))?;
    let entry = Section {
        kind: "data_hist",
        name: &name,
        obj,
    };
    entry.check_keys(&[
        "name",
        "observables",
        "observable",
        "bin_edges",
        "edges",
        "nbins",
        "bins",
        "bounds",
        "min",
        "max",
        "counts",
        "weights",
        "contents",
        "sumw2",
    ])?;
    let observables = match entry.read(&["observables"], parse_string_list)? {
        Some(names) => names,
        None => match opt_string(obj, "observable")? {
            Some(name) => vec![name],
            None => return Err(format!("{entry} missing 'observables'")),
        },
    };
    if observables.is_empty() {
        return Err(format!("{entry}: 'observables' cannot be empty"));
    }

    let edges_per_axis = |val: &JsonValue, ctx: fmt::Arguments<'_>| {
        let n_axes = val.as_array().map_or(observables.len(), Vec::len);
        if n_axes != observables.len() {
            return Err(format!(
                "{ctx}: expected {} axis edge arrays, got {n_axes}",
                observables.len()
            ));
        }
        parse_each(val, "an array of edge arrays", ctx, parse_bin_edges)
    };
    let edges_or_edges_per_axis = |val: &JsonValue, ctx: fmt::Arguments<'_>| {
        let items = val
            .as_array()
            .ok_or_else(|| format!("{ctx} must be an array"))?;
        if items.first().is_some_and(JsonValue::is_array) {
            return edges_per_axis(val, ctx);
        }
        if observables.len() != 1 {
            return Err(format!(
                "{entry}: 1D 'edges' provided for {} observables (use 'bin_edges')",
                observables.len()
            ));
        }
        Ok(vec![parse_bin_edges(val, ctx)?])
    };
    let bin_edges = if let Some(edges) = entry.read(&["bin_edges"], edges_per_axis)? {
        edges
    } else if let Some(edges) = entry.read(&["edges"], edges_or_edges_per_axis)? {
        edges
    } else if let Some(nbins) = entry.find(&["nbins", "bins"]) {
        if observables.len() != 1 {
            return Err(format!(
                "{entry}: scalar 'nbins' only applies to 1D data_hist"
            ));
        }
        let nbins = parse_usize(nbins, format_args!("{entry}.nbins"))?;
        if nbins == 0 {
            return Err(format!("{entry}: nbins must be >= 1"));
        }
        let (lo, hi) = if let Some(bounds) = entry.read(&["bounds"], parse_bounds_pair)? {
            bounds
        } else if entry.has("min") && entry.has("max") {
            (entry.number("min")?, entry.number("max")?)
        } else if let Some(v) = graph.variables.get(&observables[0]) {
            (v.min, v.max)
        } else {
            return Err(format!(
                "{entry}: uniform 'nbins' requires 'min'/'max' or declared observable '{}'",
                observables[0]
            ));
        };
        if lo >= hi {
            return Err(format!("{entry}: min ({lo}) must be < max ({hi})"));
        }
        let binning = RooBinning::Uniform { nbins, lo, hi };
        vec![binning
            .checked_edges()
            .map_err(|e| format!("{entry}: {e}"))?]
    } else {
        let mut inherited = Vec::with_capacity(observables.len());
        for obs in &observables {
            if let Some(v) = graph.variables.get(obs) {
                let bins = v.bins.as_ref().ok_or_else(|| {
                    format!("{entry}: no edges provided and observable '{obs}' has no binning")
                })?;
                inherited.push(bins.checked_edges()?);
            } else if let Some(c) = graph.categories.get(obs) {
                inherited.push((0..=c.states.len()).map(|i| i as f64).collect());
            } else {
                return Err(format!(
                    "{entry}: unknown observable '{obs}' and no explicit edges provided"
                ));
            }
        }
        inherited
    };
    let expected_bins = checked_bin_count(&name, &observables, &bin_edges, graph)?;

    let weights = entry
        .read(&["counts", "weights", "contents"], parse_f64_list)?
        .ok_or_else(|| format!("{entry} missing 'counts' (or 'weights')"))?;
    if weights.len() != expected_bins {
        return Err(format!(
            "{entry}: counts length {} does not match product of bin counts {expected_bins}",
            weights.len()
        ));
    }
    let sumw2 = entry
        .read_non_null("sumw2", parse_f64_list)?
        .unwrap_or_else(|| weights.clone());
    if sumw2.len() != weights.len() {
        return Err(format!(
            "{entry}: sumw2 length {} != counts length {}",
            sumw2.len(),
            weights.len()
        ));
    }

    Ok(RooDataHistDef {
        sum_entries: kahan_sum(&weights),
        name,
        observables,
        bin_edges,
        weights,
        sumw2,
    })
}

fn parse_decl_snapshot(
    val: &JsonValue,
    graph: &RooWorkspaceGraph,
) -> Result<(String, Vec<RooVarDef>, Vec<RooCatDef>), String> {
    let obj = as_table(val, "[[snapshot]] entry must be a table / object")?;
    let name = req_nonempty_string(obj, "name", format_args!("[[snapshot]]"))?;
    let entry = Section {
        kind: "snapshot",
        name: &name,
        obj,
    };
    entry.check_keys(&["name", "values", "parameters"])?;
    let values = entry
        .find(&["values", "parameters"])
        .ok_or_else(|| format!("{entry} missing 'values' / 'parameters'"))?;
    let mut vars = Vec::new();
    let mut cats = Vec::new();
    match values {
        JsonValue::Object(map) => {
            for (key, value) in map {
                if let Some(var) = graph.variables.get(key) {
                    vars.push(parse_snapshot_variable(&entry, var, value)?);
                } else if let Some(cat) = graph.categories.get(key) {
                    cats.push(parse_snapshot_category(&entry, cat, value)?);
                } else {
                    return Err(format!(
                        "{entry}: references unknown variable or category '{key}'"
                    ));
                }
            }
        }
        JsonValue::Array(items) => {
            for item in items {
                let param = item
                    .as_object()
                    .ok_or_else(|| format!("{entry} parameter entry must be an object"))?;
                let (var, _) = parse_decl_parameter(param, false)?;
                if !graph.variables.contains_key(&var.name) {
                    return Err(format!(
                        "{entry}: references unknown variable '{}'",
                        var.name
                    ));
                }
                vars.push(var);
            }
        }
        _ => return Err(format!("{entry}: 'values' must be a table or array")),
    }
    Ok((name, vars, cats))
}

/// A snapshot value: a number, or a table with `value` and `const`.
fn parse_snapshot_variable(
    entry: &Section<'_>,
    var: &RooVarDef,
    value: &JsonValue,
) -> Result<RooVarDef, String> {
    let ctx = format!("{entry}.{}", var.name);
    let mut var = var.clone();
    let Some(fields) = value.as_object() else {
        var.value = parse_finite_f64(value, format_args!("{ctx}"))?;
        return Ok(var);
    };
    check_allowed_keys(
        fields,
        &["value", "initial", "const", "constant"],
        format_args!("{ctx}"),
    )?;
    if let Some(v) = first_of(fields, &["value", "initial"]) {
        var.value = parse_finite_f64(v, format_args!("{ctx}.value"))?;
    }
    if let Some(v) = first_of(fields, &["const", "constant"]) {
        var.constant = parse_bool(v, format_args!("{ctx}.const"))?;
    }
    Ok(var)
}

fn parse_snapshot_category(
    entry: &Section<'_>,
    cat: &RooCatDef,
    value: &JsonValue,
) -> Result<RooCatDef, String> {
    let cat_name = &cat.name;
    let index = if let Some(label) = value.as_str() {
        state_index(cat, label).ok_or_else(|| {
            format!("{entry}: category '{cat_name}' unknown state label '{label}'")
        })?
    } else {
        parse_i32(value, format_args!("{entry}.{cat_name}"))?
    };
    if !has_state_index(&cat.states, index) {
        return Err(format!(
            "{entry}: category '{cat_name}' index {index} does not match any declared state"
        ));
    }
    Ok(RooCatDef {
        index,
        ..cat.clone()
    })
}

/// The name of the model at this position when the document gives none.
pub(super) fn default_model_name(position: usize) -> String {
    match position {
        0 => "ModelConfig".to_string(),
        _ => format!("ModelConfig_{position}"),
    }
}

fn parse_decl_model(
    val: &JsonValue,
    idx: usize,
    declared: &Declared,
    graph: &mut RooWorkspaceGraph,
) -> Result<RooModelConfigDef, String> {
    let obj = as_table(val, "[model] must be a table / object")?;
    check_allowed_keys(
        obj,
        &[
            "name",
            "pdf",
            "data",
            "observables",
            "pois",
            "parameters_of_interest",
            "nuisances",
            "global_observables",
            "fit_ranges",
            "fit_range",
            "range",
        ],
        format_args!("[model]"),
    )?;
    read_fit_ranges(obj, format_args!("[model]"), graph)?;
    let name = opt_string(obj, "name")?.unwrap_or_else(|| default_model_name(idx));
    let entry = Section {
        kind: "model",
        name: &name,
        obj,
    };

    let mut pdf = opt_string(obj, "pdf")?;
    if let Some(data_name) = opt_string(obj, "data")? {
        if !graph.datasets.contains_key(&data_name) && !graph.data_hists.contains_key(&data_name) {
            return Err(format!(
                "{entry}: references unknown dataset/data_hist '{data_name}'"
            ));
        }
        graph
            .named_sets
            .insert(format!("{name}_data"), vec![data_name]);
    }

    // Wrap main PDF in a ProdPdf with any auto-generated parameter constraint PDFs not already in its DAG.
    if let Some(root_pdf) = &pdf {
        if !graph.pdfs.contains_key(root_pdf) {
            return Err(format!("{entry}: references unknown pdf '{root_pdf}'"));
        }
        let reachable = reachable_pdfs(root_pdf, &graph.pdfs);
        let mut factors = vec![root_pdf.clone()];
        factors.extend(
            declared
                .constraint_pdfs
                .iter()
                .filter(|c| !reachable.contains(c.as_str()))
                .cloned(),
        );
        if factors.len() > 1 {
            let wrapped_name = unused_name(format!("{root_pdf}_constrained"), |name| {
                graph.pdfs.contains_key(name)
            });
            graph.pdfs.insert(
                wrapped_name.clone(),
                RooPdfDef::ProdPdf {
                    pdfs: factors,
                    conditional_obs: Vec::new(),
                },
            );
            pdf = Some(wrapped_name);
        }
    }

    let mut observables = match entry.read(&["observables"], parse_string_list)? {
        Some(names) => names,
        None => {
            let mut obs = declared.observables.clone();
            if let Some(root_pdf) = &pdf {
                for pname in reachable_pdfs(root_pdf, &graph.pdfs) {
                    if let Some(RooPdfDef::Simultaneous { index_cat, .. }) = graph.pdfs.get(&pname)
                    {
                        push_unique(&mut obs, index_cat.clone());
                    }
                }
            }
            obs
        }
    };
    let mut pois = entry
        .read(&["pois", "parameters_of_interest"], parse_string_list)?
        .unwrap_or_else(|| declared.pois.clone());
    let mut nuisances = entry.strings(&["nuisances"])?;
    let mut global_observables = entry.strings(&["global_observables"])?;
    for n in &declared.constrained {
        push_unique(&mut nuisances, n.clone());
    }
    for g in &declared.global_observables {
        push_unique(&mut global_observables, g.clone());
    }
    dedup_in_place(&mut observables);
    dedup_in_place(&mut pois);

    Ok(RooModelConfigDef {
        name,
        pdf,
        observables,
        pois,
        nuisances,
        global_observables,
    })
}

// =============================================================================
// Bulk TTree Value Converters
// =============================================================================

fn values_to_f64(vals: &Values) -> Result<Vec<f64>, String> {
    let w = vals.kind.size();
    if w == 0 || !vals.bytes.len().is_multiple_of(w) {
        return Err("malformed bulk TTree column byte length".to_string());
    }
    let n = vals.bytes.len() / w;
    let mut out = Vec::with_capacity(n);
    match vals.kind {
        Kind::F64 => {
            for chunk in vals.bytes.chunks_exact(8) {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(chunk);
                out.push(f64::from_le_bytes(arr));
            }
        }
        Kind::F32 => {
            for chunk in vals.bytes.chunks_exact(4) {
                let mut arr = [0u8; 4];
                arr.copy_from_slice(chunk);
                out.push(f32::from_le_bytes(arr) as f64);
            }
        }
        Kind::I32 => {
            for chunk in vals.bytes.chunks_exact(4) {
                let mut arr = [0u8; 4];
                arr.copy_from_slice(chunk);
                out.push(i32::from_le_bytes(arr) as f64);
            }
        }
        Kind::I64 => {
            for chunk in vals.bytes.chunks_exact(8) {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(chunk);
                out.push(i64::from_le_bytes(arr) as f64);
            }
        }
        Kind::I16 => {
            for chunk in vals.bytes.chunks_exact(2) {
                let mut arr = [0u8; 2];
                arr.copy_from_slice(chunk);
                out.push(i16::from_le_bytes(arr) as f64);
            }
        }
        Kind::U32 => {
            for chunk in vals.bytes.chunks_exact(4) {
                let mut arr = [0u8; 4];
                arr.copy_from_slice(chunk);
                out.push(u32::from_le_bytes(arr) as f64);
            }
        }
        Kind::U64 => {
            for chunk in vals.bytes.chunks_exact(8) {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(chunk);
                out.push(u64::from_le_bytes(arr) as f64);
            }
        }
        Kind::I8 => {
            for &b in &vals.bytes {
                out.push((b as i8) as f64);
            }
        }
        Kind::U8 | Kind::Bool => {
            for &b in &vals.bytes {
                out.push(b as f64);
            }
        }
        other => {
            return Err(format!(
                "unsupported TTree branch numeric kind {other:?} for real observable"
            ));
        }
    }
    Ok(out)
}

fn values_to_i32(vals: &Values) -> Result<Vec<i32>, String> {
    let w = vals.kind.size();
    if w == 0 || !vals.bytes.len().is_multiple_of(w) {
        return Err("malformed bulk TTree category column byte length".to_string());
    }
    let n = vals.bytes.len() / w;
    let mut out = Vec::with_capacity(n);
    match vals.kind {
        Kind::I32 => {
            for chunk in vals.bytes.chunks_exact(4) {
                let mut arr = [0u8; 4];
                arr.copy_from_slice(chunk);
                out.push(i32::from_le_bytes(arr));
            }
        }
        Kind::I16 => {
            for chunk in vals.bytes.chunks_exact(2) {
                let mut arr = [0u8; 2];
                arr.copy_from_slice(chunk);
                out.push(i16::from_le_bytes(arr) as i32);
            }
        }
        Kind::I64 => {
            for chunk in vals.bytes.chunks_exact(8) {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(chunk);
                out.push(i64::from_le_bytes(arr) as i32);
            }
        }
        Kind::U32 => {
            for chunk in vals.bytes.chunks_exact(4) {
                let mut arr = [0u8; 4];
                arr.copy_from_slice(chunk);
                out.push(u32::from_le_bytes(arr) as i32);
            }
        }
        Kind::I8 => {
            for &b in &vals.bytes {
                out.push((b as i8) as i32);
            }
        }
        Kind::U8 | Kind::Bool => {
            for &b in &vals.bytes {
                out.push(b as i32);
            }
        }
        other => {
            return Err(format!(
                "unsupported TTree branch numeric kind {other:?} for category observable"
            ));
        }
    }
    Ok(out)
}
