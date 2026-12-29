//! Declarative TOML / JSON workspace parser and writer driven by [`super::schema`].
//!
//! All `RooPdfDef` and `RooFuncDef` dispatch paths use `#[deny(clippy::wildcard_enum_match_arm)]`
//! and enforce strict unknown-key rejection against the canonical schema registry (`PAR-14`).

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
use super::validate::{reachable_pdfs, validate_workspace};
use super::write_nodes::{
    is_written_with_model, put_fit_ranges, put_named_ranges, write_functions, write_pdf,
    TableWriter,
};
use super::{
    alloc_const_ref, check_allowed_keys, dedup_in_place, empty_graph, json_f64, kahan_sum,
    opt_string, parse_bool, parse_bounds_pair, parse_bounds_pair_unbounded, parse_f64_bound,
    parse_f64_list, parse_finite_f64, parse_i32, parse_row_matrix, parse_string_list, parse_usize,
    push_unique, req_f64_field, req_nonempty_string, resolve_real_ref,
    validate_strictly_increasing, UNBOUNDED_MAX, UNBOUNDED_MIN,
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
            && var.min > UNBOUNDED_MIN * 0.5
            && var.max < UNBOUNDED_MAX * 0.5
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
            c if (c as u32) < 0x20 => {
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
                Some(f) if f.fract() == 0.0 && f.abs() < 1e15 => write!(out, "{f:.1}"),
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

pub(super) fn parse_declarative_value(
    root: &JsonValue,
    base_dir: Option<&Path>,
) -> Result<RooWorkspaceGraph, String> {
    let obj = root
        .as_object()
        .ok_or_else(|| "declarative workspace must be a TOML table / JSON object".to_string())?;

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
    for key in obj.keys() {
        if !ALLOWED_TOP_KEYS.contains(&key.as_str()) {
            return Err(format!(
                "unknown top-level declarative workspace key '{key}'"
            ));
        }
    }

    // 1. Workspace metadata.
    let (ws_name, ws_title) = if let Some(ws_val) = obj.get("workspace") {
        let ws_obj = ws_val
            .as_object()
            .ok_or_else(|| "[workspace] must be a table / object".to_string())?;
        check_allowed_keys(ws_obj, &["name", "title"], format_args!("[workspace]"))?;
        let name = opt_string(ws_obj, "name")?
            .or_else(|| opt_string(obj, "name").ok().flatten())
            .unwrap_or_else(|| "w".to_string());
        let title = opt_string(ws_obj, "title")?
            .or_else(|| opt_string(obj, "title").ok().flatten())
            .unwrap_or_default();
        (name, title)
    } else {
        let name = opt_string(obj, "name")?.unwrap_or_else(|| "w".to_string());
        let title = opt_string(obj, "title")?.unwrap_or_default();
        (name, title)
    };

    let mut graph = empty_graph(ws_name, ws_title);
    let mut declared_observables: Vec<String> = Vec::new();
    let mut declared_pois: Vec<String> = Vec::new();
    let mut constrained_nuisances: Vec<String> = Vec::new();
    let mut constrained_gobs: Vec<String> = Vec::new();
    let mut generated_constraint_pdfs: Vec<String> = Vec::new();

    // 2. Observables.
    for item in collect_section_items(obj, "observable", "observables")? {
        let (var, named_ranges) = parse_decl_observable(item)?;
        let name = var.name.clone();
        if graph.variables.contains_key(&name) {
            return Err(format!("duplicate observable/variable '{name}'"));
        }
        declared_observables.push(name.clone());
        graph.variables.insert(name.clone(), var);
        for (rname, lo, hi) in named_ranges {
            graph.add_named_range(&name, &rname, lo, hi);
        }
    }

    // 3. Parameters (and inline nuisance constraints).
    for item in collect_section_items(obj, "parameter", "parameters")? {
        let p_obj = item
            .as_object()
            .ok_or_else(|| "[[parameter]] entry must be a table / object".to_string())?;
        let (var, is_poi) = parse_decl_parameter(p_obj, true)?;
        let pname = var.name.clone();
        if graph.variables.contains_key(&pname) {
            return Err(format!("duplicate parameter/variable '{pname}'"));
        }
        if is_poi {
            declared_pois.push(pname.clone());
        }
        graph.variables.insert(pname.clone(), var);

        if let Some(c_val) = p_obj.get("constraint") {
            let (gobs_name, cpdf_name) = parse_decl_constraint(&pname, c_val, &mut graph)?;
            push_unique(&mut constrained_nuisances, pname);
            push_unique(&mut constrained_gobs, gobs_name);
            push_unique(&mut generated_constraint_pdfs, cpdf_name);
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
        let dname = ds.name.clone();
        if graph.datasets.contains_key(&dname) {
            return Err(format!("duplicate dataset '{dname}'"));
        }
        graph.datasets.insert(dname, ds);
    }

    // 8. DataHists (binned).
    for item in collect_section_items(obj, "data_hist", "data_hists")? {
        let dh = parse_decl_data_hist(item, &graph)?;
        let hname = dh.name.clone();
        if graph.data_hists.contains_key(&hname) {
            return Err(format!("duplicate data_hist '{hname}'"));
        }
        graph.data_hists.insert(hname, dh);
    }

    // 9. Optional named sets, snapshots, and explicit discrete_params.
    if let Some(ns_val) = obj.get("named_sets") {
        let ns_obj = ns_val
            .as_object()
            .ok_or_else(|| "named_sets must be a table / object".to_string())?;
        for (set_name, members_val) in ns_obj {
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
    let mut model_items: Vec<&JsonValue> = Vec::new();
    if let Some(m) = obj.get("model") {
        if let Some(arr) = m.as_array() {
            model_items.extend(arr.iter());
        } else {
            model_items.push(m);
        }
    }
    if let Some(ms) = obj.get("models") {
        let arr = ms
            .as_array()
            .ok_or_else(|| "models must be an array of tables / objects".to_string())?;
        model_items.extend(arr.iter());
    }

    for (idx, item) in model_items.iter().enumerate() {
        let mc = parse_decl_model(
            item,
            idx,
            &declared_observables,
            &declared_pois,
            &constrained_nuisances,
            &constrained_gobs,
            &generated_constraint_pdfs,
            &mut graph,
        )?;
        graph.model_configs.push(mc);
    }

    validate_workspace(&graph)?;
    Ok(graph)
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
    let obj = val
        .as_object()
        .ok_or_else(|| "[[observable]] entry must be a table / object".to_string())?;
    let name = req_nonempty_string(obj, "name", format_args!("[[observable]]"))?;
    check_allowed_keys(
        obj,
        &[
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
        ],
        format_args!("observable '{name}'"),
    )?;
    let title = opt_string(obj, "title")?.unwrap_or_default();

    let edges = match obj.get("edges") {
        Some(v) => {
            let e = parse_f64_list(v, format_args!("observable '{name}'.edges"))?;
            validate_strictly_increasing(&e, format_args!("observable '{name}'.edges"))?;
            Some(e)
        }
        None => None,
    };
    let uniform_nbins = match obj.get("bins").or_else(|| obj.get("nbins")) {
        Some(v) => {
            let n = parse_usize(v, format_args!("observable '{name}'.bins"))?;
            if n == 0 {
                return Err(format!("observable '{name}': bins must be >= 1"));
            }
            Some(n)
        }
        None => None,
    };
    if edges.is_some() && uniform_nbins.is_some() {
        return Err(format!(
            "observable '{name}': specify either 'bins' or 'edges', not both"
        ));
    }

    let (min, max) = if let Some(b_val) = obj.get("bounds") {
        parse_bounds_pair(b_val, format_args!("observable '{name}'.bounds"))?
    } else if obj.contains_key("min") || obj.contains_key("max") {
        let lo = req_f64_field(obj, "min", format_args!("observable '{name}'"))?;
        let hi = req_f64_field(obj, "max", format_args!("observable '{name}'"))?;
        (lo, hi)
    } else if let Some(ref e) = edges {
        let lo = *e
            .first()
            .ok_or_else(|| format!("observable '{name}': empty edges"))?;
        let hi = *e
            .last()
            .ok_or_else(|| format!("observable '{name}': empty edges"))?;
        (lo, hi)
    } else {
        return Err(format!(
            "observable '{name}' requires 'min'/'max', 'bounds', or 'edges'"
        ));
    };

    if !min.is_finite() || !max.is_finite() || min >= max {
        return Err(format!(
            "observable '{name}': require finite min < max (got [{min}, {max}])"
        ));
    }

    let bins = if let Some(e) = edges {
        Some(RooBinning::Variable { edges: e })
    } else {
        uniform_nbins.map(|nbins| RooBinning::Uniform {
            nbins,
            lo: min,
            hi: max,
        })
    };

    let value = match obj.get("value").or_else(|| obj.get("initial")) {
        Some(v) => parse_finite_f64(v, format_args!("observable '{name}'.value"))?,
        None => 0.5 * (min + max),
    };
    let error = match obj.get("error") {
        Some(v) => {
            let err = parse_finite_f64(v, format_args!("observable '{name}'.error"))?;
            if err < 0.0 {
                return Err(format!("observable '{name}': error must be >= 0"));
            }
            err
        }
        None => 0.0,
    };

    let named_ranges = match obj.get("ranges").or_else(|| obj.get("named_ranges")) {
        Some(v) => parse_named_ranges_map(v, format_args!("observable '{name}'.ranges"))?,
        None => Vec::new(),
    };

    Ok((
        RooVarDef {
            name,
            title,
            value,
            min,
            max,
            error,
            constant: false,
            bins,
        },
        named_ranges,
    ))
}

fn parse_decl_parameter(
    obj: &JsonMap<String, JsonValue>,
    allow_constraint: bool,
) -> Result<(RooVarDef, bool), String> {
    let name = req_nonempty_string(obj, "name", format_args!("[[parameter]]"))?;
    let allowed: &[&str] = if allow_constraint {
        &[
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
        ]
    } else {
        &[
            "name", "title", "initial", "value", "const", "constant", "poi", "bounds", "min",
            "max", "error",
        ]
    };
    check_allowed_keys(obj, allowed, format_args!("parameter '{name}'"))?;
    let title = opt_string(obj, "title")?.unwrap_or_default();
    let value = match obj.get("initial").or_else(|| obj.get("value")) {
        Some(v) => parse_finite_f64(v, format_args!("parameter '{name}'.initial"))?,
        None => {
            return Err(format!(
                "parameter '{name}' missing required 'initial' (or 'value')"
            ))
        }
    };
    let constant = match obj.get("const").or_else(|| obj.get("constant")) {
        Some(v) => parse_bool(v, format_args!("parameter '{name}'.const"))?,
        None => false,
    };
    let is_poi = match obj.get("poi") {
        Some(v) => parse_bool(v, format_args!("parameter '{name}'.poi"))?,
        None => false,
    };
    let (min, max) = if let Some(b_val) = obj.get("bounds") {
        parse_bounds_pair_unbounded(b_val, format_args!("parameter '{name}'.bounds"))?
    } else if obj.contains_key("min") || obj.contains_key("max") {
        let lo = match obj.get("min") {
            Some(v) => parse_f64_bound(v, UNBOUNDED_MIN, format_args!("parameter '{name}'.min"))?,
            None => UNBOUNDED_MIN,
        };
        let hi = match obj.get("max") {
            Some(v) => parse_f64_bound(v, UNBOUNDED_MAX, format_args!("parameter '{name}'.max"))?,
            None => UNBOUNDED_MAX,
        };
        (lo, hi)
    } else {
        (UNBOUNDED_MIN, UNBOUNDED_MAX)
    };
    if min > max {
        return Err(format!(
            "parameter '{name}': lower bound {min} exceeds upper bound {max}"
        ));
    }
    let error = match obj.get("error") {
        Some(v) => {
            let err = parse_finite_f64(v, format_args!("parameter '{name}'.error"))?;
            if err < 0.0 {
                return Err(format!("parameter '{name}': error must be >= 0"));
            }
            err
        }
        None => 0.0,
    };

    Ok((
        RooVarDef {
            name,
            title,
            value,
            min,
            max,
            error,
            constant,
            bins: None,
        },
        is_poi,
    ))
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

    match kind.as_str() {
        "gauss" | "gaussian" => {
            check_allowed_keys(
                obj,
                &["kind", "global_obs", "pdf_name", "mean", "sigma"],
                format_args!("parameter '{param_name}'.constraint (gauss)"),
            )?;
            let mean = match obj.get("mean") {
                Some(v) => parse_finite_f64(v, format_args!("constraint({param_name}).mean"))?,
                None => 0.0,
            };
            let sigma_val = obj.get("sigma");
            let sigma_num = match sigma_val {
                None => Some(1.0),
                Some(v) if v.is_number() => {
                    let s = parse_finite_f64(v, format_args!("constraint({param_name}).sigma"))?;
                    if s <= 0.0 {
                        return Err(format!(
                            "parameter '{param_name}': Gaussian constraint sigma must be > 0 (got {s})"
                        ));
                    }
                    Some(s)
                }
                Some(_) => None,
            };
            let sigma_ref = match sigma_val {
                None => alloc_const_ref(1.0, format_args!("{param_name}_sigma"), graph),
                Some(v) => resolve_real_ref(v, format_args!("{param_name}_sigma"), graph)?,
            };
            let span = 10.0 * sigma_num.unwrap_or(1.0).abs().max(1.0);
            insert_global_obs(&gobs_name, mean, mean - span, mean + span, graph)?;
            graph.pdfs.insert(
                pdf_name.clone(),
                RooPdfDef::Gaussian {
                    x: param_name.to_string(),
                    mean: gobs_name.clone(),
                    sigma: sigma_ref,
                },
            );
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
            let mean = match obj.get("mean") {
                Some(v) => parse_finite_f64(v, format_args!("constraint({param_name}).mean"))?,
                None => 0.0,
            };
            let sd_val = obj.get("sigma_down").ok_or_else(|| {
                format!("parameter '{param_name}': bifur_gauss constraint missing 'sigma_down'")
            })?;
            let su_val = obj.get("sigma_up").ok_or_else(|| {
                format!("parameter '{param_name}': bifur_gauss constraint missing 'sigma_up'")
            })?;
            let sd_num = if sd_val.is_number() {
                let s =
                    parse_finite_f64(sd_val, format_args!("constraint({param_name}).sigma_down"))?;
                if s <= 0.0 {
                    return Err(format!(
                        "parameter '{param_name}': bifur_gauss sigma_down must be > 0 (got {s})"
                    ));
                }
                Some(s)
            } else {
                None
            };
            let su_num = if su_val.is_number() {
                let s =
                    parse_finite_f64(su_val, format_args!("constraint({param_name}).sigma_up"))?;
                if s <= 0.0 {
                    return Err(format!(
                        "parameter '{param_name}': bifur_gauss sigma_up must be > 0 (got {s})"
                    ));
                }
                Some(s)
            } else {
                None
            };
            let sd_ref = resolve_real_ref(sd_val, format_args!("{param_name}_sigma_down"), graph)?;
            let su_ref = resolve_real_ref(su_val, format_args!("{param_name}_sigma_up"), graph)?;
            let span = 10.0 * sd_num.unwrap_or(1.0).max(su_num.unwrap_or(1.0)).max(1.0);
            insert_global_obs(&gobs_name, mean, mean - span, mean + span, graph)?;
            graph.pdfs.insert(
                pdf_name.clone(),
                RooPdfDef::BifurGauss {
                    x: param_name.to_string(),
                    mean: gobs_name.clone(),
                    sigma_l: sd_ref,
                    sigma_r: su_ref,
                },
            );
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
            let max_g = (n * 10.0).max(100.0);
            insert_global_obs(&gobs_name, n, 0.0, max_g, graph)?;
            let mean_ref = if let Some(scale_val) = obj.get("scale").or_else(|| obj.get("tau")) {
                let scale_ref =
                    resolve_real_ref(scale_val, format_args!("{param_name}_scale"), graph)?;
                let mut prod_name = format!("{pdf_name}_mean");
                let mut suffix = 1usize;
                while graph.functions.contains_key(&prod_name)
                    || graph.variables.contains_key(&prod_name)
                    || graph.pdfs.contains_key(&prod_name)
                {
                    prod_name = format!("{pdf_name}_mean_{suffix}");
                    suffix += 1;
                }
                graph.functions.insert(
                    prod_name.clone(),
                    RooFuncDef::Product(vec![scale_ref, param_name.to_string()]),
                );
                prod_name
            } else {
                param_name.to_string()
            };
            graph.pdfs.insert(
                pdf_name.clone(),
                RooPdfDef::Poisson {
                    x: gobs_name.clone(),
                    mean: mean_ref,
                    no_rounding: true,
                    protect_negative: false,
                },
            );
        }
        other => {
            return Err(format!(
                "parameter '{param_name}': unsupported constraint kind '{other}' (expected 'gauss', 'bifur_gauss', or 'poisson')"
            ));
        }
    }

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
    graph.variables.insert(
        name.to_string(),
        RooVarDef {
            name: name.to_string(),
            title: String::new(),
            value,
            min,
            max,
            error: 0.0,
            constant: true,
            bins: None,
        },
    );
    Ok(())
}

pub(super) fn parse_decl_category(val: &JsonValue) -> Result<(RooCatDef, bool), String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "[[category]] entry must be a table / object".to_string())?;
    let name = req_nonempty_string(obj, "name", format_args!("[[category]]"))?;
    check_allowed_keys(
        obj,
        &["name", "states", "index", "state", "discrete"],
        format_args!("category '{name}'"),
    )?;
    let states_val = obj
        .get("states")
        .ok_or_else(|| format!("category '{name}' missing required 'states'"))?;
    let states_arr = states_val
        .as_array()
        .ok_or_else(|| format!("category '{name}'.states must be an array"))?;
    if states_arr.is_empty() {
        return Err(format!("category '{name}': states cannot be empty"));
    }

    let mut states = Vec::with_capacity(states_arr.len());
    for (i, item) in states_arr.iter().enumerate() {
        if let Some(s) = item.as_str() {
            if s.is_empty() {
                return Err(format!("category '{name}': empty state label at index {i}"));
            }
            let idx =
                i32::try_from(i).map_err(|_| format!("category '{name}': too many states"))?;
            states.push((s.to_string(), idx));
        } else if let Some(st_obj) = item.as_object() {
            check_allowed_keys(
                st_obj,
                &["label", "name", "index"],
                format_args!("category '{name}'.states[{i}]"),
            )?;
            let label = opt_string(st_obj, "label")?
                .or_else(|| opt_string(st_obj, "name").ok().flatten())
                .ok_or_else(|| {
                    format!("category '{name}'.states[{i}] missing 'label' (or 'name')")
                })?;
            let idx = match st_obj.get("index") {
                Some(v) => parse_i32(v, format_args!("category '{name}'.states[{i}].index"))?,
                None => {
                    i32::try_from(i).map_err(|_| format!("category '{name}': too many states"))?
                }
            };
            states.push((label, idx));
        } else if let Some(pair) = item.as_array() {
            if pair.len() != 2 {
                return Err(format!(
                    "category '{name}'.states[{i}] tuple must be [label, index]"
                ));
            }
            let label = pair[0]
                .as_str()
                .ok_or_else(|| format!("category '{name}'.states[{i}][0] must be a string label"))?
                .to_string();
            let idx = parse_i32(&pair[1], format_args!("category '{name}'.states[{i}][1]"))?;
            states.push((label, idx));
        } else {
            return Err(format!(
                "category '{name}'.states[{i}] must be a string, [label, index], or {{ label, index }}"
            ));
        }
    }

    let index = if let Some(idx_val) = obj.get("index") {
        let idx = parse_i32(idx_val, format_args!("category '{name}'.index"))?;
        if !states.iter().any(|(_, s_idx)| *s_idx == idx) {
            return Err(format!(
                "category '{name}': initial index {idx} does not match any declared state"
            ));
        }
        idx
    } else if let Some(st_label) = opt_string(obj, "state")? {
        states
            .iter()
            .find(|(lbl, _)| lbl == &st_label)
            .map(|(_, idx)| *idx)
            .ok_or_else(|| {
                format!("category '{name}': initial state '{st_label}' not found in states")
            })?
    } else {
        states[0].1
    };

    let is_discrete = match obj.get("discrete") {
        Some(v) => parse_bool(v, format_args!("category '{name}'.discrete"))?,
        None => false,
    };

    Ok((
        RooCatDef {
            name,
            states,
            index,
        },
        is_discrete,
    ))
}

// =============================================================================
// Schema-Driven Declarative Function Parsing
// =============================================================================

fn parse_decl_function(
    val: &JsonValue,
    default_formula: bool,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "[[function]] / [[formula]] entry must be a table / object".to_string())?;
    let name = req_nonempty_string(obj, "name", format_args!("[[function]]"))?;
    if graph.functions.contains_key(&name) || graph.variables.contains_key(&name) {
        return Err(format!("duplicate function/variable '{name}'"));
    }

    let raw_kind = match opt_string(obj, "kind")? {
        Some(k) => k,
        None if default_formula
            || obj.contains_key("expr")
            || obj.contains_key("expression")
            || obj.contains_key("formula") =>
        {
            "formula".to_string()
        }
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
) -> Result<Vec<(String, f64, f64)>, String> {
    let map = val
        .as_object()
        .ok_or_else(|| format!("{ctx} must be a table/object mapping range_name -> [lo, hi]"))?;
    let mut out = Vec::with_capacity(map.len());
    for (rname, bounds_v) in map {
        if rname.trim().is_empty() {
            return Err(format!("{ctx}: empty range name"));
        }
        let (lo, hi) = parse_bounds_pair(bounds_v, format_args!("{ctx}.{rname}"))?;
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return Err(format!(
                "{ctx}.{rname}: require finite lo < hi (got [{lo}, {hi}])"
            ));
        }
        out.push((rname.clone(), lo, hi));
    }
    Ok(out)
}

pub(super) fn parse_fit_ranges_spec(
    val: &JsonValue,
    ctx: fmt::Arguments<'_>,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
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
    if arr.is_empty() {
        return Ok(());
    }
    if arr.iter().all(JsonValue::is_string) {
        let names = parse_string_list(val, format_args!("{ctx}"))?;
        graph.set_fit_range_names(names);
        return Ok(());
    }
    if arr.len() == 2 && arr[0].is_number() && arr[1].is_number() {
        let (lo, hi) = parse_bounds_pair(val, format_args!("{ctx}"))?;
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return Err(format!("{ctx}: require finite lo < hi (got [{lo}, {hi}])"));
        }
        graph.set_fit_ranges(&[(lo, hi)]);
        return Ok(());
    }
    let mut intervals = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let (lo, hi) = parse_bounds_pair(item, format_args!("{ctx}[{i}]"))?;
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return Err(format!(
                "{ctx}[{i}]: require finite lo < hi (got [{lo}, {hi}])"
            ));
        }
        intervals.push((lo, hi));
    }
    graph.set_fit_ranges(&intervals);
    Ok(())
}

// =============================================================================
// Schema-Driven Declarative PDF Parsing (`#[deny(clippy::wildcard_enum_match_arm)]`)
// =============================================================================

fn parse_decl_pdf(val: &JsonValue, graph: &mut RooWorkspaceGraph) -> Result<(), String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "[[pdf]] entry must be a table / object".to_string())?;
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

fn parse_decl_dataset(
    val: &JsonValue,
    base_dir: Option<&Path>,
    graph: &RooWorkspaceGraph,
) -> Result<RooDataSetDef, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "[[dataset]] entry must be a table / object".to_string())?;
    let name = req_nonempty_string(obj, "name", format_args!("[[dataset]]"))?;

    // Mode 1: External ROOT TTree
    if let Some(root_rel) = opt_string(obj, "root_file")? {
        check_allowed_keys(
            obj,
            &[
                "name",
                "root_file",
                "tree",
                "branches",
                "observables",
                "category_branches",
                "cat_branches",
                "weight_branch",
            ],
            format_args!("dataset '{name}'"),
        )?;
        return load_root_tree_dataset(&name, &root_rel, obj, base_dir);
    }

    // Mode 2: External CSV / TSV file
    if let Some(csv_rel) = opt_string(obj, "csv")? {
        check_allowed_keys(
            obj,
            &[
                "name",
                "csv",
                "delimiter",
                "columns",
                "observables",
                "category_columns",
                "cat_columns",
                "weight_column",
            ],
            format_args!("dataset '{name}'"),
        )?;
        let delim = parse_delimiter(obj, &csv_rel, ',')?;
        return load_csv_dataset(&name, &csv_rel, delim, obj, base_dir, graph);
    }
    if let Some(tsv_rel) = opt_string(obj, "tsv")? {
        check_allowed_keys(
            obj,
            &[
                "name",
                "tsv",
                "delimiter",
                "columns",
                "observables",
                "category_columns",
                "cat_columns",
                "weight_column",
            ],
            format_args!("dataset '{name}'"),
        )?;
        let delim = parse_delimiter(obj, &tsv_rel, '\t')?;
        return load_csv_dataset(&name, &tsv_rel, delim, obj, base_dir, graph);
    }

    // Mode 3: Inline rows or columnar columns (PAR-16: require explicit data source).
    check_allowed_keys(
        obj,
        &[
            "name",
            "observables",
            "rows",
            "columns",
            "category_columns",
            "cat_columns",
            "weights",
        ],
        format_args!("dataset '{name}'"),
    )?;
    let (observables, columns) = if let Some(rows_val) = obj.get("rows") {
        let obs_val = obj
            .get("observables")
            .or_else(|| obj.get("columns"))
            .ok_or_else(|| format!("dataset '{name}' with 'rows' requires 'observables' list"))?;
        let obs = parse_string_list(obs_val, format_args!("dataset '{name}'.observables"))?;
        let cols = parse_row_matrix(rows_val, obs.len(), format_args!("dataset '{name}'.rows"))?;
        (obs, cols)
    } else if let Some(cols_val) = obj.get("columns") {
        let col_map = cols_val.as_object().ok_or_else(|| {
            format!("dataset '{name}': inline 'columns' must be a table/map of column -> [f64]")
        })?;
        let obs: Vec<String> = match obj.get("observables") {
            Some(ov) => parse_string_list(ov, format_args!("dataset '{name}'.observables"))?,
            None => col_map.keys().cloned().collect(),
        };
        let mut cols = Vec::with_capacity(obs.len());
        for o in &obs {
            let cv = col_map.get(o).ok_or_else(|| {
                format!("dataset '{name}': observable '{o}' missing from inline 'columns'")
            })?;
            cols.push(parse_f64_list(
                cv,
                format_args!("dataset '{name}'.columns.{o}"),
            )?);
        }
        (obs, cols)
    } else {
        return Err(format!(
            "dataset '{name}': missing data source (one of 'rows', 'columns', 'csv', 'tsv', or 'root_file' is required)"
        ));
    };

    let cat_columns = match obj
        .get("category_columns")
        .or_else(|| obj.get("cat_columns"))
    {
        Some(v) => parse_inline_cat_columns(v, &name, graph)?,
        None => Vec::new(),
    };

    let weights = match obj.get("weights") {
        Some(v) if !v.is_null() => {
            Some(parse_f64_list(v, format_args!("dataset '{name}'.weights"))?)
        }
        _ => None,
    };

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

    for (obs, col) in observables.iter().zip(columns.iter()) {
        if col.len() != num_entries {
            return Err(format!(
                "dataset '{name}': column '{obs}' length {} != expected {num_entries}",
                col.len()
            ));
        }
    }
    for (cat, col) in &cat_columns {
        if col.len() != num_entries {
            return Err(format!(
                "dataset '{name}': category column '{cat}' length {} != expected {num_entries}",
                col.len()
            ));
        }
    }
    if let Some(ref w) = weights {
        if w.len() != num_entries {
            return Err(format!(
                "dataset '{name}': weights length {} != expected {num_entries}",
                w.len()
            ));
        }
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

pub(super) fn parse_inline_cat_columns(
    val: &JsonValue,
    ds_name: &str,
    graph: &RooWorkspaceGraph,
) -> Result<Vec<(String, Vec<i32>)>, String> {
    let map = val.as_object().ok_or_else(|| {
        format!("dataset '{ds_name}': category_columns must be a map of category -> [...]")
    })?;
    let mut out = Vec::with_capacity(map.len());
    for (cat_name, arr_val) in map {
        let arr = arr_val.as_array().ok_or_else(|| {
            format!("dataset '{ds_name}': category_columns.{cat_name} must be an array")
        })?;
        let cat_def = graph.categories.get(cat_name);
        let mut indices = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            if let Some(s) = item.as_str() {
                let idx = cat_def
                    .and_then(|c| c.states.iter().find(|(lbl, _)| lbl == s).map(|(_, idx)| *idx))
                    .ok_or_else(|| {
                        format!(
                            "dataset '{ds_name}': category_columns.{cat_name}[{i}] unknown state label '{s}'"
                        )
                    })?;
                indices.push(idx);
            } else {
                let idx = parse_i32(
                    item,
                    format_args!("dataset '{ds_name}'.category_columns.{cat_name}[{i}]"),
                )?;
                if let Some(c) = cat_def {
                    if !c.states.iter().any(|(_, s_idx)| *s_idx == idx) {
                        return Err(format!(
                            "dataset '{ds_name}': category_columns.{cat_name}[{i}] index {idx} does not match any declared state of category '{cat_name}'"
                        ));
                    }
                }
                indices.push(idx);
            }
        }
        out.push((cat_name.clone(), indices));
    }
    Ok(out)
}

pub(super) fn parse_delimiter(
    obj: &JsonMap<String, JsonValue>,
    rel_path: &str,
    default: char,
) -> Result<char, String> {
    if let Some(d) = opt_string(obj, "delimiter")? {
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
    } else if rel_path.to_ascii_lowercase().ends_with(".tsv") {
        Ok('\t')
    } else {
        Ok(default)
    }
}

fn resolve_external_path(rel: &str, base_dir: Option<&Path>) -> PathBuf {
    let p = Path::new(rel);
    if p.is_absolute() {
        p.to_path_buf()
    } else if let Some(base) = base_dir {
        base.join(p)
    } else {
        p.to_path_buf()
    }
}

pub(super) fn load_csv_dataset(
    ds_name: &str,
    rel_path: &str,
    delim: char,
    obj: &JsonMap<String, JsonValue>,
    base_dir: Option<&Path>,
    graph: &RooWorkspaceGraph,
) -> Result<RooDataSetDef, String> {
    let path = resolve_external_path(rel_path, base_dir);
    let content = std::fs::read_to_string(&path).map_err(|e| {
        format!(
            "dataset '{ds_name}': failed to read CSV file {}: {e}",
            path.display()
        )
    })?;

    let mut lines = content.lines().enumerate().filter(|(_, line)| {
        let t = line.trim();
        !t.is_empty() && !t.starts_with('#')
    });

    let (_, header_line) = lines
        .next()
        .ok_or_else(|| format!("dataset '{ds_name}': CSV file {} is empty", path.display()))?;
    let headers: Vec<String> = split_delimited_line(header_line, delim)
        .into_iter()
        .map(|s| s.trim().to_string())
        .collect();
    let header_idx: HashMap<&str, usize> = headers
        .iter()
        .enumerate()
        .map(|(i, h)| (h.as_str(), i))
        .collect();

    let weight_col = opt_string(obj, "weight_column")?;
    let cat_specs: Vec<(String, String)> = match obj
        .get("category_columns")
        .or_else(|| obj.get("cat_columns"))
    {
        Some(v) => parse_column_mapping(v, format_args!("dataset '{ds_name}'.category_columns"))?,
        None => Vec::new(),
    };
    let cat_src_set: HashSet<&str> = cat_specs.iter().map(|(_, src)| src.as_str()).collect();

    let col_specs: Vec<(String, String)> = if let Some(cv) = obj.get("columns") {
        let src_cols = parse_column_mapping(cv, format_args!("dataset '{ds_name}'.columns"))?;
        if let Some(ov) = obj.get("observables") {
            let obs_names = parse_string_list(ov, format_args!("dataset '{ds_name}'.observables"))?;
            if obs_names.len() != src_cols.len() {
                return Err(format!(
                    "dataset '{ds_name}': observables length {} != columns length {}",
                    obs_names.len(),
                    src_cols.len()
                ));
            }
            obs_names
                .into_iter()
                .zip(src_cols.into_iter().map(|(_, src)| src))
                .collect()
        } else {
            src_cols
        }
    } else if let Some(ov) = obj.get("observables") {
        parse_string_list(ov, format_args!("dataset '{ds_name}'.observables"))?
            .into_iter()
            .map(|n| (n.clone(), n))
            .collect()
    } else {
        headers
            .iter()
            .filter(|h| {
                weight_col.as_deref() != Some(h.as_str()) && !cat_src_set.contains(h.as_str())
            })
            .map(|h| (h.clone(), h.clone()))
            .collect()
    };

    let mut obs_indices = Vec::with_capacity(col_specs.len());
    let mut observables = Vec::with_capacity(col_specs.len());
    for (ws_name, csv_name) in &col_specs {
        let &idx = header_idx.get(csv_name.as_str()).ok_or_else(|| {
            format!(
                "dataset '{ds_name}': column '{csv_name}' not found in {} (available: {:?})",
                path.display(),
                headers
            )
        })?;
        observables.push(ws_name.clone());
        obs_indices.push(idx);
    }

    let mut cat_indices = Vec::with_capacity(cat_specs.len());
    for (ws_cat, csv_col) in &cat_specs {
        let &idx = header_idx.get(csv_col.as_str()).ok_or_else(|| {
            format!(
                "dataset '{ds_name}': category column '{csv_col}' not found in {}",
                path.display()
            )
        })?;
        cat_indices.push((ws_cat.clone(), idx));
    }

    let weight_idx = match &weight_col {
        Some(wc) => {
            let &idx = header_idx.get(wc.as_str()).ok_or_else(|| {
                format!(
                    "dataset '{ds_name}': weight column '{wc}' not found in {}",
                    path.display()
                )
            })?;
            Some(idx)
        }
        None => None,
    };

    let mut columns: Vec<Vec<f64>> = vec![Vec::new(); observables.len()];
    let mut cat_columns: Vec<(String, Vec<i32>)> = cat_indices
        .iter()
        .map(|(cname, _)| (cname.clone(), Vec::new()))
        .collect();
    let mut weights: Option<Vec<f64>> = weight_idx.map(|_| Vec::new());

    for (line_idx, line) in lines {
        let lineno = line_idx + 1;
        let fields = split_delimited_line(line, delim);
        for (slot, &ci) in obs_indices.iter().enumerate() {
            let raw = fields.get(ci).map(|s| s.trim()).ok_or_else(|| {
                format!(
                    "dataset '{ds_name}': {}:{lineno} missing column '{}' (index {ci})",
                    path.display(),
                    observables[slot]
                )
            })?;
            let v: f64 = raw.parse().map_err(|_| {
                format!(
                    "dataset '{ds_name}': {}:{lineno} invalid float '{raw}' in column '{}'",
                    path.display(),
                    observables[slot]
                )
            })?;
            if !v.is_finite() {
                return Err(format!(
                    "dataset '{ds_name}': {}:{lineno} non-finite value '{raw}' in column '{}'",
                    path.display(),
                    observables[slot]
                ));
            }
            columns[slot].push(v);
        }
        for (slot, (cat_name, ci)) in cat_indices.iter().enumerate() {
            let raw = fields.get(*ci).map(|s| s.trim()).ok_or_else(|| {
                format!(
                    "dataset '{ds_name}': {}:{lineno} missing category column '{cat_name}'",
                    path.display()
                )
            })?;
            let val = if let Ok(i) = raw.parse::<i32>() {
                if let Some(c) = graph.categories.get(cat_name) {
                    if !c.states.iter().any(|(_, s_idx)| *s_idx == i) {
                        return Err(format!(
                            "dataset '{ds_name}': {}:{lineno} category index {i} does not match any declared state of '{cat_name}'",
                            path.display()
                        ));
                    }
                }
                i
            } else if let Some(idx) = graph
                .categories
                .get(cat_name)
                .and_then(|c| c.states.iter().find(|(lbl, _)| lbl == raw).map(|(_, i)| *i))
            {
                idx
            } else {
                return Err(format!(
                    "dataset '{ds_name}': {}:{lineno} invalid category value '{raw}' for '{cat_name}'",
                    path.display()
                ));
            };
            cat_columns[slot].1.push(val);
        }
        if let (Some(wi), Some(ref mut wvec)) = (weight_idx, &mut weights) {
            let raw = fields.get(wi).map(|s| s.trim()).ok_or_else(|| {
                format!(
                    "dataset '{ds_name}': {}:{lineno} missing weight column",
                    path.display()
                )
            })?;
            let w: f64 = raw.parse().map_err(|_| {
                format!(
                    "dataset '{ds_name}': {}:{lineno} invalid float weight '{raw}'",
                    path.display()
                )
            })?;
            if !w.is_finite() {
                return Err(format!(
                    "dataset '{ds_name}': {}:{lineno} non-finite weight '{raw}'",
                    path.display()
                ));
            }
            wvec.push(w);
        }
    }

    finalize_dataset(
        ds_name.to_string(),
        observables,
        columns,
        cat_columns,
        weights,
    )
}

fn split_delimited_line(line: &str, delim: char) -> Vec<String> {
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
            fields.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    fields.push(cur);
    fields
}

pub(super) fn load_root_tree_dataset(
    ds_name: &str,
    rel_path: &str,
    obj: &JsonMap<String, JsonValue>,
    base_dir: Option<&Path>,
) -> Result<RooDataSetDef, String> {
    let path = resolve_external_path(rel_path, base_dir);
    let tree_path = req_nonempty_string(obj, "tree", format_args!("dataset '{ds_name}'"))?;

    let branch_specs: Vec<(String, String)> = if let Some(bv) = obj.get("branches") {
        let raw = parse_column_mapping(bv, format_args!("dataset '{ds_name}'.branches"))?;
        if let Some(ov) = obj.get("observables") {
            let obs_names = parse_string_list(ov, format_args!("dataset '{ds_name}'.observables"))?;
            if obs_names.len() != raw.len() {
                return Err(format!(
                    "dataset '{ds_name}': observables length {} != branches length {}",
                    obs_names.len(),
                    raw.len()
                ));
            }
            obs_names
                .into_iter()
                .zip(raw.into_iter().map(|(_, br)| br))
                .collect()
        } else {
            raw
        }
    } else if let Some(ov) = obj.get("observables") {
        parse_string_list(ov, format_args!("dataset '{ds_name}'.observables"))?
            .into_iter()
            .map(|n| (n.clone(), n))
            .collect()
    } else {
        return Err(format!(
            "dataset '{ds_name}': ROOT TTree dataset requires 'branches' (or 'observables')"
        ));
    };

    let cat_specs: Vec<(String, String)> = match obj
        .get("category_branches")
        .or_else(|| obj.get("cat_branches"))
    {
        Some(v) => parse_column_mapping(v, format_args!("dataset '{ds_name}'.category_branches"))?,
        None => Vec::new(),
    };
    let weight_branch = opt_string(obj, "weight_branch")?;

    let source = crate::workspace::streamer::BoundedFile::open(&path)
        .map_err(|e| format!("dataset '{ds_name}': {e}"))?;
    let root_file = RootFile::open(source).map_err(|e| {
        format!(
            "dataset '{ds_name}': failed to parse ROOT file {}: {e}",
            path.display()
        )
    })?;
    let tree = root_file.tree_at(&tree_path).map_err(|e| {
        format!(
            "dataset '{ds_name}': failed to open TTree '{tree_path}' in {}: {e}",
            path.display()
        )
    })?;
    let n_entries = usize::try_from(tree.entries).map_err(|_| {
        format!(
            "dataset '{ds_name}': negative TTree entry count {}",
            tree.entries
        )
    })?;

    let mut observables = Vec::with_capacity(branch_specs.len());
    let mut columns = Vec::with_capacity(branch_specs.len());
    for (ws_obs, br_name) in branch_specs {
        let branch = tree.branch(&br_name).ok_or_else(|| {
            format!("dataset '{ds_name}': missing branch '{br_name}' in TTree '{tree_path}'")
        })?;
        let col = if n_entries == 0 {
            Vec::new()
        } else {
            let vals = root_file
                .read_range(branch, 0, tree.entries)
                .map_err(|e| format!("dataset '{ds_name}': reading branch '{br_name}': {e}"))?;
            values_to_f64(&vals)?
        };
        observables.push(ws_obs);
        columns.push(col);
    }

    let mut cat_columns = Vec::with_capacity(cat_specs.len());
    for (ws_cat, br_name) in cat_specs {
        let branch = tree.branch(&br_name).ok_or_else(|| {
            format!(
                "dataset '{ds_name}': missing category branch '{br_name}' in TTree '{tree_path}'"
            )
        })?;
        let col = if n_entries == 0 {
            Vec::new()
        } else {
            let vals = root_file.read_range(branch, 0, tree.entries).map_err(|e| {
                format!("dataset '{ds_name}': reading category branch '{br_name}': {e}")
            })?;
            values_to_i32(&vals)?
        };
        cat_columns.push((ws_cat, col));
    }

    let weights = match weight_branch {
        Some(wb) => {
            let branch = tree.branch(&wb).ok_or_else(|| {
                format!("dataset '{ds_name}': missing weight branch '{wb}' in TTree '{tree_path}'")
            })?;
            let w = if n_entries == 0 {
                Vec::new()
            } else {
                let vals = root_file.read_range(branch, 0, tree.entries).map_err(|e| {
                    format!("dataset '{ds_name}': reading weight branch '{wb}': {e}")
                })?;
                values_to_f64(&vals)?
            };
            Some(w)
        }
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

fn parse_column_mapping(
    val: &JsonValue,
    ctx: fmt::Arguments<'_>,
) -> Result<Vec<(String, String)>, String> {
    if let Some(arr) = val.as_array() {
        let mut out = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let s = item
                .as_str()
                .ok_or_else(|| format!("{ctx}[{i}] must be a string"))?;
            if s.is_empty() {
                return Err(format!("{ctx}[{i}] cannot be empty"));
            }
            out.push((s.to_string(), s.to_string()));
        }
        return Ok(out);
    }
    if let Some(map) = val.as_object() {
        let mut out = Vec::with_capacity(map.len());
        for (ws_name, src_v) in map {
            let src = src_v
                .as_str()
                .ok_or_else(|| format!("{ctx}.{ws_name} must be a string column/branch name"))?;
            out.push((ws_name.clone(), src.to_string()));
        }
        return Ok(out);
    }
    Err(format!("{ctx} must be an array of strings or a map"))
}

fn parse_decl_data_hist(
    val: &JsonValue,
    graph: &RooWorkspaceGraph,
) -> Result<RooDataHistDef, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "[[data_hist]] entry must be a table / object".to_string())?;
    let name = req_nonempty_string(obj, "name", format_args!("[[data_hist]]"))?;
    check_allowed_keys(
        obj,
        &[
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
        ],
        format_args!("data_hist '{name}'"),
    )?;
    let observables = if let Some(v) = obj.get("observables") {
        parse_string_list(v, format_args!("data_hist '{name}'.observables"))?
    } else if let Some(s) = opt_string(obj, "observable")? {
        vec![s]
    } else {
        return Err(format!("data_hist '{name}' missing 'observables'"));
    };
    if observables.is_empty() {
        return Err(format!("data_hist '{name}': 'observables' cannot be empty"));
    }

    let bin_edges: Vec<Vec<f64>> = if let Some(be_val) = obj.get("bin_edges") {
        parse_nested_edges(
            be_val,
            observables.len(),
            &format!("data_hist '{name}'.bin_edges"),
        )?
    } else if let Some(e_val) = obj.get("edges") {
        let arr = e_val
            .as_array()
            .ok_or_else(|| format!("data_hist '{name}'.edges must be an array"))?;
        if arr.first().is_some_and(JsonValue::is_array) {
            parse_nested_edges(
                e_val,
                observables.len(),
                &format!("data_hist '{name}'.edges"),
            )?
        } else {
            if observables.len() != 1 {
                return Err(format!(
                    "data_hist '{name}': 1D 'edges' provided for {} observables (use 'bin_edges')",
                    observables.len()
                ));
            }
            let e = parse_f64_list(e_val, format_args!("data_hist '{name}'.edges"))?;
            validate_strictly_increasing(&e, format_args!("data_hist '{name}'.edges"))?;
            vec![e]
        }
    } else if let Some(nb_val) = obj.get("nbins").or_else(|| obj.get("bins")) {
        if observables.len() != 1 {
            return Err(format!(
                "data_hist '{name}': scalar 'nbins' only applies to 1D data_hist"
            ));
        }
        let nbins = parse_usize(nb_val, format_args!("data_hist '{name}'.nbins"))?;
        if nbins == 0 {
            return Err(format!("data_hist '{name}': nbins must be >= 1"));
        }
        let (lo, hi) = if let Some(bv) = obj.get("bounds") {
            parse_bounds_pair(bv, format_args!("data_hist '{name}'.bounds"))?
        } else if obj.contains_key("min") && obj.contains_key("max") {
            (
                req_f64_field(obj, "min", format_args!("data_hist '{name}'"))?,
                req_f64_field(obj, "max", format_args!("data_hist '{name}'"))?,
            )
        } else if let Some(v) = graph.variables.get(&observables[0]) {
            (v.min, v.max)
        } else {
            return Err(format!(
                "data_hist '{name}': uniform 'nbins' requires 'min'/'max' or declared observable '{}'",
                observables[0]
            ));
        };
        if lo >= hi {
            return Err(format!(
                "data_hist '{name}': min ({lo}) must be < max ({hi})"
            ));
        }
        vec![RooBinning::Uniform { nbins, lo, hi }.edges()]
    } else {
        let mut inherited = Vec::with_capacity(observables.len());
        for obs in &observables {
            if let Some(v) = graph.variables.get(obs) {
                let edges = v
                    .bins
                    .as_ref()
                    .ok_or_else(|| {
                        format!(
                            "data_hist '{name}': no edges provided and observable '{obs}' has no binning"
                        )
                    })?
                    .checked_edges()?;
                inherited.push(edges);
            } else if let Some(c) = graph.categories.get(obs) {
                let nb = c.states.len();
                inherited.push((0..=nb).map(|i| i as f64).collect());
            } else {
                return Err(format!(
                    "data_hist '{name}': unknown observable '{obs}' and no explicit edges provided"
                ));
            }
        }
        inherited
    };

    let mut expected_bins: usize = 1;
    for (obs, edges) in observables.iter().zip(bin_edges.iter()) {
        validate_strictly_increasing(edges, format_args!("data_hist '{name}' edges({obs})"))?;
        if let Some(v) = graph.variables.get(obs) {
            if v.min.is_finite()
                && v.max.is_finite()
                && v.min > UNBOUNDED_MIN * 0.5
                && v.max < UNBOUNDED_MAX * 0.5
            {
                let tol = 1e-9 * (v.max - v.min).abs().max(1.0);
                let lo = edges[0];
                let hi = *edges.last().unwrap_or(&lo);
                if lo < v.min - tol || hi > v.max + tol {
                    return Err(format!(
                        "data_hist '{name}': bin edges [{lo}, {hi}] for observable '{obs}' fall outside declared range [{}, {}]",
                        v.min, v.max
                    ));
                }
            }
        }
        let nb = edges.len().saturating_sub(1);
        expected_bins = expected_bins
            .checked_mul(nb)
            .ok_or_else(|| format!("data_hist '{name}': bin count overflow"))?;
    }

    let weights_val = obj
        .get("counts")
        .or_else(|| obj.get("weights"))
        .or_else(|| obj.get("contents"))
        .ok_or_else(|| format!("data_hist '{name}' missing 'counts' (or 'weights')"))?;
    let weights = parse_f64_list(weights_val, format_args!("data_hist '{name}'.counts"))?;
    if weights.len() != expected_bins {
        return Err(format!(
            "data_hist '{name}': counts length {} does not match product of bin counts {expected_bins}",
            weights.len()
        ));
    }

    let sumw2 = match obj.get("sumw2") {
        Some(v) if !v.is_null() => {
            let s = parse_f64_list(v, format_args!("data_hist '{name}'.sumw2"))?;
            if s.len() != weights.len() {
                return Err(format!(
                    "data_hist '{name}': sumw2 length {} != counts length {}",
                    s.len(),
                    weights.len()
                ));
            }
            s
        }
        _ => weights.clone(),
    };
    let sum_entries = kahan_sum(&weights);

    Ok(RooDataHistDef {
        name,
        observables,
        bin_edges,
        weights,
        sumw2,
        sum_entries,
    })
}

fn parse_nested_edges(
    val: &JsonValue,
    expected_dims: usize,
    ctx: &str,
) -> Result<Vec<Vec<f64>>, String> {
    let outer = val
        .as_array()
        .ok_or_else(|| format!("{ctx} must be an array of edge arrays"))?;
    if outer.len() != expected_dims {
        return Err(format!(
            "{ctx}: expected {expected_dims} axis edge arrays, got {}",
            outer.len()
        ));
    }
    let mut out = Vec::with_capacity(outer.len());
    for (d, item) in outer.iter().enumerate() {
        let edges = parse_f64_list(item, format_args!("{ctx}[{d}]"))?;
        validate_strictly_increasing(&edges, format_args!("{ctx}[{d}]"))?;
        out.push(edges);
    }
    Ok(out)
}

fn parse_decl_snapshot(
    val: &JsonValue,
    graph: &RooWorkspaceGraph,
) -> Result<(String, Vec<RooVarDef>, Vec<RooCatDef>), String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "[[snapshot]] entry must be a table / object".to_string())?;
    let name = req_nonempty_string(obj, "name", format_args!("[[snapshot]]"))?;
    check_allowed_keys(
        obj,
        &["name", "values", "parameters"],
        format_args!("snapshot '{name}'"),
    )?;
    let vars_val = obj
        .get("values")
        .or_else(|| obj.get("parameters"))
        .ok_or_else(|| format!("snapshot '{name}' missing 'values' / 'parameters'"))?;
    let mut vars = Vec::new();
    let mut cats = Vec::new();
    if let Some(map) = vars_val.as_object() {
        for (vname, vval) in map {
            if let Some(existing) = graph.variables.get(vname) {
                let mut vdef = existing.clone();
                if let Some(vobj) = vval.as_object() {
                    check_allowed_keys(
                        vobj,
                        &["value", "initial", "const", "constant"],
                        format_args!("snapshot '{name}'.{vname}"),
                    )?;
                    if let Some(nv) = vobj.get("value").or_else(|| vobj.get("initial")) {
                        vdef.value =
                            parse_finite_f64(nv, format_args!("snapshot '{name}'.{vname}.value"))?;
                    }
                    if let Some(cv) = vobj.get("const").or_else(|| vobj.get("constant")) {
                        vdef.constant =
                            parse_bool(cv, format_args!("snapshot '{name}'.{vname}.const"))?;
                    }
                } else {
                    vdef.value = parse_finite_f64(vval, format_args!("snapshot '{name}'.{vname}"))?;
                }
                vars.push(vdef);
            } else if let Some(existing_cat) = graph.categories.get(vname) {
                let mut cdef = existing_cat.clone();
                let new_idx = if let Some(lbl) = vval.as_str() {
                    cdef.states
                        .iter()
                        .find(|(l, _)| l == lbl)
                        .map(|(_, idx)| *idx)
                        .ok_or_else(|| {
                            format!(
                                "snapshot '{name}': category '{vname}' unknown state label '{lbl}'"
                            )
                        })?
                } else {
                    let idx = parse_i32(vval, format_args!("snapshot '{name}'.{vname}"))?;
                    if !cdef.states.iter().any(|(_, s_idx)| *s_idx == idx) {
                        return Err(format!(
                            "snapshot '{name}': category '{vname}' index {idx} does not match any declared state"
                        ));
                    }
                    idx
                };
                cdef.index = new_idx;
                cats.push(cdef);
            } else {
                return Err(format!(
                    "snapshot '{name}': references unknown variable or category '{vname}'"
                ));
            }
        }
    } else if let Some(arr) = vars_val.as_array() {
        for item in arr {
            let p_obj = item
                .as_object()
                .ok_or_else(|| format!("snapshot '{name}' parameter entry must be an object"))?;
            let (vdef, _) = parse_decl_parameter(p_obj, false)?;
            if !graph.variables.contains_key(&vdef.name) {
                return Err(format!(
                    "snapshot '{name}': references unknown variable '{}'",
                    vdef.name
                ));
            }
            vars.push(vdef);
        }
    } else {
        return Err(format!(
            "snapshot '{name}': 'values' must be a table or array"
        ));
    }
    Ok((name, vars, cats))
}

#[allow(clippy::too_many_arguments)]
fn parse_decl_model(
    val: &JsonValue,
    idx: usize,
    declared_observables: &[String],
    declared_pois: &[String],
    constrained_nuisances: &[String],
    constrained_gobs: &[String],
    generated_constraint_pdfs: &[String],
    graph: &mut RooWorkspaceGraph,
) -> Result<RooModelConfigDef, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "[model] must be a table / object".to_string())?;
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
    if let Some(fr_val) = obj
        .get("fit_ranges")
        .or_else(|| obj.get("fit_range"))
        .or_else(|| obj.get("range"))
    {
        parse_fit_ranges_spec(fr_val, format_args!("[model].fit_ranges"), graph)?;
    }
    let name = opt_string(obj, "name")?.unwrap_or_else(|| {
        if idx == 0 {
            "ModelConfig".to_string()
        } else {
            format!("ModelConfig_{idx}")
        }
    });

    let mut pdf = opt_string(obj, "pdf")?;
    if let Some(data_name) = opt_string(obj, "data")? {
        if !graph.datasets.contains_key(&data_name) && !graph.data_hists.contains_key(&data_name) {
            return Err(format!(
                "model '{name}': references unknown dataset/data_hist '{data_name}'"
            ));
        }
        graph
            .named_sets
            .insert(format!("{name}_data"), vec![data_name]);
    }

    // Wrap main PDF in a ProdPdf with any auto-generated parameter constraint PDFs not already in its DAG.
    if let Some(ref root_pdf) = pdf {
        if !graph.pdfs.contains_key(root_pdf) {
            return Err(format!(
                "model '{name}': references unknown pdf '{root_pdf}'"
            ));
        }
        if !generated_constraint_pdfs.is_empty() {
            let reachable = reachable_pdfs(root_pdf, &graph.pdfs);
            let missing: Vec<String> = generated_constraint_pdfs
                .iter()
                .filter(|c| !reachable.contains(c.as_str()))
                .cloned()
                .collect();
            if !missing.is_empty() {
                let mut wrapped_name = format!("{root_pdf}_constrained");
                let mut suffix = 1usize;
                while graph.pdfs.contains_key(&wrapped_name) {
                    wrapped_name = format!("{root_pdf}_constrained_{suffix}");
                    suffix += 1;
                }
                let mut factors = Vec::with_capacity(1 + missing.len());
                factors.push(root_pdf.clone());
                factors.extend(missing);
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
    }

    let mut observables = match obj.get("observables") {
        Some(v) => parse_string_list(v, format_args!("model '{name}'.observables"))?,
        None => {
            let mut obs = declared_observables.to_vec();
            if let Some(ref root_pdf) = pdf {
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
    let mut pois = match obj
        .get("pois")
        .or_else(|| obj.get("parameters_of_interest"))
    {
        Some(v) => parse_string_list(v, format_args!("model '{name}'.pois"))?,
        None => declared_pois.to_vec(),
    };
    let mut nuisances = match obj.get("nuisances") {
        Some(v) => parse_string_list(v, format_args!("model '{name}'.nuisances"))?,
        None => Vec::new(),
    };
    let mut global_observables = match obj.get("global_observables") {
        Some(v) => parse_string_list(v, format_args!("model '{name}'.global_observables"))?,
        None => Vec::new(),
    };

    for n in constrained_nuisances {
        push_unique(&mut nuisances, n.clone());
    }
    for g in constrained_gobs {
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
