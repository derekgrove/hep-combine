//! Declarative TOML / JSON workspace parser and writer driven by [`super::schema`].
//!
//! All `RooPdfDef` and `RooFuncDef` dispatch paths use `#[deny(clippy::wildcard_enum_match_arm)]`
//! and enforce strict unknown-key rejection against the canonical schema registry (`PAR-14`).

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};

use hep_root::bulk::Values;
use hep_root::columns::Kind;
use hep_root::file::RootFile;
use serde_json::{Map as JsonMap, Number as JsonNumber, Value as JsonValue};

use crate::workspace::graph::{
    RooBinning, RooCatDef, RooDataHistDef, RooDataSetDef, RooFormulaDef, RooFuncDef,
    RooModelConfigDef, RooPdfDef, RooVarDef, RooWorkspaceGraph,
};

use super::schema::{FuncKind, PdfKind};
use super::validate::{reachable_pdfs, validate_workspace};
use super::{
    alloc_const_ref, check_allowed_keys, dedup_in_place, empty_graph, kahan_sum, opt_string,
    parse_bool, parse_bounds_pair, parse_bounds_pair_unbounded, parse_f64_bound, parse_f64_list,
    parse_finite_f64, parse_i32, parse_nested_f64_list, parse_row_matrix, parse_string_list,
    parse_usize, push_unique, req_arg_field, req_f64_field, req_nonempty_string, resolve_real_ref,
    resolve_real_ref_list, rewrite_named_formula, validate_strictly_increasing, UNBOUNDED_MAX,
    UNBOUNDED_MIN,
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
    let mut root = toml::map::Map::new();

    // 1. Workspace metadata.
    let mut ws_tbl = toml::map::Map::new();
    ws_tbl.insert("name".to_string(), toml::Value::String(graph.name.clone()));
    if !graph.title.is_empty() {
        ws_tbl.insert(
            "title".to_string(),
            toml::Value::String(graph.title.clone()),
        );
    }
    root.insert("workspace".to_string(), toml::Value::Table(ws_tbl));

    // Identify observables and POIs from model_configs so variables emit in the cleanest section.
    let mut obs_set: HashSet<&str> = HashSet::new();
    let mut poi_set: HashSet<&str> = HashSet::new();
    for mc in &graph.model_configs {
        for o in &mc.observables {
            obs_set.insert(o.as_str());
        }
        for p in &mc.pois {
            poi_set.insert(p.as_str());
        }
    }
    for ds in graph.datasets.values() {
        for o in &ds.observables {
            obs_set.insert(o.as_str());
        }
    }
    for dh in graph.data_hists.values() {
        for o in &dh.observables {
            obs_set.insert(o.as_str());
        }
    }

    // 2. Observables & Parameters.
    let mut observables_arr = Vec::new();
    let mut parameters_arr = Vec::new();
    let mut emitted_obs_names: HashSet<&str> = HashSet::new();
    for var in graph.variables.values() {
        let is_obs = obs_set.contains(var.name.as_str())
            && !var.constant
            && var.min.is_finite()
            && var.max.is_finite()
            && var.min < var.max
            && var.min > UNBOUNDED_MIN * 0.5
            && var.max < UNBOUNDED_MAX * 0.5
            && !matches!(var.bins, Some(RooBinning::Unsupported(_)));
        if is_obs {
            emitted_obs_names.insert(var.name.as_str());
            let mut tbl = toml::map::Map::new();
            tbl.insert("name".to_string(), toml::Value::String(var.name.clone()));
            if !var.title.is_empty() {
                tbl.insert("title".to_string(), toml::Value::String(var.title.clone()));
            }
            tbl.insert("min".to_string(), toml_f64(var.min)?);
            tbl.insert("max".to_string(), toml_f64(var.max)?);
            tbl.insert("value".to_string(), toml_f64(var.value)?);
            if var.error > 0.0 {
                tbl.insert("error".to_string(), toml_f64(var.error)?);
            }
            match &var.bins {
                Some(RooBinning::Uniform { nbins, .. }) => {
                    tbl.insert("bins".to_string(), toml::Value::Integer(*nbins as i64));
                }
                Some(RooBinning::Variable { edges }) => {
                    tbl.insert("edges".to_string(), toml_f64_vec(edges)?);
                }
                Some(RooBinning::Unsupported(_)) | None => {}
            }
            let nr = graph.var_named_ranges(&var.name);
            if !nr.is_empty() {
                let mut rmap = toml::map::Map::new();
                for (rname, (lo, hi)) in nr {
                    rmap.insert(rname, toml_f64_vec(&[lo, hi])?);
                }
                tbl.insert("ranges".to_string(), toml::Value::Table(rmap));
            }
            observables_arr.push(toml::Value::Table(tbl));
        } else {
            let mut tbl = toml::map::Map::new();
            tbl.insert("name".to_string(), toml::Value::String(var.name.clone()));
            if !var.title.is_empty() {
                tbl.insert("title".to_string(), toml::Value::String(var.title.clone()));
            }
            tbl.insert("initial".to_string(), toml_f64(var.value)?);
            if var.constant {
                tbl.insert("const".to_string(), toml::Value::Boolean(true));
            }
            if poi_set.contains(var.name.as_str()) {
                tbl.insert("poi".to_string(), toml::Value::Boolean(true));
            }
            if var.min > UNBOUNDED_MIN * 0.5 || var.max < UNBOUNDED_MAX * 0.5 {
                tbl.insert(
                    "bounds".to_string(),
                    toml::Value::Array(vec![toml_bound(var.min)?, toml_bound(var.max)?]),
                );
            }
            if var.error > 0.0 {
                tbl.insert("error".to_string(), toml_f64(var.error)?);
            }
            parameters_arr.push(toml::Value::Table(tbl));
        }
    }
    if !observables_arr.is_empty() {
        root.insert(
            "observable".to_string(),
            toml::Value::Array(observables_arr),
        );
    }
    if !parameters_arr.is_empty() {
        root.insert("parameter".to_string(), toml::Value::Array(parameters_arr));
    }

    // 3. Categories.
    if !graph.categories.is_empty() {
        let mut cats_arr = Vec::with_capacity(graph.categories.len());
        for cat in graph.categories.values() {
            let mut tbl = toml::map::Map::new();
            tbl.insert("name".to_string(), toml::Value::String(cat.name.clone()));
            let states: Vec<toml::Value> = cat
                .states
                .iter()
                .map(|(lbl, idx)| {
                    toml::Value::Array(vec![
                        toml::Value::String(lbl.clone()),
                        toml::Value::Integer(*idx as i64),
                    ])
                })
                .collect();
            tbl.insert("states".to_string(), toml::Value::Array(states));
            tbl.insert("index".to_string(), toml::Value::Integer(cat.index as i64));
            if graph.discrete_params.contains(&cat.name) {
                tbl.insert("discrete".to_string(), toml::Value::Boolean(true));
            }
            cats_arr.push(toml::Value::Table(tbl));
        }
        root.insert("category".to_string(), toml::Value::Array(cats_arr));
    }

    // 4. Functions & standalone formulas.
    let mut funcs_arr = Vec::new();
    for (fname, fdef) in &graph.functions {
        funcs_arr.push(toml::Value::Table(export_decl_func(fname, fdef)?));
    }
    for (fname, form) in &graph.formulas {
        if !graph.functions.contains_key(fname) {
            let fdef = RooFuncDef::Formula {
                expression: form.expression.clone(),
                dependents: form.dependents.clone(),
            };
            funcs_arr.push(toml::Value::Table(export_decl_func(fname, &fdef)?));
        }
    }
    if !funcs_arr.is_empty() {
        root.insert("function".to_string(), toml::Value::Array(funcs_arr));
    }

    // 5. PDFs.
    if !graph.pdfs.is_empty() {
        let mut pdfs_arr = Vec::with_capacity(graph.pdfs.len());
        for (pname, pdef) in &graph.pdfs {
            pdfs_arr.push(toml::Value::Table(export_decl_pdf(pname, pdef)?));
        }
        root.insert("pdf".to_string(), toml::Value::Array(pdfs_arr));
    }

    // 6. Datasets.
    if !graph.datasets.is_empty() {
        let mut ds_arr = Vec::with_capacity(graph.datasets.len());
        for ds in graph.datasets.values() {
            let mut tbl = toml::map::Map::new();
            tbl.insert("name".to_string(), toml::Value::String(ds.name.clone()));
            tbl.insert("observables".to_string(), toml_string_vec(&ds.observables));
            let mut col_map = toml::map::Map::new();
            for (obs, col) in ds.observables.iter().zip(ds.columns.iter()) {
                col_map.insert(obs.clone(), toml_f64_vec(col)?);
            }
            tbl.insert("columns".to_string(), toml::Value::Table(col_map));
            if !ds.cat_columns.is_empty() {
                let mut cmap = toml::map::Map::new();
                for (cname, vals) in &ds.cat_columns {
                    cmap.insert(
                        cname.clone(),
                        toml::Value::Array(
                            vals.iter()
                                .map(|&i| toml::Value::Integer(i as i64))
                                .collect(),
                        ),
                    );
                }
                tbl.insert("cat_columns".to_string(), toml::Value::Table(cmap));
            }
            if let Some(ref w) = ds.weights {
                tbl.insert("weights".to_string(), toml_f64_vec(w)?);
            }
            ds_arr.push(toml::Value::Table(tbl));
        }
        root.insert("dataset".to_string(), toml::Value::Array(ds_arr));
    }

    // 7. DataHists.
    if !graph.data_hists.is_empty() {
        let mut dh_arr = Vec::with_capacity(graph.data_hists.len());
        for dh in graph.data_hists.values() {
            let mut tbl = toml::map::Map::new();
            tbl.insert("name".to_string(), toml::Value::String(dh.name.clone()));
            tbl.insert("observables".to_string(), toml_string_vec(&dh.observables));
            let mut edges_outer = Vec::with_capacity(dh.bin_edges.len());
            for ax_edges in &dh.bin_edges {
                edges_outer.push(toml_f64_vec(ax_edges)?);
            }
            tbl.insert("bin_edges".to_string(), toml::Value::Array(edges_outer));
            tbl.insert("counts".to_string(), toml_f64_vec(&dh.weights)?);
            tbl.insert("sumw2".to_string(), toml_f64_vec(&dh.sumw2)?);
            dh_arr.push(toml::Value::Table(tbl));
        }
        root.insert("data_hist".to_string(), toml::Value::Array(dh_arr));
    }

    // 8. Named sets, discrete_params, snapshots.
    if !graph.named_sets.is_empty() {
        let mut ns_tbl = toml::map::Map::new();
        let has_models = !graph.model_configs.is_empty();
        for (k, v) in &graph.named_sets {
            if let Some(rest) = k.strip_prefix(RooWorkspaceGraph::NAMED_RANGE_PREFIX) {
                if let Some((vname, _)) = rest.split_once(':') {
                    if emitted_obs_names.contains(vname) {
                        continue;
                    }
                }
            }
            if has_models
                && (k == RooWorkspaceGraph::FIT_RANGES_KEY
                    || k == RooWorkspaceGraph::FIT_RANGE_NAMES_KEY)
            {
                continue;
            }
            ns_tbl.insert(k.clone(), toml_string_vec(v));
        }
        if !ns_tbl.is_empty() {
            root.insert("named_sets".to_string(), toml::Value::Table(ns_tbl));
        }
    }
    if !graph.discrete_params.is_empty() {
        root.insert(
            "discrete_params".to_string(),
            toml_string_vec(&graph.discrete_params),
        );
    }
    if !graph.snapshots.is_empty() {
        let mut snaps = Vec::with_capacity(graph.snapshots.len());
        for (sname, svars) in &graph.snapshots {
            let mut tbl = toml::map::Map::new();
            tbl.insert("name".to_string(), toml::Value::String(sname.clone()));
            let mut vals_tbl = toml::map::Map::new();
            for v in svars {
                let mut vtbl = toml::map::Map::new();
                vtbl.insert("value".to_string(), toml_f64(v.value)?);
                vtbl.insert("const".to_string(), toml::Value::Boolean(v.constant));
                vals_tbl.insert(v.name.clone(), toml::Value::Table(vtbl));
            }
            if let Some(scats) = graph.snapshot_categories.get(sname) {
                for c in scats {
                    vals_tbl.insert(c.name.clone(), toml::Value::Integer(c.index as i64));
                }
            }
            tbl.insert("values".to_string(), toml::Value::Table(vals_tbl));
            snaps.push(toml::Value::Table(tbl));
        }
        root.insert("snapshot".to_string(), toml::Value::Array(snaps));
    }

    // 9. ModelConfigs.
    if !graph.model_configs.is_empty() {
        let fit_range_names = graph.fit_range_names();
        let fit_ranges = graph.fit_ranges();
        let mut models_arr = Vec::with_capacity(graph.model_configs.len());
        for (mc_idx, mc) in graph.model_configs.iter().enumerate() {
            let mut tbl = toml::map::Map::new();
            tbl.insert("name".to_string(), toml::Value::String(mc.name.clone()));
            if let Some(ref p) = mc.pdf {
                tbl.insert("pdf".to_string(), toml::Value::String(p.clone()));
            }
            let data_key = format!("{}_data", mc.name);
            if let Some(dlist) = graph.named_sets.get(&data_key) {
                if let Some(first) = dlist.first() {
                    if graph.datasets.contains_key(first) || graph.data_hists.contains_key(first) {
                        tbl.insert("data".to_string(), toml::Value::String(first.clone()));
                    }
                }
            }
            tbl.insert("observables".to_string(), toml_string_vec(&mc.observables));
            tbl.insert("pois".to_string(), toml_string_vec(&mc.pois));
            tbl.insert("nuisances".to_string(), toml_string_vec(&mc.nuisances));
            tbl.insert(
                "global_observables".to_string(),
                toml_string_vec(&mc.global_observables),
            );
            if mc_idx == 0 {
                if !fit_range_names.is_empty() {
                    tbl.insert("fit_ranges".to_string(), toml_string_vec(&fit_range_names));
                } else if !fit_ranges.is_empty() {
                    let mut arr = Vec::with_capacity(fit_ranges.len());
                    for &(lo, hi) in &fit_ranges {
                        arr.push(toml_f64_vec(&[lo, hi])?);
                    }
                    tbl.insert("fit_ranges".to_string(), toml::Value::Array(arr));
                }
            }
            models_arr.push(toml::Value::Table(tbl));
        }
        root.insert("models".to_string(), toml::Value::Array(models_arr));
    }

    Ok(format_toml_document(&root))
}

fn format_toml_key(k: &str) -> String {
    if !k.is_empty()
        && k.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        k.to_string()
    } else {
        format_toml_string(k)
    }
}

fn format_toml_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_toml_inline_value(v: &toml::Value) -> String {
    match v {
        toml::Value::String(s) => format_toml_string(s),
        toml::Value::Integer(n) => n.to_string(),
        toml::Value::Float(f) => {
            if f.fract() == 0.0 && f.abs() < 1e15 {
                format!("{f:.1}")
            } else {
                format!("{f}")
            }
        }
        toml::Value::Boolean(b) => b.to_string(),
        toml::Value::Datetime(dt) => format_toml_string(&dt.to_string()),
        toml::Value::Array(arr) => {
            let parts: Vec<String> = arr.iter().map(format_toml_inline_value).collect();
            format!("[{}]", parts.join(", "))
        }
        toml::Value::Table(tbl) => {
            let parts: Vec<String> = tbl
                .iter()
                .map(|(k, val)| {
                    format!("{} = {}", format_toml_key(k), format_toml_inline_value(val))
                })
                .collect();
            format!("{{ {} }}", parts.join(", "))
        }
    }
}

fn format_toml_document(root: &toml::map::Map<String, toml::Value>) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    // 1. Scalar / non-table-array keys at top level.
    for (k, v) in root {
        let is_section = match v {
            toml::Value::Table(_) => true,
            toml::Value::Array(arr) => {
                !arr.is_empty() && arr.iter().all(|item| matches!(item, toml::Value::Table(_)))
            }
            _ => false,
        };
        if !is_section {
            let _ = writeln!(
                out,
                "{} = {}",
                format_toml_key(k),
                format_toml_inline_value(v)
            );
        }
    }
    // 2. Top-level tables (`[workspace]`, `[named_sets]`, ...).
    for (k, v) in root {
        if let toml::Value::Table(tbl) = v {
            if !out.is_empty() {
                out.push('\n');
            }
            let _ = writeln!(out, "[{}]", format_toml_key(k));
            for (tk, tv) in tbl {
                let _ = writeln!(
                    out,
                    "{} = {}",
                    format_toml_key(tk),
                    format_toml_inline_value(tv)
                );
            }
        }
    }
    // 3. Arrays of tables (`[[observable]]`, `[[parameter]]`, `[[pdf]]`, ...).
    for (k, v) in root {
        if let toml::Value::Array(arr) = v {
            if !arr.is_empty() && arr.iter().all(|item| matches!(item, toml::Value::Table(_))) {
                for item in arr {
                    if let toml::Value::Table(tbl) = item {
                        if !out.is_empty() {
                            out.push('\n');
                        }
                        let _ = writeln!(out, "[[{}]]", format_toml_key(k));
                        for (tk, tv) in tbl {
                            let _ = writeln!(
                                out,
                                "{} = {}",
                                format_toml_key(tk),
                                format_toml_inline_value(tv)
                            );
                        }
                    }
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
    check_allowed_keys(
        obj,
        &fkind.spec().toml_allowed_keys.iter().collect::<Vec<_>>(),
        format_args!("{} function '{name}'", fkind.spec().toml_kind),
    )?;

    let func = parse_decl_function_by_kind(fkind, &name, obj, graph)?;
    graph.functions.insert(name, func);
    Ok(())
}

#[deny(clippy::wildcard_enum_match_arm)]
fn parse_decl_function_by_kind(
    kind: FuncKind,
    name: &str,
    obj: &JsonMap<String, JsonValue>,
    graph: &mut RooWorkspaceGraph,
) -> Result<RooFuncDef, String> {
    match kind {
        FuncKind::Const => {
            let v = req_f64_field(obj, "value", format_args!("function '{name}'"))?;
            Ok(RooFuncDef::Const(v))
        }
        FuncKind::Formula => {
            let raw_expr = opt_string(obj, "expr")?
                .or_else(|| opt_string(obj, "expression").ok().flatten())
                .or_else(|| opt_string(obj, "formula").ok().flatten())
                .ok_or_else(|| format!("formula '{name}' missing 'expr' / 'expression'"))?;
            let explicit_deps = match obj
                .get("args")
                .or_else(|| obj.get("dependents"))
                .or_else(|| obj.get("vars"))
            {
                Some(v) => Some(resolve_real_ref_list(v, format_args!("{name}_arg"), graph)?),
                None => None,
            };
            let (expression, dependents) = rewrite_named_formula(name, &raw_expr, explicit_deps)?;
            graph.formulas.insert(
                name.to_string(),
                RooFormulaDef {
                    name: name.to_string(),
                    expression: expression.clone(),
                    dependents: dependents.clone(),
                },
            );
            Ok(RooFuncDef::Formula {
                expression,
                dependents,
            })
        }
        FuncKind::Product => {
            let v = obj
                .get("args")
                .or_else(|| obj.get("factors"))
                .ok_or_else(|| format!("product function '{name}' missing 'args' / 'factors'"))?;
            let factors = resolve_real_ref_list(v, format_args!("{name}_factor"), graph)?;
            if factors.is_empty() {
                return Err(format!(
                    "product function '{name}' cannot have empty factors"
                ));
            }
            Ok(RooFuncDef::Product(factors))
        }
        FuncKind::Addition => {
            let v = obj
                .get("args")
                .or_else(|| obj.get("terms"))
                .or_else(|| obj.get("summands"))
                .ok_or_else(|| format!("addition function '{name}' missing 'args' / 'terms'"))?;
            let terms = resolve_real_ref_list(v, format_args!("{name}_term"), graph)?;
            if terms.is_empty() {
                return Err(format!(
                    "addition function '{name}' cannot have empty terms"
                ));
            }
            Ok(RooFuncDef::Addition(terms))
        }
        FuncKind::LinearVar => {
            let var_v = obj
                .get("var")
                .or_else(|| obj.get("x"))
                .ok_or_else(|| format!("linear function '{name}' missing 'var' (or 'x')"))?;
            let slope_v = obj
                .get("slope")
                .ok_or_else(|| format!("linear function '{name}' missing 'slope'"))?;
            let offset_v = obj
                .get("offset")
                .ok_or_else(|| format!("linear function '{name}' missing 'offset'"))?;
            Ok(RooFuncDef::LinearVar {
                var: resolve_real_ref(var_v, format_args!("{name}_var"), graph)?,
                slope: resolve_real_ref(slope_v, format_args!("{name}_slope"), graph)?,
                offset: resolve_real_ref(offset_v, format_args!("{name}_offset"), graph)?,
            })
        }
        FuncKind::RecursiveFraction => {
            let v = obj
                .get("args")
                .or_else(|| obj.get("coeffs"))
                .or_else(|| obj.get("coefficients"))
                .ok_or_else(|| {
                    format!("recursive_fraction function '{name}' missing 'args' / 'coeffs'")
                })?;
            Ok(RooFuncDef::RecursiveFraction(resolve_real_ref_list(
                v,
                format_args!("{name}_rf"),
                graph,
            )?))
        }
        FuncKind::ProcessNormalization => {
            let nominal = match obj.get("nominal") {
                Some(v) => parse_finite_f64(v, format_args!("process_norm '{name}'.nominal"))?,
                None => 1.0,
            };
            let sym_log_kappas = match obj.get("sym_log_kappas").or_else(|| obj.get("sym_kappas")) {
                Some(v) => parse_sym_log_kappas(v, name)?,
                None => Vec::new(),
            };
            let asym_log_kappas = match obj
                .get("asym_log_kappas")
                .or_else(|| obj.get("asym_kappas"))
            {
                Some(v) => parse_asym_log_kappas(v, name)?,
                None => Vec::new(),
            };
            let other_factors = match obj.get("other_factors").or_else(|| obj.get("factors")) {
                Some(v) => resolve_real_ref_list(v, format_args!("{name}_other"), graph)?,
                None => Vec::new(),
            };
            Ok(RooFuncDef::ProcessNormalization {
                nominal,
                sym_log_kappas,
                asym_log_kappas,
                other_factors,
            })
        }
        FuncKind::AsymPow => {
            let klo = obj
                .get("kappa_low")
                .ok_or_else(|| format!("asym_pow '{name}' missing 'kappa_low'"))?;
            let khi = obj
                .get("kappa_high")
                .ok_or_else(|| format!("asym_pow '{name}' missing 'kappa_high'"))?;
            let theta = obj
                .get("theta")
                .ok_or_else(|| format!("asym_pow '{name}' missing 'theta'"))?;
            Ok(RooFuncDef::AsymPow {
                kappa_low: resolve_real_ref(klo, format_args!("{name}_klo"), graph)?,
                kappa_high: resolve_real_ref(khi, format_args!("{name}_khi"), graph)?,
                theta: resolve_real_ref(theta, format_args!("{name}_theta"), graph)?,
            })
        }
        FuncKind::Spline1D => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let xs = parse_f64_list(
                obj.get("xs")
                    .ok_or_else(|| format!("spline_1d '{name}' missing 'xs'"))?,
                format_args!("spline_1d '{name}'.xs"),
            )?;
            let ys = parse_f64_list(
                obj.get("ys")
                    .ok_or_else(|| format!("spline_1d '{name}' missing 'ys'"))?,
                format_args!("spline_1d '{name}'.ys"),
            )?;
            let interp_type = opt_string(obj, "interp_type")?.unwrap_or_default();
            Ok(RooFuncDef::Spline1D {
                x,
                xs,
                ys,
                interp_type,
            })
        }
        FuncKind::HistFunc => {
            let observables = if let Some(ov) = obj.get("observables") {
                parse_string_list(ov, format_args!("hist_func '{name}'.observables"))?
            } else if let Some(x) =
                opt_string(obj, "observable")?.or_else(|| opt_string(obj, "x").ok().flatten())
            {
                vec![x]
            } else {
                return Err(format!("hist_func '{name}' missing 'observables'"));
            };
            let data_hist = opt_string(obj, "data_hist")?
                .or_else(|| opt_string(obj, "data").ok().flatten())
                .ok_or_else(|| format!("hist_func '{name}' missing 'data_hist'"))?;
            let interpolation_order = match obj.get("interpolation_order") {
                Some(v) => parse_i32(v, format_args!("hist_func '{name}'.interpolation_order"))?,
                None => 0,
            };
            let cdf_boundaries = match obj.get("cdf_boundaries") {
                Some(v) => parse_bool(v, format_args!("hist_func '{name}'.cdf_boundaries"))?,
                None => false,
            };
            Ok(RooFuncDef::HistFunc {
                observables,
                data_hist,
                interpolation_order,
                cdf_boundaries,
            })
        }
        FuncKind::CmsHistFunc => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let bin_edges = parse_f64_list(
                obj.get("bin_edges")
                    .ok_or_else(|| format!("cms_hist_func '{name}' missing 'bin_edges'"))?,
                format_args!("cms_hist_func '{name}'.bin_edges"),
            )?;
            let bin_widths = match obj.get("bin_widths") {
                Some(v) => parse_f64_list(v, format_args!("cms_hist_func '{name}'.bin_widths"))?,
                None => bin_edges.windows(2).map(|w| w[1] - w[0]).collect(),
            };
            let nominal = parse_f64_list(
                obj.get("nominal")
                    .ok_or_else(|| format!("cms_hist_func '{name}' missing 'nominal'"))?,
                format_args!("cms_hist_func '{name}'.nominal"),
            )?;
            let bin_errors = match obj.get("bin_errors") {
                Some(v) => parse_f64_list(v, format_args!("cms_hist_func '{name}'.bin_errors"))?,
                None => vec![0.0; nominal.len()],
            };
            let vmorphs = match obj.get("vmorphs") {
                Some(v) => parse_string_list(v, format_args!("cms_hist_func '{name}'.vmorphs"))?,
                None => Vec::new(),
            };
            let vmorph_templates =
                parse_vmorph_templates(obj, format_args!("cms_hist_func '{name}'"))?;
            let vtype = match obj.get("vtype") {
                Some(v) => parse_i32(v, format_args!("cms_hist_func '{name}'.vtype"))?,
                None => 0,
            };
            let vsmooth_par = match obj.get("vsmooth_par") {
                Some(v) => parse_finite_f64(v, format_args!("cms_hist_func '{name}'.vsmooth_par"))?,
                None => 1.0,
            };
            let divide_by_width = match obj.get("divide_by_width") {
                Some(v) => parse_bool(v, format_args!("cms_hist_func '{name}'.divide_by_width"))?,
                None => false,
            };
            Ok(RooFuncDef::CmsHistFunc {
                x,
                bin_edges,
                bin_widths,
                nominal,
                bin_errors,
                vmorphs,
                vmorph_templates,
                vtype,
                vsmooth_par,
                divide_by_width,
            })
        }
        FuncKind::CmsHistFuncWrapper => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let func =
                req_nonempty_string(obj, "func", format_args!("cms_hist_func_wrapper '{name}'"))?;
            let err =
                req_nonempty_string(obj, "err", format_args!("cms_hist_func_wrapper '{name}'"))?;
            let idx = parse_usize(
                obj.get("idx")
                    .ok_or_else(|| format!("cms_hist_func_wrapper '{name}' missing 'idx'"))?,
                format_args!("cms_hist_func_wrapper '{name}'.idx"),
            )?;
            Ok(RooFuncDef::CmsHistFuncWrapper { x, func, err, idx })
        }
        FuncKind::CmsHistErrorPropagator => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let funcs = parse_string_list(
                obj.get("funcs")
                    .ok_or_else(|| format!("cms_hist_error_propagator '{name}' missing 'funcs'"))?,
                format_args!("cms_hist_error_propagator '{name}'.funcs"),
            )?;
            let coeffs = parse_string_list(
                obj.get("coeffs").ok_or_else(|| {
                    format!("cms_hist_error_propagator '{name}' missing 'coeffs'")
                })?,
                format_args!("cms_hist_error_propagator '{name}'.coeffs"),
            )?;
            let binpars = match obj.get("binpars") {
                Some(v) => parse_string_list(
                    v,
                    format_args!("cms_hist_error_propagator '{name}'.binpars"),
                )?,
                None => Vec::new(),
            };
            let bintypes =
                parse_bintypes_matrix(obj, format_args!("cms_hist_error_propagator '{name}'"))?;
            Ok(RooFuncDef::CmsHistErrorPropagator {
                x,
                funcs,
                coeffs,
                binpars,
                bintypes,
            })
        }
        FuncKind::CmsHistSum => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let ctx = format!("cms_hist_sum '{name}'");
            let bin_edges = parse_f64_list(
                obj.get("bin_edges")
                    .ok_or_else(|| format!("{ctx} missing 'bin_edges'"))?,
                format_args!("{ctx}.bin_edges"),
            )?;
            let bin_widths = match obj.get("bin_widths") {
                Some(v) => parse_f64_list(v, format_args!("{ctx}.bin_widths"))?,
                None => bin_edges.windows(2).map(|w| w[1] - w[0]).collect(),
            };
            let morphpars = match obj.get("morphpars") {
                Some(v) => parse_string_list(v, format_args!("{ctx}.morphpars"))?,
                None => Vec::new(),
            };
            let coeffpars = match obj.get("coeffpars") {
                Some(v) => parse_string_list(v, format_args!("{ctx}.coeffpars"))?,
                None => Vec::new(),
            };
            let binpars = match obj.get("binpars") {
                Some(v) => parse_string_list(v, format_args!("{ctx}.binpars"))?,
                None => Vec::new(),
            };
            let storage = parse_nested_f64_list(obj, "storage", format_args!("{ctx}"))?;
            let process_fields = match obj.get("process_fields") {
                Some(v) => parse_i32_list(v, format_args!("{ctx}.process_fields"))?,
                None => Vec::new(),
            };
            let vmorph_fields = match obj.get("vmorph_fields") {
                Some(v) => parse_i32_list(v, format_args!("{ctx}.vmorph_fields"))?,
                None => Vec::new(),
            };
            let n_procs = match obj.get("n_procs") {
                Some(v) => parse_usize(v, format_args!("{ctx}.n_procs"))?,
                None => process_fields.len().max(coeffpars.len()),
            };
            let n_morphs = match obj.get("n_morphs") {
                Some(v) => parse_usize(v, format_args!("{ctx}.n_morphs"))?,
                None => morphpars.len(),
            };
            let bin_errors = parse_nested_f64_list(obj, "bin_errors", format_args!("{ctx}"))?;
            let vtype = match obj.get("vtype") {
                Some(v) => parse_i32_list(v, format_args!("{ctx}.vtype"))?,
                None => vec![0; n_procs],
            };
            let vsmooth_par = match obj.get("vsmooth_par") {
                Some(v) => parse_f64_list(v, format_args!("{ctx}.vsmooth_par"))?,
                None => vec![1.0; n_procs],
            };
            let bintypes = parse_bintypes_matrix(obj, format_args!("{ctx}"))?;
            Ok(RooFuncDef::CmsHistSum {
                x,
                bin_edges,
                bin_widths,
                morphpars,
                coeffpars,
                binpars,
                n_procs,
                n_morphs,
                storage,
                process_fields,
                vmorph_fields,
                bin_errors,
                vtype,
                vsmooth_par,
                bintypes,
            })
        }
        FuncKind::CmsHistHorizontalMorph => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let ctx = format!("cms_hist_horizontal_morph '{name}'");
            let bin_edges = parse_f64_list(
                obj.get("bin_edges")
                    .ok_or_else(|| format!("{ctx} missing 'bin_edges'"))?,
                format_args!("{ctx}.bin_edges"),
            )?;
            let bin_widths = match obj.get("bin_widths") {
                Some(v) => parse_f64_list(v, format_args!("{ctx}.bin_widths"))?,
                None => bin_edges.windows(2).map(|w| w[1] - w[0]).collect(),
            };
            let hmorph = req_arg_field(obj, &["hmorph"], name, "hmorph", graph)?;
            let hpoints = parse_f64_list(
                obj.get("hpoints")
                    .ok_or_else(|| format!("{ctx} missing 'hpoints'"))?,
                format_args!("{ctx}.hpoints"),
            )?;
            let templates = parse_nested_f64_list(obj, "templates", format_args!("{ctx}"))?;
            let bin_errors = match obj.get("bin_errors") {
                Some(v) => parse_f64_list(v, format_args!("{ctx}.bin_errors"))?,
                None => vec![0.0; bin_widths.len()],
            };
            let vmorphs = match obj.get("vmorphs") {
                Some(v) => parse_string_list(v, format_args!("{ctx}.vmorphs"))?,
                None => Vec::new(),
            };
            let vmorph_templates = parse_hmorph_vmorph_templates(obj, format_args!("{ctx}"))?;
            let htype = match obj.get("htype") {
                Some(v) => parse_i32(v, format_args!("{ctx}.htype"))?,
                None => 1,
            };
            let mtype = match obj.get("mtype") {
                Some(v) => parse_i32(v, format_args!("{ctx}.mtype"))?,
                None => 0,
            };
            let vtype = match obj.get("vtype") {
                Some(v) => parse_i32(v, format_args!("{ctx}.vtype"))?,
                None => 0,
            };
            let vsmooth_par = match obj.get("vsmooth_par") {
                Some(v) => parse_finite_f64(v, format_args!("{ctx}.vsmooth_par"))?,
                None => 1.0,
            };
            let divide_by_width = match obj.get("divide_by_width") {
                Some(v) => parse_bool(v, format_args!("{ctx}.divide_by_width"))?,
                None => false,
            };
            Ok(RooFuncDef::CmsHistHorizontalMorph {
                x,
                bin_edges,
                bin_widths,
                bin_errors,
                hmorph,
                hpoints,
                templates,
                vmorphs,
                vmorph_templates,
                htype,
                mtype,
                vtype,
                vsmooth_par,
                divide_by_width,
            })
        }
        FuncKind::Unsupported => {
            let class_name = req_nonempty_string(
                obj,
                "class_name",
                format_args!("unsupported function '{name}'"),
            )?;
            let servers = match obj.get("servers") {
                Some(v) => {
                    parse_string_list(v, format_args!("unsupported function '{name}'.servers"))?
                }
                None => Vec::new(),
            };
            Ok(RooFuncDef::Unsupported {
                class_name,
                servers,
            })
        }
    }
}

pub(super) type VmorphTemplatePair = (Vec<f64>, Vec<f64>);

pub(super) fn parse_vmorph_templates(
    obj: &JsonMap<String, JsonValue>,
    ctx: fmt::Arguments<'_>,
) -> Result<Vec<VmorphTemplatePair>, String> {
    match obj.get("vmorph_templates") {
        Some(JsonValue::Array(pairs)) => {
            let mut out = Vec::with_capacity(pairs.len());
            for (i, item) in pairs.iter().enumerate() {
                let pair = item
                    .as_array()
                    .ok_or_else(|| format!("{ctx}.vmorph_templates[{i}] must be [down, up]"))?;
                if pair.len() != 2 {
                    return Err(format!("{ctx}.vmorph_templates[{i}] must have length 2"));
                }
                let down =
                    parse_f64_list(&pair[0], format_args!("{ctx}.vmorph_templates[{i}][0]"))?;
                let up = parse_f64_list(&pair[1], format_args!("{ctx}.vmorph_templates[{i}][1]"))?;
                out.push((down, up));
            }
            Ok(out)
        }
        None => Ok(Vec::new()),
        _ => Err(format!("{ctx}.vmorph_templates must be an array")),
    }
}

pub(super) fn parse_bintypes_matrix(
    obj: &JsonMap<String, JsonValue>,
    ctx: fmt::Arguments<'_>,
) -> Result<Vec<Vec<u32>>, String> {
    match obj.get("bintypes") {
        Some(JsonValue::Array(rows)) => {
            let mut out = Vec::with_capacity(rows.len());
            for (ri, r) in rows.iter().enumerate() {
                let arr = r
                    .as_array()
                    .ok_or_else(|| format!("{ctx}.bintypes[{ri}] must be an array"))?;
                let mut row = Vec::with_capacity(arr.len());
                for (ci, item) in arr.iter().enumerate() {
                    let u = parse_usize(item, format_args!("{ctx}.bintypes[{ri}][{ci}]"))?;
                    let b = u32::try_from(u)
                        .map_err(|_| format!("{ctx}.bintypes[{ri}][{ci}]={u} out of u32 range"))?;
                    row.push(b);
                }
                out.push(row);
            }
            Ok(out)
        }
        None => Ok(Vec::new()),
        _ => Err(format!("{ctx}.bintypes must be an array")),
    }
}

pub(super) fn parse_i32_list(val: &JsonValue, ctx: fmt::Arguments<'_>) -> Result<Vec<i32>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx} must be an array of integers"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        out.push(parse_i32(item, format_args!("{ctx}[{i}]"))?);
    }
    Ok(out)
}

pub(super) fn parse_matrix_f64(
    val: &JsonValue,
    ctx: fmt::Arguments<'_>,
) -> Result<Vec<f64>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx} must be a flat array or 2D matrix of numbers"))?;
    if arr.is_empty() {
        return Ok(Vec::new());
    }
    if arr[0].is_array() {
        let mut flat = Vec::new();
        for (r, row_val) in arr.iter().enumerate() {
            let row = parse_f64_list(row_val, format_args!("{ctx}[{r}]"))?;
            flat.extend(row);
        }
        Ok(flat)
    } else {
        parse_f64_list(val, format_args!("{ctx}"))
    }
}

pub(super) fn parse_hmorph_vmorph_templates(
    obj: &JsonMap<String, JsonValue>,
    ctx: fmt::Arguments<'_>,
) -> Result<Vec<Vec<VmorphTemplatePair>>, String> {
    match obj.get("vmorph_templates") {
        Some(JsonValue::Array(hps)) => {
            let mut out = Vec::with_capacity(hps.len());
            for (hp, hp_val) in hps.iter().enumerate() {
                let pairs = hp_val.as_array().ok_or_else(|| {
                    format!("{ctx}.vmorph_templates[{hp}] must be an array of [down, up] pairs")
                })?;
                let mut hp_out = Vec::with_capacity(pairs.len());
                for (vm, item) in pairs.iter().enumerate() {
                    let pair = item.as_array().ok_or_else(|| {
                        format!("{ctx}.vmorph_templates[{hp}][{vm}] must be [down, up]")
                    })?;
                    if pair.len() != 2 {
                        return Err(format!(
                            "{ctx}.vmorph_templates[{hp}][{vm}] must have length 2"
                        ));
                    }
                    let dn = parse_f64_list(
                        &pair[0],
                        format_args!("{ctx}.vmorph_templates[{hp}][{vm}][0]"),
                    )?;
                    let up = parse_f64_list(
                        &pair[1],
                        format_args!("{ctx}.vmorph_templates[{hp}][{vm}][1]"),
                    )?;
                    hp_out.push((dn, up));
                }
                out.push(hp_out);
            }
            Ok(out)
        }
        None => Ok(Vec::new()),
        _ => Err(format!("{ctx}.vmorph_templates must be an array")),
    }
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

pub(super) fn parse_sym_log_kappas(
    val: &JsonValue,
    owner: &str,
) -> Result<Vec<(String, f64)>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("process_norm '{owner}': sym_log_kappas must be an array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        if let Some(pair) = item.as_array() {
            if pair.len() != 2 {
                return Err(format!(
                    "process_norm '{owner}': sym_log_kappas[{i}] must be [param, log_kappa]"
                ));
            }
            let p = pair[0]
                .as_str()
                .ok_or_else(|| {
                    format!("process_norm '{owner}': sym_log_kappas[{i}][0] must be string")
                })?
                .to_string();
            let lk = parse_finite_f64(
                &pair[1],
                format_args!("process_norm '{owner}'.sym_log_kappas[{i}][1]"),
            )?;
            out.push((p, lk));
        } else if let Some(o) = item.as_object() {
            check_allowed_keys(
                o,
                &["param", "theta", "log_kappa", "kappa"],
                format_args!("process_norm '{owner}'.sym_log_kappas[{i}]"),
            )?;
            let p = opt_string(o, "param")?
                .or_else(|| opt_string(o, "theta").ok().flatten())
                .ok_or_else(|| {
                    format!("process_norm '{owner}': sym_log_kappas[{i}] missing 'param'/'theta'")
                })?;
            let lk = if let Some(v) = o.get("log_kappa") {
                parse_finite_f64(
                    v,
                    format_args!("process_norm '{owner}'.sym_log_kappas[{i}].log_kappa"),
                )?
            } else if let Some(v) = o.get("kappa") {
                let k = parse_finite_f64(
                    v,
                    format_args!("process_norm '{owner}'.sym_log_kappas[{i}].kappa"),
                )?;
                if k <= 0.0 {
                    return Err(format!(
                        "process_norm '{owner}': kappa must be > 0 (got {k})"
                    ));
                }
                k.ln()
            } else {
                return Err(format!(
                    "process_norm '{owner}': sym_log_kappas[{i}] missing 'log_kappa' or 'kappa'"
                ));
            };
            out.push((p, lk));
        } else {
            return Err(format!(
                "process_norm '{owner}': invalid sym_log_kappas[{i}] entry"
            ));
        }
    }
    Ok(out)
}

pub(super) fn parse_asym_log_kappas(
    val: &JsonValue,
    owner: &str,
) -> Result<Vec<(String, f64, f64)>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("process_norm '{owner}': asym_log_kappas must be an array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        if let Some(triple) = item.as_array() {
            if triple.len() != 3 {
                return Err(format!(
                    "process_norm '{owner}': asym_log_kappas[{i}] must be [param, log_kappa_low, log_kappa_high]"
                ));
            }
            let p = triple[0]
                .as_str()
                .ok_or_else(|| {
                    format!("process_norm '{owner}': asym_log_kappas[{i}][0] must be string")
                })?
                .to_string();
            let lo = parse_finite_f64(
                &triple[1],
                format_args!("process_norm '{owner}'.asym_log_kappas[{i}][1]"),
            )?;
            let hi = parse_finite_f64(
                &triple[2],
                format_args!("process_norm '{owner}'.asym_log_kappas[{i}][2]"),
            )?;
            out.push((p, lo, hi));
        } else if let Some(o) = item.as_object() {
            check_allowed_keys(
                o,
                &[
                    "param",
                    "theta",
                    "log_kappa_low",
                    "log_kappa_high",
                    "kappa_low",
                    "kappa_high",
                ],
                format_args!("process_norm '{owner}'.asym_log_kappas[{i}]"),
            )?;
            let p = opt_string(o, "param")?
                .or_else(|| opt_string(o, "theta").ok().flatten())
                .ok_or_else(|| {
                    format!("process_norm '{owner}': asym_log_kappas[{i}] missing 'param'/'theta'")
                })?;
            let (lo, hi) = if let (Some(lv), Some(hv)) =
                (o.get("log_kappa_low"), o.get("log_kappa_high"))
            {
                (
                    parse_finite_f64(lv, format_args!("process_norm '{owner}'.log_kappa_low"))?,
                    parse_finite_f64(hv, format_args!("process_norm '{owner}'.log_kappa_high"))?,
                )
            } else if let (Some(lv), Some(hv)) = (o.get("kappa_low"), o.get("kappa_high")) {
                let kl = parse_finite_f64(lv, format_args!("process_norm '{owner}'.kappa_low"))?;
                let kh = parse_finite_f64(hv, format_args!("process_norm '{owner}'.kappa_high"))?;
                if kl <= 0.0 || kh <= 0.0 {
                    return Err(format!(
                        "process_norm '{owner}': kappa_low and kappa_high must be > 0"
                    ));
                }
                (kl.ln(), kh.ln())
            } else {
                return Err(format!(
                    "process_norm '{owner}': asym_log_kappas[{i}] missing log_kappa_low/high or kappa_low/high"
                ));
            };
            out.push((p, lo, hi));
        } else {
            return Err(format!(
                "process_norm '{owner}': invalid asym_log_kappas[{i}] entry"
            ));
        }
    }
    Ok(out)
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
    check_allowed_keys(
        obj,
        &pdf_kind.spec().toml_allowed_keys.iter().collect::<Vec<_>>(),
        format_args!("{} pdf '{name}'", pdf_kind.spec().toml_kind),
    )?;

    let pdf = parse_decl_pdf_by_kind(pdf_kind, &name, obj, graph)?;
    graph.pdfs.insert(name, pdf);
    Ok(())
}

#[deny(clippy::wildcard_enum_match_arm)]
fn parse_decl_pdf_by_kind(
    kind: PdfKind,
    name: &str,
    obj: &JsonMap<String, JsonValue>,
    graph: &mut RooWorkspaceGraph,
) -> Result<RooPdfDef, String> {
    match kind {
        PdfKind::Gaussian => Ok(RooPdfDef::Gaussian {
            x: req_arg_field(obj, &["x"], name, "x", graph)?,
            mean: req_arg_field(obj, &["mean", "mu"], name, "mean", graph)?,
            sigma: req_arg_field(obj, &["sigma"], name, "sigma", graph)?,
        }),
        PdfKind::BifurGauss => Ok(RooPdfDef::BifurGauss {
            x: req_arg_field(obj, &["x"], name, "x", graph)?,
            mean: req_arg_field(obj, &["mean", "mu"], name, "mean", graph)?,
            sigma_l: req_arg_field(
                obj,
                &["sigma_l", "sigma_L", "sigmaL", "sigma_down"],
                name,
                "sigma_l",
                graph,
            )?,
            sigma_r: req_arg_field(
                obj,
                &["sigma_r", "sigma_R", "sigmaR", "sigma_up"],
                name,
                "sigma_r",
                graph,
            )?,
        }),
        PdfKind::Poisson => {
            let no_rounding = match obj.get("no_rounding") {
                Some(v) => parse_bool(v, format_args!("poisson pdf '{name}'.no_rounding"))?,
                None => match obj.get("integer") {
                    Some(v) => !parse_bool(v, format_args!("poisson pdf '{name}'.integer"))?,
                    None => false,
                },
            };
            let protect_negative = match obj.get("protect_negative") {
                Some(v) => parse_bool(v, format_args!("poisson pdf '{name}'.protect_negative"))?,
                None => false,
            };
            Ok(RooPdfDef::Poisson {
                x: req_arg_field(obj, &["x", "k", "n"], name, "x", graph)?,
                mean: req_arg_field(obj, &["mean", "mu", "rate", "lambda"], name, "mean", graph)?,
                no_rounding,
                protect_negative,
            })
        }
        PdfKind::Gamma => Ok(RooPdfDef::Gamma {
            x: req_arg_field(obj, &["x"], name, "x", graph)?,
            gamma: req_arg_field(obj, &["gamma"], name, "gamma", graph)?,
            beta: req_arg_field(obj, &["beta"], name, "beta", graph)?,
            mu: req_arg_field(obj, &["mu", "mean"], name, "mu", graph)?,
        }),
        PdfKind::Uniform => {
            let observables = if let Some(v) = obj.get("observables") {
                parse_string_list(v, format_args!("uniform pdf '{name}'.observables"))?
            } else if let Some(v) = obj.get("x") {
                if let Some(s) = v.as_str() {
                    vec![s.to_string()]
                } else {
                    parse_string_list(v, format_args!("uniform pdf '{name}'.x"))?
                }
            } else if let Some(s) = opt_string(obj, "observable")? {
                vec![s]
            } else {
                return Err(format!(
                    "uniform pdf '{name}' missing 'observables' (or 'x')"
                ));
            };
            Ok(RooPdfDef::Uniform { observables })
        }
        PdfKind::CrystalBall => Ok(RooPdfDef::CrystalBall {
            x: req_arg_field(obj, &["x", "m"], name, "x", graph)?,
            mean: req_arg_field(obj, &["mean", "mu", "m0"], name, "mean", graph)?,
            sigma: req_arg_field(obj, &["sigma"], name, "sigma", graph)?,
            alpha: req_arg_field(obj, &["alpha"], name, "alpha", graph)?,
            n: req_arg_field(obj, &["n"], name, "n", graph)?,
        }),
        PdfKind::DoubleCrystalBall => {
            let sigma_r = match obj.get("sigma_r").or_else(|| obj.get("sigma_R")) {
                Some(v) if !v.is_null() => {
                    Some(resolve_real_ref(v, format_args!("{name}_sigma_r"), graph)?)
                }
                _ => None,
            };
            Ok(RooPdfDef::DoubleCrystalBall {
                x: req_arg_field(obj, &["x", "m"], name, "x", graph)?,
                mean: req_arg_field(obj, &["mean", "mu", "x0", "m0"], name, "mean", graph)?,
                sigma: req_arg_field(
                    obj,
                    &["sigma", "sigma_l", "sigma_L", "width"],
                    name,
                    "sigma",
                    graph,
                )?,
                sigma_r,
                alpha_l: req_arg_field(
                    obj,
                    &["alpha_l", "alpha_L", "alpha1"],
                    name,
                    "alpha_l",
                    graph,
                )?,
                n_l: req_arg_field(obj, &["n_l", "n_L", "n1"], name, "n_l", graph)?,
                alpha_r: req_arg_field(
                    obj,
                    &["alpha_r", "alpha_R", "alpha2"],
                    name,
                    "alpha_r",
                    graph,
                )?,
                n_r: req_arg_field(obj, &["n_r", "n_R", "n2"], name, "n_r", graph)?,
            })
        }
        PdfKind::Voigtian => Ok(RooPdfDef::Voigtian {
            x: req_arg_field(obj, &["x"], name, "x", graph)?,
            mean: req_arg_field(obj, &["mean", "mu"], name, "mean", graph)?,
            width: req_arg_field(obj, &["width", "gamma"], name, "width", graph)?,
            sigma: req_arg_field(obj, &["sigma"], name, "sigma", graph)?,
        }),
        PdfKind::BreitWigner => Ok(RooPdfDef::BreitWigner {
            x: req_arg_field(obj, &["x"], name, "x", graph)?,
            mean: req_arg_field(obj, &["mean", "mu"], name, "mean", graph)?,
            width: req_arg_field(obj, &["width", "gamma"], name, "width", graph)?,
        }),
        PdfKind::Landau => Ok(RooPdfDef::Landau {
            x: req_arg_field(obj, &["x"], name, "x", graph)?,
            mean: req_arg_field(obj, &["mean", "mu", "mpv"], name, "mean", graph)?,
            sigma: req_arg_field(obj, &["sigma"], name, "sigma", graph)?,
        }),
        PdfKind::Argus => {
            let p = match obj.get("p").or_else(|| obj.get("power")) {
                Some(v) => resolve_real_ref(v, format_args!("{name}_p"), graph)?,
                None => alloc_const_ref(0.5, format_args!("{name}_p"), graph),
            };
            Ok(RooPdfDef::Argus {
                x: req_arg_field(obj, &["x", "m", "mass"], name, "x", graph)?,
                m0: req_arg_field(obj, &["m0", "resonance"], name, "m0", graph)?,
                c: req_arg_field(obj, &["c", "slope"], name, "c", graph)?,
                p,
            })
        }
        PdfKind::Exponential => {
            let negate = match obj.get("negate") {
                Some(v) => parse_bool(v, format_args!("pdf '{name}'.negate"))?,
                None => false,
            };
            Ok(RooPdfDef::Exponential {
                x: req_arg_field(obj, &["x"], name, "x", graph)?,
                lambda: req_arg_field(obj, &["lambda", "c", "slope"], name, "lambda", graph)?,
                negate,
            })
        }
        PdfKind::SumExp => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let terms_val = obj
                .get("terms")
                .ok_or_else(|| format!("sum_exp pdf '{name}' missing 'terms'"))?;
            let terms = parse_sum_exp_terms(terms_val, name, graph)?;
            if terms.is_empty() {
                return Err(format!("sum_exp pdf '{name}': 'terms' cannot be empty"));
            }
            Ok(RooPdfDef::SumExp { x, terms })
        }
        PdfKind::PowerLaw => Ok(RooPdfDef::PowerLaw {
            x: req_arg_field(obj, &["x"], name, "x", graph)?,
            exponent: req_arg_field(obj, &["exponent", "c", "alpha"], name, "exponent", graph)?,
        }),
        PdfKind::Laurent => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let terms_val = obj
                .get("terms")
                .ok_or_else(|| format!("laurent pdf '{name}' missing 'terms'"))?;
            let terms = parse_laurent_terms(terms_val, name, graph)?;
            if terms.is_empty() {
                return Err(format!("laurent pdf '{name}': 'terms' cannot be empty"));
            }
            Ok(RooPdfDef::Laurent { x, terms })
        }
        PdfKind::Dijet => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let sqrt_s = req_f64_field(obj, "sqrt_s", format_args!("dijet pdf '{name}'"))?;
            if sqrt_s <= 0.0 {
                return Err(format!(
                    "dijet pdf '{name}': sqrt_s must be > 0 (got {sqrt_s})"
                ));
            }
            let params_val = obj
                .get("params")
                .or_else(|| obj.get("coeffs"))
                .ok_or_else(|| format!("dijet pdf '{name}' missing 'params'"))?;
            let params = resolve_real_ref_list(params_val, format_args!("{name}_p"), graph)?;
            if params.is_empty() {
                return Err(format!("dijet pdf '{name}': 'params' cannot be empty"));
            }
            Ok(RooPdfDef::Dijet { x, sqrt_s, params })
        }
        PdfKind::Bernstein => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let coeffs_val = obj
                .get("coeffs")
                .or_else(|| obj.get("coefficients"))
                .ok_or_else(|| format!("bernstein pdf '{name}' missing 'coeffs'"))?;
            let coeffs = resolve_real_ref_list(coeffs_val, format_args!("{name}_c"), graph)?;
            if coeffs.is_empty() {
                return Err(format!("bernstein pdf '{name}': 'coeffs' cannot be empty"));
            }
            let xmin = match obj.get("xmin") {
                Some(v) if !v.is_null() => {
                    Some(parse_finite_f64(v, format_args!("pdf '{name}'.xmin"))?)
                }
                _ => None,
            };
            let xmax = match obj.get("xmax") {
                Some(v) if !v.is_null() => {
                    Some(parse_finite_f64(v, format_args!("pdf '{name}'.xmax"))?)
                }
                _ => None,
            };
            let squared = match obj.get("squared") {
                Some(v) => parse_bool(v, format_args!("pdf '{name}'.squared"))?,
                None => false,
            };
            let implicit_c0 = match obj.get("implicit_c0") {
                Some(v) => parse_bool(v, format_args!("pdf '{name}'.implicit_c0"))?,
                None => false,
            };
            Ok(RooPdfDef::Bernstein {
                x,
                coeffs,
                xmin,
                xmax,
                squared,
                implicit_c0,
            })
        }
        PdfKind::Chebychev => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let coeffs_val = obj
                .get("coeffs")
                .or_else(|| obj.get("coefficients"))
                .ok_or_else(|| format!("chebychev pdf '{name}' missing 'coeffs'"))?;
            let coeffs = resolve_real_ref_list(coeffs_val, format_args!("{name}_c"), graph)?;
            Ok(RooPdfDef::Chebychev { x, coeffs })
        }
        PdfKind::Polynomial => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let coeffs_val = obj
                .get("coeffs")
                .or_else(|| obj.get("coefficients"))
                .ok_or_else(|| format!("polynomial pdf '{name}' missing 'coeffs'"))?;
            let coeffs = resolve_real_ref_list(coeffs_val, format_args!("{name}_c"), graph)?;
            let lowest_order = match obj.get("lowest_order") {
                Some(v) => parse_i32(v, format_args!("pdf '{name}'.lowest_order"))?,
                None => 1,
            };
            Ok(RooPdfDef::Polynomial {
                x,
                coeffs,
                lowest_order,
            })
        }
        PdfKind::GenericPdf => {
            let raw_expr = opt_string(obj, "formula")?
                .or_else(|| opt_string(obj, "expr").ok().flatten())
                .or_else(|| opt_string(obj, "expression").ok().flatten())
                .ok_or_else(|| format!("generic pdf '{name}' missing 'formula' / 'expr'"))?;
            let explicit_deps = match obj
                .get("dependents")
                .or_else(|| obj.get("args"))
                .or_else(|| obj.get("vars"))
            {
                Some(v) => Some(resolve_real_ref_list(v, format_args!("{name}_dep"), graph)?),
                None => None,
            };
            let (formula, dependents) = rewrite_named_formula(name, &raw_expr, explicit_deps)?;
            if let Some(obs_val) = obj.get("observables") {
                let obs =
                    parse_string_list(obs_val, format_args!("generic pdf '{name}'.observables"))?;
                for o in obs {
                    if !dependents.iter().any(|d| d == &o) {
                        return Err(format!(
                            "generic pdf '{name}': declared observable '{o}' does not appear in dependents ({dependents:?})"
                        ));
                    }
                }
            }
            Ok(RooPdfDef::GenericPdf {
                formula,
                dependents,
            })
        }
        PdfKind::HistPdf => {
            let observables = if let Some(v) = obj.get("observables") {
                parse_string_list(v, format_args!("hist pdf '{name}'.observables"))?
            } else if let Some(s) =
                opt_string(obj, "observable")?.or_else(|| opt_string(obj, "x").ok().flatten())
            {
                vec![s]
            } else {
                return Err(format!("hist pdf '{name}' missing 'observables' (or 'x')"));
            };
            let data_hist = opt_string(obj, "data_hist")?
                .or_else(|| opt_string(obj, "hist").ok().flatten())
                .or_else(|| opt_string(obj, "data").ok().flatten())
                .ok_or_else(|| format!("hist pdf '{name}' missing 'data_hist'"))?;
            let interpolation_order = match obj.get("interpolation_order") {
                Some(v) => parse_i32(v, format_args!("hist pdf '{name}'.interpolation_order"))?,
                None => 0,
            };
            Ok(RooPdfDef::HistPdf {
                observables,
                data_hist,
                interpolation_order,
            })
        }
        PdfKind::ParametricShapeBinPdf => {
            let inner =
                req_nonempty_string(obj, "pdf", format_args!("parametric_shape_bin '{name}'"))?;
            let observable = opt_string(obj, "observable")?
                .or_else(|| opt_string(obj, "x").ok().flatten())
                .ok_or_else(|| {
                    format!("parametric_shape_bin pdf '{name}' missing 'observable' (or 'x')")
                })?;
            let bin_edges = if let Some(v) = obj.get("bin_edges").or_else(|| obj.get("edges")) {
                let edges =
                    parse_f64_list(v, format_args!("parametric_shape_bin '{name}'.bin_edges"))?;
                validate_strictly_increasing(
                    &edges,
                    format_args!("parametric_shape_bin '{name}'.bin_edges"),
                )?;
                edges
            } else if let Some(var) = graph.variables.get(&observable) {
                var.bins
                    .as_ref()
                    .ok_or_else(|| {
                        format!(
                            "parametric_shape_bin '{name}': 'bin_edges' omitted and observable '{observable}' has no binning"
                        )
                    })?
                    .checked_edges()?
            } else {
                return Err(format!(
                    "parametric_shape_bin '{name}' missing 'bin_edges' (and unknown observable '{observable}')"
                ));
            };
            Ok(RooPdfDef::ParametricShapeBinPdf {
                pdf: inner,
                observable,
                bin_edges,
            })
        }
        PdfKind::AddPdf => {
            let pdfs_val = obj
                .get("pdfs")
                .or_else(|| obj.get("summands"))
                .ok_or_else(|| format!("add pdf '{name}' missing 'pdfs'"))?;
            let pdfs = parse_string_list(pdfs_val, format_args!("add pdf '{name}'.pdfs"))?;
            if pdfs.is_empty() {
                return Err(format!("add pdf '{name}': 'pdfs' cannot be empty"));
            }
            let used_yields_key = obj.contains_key("yields");
            let coeffs_val = obj
                .get("coeffs")
                .or_else(|| obj.get("coefficients"))
                .or_else(|| obj.get("yields"))
                .or_else(|| obj.get("fractions"));
            let coeffs = match coeffs_val {
                Some(v) => resolve_real_ref_list(v, format_args!("{name}_c"), graph)?,
                None => Vec::new(),
            };
            let recursive = match obj.get("recursive") {
                Some(v) => parse_bool(v, format_args!("add pdf '{name}'.recursive"))?,
                None => false,
            };
            let extended = match obj.get("extended") {
                Some(v) => parse_bool(v, format_args!("add pdf '{name}'.extended"))?,
                None => {
                    used_yields_key
                        || coeffs.is_empty()
                        || (!recursive && coeffs.len() == pdfs.len())
                }
            };
            let ref_coef_range_name =
                opt_string(obj, "ref_coef_range_name")?.filter(|s| !s.is_empty());
            Ok(RooPdfDef::AddPdf {
                pdfs,
                coeffs,
                recursive,
                extended,
                ref_coef_range_name,
            })
        }
        PdfKind::ExtendPdf => {
            let inner = req_nonempty_string(obj, "pdf", format_args!("extend pdf '{name}'"))?;
            let norm = req_arg_field(obj, &["norm", "yield", "n"], name, "norm", graph)?;
            let range_name = opt_string(obj, "range_name")?.filter(|s| !s.is_empty());
            Ok(RooPdfDef::ExtendPdf {
                pdf: inner,
                norm,
                range_name,
            })
        }
        PdfKind::ProdPdf => {
            let pdfs_val = obj
                .get("pdfs")
                .or_else(|| obj.get("factors"))
                .ok_or_else(|| format!("prod pdf '{name}' missing 'pdfs'"))?;
            let pdfs = parse_string_list(pdfs_val, format_args!("prod pdf '{name}'.pdfs"))?;
            if pdfs.is_empty() {
                return Err(format!("prod pdf '{name}': 'pdfs' cannot be empty"));
            }
            let conditional_obs = match obj
                .get("conditional_obs")
                .or_else(|| obj.get("conditional_observables"))
            {
                Some(v) => parse_conditional_obs(v, name)?,
                None => Vec::new(),
            };
            Ok(RooPdfDef::ProdPdf {
                pdfs,
                conditional_obs,
            })
        }
        PdfKind::Simultaneous => {
            let index_cat = opt_string(obj, "index_cat")?
                .or_else(|| opt_string(obj, "category").ok().flatten())
                .or_else(|| opt_string(obj, "cat").ok().flatten())
                .ok_or_else(|| format!("simultaneous pdf '{name}' missing 'index_cat'"))?;
            let ch_val = obj
                .get("channels")
                .or_else(|| obj.get("channel_pdfs"))
                .ok_or_else(|| format!("simultaneous pdf '{name}' missing 'channels'"))?;
            let channel_pdfs = parse_channel_pdfs(ch_val, name)?;
            Ok(RooPdfDef::Simultaneous {
                index_cat,
                channel_pdfs,
            })
        }
        PdfKind::MultiPdf => {
            let cat = opt_string(obj, "cat")?
                .or_else(|| opt_string(obj, "category").ok().flatten())
                .or_else(|| opt_string(obj, "index_cat").ok().flatten())
                .ok_or_else(|| format!("multi_pdf '{name}' missing 'cat' / 'category'"))?;
            let pdfs_val = obj
                .get("pdfs")
                .ok_or_else(|| format!("multi_pdf '{name}' missing 'pdfs'"))?;
            let pdfs = parse_string_list(pdfs_val, format_args!("multi_pdf '{name}'.pdfs"))?;
            if pdfs.is_empty() {
                return Err(format!("multi_pdf '{name}': 'pdfs' cannot be empty"));
            }
            let correction = match obj
                .get("correction")
                .or_else(|| obj.get("c_factor"))
                .or_else(|| obj.get("penalty"))
            {
                Some(v) => parse_finite_f64(v, format_args!("multi_pdf '{name}'.correction"))?,
                None => 0.5,
            };
            let per_pdf_corrections = match obj
                .get("per_pdf_corrections")
                .or_else(|| obj.get("corrections"))
                .or_else(|| obj.get("ndof"))
            {
                Some(v) => {
                    let vals =
                        parse_f64_list(v, format_args!("multi_pdf '{name}'.per_pdf_corrections"))?;
                    if !vals.is_empty() && vals.len() != pdfs.len() {
                        return Err(format!(
                            "multi_pdf '{name}': per_pdf_corrections length {} != pdfs length {}",
                            vals.len(),
                            pdfs.len()
                        ));
                    }
                    vals
                }
                None => Vec::new(),
            };
            push_unique(&mut graph.discrete_params, cat.clone());
            Ok(RooPdfDef::MultiPdf {
                cat,
                pdfs,
                correction,
                per_pdf_corrections,
            })
        }
        PdfKind::ParametricHist => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let pv = obj
                .get("pars")
                .ok_or_else(|| format!("parametric_hist pdf '{name}' missing 'pars'"))?;
            let pars = resolve_real_ref_list(pv, format_args!("{name}_par"), graph)?;
            let bin_edges = match obj.get("bin_edges").or_else(|| obj.get("edges")) {
                Some(v) => parse_f64_list(v, format_args!("parametric_hist '{name}'.bin_edges"))?,
                None => Vec::new(),
            };
            let morph_coeffs = match obj.get("morph_coeffs") {
                Some(v) => resolve_real_ref_list(v, format_args!("{name}_mc"), graph)?,
                None => Vec::new(),
            };
            let smooth_region = match obj.get("smooth_region") {
                Some(v) => {
                    parse_finite_f64(v, format_args!("parametric_hist '{name}'.smooth_region"))?
                }
                None => 1.0,
            };
            let ctx = format!("parametric_hist '{name}'");
            let morph_diffs = parse_nested_f64_list(obj, "morph_diffs", format_args!("{ctx}"))?;
            let morph_sums = parse_nested_f64_list(obj, "morph_sums", format_args!("{ctx}"))?;
            Ok(RooPdfDef::ParametricHist {
                x,
                pars,
                bin_edges,
                morph_coeffs,
                smooth_region,
                morph_diffs,
                morph_sums,
            })
        }
        PdfKind::RealSumPdf => {
            let fv = obj
                .get("funcs")
                .or_else(|| obj.get("samples"))
                .ok_or_else(|| format!("real_sum pdf '{name}' missing 'funcs'"))?;
            let funcs = parse_string_list(fv, format_args!("real_sum pdf '{name}'.funcs"))?;
            let coeffs = match obj.get("coeffs").or_else(|| obj.get("coefficients")) {
                Some(v) => resolve_real_ref_list(v, format_args!("{name}_c"), graph)?,
                None => Vec::new(),
            };
            let extended = match obj.get("extended") {
                Some(v) => parse_bool(v, format_args!("real_sum pdf '{name}'.extended"))?,
                None => false,
            };
            let do_floor = match obj.get("do_floor") {
                Some(v) => parse_bool(v, format_args!("real_sum pdf '{name}'.do_floor"))?,
                None => false,
            };
            Ok(RooPdfDef::RealSumPdf {
                funcs,
                coeffs,
                extended,
                do_floor,
            })
        }
        PdfKind::FftConv => {
            let x = req_arg_field(obj, &["x", "observable"], name, "x", graph)?;
            let pdf1 = opt_string(obj, "pdf1")?
                .or_else(|| opt_string(obj, "physics").ok().flatten())
                .ok_or_else(|| format!("fft_conv pdf '{name}' missing 'pdf1' (or 'physics')"))?;
            let pdf2 = opt_string(obj, "pdf2")?
                .or_else(|| opt_string(obj, "resolution").ok().flatten())
                .ok_or_else(|| format!("fft_conv pdf '{name}' missing 'pdf2' (or 'resolution')"))?;
            let buffer_fraction = match obj.get("buffer_fraction").or_else(|| obj.get("buf_frac")) {
                Some(v) => parse_finite_f64(v, format_args!("fft_conv '{name}'.buffer_fraction"))?,
                None => crate::pdfs::DEFAULT_BUFFER_FRACTION,
            };
            let buffer_strategy = match obj.get("buffer_strategy").or_else(|| obj.get("buf_strat"))
            {
                Some(v) => parse_i32(v, format_args!("fft_conv '{name}'.buffer_strategy"))?,
                None => 0,
            };
            let n_bins = match obj.get("n_bins").or_else(|| obj.get("bins")) {
                Some(v) if !v.is_null() => {
                    let raw = parse_i32(v, format_args!("fft_conv '{name}'.n_bins"))?;
                    let nb = usize::try_from(raw)
                        .map_err(|_| format!("fft_conv '{name}'.n_bins must be >= 0"))?;
                    Some(crate::pdfs::normalize_fft_bins(nb)?)
                }
                _ => None,
            };
            let shift1 = match obj.get("shift1") {
                Some(v) => parse_finite_f64(v, format_args!("fft_conv '{name}'.shift1"))?,
                None => 0.0,
            };
            let shift2 = match obj.get("shift2") {
                Some(v) => parse_finite_f64(v, format_args!("fft_conv '{name}'.shift2"))?,
                None => 0.0,
            };
            let cache_obs = match obj.get("cache_obs") {
                Some(v) => parse_string_list(v, format_args!("fft_conv '{name}'.cache_obs"))?,
                None => Vec::new(),
            };
            Ok(RooPdfDef::FftConv {
                x,
                pdf1,
                pdf2,
                buffer_fraction,
                buffer_strategy,
                n_bins,
                shift1,
                shift2,
                cache_obs,
            })
        }
        PdfKind::FastVerticalInterpHistPdf2D => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let y = req_arg_field(obj, &["y"], name, "y", graph)?;
            let coefs = match obj.get("coefs").or_else(|| obj.get("coeffs")) {
                Some(v) => resolve_real_ref_list(v, format_args!("{name}_c"), graph)?,
                None => Vec::new(),
            };
            let funcs = match obj.get("funcs").or_else(|| obj.get("pdfs")) {
                Some(v) => parse_string_list(
                    v,
                    format_args!("fast_vertical_interp_hist_2d '{name}'.funcs"),
                )?,
                None => Vec::new(),
            };
            let smooth_region = match obj.get("smooth_region") {
                Some(v) => parse_finite_f64(
                    v,
                    format_args!("fast_vertical_interp_hist_2d '{name}'.smooth_region"),
                )?,
                None => 1.0,
            };
            let smooth_algo = match obj.get("smooth_algo") {
                Some(v) => parse_i32(
                    v,
                    format_args!("fast_vertical_interp_hist_2d '{name}'.smooth_algo"),
                )?,
                None => 1,
            };
            let conditional = match obj.get("conditional") {
                Some(v) => parse_bool(
                    v,
                    format_args!("fast_vertical_interp_hist_2d '{name}'.conditional"),
                )?,
                None => false,
            };
            let inline_x_edges = match obj.get("x_edges") {
                Some(v) => parse_f64_list(
                    v,
                    format_args!("fast_vertical_interp_hist_2d '{name}'.x_edges"),
                )?,
                None => Vec::new(),
            };
            let inline_y_edges = match obj.get("y_edges") {
                Some(v) => parse_f64_list(
                    v,
                    format_args!("fast_vertical_interp_hist_2d '{name}'.y_edges"),
                )?,
                None => Vec::new(),
            };
            let inline_nominal = match obj.get("nominal") {
                Some(v) => parse_f64_list(
                    v,
                    format_args!("fast_vertical_interp_hist_2d '{name}'.nominal"),
                )?,
                None => Vec::new(),
            };
            let ctx = format!("fast_vertical_interp_hist_2d '{name}'");
            let inline_morph_diffs =
                parse_nested_f64_list(obj, "morph_diffs", format_args!("{ctx}"))?;
            let inline_morph_sums =
                parse_nested_f64_list(obj, "morph_sums", format_args!("{ctx}"))?;
            Ok(RooPdfDef::FastVerticalInterpHistPdf2D {
                x,
                y,
                coefs,
                funcs,
                smooth_region,
                smooth_algo,
                conditional,
                inline_x_edges,
                inline_y_edges,
                inline_nominal,
                inline_morph_diffs,
                inline_morph_sums,
            })
        }
        PdfKind::ModZ => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let a = req_arg_field(obj, &["a"], name, "a", graph)?;
            let opt_arg =
                |key: &str, graph: &mut RooWorkspaceGraph| -> Result<Option<String>, String> {
                    match obj.get(key) {
                        Some(v) if !v.is_null() => Ok(Some(resolve_real_ref(
                            v,
                            format_args!("{name}_{key}"),
                            graph,
                        )?)),
                        _ => Ok(None),
                    }
                };
            let b = opt_arg("b", graph)?;
            let c = opt_arg("c", graph)?;
            let m = opt_arg("m", graph)?;
            let w = opt_arg("w", graph)?;
            let bern_coeffs = match obj.get("bern_coeffs").or_else(|| obj.get("coefficients")) {
                Some(v) => resolve_real_ref_list(v, format_args!("{name}_bc"), graph)?,
                None => Vec::new(),
            };
            let xmin = match obj.get("xmin") {
                Some(v) if !v.is_null() => {
                    Some(parse_finite_f64(v, format_args!("mod_z '{name}'.xmin"))?)
                }
                _ => None,
            };
            let xmax = match obj.get("xmax") {
                Some(v) if !v.is_null() => {
                    Some(parse_finite_f64(v, format_args!("mod_z '{name}'.xmax"))?)
                }
                _ => None,
            };
            Ok(RooPdfDef::ModZ {
                x,
                a,
                b,
                c,
                m,
                w,
                bern_coeffs,
                xmin,
                xmax,
            })
        }
        PdfKind::SumTwoExp => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let a1 = req_arg_field(obj, &["a1"], name, "a1", graph)?;
            let a2 = req_arg_field(obj, &["a2"], name, "a2", graph)?;
            let f = req_arg_field(obj, &["f", "frac", "fraction"], name, "f", graph)?;
            let m = match obj.get("m") {
                Some(v) if !v.is_null() => {
                    Some(resolve_real_ref(v, format_args!("{name}_m"), graph)?)
                }
                _ => None,
            };
            let offset = match obj.get("offset") {
                Some(v) => parse_bool(v, format_args!("sum_two_exp '{name}'.offset"))?,
                None => true,
            };
            Ok(RooPdfDef::SumTwoExp {
                x,
                a1,
                a2,
                f,
                m,
                offset,
            })
        }
        PdfKind::Lognormal => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let m0 = req_arg_field(obj, &["m0", "mu", "median"], name, "m0", graph)?;
            let k = req_arg_field(obj, &["k", "sigma"], name, "k", graph)?;
            let use_standard_parametrization = match obj
                .get("use_standard_parametrization")
                .or_else(|| obj.get("standard"))
            {
                Some(v) => parse_bool(
                    v,
                    format_args!("lognormal '{name}'.use_standard_parametrization"),
                )?,
                None => false,
            };
            Ok(RooPdfDef::Lognormal {
                x,
                m0,
                k,
                use_standard_parametrization,
            })
        }
        PdfKind::Novosibirsk => Ok(RooPdfDef::Novosibirsk {
            x: req_arg_field(obj, &["x"], name, "x", graph)?,
            peak: req_arg_field(obj, &["peak", "mean", "mu"], name, "peak", graph)?,
            width: req_arg_field(obj, &["width", "sigma"], name, "width", graph)?,
            tail: req_arg_field(obj, &["tail"], name, "tail", graph)?,
        }),
        PdfKind::Johnson => {
            let mass_threshold = match obj.get("mass_threshold") {
                Some(v) if !v.is_null() => Some(parse_finite_f64(
                    v,
                    format_args!("johnson '{name}'.mass_threshold"),
                )?),
                _ => None,
            };
            Ok(RooPdfDef::Johnson {
                x: req_arg_field(obj, &["x", "mass"], name, "x", graph)?,
                mu: req_arg_field(obj, &["mu"], name, "mu", graph)?,
                lambda: req_arg_field(obj, &["lambda"], name, "lambda", graph)?,
                gamma: req_arg_field(obj, &["gamma"], name, "gamma", graph)?,
                delta: req_arg_field(obj, &["delta"], name, "delta", graph)?,
                mass_threshold,
            })
        }
        PdfKind::ExpPdf => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let a1 = req_arg_field(obj, &["a1", "lambda", "c"], name, "a1", graph)?;
            let m = match obj.get("m") {
                Some(v) if !v.is_null() => {
                    Some(resolve_real_ref(v, format_args!("{name}_m"), graph)?)
                }
                _ => None,
            };
            let offset = match obj.get("offset") {
                Some(v) => parse_bool(v, format_args!("exp_pdf '{name}'.offset"))?,
                None => false,
            };
            Ok(RooPdfDef::ExpPdf { x, a1, m, offset })
        }
        PdfKind::PowerLawPdf => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let exponent = req_arg_field(
                obj,
                &["exponent", "a1", "c", "alpha"],
                name,
                "exponent",
                graph,
            )?;
            let m = match obj.get("m") {
                Some(v) if !v.is_null() => {
                    Some(resolve_real_ref(v, format_args!("{name}_m"), graph)?)
                }
                _ => None,
            };
            let offset = match obj.get("offset") {
                Some(v) => parse_bool(v, format_args!("power_law_pdf '{name}'.offset"))?,
                None => false,
            };
            Ok(RooPdfDef::PowerLawPdf {
                x,
                exponent,
                m,
                offset,
            })
        }
        PdfKind::FastVerticalInterpHistPdf => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let ctx = format!("fast_vertical_interp_hist '{name}'");
            let coefs = match obj.get("coefs").or_else(|| obj.get("coeffs")) {
                Some(v) => resolve_real_ref_list(v, format_args!("{name}_c"), graph)?,
                None => Vec::new(),
            };
            let funcs = match obj.get("funcs").or_else(|| obj.get("pdfs")) {
                Some(v) => parse_string_list(v, format_args!("{ctx}.funcs"))?,
                None => Vec::new(),
            };
            let smooth_region = match obj.get("smooth_region") {
                Some(v) => parse_finite_f64(v, format_args!("{ctx}.smooth_region"))?,
                None => 1.0,
            };
            let smooth_algo = match obj.get("smooth_algo") {
                Some(v) => parse_i32(v, format_args!("{ctx}.smooth_algo"))?,
                None => 1,
            };
            let inline_edges = match obj.get("edges").or_else(|| obj.get("bin_edges")) {
                Some(v) => parse_f64_list(v, format_args!("{ctx}.edges"))?,
                None => Vec::new(),
            };
            let inline_nominal = match obj.get("nominal") {
                Some(v) => parse_f64_list(v, format_args!("{ctx}.nominal"))?,
                None => Vec::new(),
            };
            let inline_morph_diffs =
                parse_nested_f64_list(obj, "morph_diffs", format_args!("{ctx}"))?;
            let inline_morph_sums =
                parse_nested_f64_list(obj, "morph_sums", format_args!("{ctx}"))?;
            Ok(RooPdfDef::FastVerticalInterpHistPdf {
                x,
                coefs,
                funcs,
                smooth_region,
                smooth_algo,
                inline_edges,
                inline_nominal,
                inline_morph_diffs,
                inline_morph_sums,
            })
        }
        PdfKind::VerticalInterpPdf => {
            let ctx = format!("vertical_interp '{name}'");
            let fv = obj
                .get("funcs")
                .or_else(|| obj.get("pdfs"))
                .ok_or_else(|| format!("{ctx} missing 'funcs'"))?;
            let funcs = parse_string_list(fv, format_args!("{ctx}.funcs"))?;
            let coefs = match obj.get("coefs").or_else(|| obj.get("coeffs")) {
                Some(v) => resolve_real_ref_list(v, format_args!("{name}_c"), graph)?,
                None => Vec::new(),
            };
            let quadratic_region = match obj
                .get("quadratic_region")
                .or_else(|| obj.get("smooth_region"))
            {
                Some(v) => parse_finite_f64(v, format_args!("{ctx}.quadratic_region"))?,
                None => 1.0,
            };
            let quadratic_algo = match obj.get("quadratic_algo").or_else(|| obj.get("smooth_algo"))
            {
                Some(v) => parse_i32(v, format_args!("{ctx}.quadratic_algo"))?,
                None => 0,
            };
            let pdf_floor = match obj.get("pdf_floor") {
                Some(v) => parse_finite_f64(v, format_args!("{ctx}.pdf_floor"))?,
                None => 1e-10,
            };
            let integral_floor = match obj.get("integral_floor") {
                Some(v) => parse_finite_f64(v, format_args!("{ctx}.integral_floor"))?,
                None => 1e-10,
            };
            Ok(RooPdfDef::VerticalInterpPdf {
                funcs,
                coefs,
                quadratic_region,
                quadratic_algo,
                pdf_floor,
                integral_floor,
            })
        }
        PdfKind::MultiVarGaussian => {
            let ctx = format!("multivar_gaussian '{name}'");
            let xv = obj
                .get("x")
                .or_else(|| obj.get("vars"))
                .ok_or_else(|| format!("{ctx} missing 'x'"))?;
            let x = resolve_real_ref_list(xv, format_args!("{name}_x"), graph)?;
            let mv = obj
                .get("mu")
                .or_else(|| obj.get("mean"))
                .or_else(|| obj.get("means"))
                .ok_or_else(|| format!("{ctx} missing 'mu'"))?;
            let mu = resolve_real_ref_list(mv, format_args!("{name}_mu"), graph)?;
            let cov = match obj.get("cov").or_else(|| obj.get("covariance")) {
                Some(v) => parse_matrix_f64(v, format_args!("{ctx}.cov"))?,
                None => Vec::new(),
            };
            let precision = match obj.get("precision").or_else(|| obj.get("inv_cov")) {
                Some(v) => parse_matrix_f64(v, format_args!("{ctx}.precision"))?,
                None => Vec::new(),
            };
            Ok(RooPdfDef::MultiVarGaussian {
                x,
                mu,
                cov,
                precision,
            })
        }
        PdfKind::Unsupported => {
            let class_name =
                req_nonempty_string(obj, "class_name", format_args!("unsupported pdf '{name}'"))?;
            let servers = match obj.get("servers") {
                Some(v) => parse_string_list(v, format_args!("unsupported pdf '{name}'.servers"))?,
                None => Vec::new(),
            };
            Ok(RooPdfDef::Unsupported {
                class_name,
                servers,
            })
        }
    }
}

// =============================================================================
// Schema-Driven Declarative TOML Export (`#[deny(clippy::wildcard_enum_match_arm)]`)
// =============================================================================

#[deny(clippy::wildcard_enum_match_arm)]
fn export_decl_func(
    name: &str,
    fdef: &RooFuncDef,
) -> Result<toml::map::Map<String, toml::Value>, String> {
    let mut o = toml::map::Map::new();
    o.insert("name".to_string(), toml::Value::String(name.to_string()));
    o.insert(
        "kind".to_string(),
        toml::Value::String(FuncKind::of_def(fdef).spec().toml_kind.to_string()),
    );
    match fdef {
        RooFuncDef::Const(v) => {
            o.insert("value".to_string(), toml_f64(*v)?);
        }
        RooFuncDef::Formula {
            expression,
            dependents,
        } => {
            o.insert(
                "expression".to_string(),
                toml::Value::String(expression.clone()),
            );
            o.insert("dependents".to_string(), toml_string_vec(dependents));
        }
        RooFuncDef::Product(factors) => {
            o.insert("factors".to_string(), toml_string_vec(factors));
        }
        RooFuncDef::Addition(terms) => {
            o.insert("terms".to_string(), toml_string_vec(terms));
        }
        RooFuncDef::LinearVar { var, slope, offset } => {
            o.insert("var".to_string(), toml::Value::String(var.clone()));
            o.insert("slope".to_string(), toml::Value::String(slope.clone()));
            o.insert("offset".to_string(), toml::Value::String(offset.clone()));
        }
        RooFuncDef::RecursiveFraction(items) => {
            o.insert("coeffs".to_string(), toml_string_vec(items));
        }
        RooFuncDef::ProcessNormalization {
            nominal,
            sym_log_kappas,
            asym_log_kappas,
            other_factors,
        } => {
            o.insert("nominal".to_string(), toml_f64(*nominal)?);
            let mut syms = Vec::with_capacity(sym_log_kappas.len());
            for (p, lk) in sym_log_kappas {
                syms.push(toml::Value::Array(vec![
                    toml::Value::String(p.clone()),
                    toml_f64(*lk)?,
                ]));
            }
            if !syms.is_empty() {
                o.insert("sym_log_kappas".to_string(), toml::Value::Array(syms));
            }
            let mut asyms = Vec::with_capacity(asym_log_kappas.len());
            for (p, lo, hi) in asym_log_kappas {
                asyms.push(toml::Value::Array(vec![
                    toml::Value::String(p.clone()),
                    toml_f64(*lo)?,
                    toml_f64(*hi)?,
                ]));
            }
            if !asyms.is_empty() {
                o.insert("asym_log_kappas".to_string(), toml::Value::Array(asyms));
            }
            if !other_factors.is_empty() {
                o.insert("other_factors".to_string(), toml_string_vec(other_factors));
            }
        }
        RooFuncDef::AsymPow {
            kappa_low,
            kappa_high,
            theta,
        } => {
            o.insert(
                "kappa_low".to_string(),
                toml::Value::String(kappa_low.clone()),
            );
            o.insert(
                "kappa_high".to_string(),
                toml::Value::String(kappa_high.clone()),
            );
            o.insert("theta".to_string(), toml::Value::String(theta.clone()));
        }
        RooFuncDef::Spline1D {
            x,
            xs,
            ys,
            interp_type,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("xs".to_string(), toml_f64_vec(xs)?);
            o.insert("ys".to_string(), toml_f64_vec(ys)?);
            if !interp_type.is_empty() {
                o.insert(
                    "interp_type".to_string(),
                    toml::Value::String(interp_type.clone()),
                );
            }
        }
        RooFuncDef::HistFunc {
            observables,
            data_hist,
            interpolation_order,
            cdf_boundaries,
        } => {
            o.insert("observables".to_string(), toml_string_vec(observables));
            o.insert(
                "data_hist".to_string(),
                toml::Value::String(data_hist.clone()),
            );
            o.insert(
                "interpolation_order".to_string(),
                toml::Value::Integer(*interpolation_order as i64),
            );
            o.insert(
                "cdf_boundaries".to_string(),
                toml::Value::Boolean(*cdf_boundaries),
            );
        }
        RooFuncDef::CmsHistFunc {
            x,
            bin_edges,
            bin_widths,
            nominal,
            bin_errors,
            vmorphs,
            vmorph_templates,
            vtype,
            vsmooth_par,
            divide_by_width,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("bin_edges".to_string(), toml_f64_vec(bin_edges)?);
            o.insert("bin_widths".to_string(), toml_f64_vec(bin_widths)?);
            o.insert("nominal".to_string(), toml_f64_vec(nominal)?);
            o.insert("bin_errors".to_string(), toml_f64_vec(bin_errors)?);
            o.insert("vmorphs".to_string(), toml_string_vec(vmorphs));
            if !vmorph_templates.is_empty() {
                let mut pairs = Vec::with_capacity(vmorph_templates.len());
                for (down, up) in vmorph_templates {
                    pairs.push(toml::Value::Array(vec![
                        toml_f64_vec(down)?,
                        toml_f64_vec(up)?,
                    ]));
                }
                o.insert("vmorph_templates".to_string(), toml::Value::Array(pairs));
            }
            o.insert("vtype".to_string(), toml::Value::Integer(*vtype as i64));
            o.insert("vsmooth_par".to_string(), toml_f64(*vsmooth_par)?);
            o.insert(
                "divide_by_width".to_string(),
                toml::Value::Boolean(*divide_by_width),
            );
        }
        RooFuncDef::CmsHistFuncWrapper { x, func, err, idx } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("func".to_string(), toml::Value::String(func.clone()));
            o.insert("err".to_string(), toml::Value::String(err.clone()));
            o.insert("idx".to_string(), toml::Value::Integer(*idx as i64));
        }
        RooFuncDef::CmsHistErrorPropagator {
            x,
            funcs,
            coeffs,
            binpars,
            bintypes,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("funcs".to_string(), toml_string_vec(funcs));
            o.insert("coeffs".to_string(), toml_string_vec(coeffs));
            o.insert("binpars".to_string(), toml_string_vec(binpars));
            let bt = bintypes
                .iter()
                .map(|row| {
                    toml::Value::Array(
                        row.iter()
                            .map(|&u| toml::Value::Integer(u as i64))
                            .collect(),
                    )
                })
                .collect();
            o.insert("bintypes".to_string(), toml::Value::Array(bt));
        }
        RooFuncDef::CmsHistSum {
            x,
            bin_edges,
            bin_widths,
            morphpars,
            coeffpars,
            binpars,
            n_procs,
            n_morphs,
            storage,
            process_fields,
            vmorph_fields,
            bin_errors,
            vtype,
            vsmooth_par,
            bintypes,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("bin_edges".to_string(), toml_f64_vec(bin_edges)?);
            o.insert("bin_widths".to_string(), toml_f64_vec(bin_widths)?);
            o.insert("morphpars".to_string(), toml_string_vec(morphpars));
            o.insert("coeffpars".to_string(), toml_string_vec(coeffpars));
            o.insert("binpars".to_string(), toml_string_vec(binpars));
            o.insert("n_procs".to_string(), toml::Value::Integer(*n_procs as i64));
            o.insert(
                "n_morphs".to_string(),
                toml::Value::Integer(*n_morphs as i64),
            );
            let mut st_arr = Vec::with_capacity(storage.len());
            for row in storage {
                st_arr.push(toml_f64_vec(row)?);
            }
            o.insert("storage".to_string(), toml::Value::Array(st_arr));
            o.insert(
                "process_fields".to_string(),
                toml::Value::Array(
                    process_fields
                        .iter()
                        .map(|&v| toml::Value::Integer(v as i64))
                        .collect(),
                ),
            );
            o.insert(
                "vmorph_fields".to_string(),
                toml::Value::Array(
                    vmorph_fields
                        .iter()
                        .map(|&v| toml::Value::Integer(v as i64))
                        .collect(),
                ),
            );
            if !bin_errors.is_empty() {
                let mut be_arr = Vec::with_capacity(bin_errors.len());
                for row in bin_errors {
                    be_arr.push(toml_f64_vec(row)?);
                }
                o.insert("bin_errors".to_string(), toml::Value::Array(be_arr));
            }
            o.insert(
                "vtype".to_string(),
                toml::Value::Array(
                    vtype
                        .iter()
                        .map(|&v| toml::Value::Integer(v as i64))
                        .collect(),
                ),
            );
            o.insert("vsmooth_par".to_string(), toml_f64_vec(vsmooth_par)?);
            if !bintypes.is_empty() {
                let bt = bintypes
                    .iter()
                    .map(|row| {
                        toml::Value::Array(
                            row.iter()
                                .map(|&u| toml::Value::Integer(u as i64))
                                .collect(),
                        )
                    })
                    .collect();
                o.insert("bintypes".to_string(), toml::Value::Array(bt));
            }
        }
        RooFuncDef::CmsHistHorizontalMorph {
            x,
            bin_edges,
            bin_widths,
            bin_errors,
            hmorph,
            hpoints,
            templates,
            vmorphs,
            vmorph_templates,
            htype,
            mtype,
            vtype,
            vsmooth_par,
            divide_by_width,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("bin_edges".to_string(), toml_f64_vec(bin_edges)?);
            o.insert("bin_widths".to_string(), toml_f64_vec(bin_widths)?);
            o.insert("bin_errors".to_string(), toml_f64_vec(bin_errors)?);
            o.insert("hmorph".to_string(), toml::Value::String(hmorph.clone()));
            o.insert("hpoints".to_string(), toml_f64_vec(hpoints)?);
            let mut t_arr = Vec::with_capacity(templates.len());
            for row in templates {
                t_arr.push(toml_f64_vec(row)?);
            }
            o.insert("templates".to_string(), toml::Value::Array(t_arr));
            if !vmorphs.is_empty() {
                o.insert("vmorphs".to_string(), toml_string_vec(vmorphs));
            }
            if !vmorph_templates.is_empty() {
                let mut hps = Vec::with_capacity(vmorph_templates.len());
                for hp in vmorph_templates {
                    let mut pairs = Vec::with_capacity(hp.len());
                    for (dn, up) in hp {
                        pairs.push(toml::Value::Array(vec![
                            toml_f64_vec(dn)?,
                            toml_f64_vec(up)?,
                        ]));
                    }
                    hps.push(toml::Value::Array(pairs));
                }
                o.insert("vmorph_templates".to_string(), toml::Value::Array(hps));
            }
            o.insert("htype".to_string(), toml::Value::Integer(*htype as i64));
            o.insert("mtype".to_string(), toml::Value::Integer(*mtype as i64));
            o.insert("vtype".to_string(), toml::Value::Integer(*vtype as i64));
            o.insert("vsmooth_par".to_string(), toml_f64(*vsmooth_par)?);
            o.insert(
                "divide_by_width".to_string(),
                toml::Value::Boolean(*divide_by_width),
            );
        }
        RooFuncDef::Unsupported {
            class_name,
            servers,
        } => {
            o.insert(
                "class_name".to_string(),
                toml::Value::String(class_name.clone()),
            );
            o.insert("servers".to_string(), toml_string_vec(servers));
        }
    }
    Ok(o)
}

#[deny(clippy::wildcard_enum_match_arm)]
fn export_decl_pdf(
    name: &str,
    pdef: &RooPdfDef,
) -> Result<toml::map::Map<String, toml::Value>, String> {
    let mut o = toml::map::Map::new();
    o.insert("name".to_string(), toml::Value::String(name.to_string()));
    o.insert(
        "kind".to_string(),
        toml::Value::String(PdfKind::of_def(pdef).spec().toml_kind.to_string()),
    );
    match pdef {
        RooPdfDef::Gaussian { x, mean, sigma } | RooPdfDef::Landau { x, mean, sigma } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("mean".to_string(), toml::Value::String(mean.clone()));
            o.insert("sigma".to_string(), toml::Value::String(sigma.clone()));
        }
        RooPdfDef::CrystalBall {
            x,
            mean,
            sigma,
            alpha,
            n,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("mean".to_string(), toml::Value::String(mean.clone()));
            o.insert("sigma".to_string(), toml::Value::String(sigma.clone()));
            o.insert("alpha".to_string(), toml::Value::String(alpha.clone()));
            o.insert("n".to_string(), toml::Value::String(n.clone()));
        }
        RooPdfDef::DoubleCrystalBall {
            x,
            mean,
            sigma,
            sigma_r,
            alpha_l,
            n_l,
            alpha_r,
            n_r,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("mean".to_string(), toml::Value::String(mean.clone()));
            o.insert("sigma".to_string(), toml::Value::String(sigma.clone()));
            if let Some(sr) = sigma_r {
                o.insert("sigma_r".to_string(), toml::Value::String(sr.clone()));
            }
            o.insert("alpha_l".to_string(), toml::Value::String(alpha_l.clone()));
            o.insert("n_l".to_string(), toml::Value::String(n_l.clone()));
            o.insert("alpha_r".to_string(), toml::Value::String(alpha_r.clone()));
            o.insert("n_r".to_string(), toml::Value::String(n_r.clone()));
        }
        RooPdfDef::Voigtian {
            x,
            mean,
            width,
            sigma,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("mean".to_string(), toml::Value::String(mean.clone()));
            o.insert("width".to_string(), toml::Value::String(width.clone()));
            o.insert("sigma".to_string(), toml::Value::String(sigma.clone()));
        }
        RooPdfDef::BreitWigner { x, mean, width } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("mean".to_string(), toml::Value::String(mean.clone()));
            o.insert("width".to_string(), toml::Value::String(width.clone()));
        }
        RooPdfDef::Argus { x, m0, c, p } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("m0".to_string(), toml::Value::String(m0.clone()));
            o.insert("c".to_string(), toml::Value::String(c.clone()));
            o.insert("p".to_string(), toml::Value::String(p.clone()));
        }
        RooPdfDef::Exponential { x, lambda, negate } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("lambda".to_string(), toml::Value::String(lambda.clone()));
            if *negate {
                o.insert("negate".to_string(), toml::Value::Boolean(true));
            }
        }
        RooPdfDef::SumExp { x, terms } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            let arr: Vec<toml::Value> = terms
                .iter()
                .map(|(c, l)| {
                    toml::Value::Array(vec![
                        toml::Value::String(c.clone()),
                        toml::Value::String(l.clone()),
                    ])
                })
                .collect();
            o.insert("terms".to_string(), toml::Value::Array(arr));
        }
        RooPdfDef::PowerLaw { x, exponent } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert(
                "exponent".to_string(),
                toml::Value::String(exponent.clone()),
            );
        }
        RooPdfDef::Laurent { x, terms } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            let mut arr = Vec::with_capacity(terms.len());
            for (c, p) in terms {
                arr.push(toml::Value::Array(vec![
                    toml::Value::String(c.clone()),
                    toml_f64(*p)?,
                ]));
            }
            o.insert("terms".to_string(), toml::Value::Array(arr));
        }
        RooPdfDef::Dijet { x, sqrt_s, params } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("sqrt_s".to_string(), toml_f64(*sqrt_s)?);
            o.insert("params".to_string(), toml_string_vec(params));
        }
        RooPdfDef::Bernstein {
            x,
            coeffs,
            xmin,
            xmax,
            squared,
            implicit_c0,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("coeffs".to_string(), toml_string_vec(coeffs));
            if let Some(lo) = xmin {
                o.insert("xmin".to_string(), toml_f64(*lo)?);
            }
            if let Some(hi) = xmax {
                o.insert("xmax".to_string(), toml_f64(*hi)?);
            }
            if *squared {
                o.insert("squared".to_string(), toml::Value::Boolean(true));
            }
            if *implicit_c0 {
                o.insert("implicit_c0".to_string(), toml::Value::Boolean(true));
            }
        }
        RooPdfDef::Chebychev { x, coeffs } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("coeffs".to_string(), toml_string_vec(coeffs));
        }
        RooPdfDef::Polynomial {
            x,
            coeffs,
            lowest_order,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("coeffs".to_string(), toml_string_vec(coeffs));
            o.insert(
                "lowest_order".to_string(),
                toml::Value::Integer(*lowest_order as i64),
            );
        }
        RooPdfDef::GenericPdf {
            formula,
            dependents,
        } => {
            o.insert("formula".to_string(), toml::Value::String(formula.clone()));
            o.insert("dependents".to_string(), toml_string_vec(dependents));
        }
        RooPdfDef::HistPdf {
            observables,
            data_hist,
            interpolation_order,
        } => {
            o.insert("observables".to_string(), toml_string_vec(observables));
            o.insert(
                "data_hist".to_string(),
                toml::Value::String(data_hist.clone()),
            );
            o.insert(
                "interpolation_order".to_string(),
                toml::Value::Integer(*interpolation_order as i64),
            );
        }
        RooPdfDef::ParametricShapeBinPdf {
            pdf,
            observable,
            bin_edges,
        } => {
            o.insert("pdf".to_string(), toml::Value::String(pdf.clone()));
            o.insert(
                "observable".to_string(),
                toml::Value::String(observable.clone()),
            );
            o.insert("bin_edges".to_string(), toml_f64_vec(bin_edges)?);
        }
        RooPdfDef::AddPdf {
            pdfs,
            coeffs,
            recursive,
            extended,
            ref_coef_range_name,
        } => {
            o.insert("pdfs".to_string(), toml_string_vec(pdfs));
            o.insert("coeffs".to_string(), toml_string_vec(coeffs));
            o.insert("recursive".to_string(), toml::Value::Boolean(*recursive));
            o.insert("extended".to_string(), toml::Value::Boolean(*extended));
            if let Some(rn) = ref_coef_range_name {
                o.insert(
                    "ref_coef_range_name".to_string(),
                    toml::Value::String(rn.clone()),
                );
            }
        }
        RooPdfDef::ExtendPdf {
            pdf,
            norm,
            range_name,
        } => {
            o.insert("pdf".to_string(), toml::Value::String(pdf.clone()));
            o.insert("norm".to_string(), toml::Value::String(norm.clone()));
            if let Some(rn) = range_name {
                o.insert("range_name".to_string(), toml::Value::String(rn.clone()));
            }
        }
        RooPdfDef::ProdPdf {
            pdfs,
            conditional_obs,
        } => {
            o.insert("pdfs".to_string(), toml_string_vec(pdfs));
            if !conditional_obs.is_empty() {
                let mut cmap = toml::map::Map::new();
                for (p, obs) in conditional_obs {
                    cmap.insert(p.clone(), toml_string_vec(obs));
                }
                o.insert("conditional_obs".to_string(), toml::Value::Table(cmap));
            }
        }
        RooPdfDef::Simultaneous {
            index_cat,
            channel_pdfs,
        } => {
            o.insert(
                "index_cat".to_string(),
                toml::Value::String(index_cat.clone()),
            );
            let mut ch_map = toml::map::Map::new();
            for (lbl, p) in channel_pdfs {
                ch_map.insert(lbl.clone(), toml::Value::String(p.clone()));
            }
            o.insert("channels".to_string(), toml::Value::Table(ch_map));
        }
        RooPdfDef::MultiPdf {
            cat,
            pdfs,
            correction,
            per_pdf_corrections,
        } => {
            o.insert("cat".to_string(), toml::Value::String(cat.clone()));
            o.insert("pdfs".to_string(), toml_string_vec(pdfs));
            o.insert("correction".to_string(), toml_f64(*correction)?);
            if !per_pdf_corrections.is_empty() {
                o.insert(
                    "per_pdf_corrections".to_string(),
                    toml_f64_vec(per_pdf_corrections)?,
                );
            }
        }
        RooPdfDef::BifurGauss {
            x,
            mean,
            sigma_l,
            sigma_r,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("mean".to_string(), toml::Value::String(mean.clone()));
            o.insert("sigma_l".to_string(), toml::Value::String(sigma_l.clone()));
            o.insert("sigma_r".to_string(), toml::Value::String(sigma_r.clone()));
        }
        RooPdfDef::Uniform { observables } => {
            o.insert("observables".to_string(), toml_string_vec(observables));
        }
        RooPdfDef::Gamma { x, gamma, beta, mu } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("gamma".to_string(), toml::Value::String(gamma.clone()));
            o.insert("beta".to_string(), toml::Value::String(beta.clone()));
            o.insert("mu".to_string(), toml::Value::String(mu.clone()));
        }
        RooPdfDef::Poisson {
            x,
            mean,
            no_rounding,
            protect_negative,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("mean".to_string(), toml::Value::String(mean.clone()));
            o.insert(
                "no_rounding".to_string(),
                toml::Value::Boolean(*no_rounding),
            );
            o.insert(
                "protect_negative".to_string(),
                toml::Value::Boolean(*protect_negative),
            );
        }
        RooPdfDef::ParametricHist {
            x,
            pars,
            bin_edges,
            morph_coeffs,
            smooth_region,
            morph_diffs,
            morph_sums,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("pars".to_string(), toml_string_vec(pars));
            if !bin_edges.is_empty() {
                o.insert("bin_edges".to_string(), toml_f64_vec(bin_edges)?);
            }
            if !morph_coeffs.is_empty() {
                o.insert("morph_coeffs".to_string(), toml_string_vec(morph_coeffs));
                o.insert("smooth_region".to_string(), toml_f64(*smooth_region)?);
            }
            if !morph_diffs.is_empty() {
                let mut rows = Vec::with_capacity(morph_diffs.len());
                for r in morph_diffs {
                    rows.push(toml_f64_vec(r)?);
                }
                o.insert("morph_diffs".to_string(), toml::Value::Array(rows));
            }
            if !morph_sums.is_empty() {
                let mut rows = Vec::with_capacity(morph_sums.len());
                for r in morph_sums {
                    rows.push(toml_f64_vec(r)?);
                }
                o.insert("morph_sums".to_string(), toml::Value::Array(rows));
            }
        }
        RooPdfDef::RealSumPdf {
            funcs,
            coeffs,
            extended,
            do_floor,
        } => {
            o.insert("funcs".to_string(), toml_string_vec(funcs));
            o.insert("coeffs".to_string(), toml_string_vec(coeffs));
            o.insert("extended".to_string(), toml::Value::Boolean(*extended));
            o.insert("do_floor".to_string(), toml::Value::Boolean(*do_floor));
        }
        RooPdfDef::FftConv {
            x,
            pdf1,
            pdf2,
            buffer_fraction,
            buffer_strategy,
            n_bins,
            shift1,
            shift2,
            cache_obs,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("pdf1".to_string(), toml::Value::String(pdf1.clone()));
            o.insert("pdf2".to_string(), toml::Value::String(pdf2.clone()));
            o.insert("buffer_fraction".to_string(), toml_f64(*buffer_fraction)?);
            if *buffer_strategy != 0 {
                o.insert(
                    "buffer_strategy".to_string(),
                    toml::Value::Integer(*buffer_strategy as i64),
                );
            }
            if let Some(nb) = n_bins {
                o.insert("n_bins".to_string(), toml::Value::Integer(*nb as i64));
            }
            if *shift1 != 0.0 {
                o.insert("shift1".to_string(), toml_f64(*shift1)?);
            }
            if *shift2 != 0.0 {
                o.insert("shift2".to_string(), toml_f64(*shift2)?);
            }
            if !cache_obs.is_empty() {
                o.insert("cache_obs".to_string(), toml_string_vec(cache_obs));
            }
        }
        RooPdfDef::FastVerticalInterpHistPdf2D {
            x,
            y,
            coefs,
            funcs,
            smooth_region,
            smooth_algo,
            conditional,
            inline_x_edges,
            inline_y_edges,
            inline_nominal,
            inline_morph_diffs,
            inline_morph_sums,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("y".to_string(), toml::Value::String(y.clone()));
            o.insert("coefs".to_string(), toml_string_vec(coefs));
            if !funcs.is_empty() {
                o.insert("funcs".to_string(), toml_string_vec(funcs));
            }
            o.insert("smooth_region".to_string(), toml_f64(*smooth_region)?);
            o.insert(
                "smooth_algo".to_string(),
                toml::Value::Integer(*smooth_algo as i64),
            );
            o.insert(
                "conditional".to_string(),
                toml::Value::Boolean(*conditional),
            );
            if !inline_nominal.is_empty() {
                o.insert("x_edges".to_string(), toml_f64_vec(inline_x_edges)?);
                o.insert("y_edges".to_string(), toml_f64_vec(inline_y_edges)?);
                o.insert("nominal".to_string(), toml_f64_vec(inline_nominal)?);
                let mut diffs = Vec::with_capacity(inline_morph_diffs.len());
                for d in inline_morph_diffs {
                    diffs.push(toml_f64_vec(d)?);
                }
                let mut sums = Vec::with_capacity(inline_morph_sums.len());
                for s in inline_morph_sums {
                    sums.push(toml_f64_vec(s)?);
                }
                o.insert("morph_diffs".to_string(), toml::Value::Array(diffs));
                o.insert("morph_sums".to_string(), toml::Value::Array(sums));
            }
        }
        RooPdfDef::ModZ {
            x,
            a,
            b,
            c,
            m,
            w,
            bern_coeffs,
            xmin,
            xmax,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("a".to_string(), toml::Value::String(a.clone()));
            if let Some(bv) = b {
                o.insert("b".to_string(), toml::Value::String(bv.clone()));
            }
            if let Some(cv) = c {
                o.insert("c".to_string(), toml::Value::String(cv.clone()));
            }
            if let Some(mv) = m {
                o.insert("m".to_string(), toml::Value::String(mv.clone()));
            }
            if let Some(wv) = w {
                o.insert("w".to_string(), toml::Value::String(wv.clone()));
            }
            if !bern_coeffs.is_empty() {
                o.insert("bern_coeffs".to_string(), toml_string_vec(bern_coeffs));
            }
            if let Some(lo) = xmin {
                o.insert("xmin".to_string(), toml_f64(*lo)?);
            }
            if let Some(hi) = xmax {
                o.insert("xmax".to_string(), toml_f64(*hi)?);
            }
        }
        RooPdfDef::SumTwoExp {
            x,
            a1,
            a2,
            f,
            m,
            offset,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("a1".to_string(), toml::Value::String(a1.clone()));
            o.insert("a2".to_string(), toml::Value::String(a2.clone()));
            o.insert("f".to_string(), toml::Value::String(f.clone()));
            if let Some(mv) = m {
                o.insert("m".to_string(), toml::Value::String(mv.clone()));
            }
            o.insert("offset".to_string(), toml::Value::Boolean(*offset));
        }
        RooPdfDef::Lognormal {
            x,
            m0,
            k,
            use_standard_parametrization,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("m0".to_string(), toml::Value::String(m0.clone()));
            o.insert("k".to_string(), toml::Value::String(k.clone()));
            if *use_standard_parametrization {
                o.insert(
                    "use_standard_parametrization".to_string(),
                    toml::Value::Boolean(true),
                );
            }
        }
        RooPdfDef::Novosibirsk {
            x,
            peak,
            width,
            tail,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("peak".to_string(), toml::Value::String(peak.clone()));
            o.insert("width".to_string(), toml::Value::String(width.clone()));
            o.insert("tail".to_string(), toml::Value::String(tail.clone()));
        }
        RooPdfDef::Johnson {
            x,
            mu,
            lambda,
            gamma,
            delta,
            mass_threshold,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("mu".to_string(), toml::Value::String(mu.clone()));
            o.insert("lambda".to_string(), toml::Value::String(lambda.clone()));
            o.insert("gamma".to_string(), toml::Value::String(gamma.clone()));
            o.insert("delta".to_string(), toml::Value::String(delta.clone()));
            if let Some(thr) = mass_threshold {
                o.insert("mass_threshold".to_string(), toml_f64(*thr)?);
            }
        }
        RooPdfDef::ExpPdf { x, a1, m, offset } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("a1".to_string(), toml::Value::String(a1.clone()));
            if let Some(mv) = m {
                o.insert("m".to_string(), toml::Value::String(mv.clone()));
            }
            if *offset {
                o.insert("offset".to_string(), toml::Value::Boolean(true));
            }
        }
        RooPdfDef::PowerLawPdf {
            x,
            exponent,
            m,
            offset,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert(
                "exponent".to_string(),
                toml::Value::String(exponent.clone()),
            );
            if let Some(mv) = m {
                o.insert("m".to_string(), toml::Value::String(mv.clone()));
            }
            if *offset {
                o.insert("offset".to_string(), toml::Value::Boolean(true));
            }
        }
        RooPdfDef::FastVerticalInterpHistPdf {
            x,
            coefs,
            funcs,
            smooth_region,
            smooth_algo,
            inline_edges,
            inline_nominal,
            inline_morph_diffs,
            inline_morph_sums,
        } => {
            o.insert("x".to_string(), toml::Value::String(x.clone()));
            o.insert("coefs".to_string(), toml_string_vec(coefs));
            if !funcs.is_empty() {
                o.insert("funcs".to_string(), toml_string_vec(funcs));
            }
            o.insert("smooth_region".to_string(), toml_f64(*smooth_region)?);
            o.insert(
                "smooth_algo".to_string(),
                toml::Value::Integer(*smooth_algo as i64),
            );
            if !inline_nominal.is_empty() {
                o.insert("edges".to_string(), toml_f64_vec(inline_edges)?);
                o.insert("nominal".to_string(), toml_f64_vec(inline_nominal)?);
                let mut diffs = Vec::with_capacity(inline_morph_diffs.len());
                for d in inline_morph_diffs {
                    diffs.push(toml_f64_vec(d)?);
                }
                let mut sums = Vec::with_capacity(inline_morph_sums.len());
                for s in inline_morph_sums {
                    sums.push(toml_f64_vec(s)?);
                }
                o.insert("morph_diffs".to_string(), toml::Value::Array(diffs));
                o.insert("morph_sums".to_string(), toml::Value::Array(sums));
            }
        }
        RooPdfDef::VerticalInterpPdf {
            funcs,
            coefs,
            quadratic_region,
            quadratic_algo,
            pdf_floor,
            integral_floor,
        } => {
            o.insert("funcs".to_string(), toml_string_vec(funcs));
            o.insert("coefs".to_string(), toml_string_vec(coefs));
            o.insert("quadratic_region".to_string(), toml_f64(*quadratic_region)?);
            o.insert(
                "quadratic_algo".to_string(),
                toml::Value::Integer(*quadratic_algo as i64),
            );
            o.insert("pdf_floor".to_string(), toml_f64(*pdf_floor)?);
            o.insert("integral_floor".to_string(), toml_f64(*integral_floor)?);
        }
        RooPdfDef::MultiVarGaussian {
            x,
            mu,
            cov,
            precision,
        } => {
            o.insert("x".to_string(), toml_string_vec(x));
            o.insert("mu".to_string(), toml_string_vec(mu));
            if !cov.is_empty() {
                o.insert("cov".to_string(), toml_f64_vec(cov)?);
            }
            if !precision.is_empty() {
                o.insert("precision".to_string(), toml_f64_vec(precision)?);
            }
        }
        RooPdfDef::Unsupported {
            class_name,
            servers,
        } => {
            o.insert(
                "class_name".to_string(),
                toml::Value::String(class_name.clone()),
            );
            o.insert("servers".to_string(), toml_string_vec(servers));
        }
    }
    Ok(o)
}

fn toml_f64(v: f64) -> Result<toml::Value, String> {
    if v.is_finite() {
        Ok(toml::Value::Float(v))
    } else {
        Err(format!(
            "cannot encode non-finite float {v} in declarative TOML"
        ))
    }
}

fn toml_bound(v: f64) -> Result<toml::Value, String> {
    if v.is_finite() {
        Ok(toml::Value::Float(v))
    } else if v == f64::INFINITY {
        Ok(toml::Value::String("inf".to_string()))
    } else if v == f64::NEG_INFINITY {
        Ok(toml::Value::String("-inf".to_string()))
    } else {
        Err("cannot encode NaN bound in declarative TOML".to_string())
    }
}

fn toml_f64_vec(xs: &[f64]) -> Result<toml::Value, String> {
    let mut out = Vec::with_capacity(xs.len());
    for &x in xs {
        out.push(toml_f64(x)?);
    }
    Ok(toml::Value::Array(out))
}

fn toml_string_vec(xs: &[String]) -> toml::Value {
    toml::Value::Array(xs.iter().map(|s| toml::Value::String(s.clone())).collect())
}

// =============================================================================
// Shared Structured Sub-Field Parsers (Used by BOTH `toml_io` & `hs3_io`)
// =============================================================================

pub(super) fn parse_sum_exp_terms(
    val: &JsonValue,
    owner: &str,
    graph: &mut RooWorkspaceGraph,
) -> Result<Vec<(String, String)>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("sum_exp pdf '{owner}': 'terms' must be an array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        if let Some(pair) = item.as_array() {
            if pair.len() != 2 {
                return Err(format!(
                    "sum_exp pdf '{owner}': terms[{i}] must be [coeff, lambda]"
                ));
            }
            let c = resolve_real_ref(&pair[0], format_args!("{owner}_c{i}"), graph)?;
            let l = resolve_real_ref(&pair[1], format_args!("{owner}_l{i}"), graph)?;
            out.push((c, l));
        } else if let Some(o) = item.as_object() {
            check_allowed_keys(
                o,
                &["coeff", "c", "lambda", "slope"],
                format_args!("sum_exp pdf '{owner}'.terms[{i}]"),
            )?;
            let c_val = o.get("coeff").or_else(|| o.get("c")).ok_or_else(|| {
                format!("sum_exp pdf '{owner}': terms[{i}] missing 'coeff' / 'c'")
            })?;
            let l_val = o
                .get("lambda")
                .or_else(|| o.get("slope"))
                .ok_or_else(|| format!("sum_exp pdf '{owner}': terms[{i}] missing 'lambda'"))?;
            let c = resolve_real_ref(c_val, format_args!("{owner}_c{i}"), graph)?;
            let l = resolve_real_ref(l_val, format_args!("{owner}_l{i}"), graph)?;
            out.push((c, l));
        } else {
            return Err(format!("sum_exp pdf '{owner}': invalid terms[{i}] entry"));
        }
    }
    Ok(out)
}

pub(super) fn parse_laurent_terms(
    val: &JsonValue,
    owner: &str,
    graph: &mut RooWorkspaceGraph,
) -> Result<Vec<(String, f64)>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("laurent pdf '{owner}': 'terms' must be an array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        if let Some(pair) = item.as_array() {
            if pair.len() != 2 {
                return Err(format!(
                    "laurent pdf '{owner}': terms[{i}] must be [coeff, power]"
                ));
            }
            let c = resolve_real_ref(&pair[0], format_args!("{owner}_c{i}"), graph)?;
            let p = parse_finite_f64(&pair[1], format_args!("laurent '{owner}'.terms[{i}][1]"))?;
            out.push((c, p));
        } else if let Some(o) = item.as_object() {
            check_allowed_keys(
                o,
                &["coeff", "c", "power", "p"],
                format_args!("laurent pdf '{owner}'.terms[{i}]"),
            )?;
            let c_val = o.get("coeff").or_else(|| o.get("c")).ok_or_else(|| {
                format!("laurent pdf '{owner}': terms[{i}] missing 'coeff' / 'c'")
            })?;
            let p_val = o
                .get("power")
                .or_else(|| o.get("p"))
                .ok_or_else(|| format!("laurent pdf '{owner}': terms[{i}] missing 'power'"))?;
            let c = resolve_real_ref(c_val, format_args!("{owner}_c{i}"), graph)?;
            let p = parse_finite_f64(p_val, format_args!("laurent '{owner}'.terms[{i}].power"))?;
            out.push((c, p));
        } else {
            return Err(format!("laurent pdf '{owner}': invalid terms[{i}] entry"));
        }
    }
    Ok(out)
}

pub(super) fn parse_conditional_obs(
    val: &JsonValue,
    owner: &str,
) -> Result<Vec<(String, Vec<String>)>, String> {
    if let Some(map) = val.as_object() {
        let mut out = Vec::with_capacity(map.len());
        for (pdf_name, obs_v) in map {
            let obs = parse_string_list(
                obs_v,
                format_args!("prod pdf '{owner}'.conditional_obs.{pdf_name}"),
            )?;
            out.push((pdf_name.clone(), obs));
        }
        return Ok(out);
    }
    if let Some(arr) = val.as_array() {
        let mut out = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            if let Some(o) = item.as_object() {
                check_allowed_keys(
                    o,
                    &["pdf", "observables", "obs"],
                    format_args!("prod pdf '{owner}'.conditional_obs[{i}]"),
                )?;
                let pdf = req_nonempty_string(
                    o,
                    "pdf",
                    format_args!("prod pdf '{owner}'.conditional_obs[{i}]"),
                )?;
                let obs_v = o
                    .get("observables")
                    .or_else(|| o.get("obs"))
                    .ok_or_else(|| {
                        format!("prod pdf '{owner}'.conditional_obs[{i}] missing 'observables'")
                    })?;
                let obs = parse_string_list(
                    obs_v,
                    format_args!("prod pdf '{owner}'.conditional_obs[{i}].observables"),
                )?;
                out.push((pdf, obs));
            } else if let Some(pair) = item.as_array() {
                if pair.len() != 2 {
                    return Err(format!(
                        "prod pdf '{owner}'.conditional_obs[{i}] must be [pdf, [obs...]]"
                    ));
                }
                let pdf = pair[0]
                    .as_str()
                    .ok_or_else(|| {
                        format!("prod pdf '{owner}'.conditional_obs[{i}][0] must be a pdf name")
                    })?
                    .to_string();
                let obs = parse_string_list(
                    &pair[1],
                    format_args!("prod pdf '{owner}'.conditional_obs[{i}][1]"),
                )?;
                out.push((pdf, obs));
            } else {
                return Err(format!(
                    "prod pdf '{owner}'.conditional_obs[{i}] has invalid format"
                ));
            }
        }
        return Ok(out);
    }
    Err(format!(
        "prod pdf '{owner}': conditional_obs must be a map or array"
    ))
}

pub(super) fn parse_channel_pdfs(
    val: &JsonValue,
    owner: &str,
) -> Result<Vec<(String, String)>, String> {
    if let Some(map) = val.as_object() {
        let mut out = Vec::with_capacity(map.len());
        for (ch, pdf_v) in map {
            let pdf = pdf_v.as_str().ok_or_else(|| {
                format!("simultaneous pdf '{owner}': channel '{ch}' pdf must be a string")
            })?;
            out.push((ch.clone(), pdf.to_string()));
        }
        return Ok(out);
    }
    if let Some(arr) = val.as_array() {
        let mut out = Vec::with_capacity(arr.len());
        let mut seen = HashSet::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let (ch, pdf) = if let Some(pair) = item.as_array() {
                if pair.len() != 2 {
                    return Err(format!(
                        "simultaneous pdf '{owner}': channels[{i}] must be [label, pdf]"
                    ));
                }
                let ch = pair[0]
                    .as_str()
                    .ok_or_else(|| {
                        format!("simultaneous pdf '{owner}': channels[{i}][0] must be string")
                    })?
                    .to_string();
                let pdf = pair[1]
                    .as_str()
                    .ok_or_else(|| {
                        format!("simultaneous pdf '{owner}': channels[{i}][1] must be string")
                    })?
                    .to_string();
                (ch, pdf)
            } else if let Some(o) = item.as_object() {
                check_allowed_keys(
                    o,
                    &["channel", "label", "pdf"],
                    format_args!("simultaneous pdf '{owner}'.channels[{i}]"),
                )?;
                let ch = opt_string(o, "channel")?
                    .or_else(|| opt_string(o, "label").ok().flatten())
                    .ok_or_else(|| {
                        format!(
                            "simultaneous pdf '{owner}': channels[{i}] missing 'channel' / 'label'"
                        )
                    })?;
                let pdf = req_nonempty_string(
                    o,
                    "pdf",
                    format_args!("simultaneous pdf '{owner}'.channels[{i}]"),
                )?;
                (ch, pdf)
            } else {
                return Err(format!(
                    "simultaneous pdf '{owner}': invalid channels[{i}] entry"
                ));
            };
            if !seen.insert(ch.clone()) {
                return Err(format!(
                    "simultaneous pdf '{owner}': duplicate channel '{ch}'"
                ));
            }
            out.push((ch, pdf));
        }
        return Ok(out);
    }
    Err(format!(
        "simultaneous pdf '{owner}': channels must be a map or array"
    ))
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
