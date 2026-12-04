//! Declarative TOML / JSON / HS3 v0.2-subset parametric & `MultiPdf` workspace frontend (`G2.04`–`G2.06`).
//!
//! Lowers human-friendly declarative TOML, declarative JSON, and standard HS3 `v0.2` JSON
//! specifications directly into the unified [`crate::workspace::RooWorkspaceGraph`] intermediate
//! representation, provides a lossless HS3 `v0.2` JSON exporter ([`export_hs3_json`]), an
//! auto-detecting workspace loader ([`load_workspace_any`]), a reference/DAG validator
//! ([`validate_workspace`]), and a human-readable workspace inspector ([`summarize_workspace`]).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use hep_root::bulk::Values;
use hep_root::columns::Kind;
use hep_root::file::RootFile;
use hep_root::source::LocalFile;
use serde_json::{Map as JsonMap, Number as JsonNumber, Value as JsonValue};

use crate::workspace::graph::{
    RooBinning, RooCatDef, RooDataHistDef, RooDataSetDef, RooFormulaDef, RooFuncDef,
    RooModelConfigDef, RooPdfDef, RooVarDef, RooWorkspaceGraph,
};
use crate::workspace::read_rooworkspace;

/// Default lower bound for unbounded variables, matching [`crate::workspace::graph`].
const UNBOUNDED_MIN: f64 = -1e30;
/// Default upper bound for unbounded variables, matching [`crate::workspace::graph`].
const UNBOUNDED_MAX: f64 = 1e30;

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
pub fn load_workspace_any(
    path: &Path,
    ws_name: Option<&str>,
) -> Result<RooWorkspaceGraph, String> {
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
    let raw = std::fs::read(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if raw.starts_with(b"root") {
        return read_rooworkspace(path, ws_name);
    }
    let text = String::from_utf8(raw)
        .map_err(|e| format!("{} is neither a ROOT file nor valid UTF-8 text: {e}", path.display()))?;
    if text.trim_start().starts_with('{') {
        parse_json_auto(&text, path.parent())
    } else {
        parse_declarative_toml(&text, path.parent())
    }
}

/// Parse an HS3 `v0.2`-compatible JSON workspace into a [`RooWorkspaceGraph`].
pub fn parse_hs3_json(
    text: &str,
    base_dir: Option<&Path>,
) -> Result<RooWorkspaceGraph, String> {
    let root: JsonValue = serde_json::from_str(text)
        .map_err(|e| format!("failed to parse HS3 JSON: {e}"))?;
    parse_hs3_value(&root, base_dir)
}

/// Export any [`RooWorkspaceGraph`] into pretty-printed HS3 `v0.2`-compatible JSON.
///
/// The emitted JSON carries `"hs3_version": "0.2"` and round-trips losslessly through
/// [`parse_hs3_json`].
pub fn export_hs3_json(graph: &RooWorkspaceGraph) -> Result<String, String> {
    let value = build_hs3_json_value(graph)?;
    serde_json::to_string_pretty(&value)
        .map_err(|e| format!("failed to serialize HS3 JSON: {e}"))
}

// =============================================================================
// JSON Auto-Sniffing & TOML -> JSON Conversion
// =============================================================================

fn parse_json_auto(text: &str, base_dir: Option<&Path>) -> Result<RooWorkspaceGraph, String> {
    let val: JsonValue = serde_json::from_str(text)
        .map_err(|e| format!("failed to parse workspace JSON: {e}"))?;
    if is_hs3_json(&val) {
        parse_hs3_value(&val, base_dir)
    } else {
        parse_declarative_value(&val, base_dir)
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

fn empty_graph(name: String, title: String) -> RooWorkspaceGraph {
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
        named_sets: BTreeMap::new(),
        discrete_params: Vec::new(),
    }
}

fn parse_declarative_value(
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
            return Err(format!("unknown top-level declarative workspace key '{key}'"));
        }
    }

    // 1. Workspace metadata.
    let (ws_name, ws_title) = if let Some(ws_val) = obj.get("workspace") {
        let ws_obj = ws_val
            .as_object()
            .ok_or_else(|| "[workspace] must be a table / object".to_string())?;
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
        let var = parse_decl_observable(item)?;
        let name = var.name.clone();
        if graph.variables.contains_key(&name) {
            return Err(format!("duplicate observable/variable '{name}'"));
        }
        declared_observables.push(name.clone());
        graph.variables.insert(name, var);
    }

    // 3. Parameters (and inline nuisance constraints).
    for item in collect_section_items(obj, "parameter", "parameters")? {
        let p_obj = item
            .as_object()
            .ok_or_else(|| "[[parameter]] entry must be a table / object".to_string())?;
        let (var, is_poi) = parse_decl_parameter(p_obj)?;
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
            let members = parse_string_list(members_val, &format!("named_sets.{set_name}"))?;
            graph.named_sets.insert(set_name.clone(), members);
        }
    }
    if let Some(dp_val) = obj.get("discrete_params") {
        for p in parse_string_list(dp_val, "discrete_params")? {
            push_unique(&mut graph.discrete_params, p);
        }
    }
    for item in collect_section_items(obj, "snapshot", "snapshots")? {
        let (snap_name, snap_vars) = parse_decl_snapshot(item, &graph)?;
        graph.snapshots.insert(snap_name, snap_vars);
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

fn parse_decl_observable(val: &JsonValue) -> Result<RooVarDef, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "[[observable]] entry must be a table / object".to_string())?;
    let name = req_nonempty_string(obj, "name", "[[observable]]")?;
    let title = opt_string(obj, "title")?.unwrap_or_default();

    let edges = match obj.get("edges") {
        Some(v) => {
            let e = parse_f64_list(v, &format!("observable '{name}'.edges"))?;
            validate_strictly_increasing(&e, &format!("observable '{name}'.edges"))?;
            Some(e)
        }
        None => None,
    };
    let uniform_nbins = match obj.get("bins").or_else(|| obj.get("nbins")) {
        Some(v) => {
            let n = parse_usize(v, &format!("observable '{name}'.bins"))?;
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
        parse_bounds_pair(b_val, &format!("observable '{name}'.bounds"))?
    } else if obj.contains_key("min") || obj.contains_key("max") {
        let lo = req_f64_field(obj, "min", &format!("observable '{name}'"))?;
        let hi = req_f64_field(obj, "max", &format!("observable '{name}'"))?;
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
        Some(v) => parse_finite_f64(v, &format!("observable '{name}'.value"))?,
        None => 0.5 * (min + max),
    };
    let error = match obj.get("error") {
        Some(v) => {
            let err = parse_finite_f64(v, &format!("observable '{name}'.error"))?;
            if err < 0.0 {
                return Err(format!("observable '{name}': error must be >= 0"));
            }
            err
        }
        None => 0.0,
    };

    Ok(RooVarDef {
        name,
        title,
        value,
        min,
        max,
        error,
        constant: false,
        bins,
    })
}

fn parse_decl_parameter(obj: &JsonMap<String, JsonValue>) -> Result<(RooVarDef, bool), String> {
    let name = req_nonempty_string(obj, "name", "[[parameter]]")?;
    let title = opt_string(obj, "title")?.unwrap_or_default();
    let value = match obj.get("initial").or_else(|| obj.get("value")) {
        Some(v) => parse_finite_f64(v, &format!("parameter '{name}'.initial"))?,
        None => {
            return Err(format!(
                "parameter '{name}' missing required 'initial' (or 'value')"
            ))
        }
    };
    let constant = match obj.get("const").or_else(|| obj.get("constant")) {
        Some(v) => parse_bool(v, &format!("parameter '{name}'.const"))?,
        None => false,
    };
    let is_poi = match obj.get("poi") {
        Some(v) => parse_bool(v, &format!("parameter '{name}'.poi"))?,
        None => false,
    };
    let (min, max) = if let Some(b_val) = obj.get("bounds") {
        parse_bounds_pair_unbounded(b_val, &format!("parameter '{name}'.bounds"))?
    } else if obj.contains_key("min") || obj.contains_key("max") {
        let lo = match obj.get("min") {
            Some(v) => parse_f64_bound(v, UNBOUNDED_MIN, &format!("parameter '{name}'.min"))?,
            None => UNBOUNDED_MIN,
        };
        let hi = match obj.get("max") {
            Some(v) => parse_f64_bound(v, UNBOUNDED_MAX, &format!("parameter '{name}'.max"))?,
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
            let err = parse_finite_f64(v, &format!("parameter '{name}'.error"))?;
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
    let obj = val.as_object().ok_or_else(|| {
        format!("parameter '{param_name}': constraint must be a table / object")
    })?;
    let kind = req_nonempty_string(obj, "kind", &format!("parameter '{param_name}'.constraint"))?
        .to_ascii_lowercase();
    let gobs_name = opt_string(obj, "global_obs")?
        .unwrap_or_else(|| format!("{param_name}_In"));
    let pdf_name = opt_string(obj, "pdf_name")?
        .unwrap_or_else(|| format!("{param_name}_Pdf"));

    if graph.pdfs.contains_key(&pdf_name) {
        return Err(format!(
            "parameter '{param_name}': constraint PDF name '{pdf_name}' already exists"
        ));
    }

    match kind.as_str() {
        "gauss" | "gaussian" => {
            let mean = match obj.get("mean") {
                Some(v) => parse_finite_f64(v, &format!("constraint({param_name}).mean"))?,
                None => 0.0,
            };
            let sigma_val = obj.get("sigma");
            let sigma_num = match sigma_val {
                None => Some(1.0),
                Some(v) if v.is_number() => {
                    let s = parse_finite_f64(v, &format!("constraint({param_name}).sigma"))?;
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
                None => alloc_const_ref(1.0, &format!("{param_name}_sigma"), graph),
                Some(v) => resolve_real_ref(v, &format!("{param_name}_sigma"), graph)?,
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
            let mean = match obj.get("mean") {
                Some(v) => parse_finite_f64(v, &format!("constraint({param_name}).mean"))?,
                None => 0.0,
            };
            let sd_val = obj.get("sigma_down").ok_or_else(|| {
                format!("parameter '{param_name}': bifur_gauss constraint missing 'sigma_down'")
            })?;
            let su_val = obj.get("sigma_up").ok_or_else(|| {
                format!("parameter '{param_name}': bifur_gauss constraint missing 'sigma_up'")
            })?;
            let sd_num = if sd_val.is_number() {
                let s = parse_finite_f64(sd_val, &format!("constraint({param_name}).sigma_down"))?;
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
                let s = parse_finite_f64(su_val, &format!("constraint({param_name}).sigma_up"))?;
                if s <= 0.0 {
                    return Err(format!(
                        "parameter '{param_name}': bifur_gauss sigma_up must be > 0 (got {s})"
                    ));
                }
                Some(s)
            } else {
                None
            };
            let sd_ref = resolve_real_ref(sd_val, &format!("{param_name}_sigma_down"), graph)?;
            let su_ref = resolve_real_ref(su_val, &format!("{param_name}_sigma_up"), graph)?;
            let span = 10.0 * sd_num.unwrap_or(1.0).max(su_num.unwrap_or(1.0)).max(1.0);
            insert_global_obs(&gobs_name, mean, mean - span, mean + span, graph)?;
            graph.pdfs.insert(
                pdf_name.clone(),
                RooPdfDef::GenericPdf {
                    formula: "exp(-0.5 * ((@0 - @1) / (@0 < @1 ? @2 : @3))^2)".to_string(),
                    dependents: vec![
                        param_name.to_string(),
                        gobs_name.clone(),
                        sd_ref,
                        su_ref,
                    ],
                },
            );
        }
        "poisson" => {
            let n = req_f64_field(obj, "n", &format!("constraint({param_name})"))?;
            if n < 0.0 {
                return Err(format!(
                    "parameter '{param_name}': Poisson constraint count 'n' must be >= 0 (got {n})"
                ));
            }
            let max_g = (n * 10.0).max(100.0);
            insert_global_obs(&gobs_name, n, 0.0, max_g, graph)?;
            if let Some(scale_val) = obj.get("scale").or_else(|| obj.get("tau")) {
                let scale_ref = resolve_real_ref(scale_val, &format!("{param_name}_scale"), graph)?;
                graph.pdfs.insert(
                    pdf_name.clone(),
                    RooPdfDef::GenericPdf {
                        formula:
                            "(@1 > 0 ? exp(@1 * log((@2 * @0) / @1) - ((@2 * @0) - @1)) : exp(-(@2 * @0)))"
                                .to_string(),
                        dependents: vec![param_name.to_string(), gobs_name.clone(), scale_ref],
                    },
                );
            } else {
                graph.pdfs.insert(
                    pdf_name.clone(),
                    RooPdfDef::GenericPdf {
                        formula: "(@1 > 0 ? exp(@1 * log(@0 / @1) - (@0 - @1)) : exp(-@0))"
                            .to_string(),
                        dependents: vec![param_name.to_string(), gobs_name.clone()],
                    },
                );
            }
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

fn parse_decl_category(val: &JsonValue) -> Result<(RooCatDef, bool), String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "[[category]] entry must be a table / object".to_string())?;
    let name = req_nonempty_string(obj, "name", "[[category]]")?;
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
            let idx = i32::try_from(i)
                .map_err(|_| format!("category '{name}': too many states"))?;
            states.push((s.to_string(), idx));
        } else if let Some(st_obj) = item.as_object() {
            let label = opt_string(st_obj, "label")?
                .or_else(|| opt_string(st_obj, "name").ok().flatten())
                .ok_or_else(|| {
                    format!("category '{name}'.states[{i}] missing 'label' (or 'name')")
                })?;
            let idx = match st_obj.get("index") {
                Some(v) => parse_i32(v, &format!("category '{name}'.states[{i}].index"))?,
                None => i32::try_from(i)
                    .map_err(|_| format!("category '{name}': too many states"))?,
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
            let idx = parse_i32(&pair[1], &format!("category '{name}'.states[{i}][1]"))?;
            states.push((label, idx));
        } else {
            return Err(format!(
                "category '{name}'.states[{i}] must be a string, [label, index], or {{ label, index }}"
            ));
        }
    }

    let index = if let Some(idx_val) = obj.get("index") {
        let idx = parse_i32(idx_val, &format!("category '{name}'.index"))?;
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
        Some(v) => parse_bool(v, &format!("category '{name}'.discrete"))?,
        None => false,
    };

    Ok((RooCatDef { name, states, index }, is_discrete))
}

fn parse_decl_function(
    val: &JsonValue,
    default_formula: bool,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "[[function]] / [[formula]] entry must be a table / object".to_string())?;
    let name = req_nonempty_string(obj, "name", "[[function]]")?;
    if graph.functions.contains_key(&name) || graph.variables.contains_key(&name) {
        return Err(format!("duplicate function/variable '{name}'"));
    }

    let kind = match opt_string(obj, "kind")? {
        Some(k) => k.to_ascii_lowercase(),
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

    let func = match kind.as_str() {
        "const" | "constant" => {
            let v = req_f64_field(obj, "value", &format!("function '{name}'"))?;
            RooFuncDef::Const(v)
        }
        "formula" => {
            let raw_expr = opt_string(obj, "expr")?
                .or_else(|| opt_string(obj, "expression").ok().flatten())
                .or_else(|| opt_string(obj, "formula").ok().flatten())
                .ok_or_else(|| format!("formula '{name}' missing 'expr' / 'expression'"))?;
            let explicit_deps = match obj
                .get("args")
                .or_else(|| obj.get("dependents"))
                .or_else(|| obj.get("vars"))
            {
                Some(v) => Some(resolve_real_ref_list(v, &format!("{name}_arg"), graph)?),
                None => None,
            };
            let (expression, dependents) =
                rewrite_named_formula(&name, &raw_expr, explicit_deps)?;
            graph.formulas.insert(
                name.clone(),
                RooFormulaDef {
                    name: name.clone(),
                    expression: expression.clone(),
                    dependents: dependents.clone(),
                },
            );
            RooFuncDef::Formula {
                expression,
                dependents,
            }
        }
        "product" => {
            let v = obj
                .get("args")
                .or_else(|| obj.get("factors"))
                .ok_or_else(|| format!("product function '{name}' missing 'args' / 'factors'"))?;
            let factors = resolve_real_ref_list(v, &format!("{name}_factor"), graph)?;
            if factors.is_empty() {
                return Err(format!("product function '{name}' cannot have empty factors"));
            }
            RooFuncDef::Product(factors)
        }
        "addition" | "sum" => {
            let v = obj
                .get("args")
                .or_else(|| obj.get("terms"))
                .or_else(|| obj.get("summands"))
                .ok_or_else(|| format!("addition function '{name}' missing 'args' / 'terms'"))?;
            let terms = resolve_real_ref_list(v, &format!("{name}_term"), graph)?;
            if terms.is_empty() {
                return Err(format!("addition function '{name}' cannot have empty terms"));
            }
            RooFuncDef::Addition(terms)
        }
        "linear" | "linear_var" => {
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
            RooFuncDef::LinearVar {
                var: resolve_real_ref(var_v, &format!("{name}_var"), graph)?,
                slope: resolve_real_ref(slope_v, &format!("{name}_slope"), graph)?,
                offset: resolve_real_ref(offset_v, &format!("{name}_offset"), graph)?,
            }
        }
        "recursive_fraction" => {
            let v = obj
                .get("args")
                .or_else(|| obj.get("coeffs"))
                .ok_or_else(|| {
                    format!("recursive_fraction function '{name}' missing 'args' / 'coeffs'")
                })?;
            let items = resolve_real_ref_list(v, &format!("{name}_rf"), graph)?;
            RooFuncDef::RecursiveFraction(items)
        }
        "process_norm" | "process_normalization" => {
            let nominal = match obj.get("nominal") {
                Some(v) => parse_finite_f64(v, &format!("process_norm '{name}'.nominal"))?,
                None => 1.0,
            };
            let sym_log_kappas = match obj.get("sym_log_kappas").or_else(|| obj.get("sym_kappas")) {
                Some(v) => parse_sym_log_kappas(v, &name)?,
                None => Vec::new(),
            };
            let asym_log_kappas =
                match obj.get("asym_log_kappas").or_else(|| obj.get("asym_kappas")) {
                    Some(v) => parse_asym_log_kappas(v, &name)?,
                    None => Vec::new(),
                };
            let other_factors = match obj.get("other_factors").or_else(|| obj.get("factors")) {
                Some(v) => resolve_real_ref_list(v, &format!("{name}_other"), graph)?,
                None => Vec::new(),
            };
            RooFuncDef::ProcessNormalization {
                nominal,
                sym_log_kappas,
                asym_log_kappas,
                other_factors,
            }
        }
        "asym_pow" => {
            let klo = obj
                .get("kappa_low")
                .ok_or_else(|| format!("asym_pow '{name}' missing 'kappa_low'"))?;
            let khi = obj
                .get("kappa_high")
                .ok_or_else(|| format!("asym_pow '{name}' missing 'kappa_high'"))?;
            let theta = obj
                .get("theta")
                .ok_or_else(|| format!("asym_pow '{name}' missing 'theta'"))?;
            RooFuncDef::AsymPow {
                kappa_low: resolve_real_ref(klo, &format!("{name}_klo"), graph)?,
                kappa_high: resolve_real_ref(khi, &format!("{name}_khi"), graph)?,
                theta: resolve_real_ref(theta, &format!("{name}_theta"), graph)?,
            }
        }
        other => {
            return Err(format!(
                "function '{name}': unsupported function kind '{other}'"
            ));
        }
    };

    graph.functions.insert(name, func);
    Ok(())
}

fn parse_sym_log_kappas(val: &JsonValue, owner: &str) -> Result<Vec<(String, f64)>, String> {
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
                .ok_or_else(|| format!("process_norm '{owner}': sym_log_kappas[{i}][0] must be string"))?
                .to_string();
            let lk = parse_finite_f64(
                &pair[1],
                &format!("process_norm '{owner}'.sym_log_kappas[{i}][1]"),
            )?;
            out.push((p, lk));
        } else if let Some(o) = item.as_object() {
            let p = opt_string(o, "param")?
                .or_else(|| opt_string(o, "theta").ok().flatten())
                .ok_or_else(|| {
                    format!("process_norm '{owner}': sym_log_kappas[{i}] missing 'param'/'theta'")
                })?;
            let lk = if let Some(v) = o.get("log_kappa") {
                parse_finite_f64(v, &format!("process_norm '{owner}'.sym_log_kappas[{i}].log_kappa"))?
            } else if let Some(v) = o.get("kappa") {
                let k = parse_finite_f64(v, &format!("process_norm '{owner}'.sym_log_kappas[{i}].kappa"))?;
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

fn parse_asym_log_kappas(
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
                &format!("process_norm '{owner}'.asym_log_kappas[{i}][1]"),
            )?;
            let hi = parse_finite_f64(
                &triple[2],
                &format!("process_norm '{owner}'.asym_log_kappas[{i}][2]"),
            )?;
            out.push((p, lo, hi));
        } else if let Some(o) = item.as_object() {
            let p = opt_string(o, "param")?
                .or_else(|| opt_string(o, "theta").ok().flatten())
                .ok_or_else(|| {
                    format!("process_norm '{owner}': asym_log_kappas[{i}] missing 'param'/'theta'")
                })?;
            let (lo, hi) = if let (Some(lv), Some(hv)) =
                (o.get("log_kappa_low"), o.get("log_kappa_high"))
            {
                (
                    parse_finite_f64(lv, &format!("process_norm '{owner}'.log_kappa_low"))?,
                    parse_finite_f64(hv, &format!("process_norm '{owner}'.log_kappa_high"))?,
                )
            } else if let (Some(lv), Some(hv)) = (o.get("kappa_low"), o.get("kappa_high")) {
                let kl = parse_finite_f64(lv, &format!("process_norm '{owner}'.kappa_low"))?;
                let kh = parse_finite_f64(hv, &format!("process_norm '{owner}'.kappa_high"))?;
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

fn parse_decl_pdf(val: &JsonValue, graph: &mut RooWorkspaceGraph) -> Result<(), String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "[[pdf]] entry must be a table / object".to_string())?;
    let name = req_nonempty_string(obj, "name", "[[pdf]]")?;
    if graph.pdfs.contains_key(&name) {
        return Err(format!("duplicate pdf '{name}'"));
    }
    let kind = req_nonempty_string(obj, "kind", &format!("pdf '{name}'"))?.to_ascii_lowercase();

    let pdf = match kind.as_str() {
        "gaussian" | "gauss" | "normal" => RooPdfDef::Gaussian {
            x: req_arg_field(obj, &["x"], &name, "x", graph)?,
            mean: req_arg_field(obj, &["mean", "mu"], &name, "mean", graph)?,
            sigma: req_arg_field(obj, &["sigma"], &name, "sigma", graph)?,
        },
        "crystal_ball" | "cb" => RooPdfDef::CrystalBall {
            x: req_arg_field(obj, &["x", "m"], &name, "x", graph)?,
            mean: req_arg_field(obj, &["mean", "mu", "m0"], &name, "mean", graph)?,
            sigma: req_arg_field(obj, &["sigma"], &name, "sigma", graph)?,
            alpha: req_arg_field(obj, &["alpha"], &name, "alpha", graph)?,
            n: req_arg_field(obj, &["n"], &name, "n", graph)?,
        },
        "double_crystal_ball" | "dcb" | "double_cb" => {
            let sigma_r = match obj.get("sigma_r").or_else(|| obj.get("sigma_R")) {
                Some(v) if !v.is_null() => {
                    Some(resolve_real_ref(v, &format!("{name}_sigma_r"), graph)?)
                }
                _ => None,
            };
            RooPdfDef::DoubleCrystalBall {
                x: req_arg_field(obj, &["x", "m"], &name, "x", graph)?,
                mean: req_arg_field(obj, &["mean", "mu", "x0", "m0"], &name, "mean", graph)?,
                sigma: req_arg_field(obj, &["sigma", "sigma_l", "sigma_L", "width"], &name, "sigma", graph)?,
                sigma_r,
                alpha_l: req_arg_field(obj, &["alpha_l", "alpha_L", "alpha1"], &name, "alpha_l", graph)?,
                n_l: req_arg_field(obj, &["n_l", "n_L", "n1"], &name, "n_l", graph)?,
                alpha_r: req_arg_field(obj, &["alpha_r", "alpha_R", "alpha2"], &name, "alpha_r", graph)?,
                n_r: req_arg_field(obj, &["n_r", "n_R", "n2"], &name, "n_r", graph)?,
            }
        }
        "voigtian" | "voigt" => RooPdfDef::Voigtian {
            x: req_arg_field(obj, &["x"], &name, "x", graph)?,
            mean: req_arg_field(obj, &["mean", "mu"], &name, "mean", graph)?,
            width: req_arg_field(obj, &["width", "gamma"], &name, "width", graph)?,
            sigma: req_arg_field(obj, &["sigma"], &name, "sigma", graph)?,
        },
        "breit_wigner" | "bw" | "cauchy" => RooPdfDef::BreitWigner {
            x: req_arg_field(obj, &["x"], &name, "x", graph)?,
            mean: req_arg_field(obj, &["mean", "mu"], &name, "mean", graph)?,
            width: req_arg_field(obj, &["width", "gamma"], &name, "width", graph)?,
        },
        "landau" => RooPdfDef::Landau {
            x: req_arg_field(obj, &["x"], &name, "x", graph)?,
            mean: req_arg_field(obj, &["mean", "mu", "mpv"], &name, "mean", graph)?,
            sigma: req_arg_field(obj, &["sigma"], &name, "sigma", graph)?,
        },
        "argus" => {
            let p = match obj.get("p") {
                Some(v) => resolve_real_ref(v, &format!("{name}_p"), graph)?,
                None => alloc_const_ref(0.5, &format!("{name}_p"), graph),
            };
            RooPdfDef::Argus {
                x: req_arg_field(obj, &["x", "m"], &name, "x", graph)?,
                m0: req_arg_field(obj, &["m0"], &name, "m0", graph)?,
                c: req_arg_field(obj, &["c"], &name, "c", graph)?,
                p,
            }
        }
        "exponential" | "exp" => {
            let negate = match obj.get("negate") {
                Some(v) => parse_bool(v, &format!("pdf '{name}'.negate"))?,
                None => false,
            };
            RooPdfDef::Exponential {
                x: req_arg_field(obj, &["x"], &name, "x", graph)?,
                lambda: req_arg_field(obj, &["lambda", "c", "slope"], &name, "lambda", graph)?,
                negate,
            }
        }
        "sum_exp" | "sum_exponential" => {
            let x = req_arg_field(obj, &["x"], &name, "x", graph)?;
            let terms_val = obj
                .get("terms")
                .ok_or_else(|| format!("sum_exp pdf '{name}' missing 'terms'"))?;
            let terms = parse_sum_exp_terms(terms_val, &name, graph)?;
            if terms.is_empty() {
                return Err(format!("sum_exp pdf '{name}': 'terms' cannot be empty"));
            }
            RooPdfDef::SumExp { x, terms }
        }
        "power_law" | "power" => RooPdfDef::PowerLaw {
            x: req_arg_field(obj, &["x"], &name, "x", graph)?,
            exponent: req_arg_field(obj, &["exponent", "c", "alpha"], &name, "exponent", graph)?,
        },
        "laurent" => {
            let x = req_arg_field(obj, &["x"], &name, "x", graph)?;
            let terms_val = obj
                .get("terms")
                .ok_or_else(|| format!("laurent pdf '{name}' missing 'terms'"))?;
            let terms = parse_laurent_terms(terms_val, &name, graph)?;
            if terms.is_empty() {
                return Err(format!("laurent pdf '{name}': 'terms' cannot be empty"));
            }
            RooPdfDef::Laurent { x, terms }
        }
        "dijet" => {
            let x = req_arg_field(obj, &["x"], &name, "x", graph)?;
            let sqrt_s = req_f64_field(obj, "sqrt_s", &format!("dijet pdf '{name}'"))?;
            if sqrt_s <= 0.0 {
                return Err(format!("dijet pdf '{name}': sqrt_s must be > 0 (got {sqrt_s})"));
            }
            let params_val = obj
                .get("params")
                .or_else(|| obj.get("coeffs"))
                .ok_or_else(|| format!("dijet pdf '{name}' missing 'params'"))?;
            let params = resolve_real_ref_list(params_val, &format!("{name}_p"), graph)?;
            if params.is_empty() {
                return Err(format!("dijet pdf '{name}': 'params' cannot be empty"));
            }
            RooPdfDef::Dijet { x, sqrt_s, params }
        }
        "bernstein" => {
            let x = req_arg_field(obj, &["x"], &name, "x", graph)?;
            let coeffs_val = obj
                .get("coeffs")
                .or_else(|| obj.get("coefficients"))
                .ok_or_else(|| format!("bernstein pdf '{name}' missing 'coeffs'"))?;
            let coeffs = resolve_real_ref_list(coeffs_val, &format!("{name}_c"), graph)?;
            if coeffs.is_empty() {
                return Err(format!("bernstein pdf '{name}': 'coeffs' cannot be empty"));
            }
            let xmin = match obj.get("xmin") {
                Some(v) if !v.is_null() => Some(parse_finite_f64(v, &format!("pdf '{name}'.xmin"))?),
                _ => None,
            };
            let xmax = match obj.get("xmax") {
                Some(v) if !v.is_null() => Some(parse_finite_f64(v, &format!("pdf '{name}'.xmax"))?),
                _ => None,
            };
            let squared = match obj.get("squared") {
                Some(v) => parse_bool(v, &format!("pdf '{name}'.squared"))?,
                None => false,
            };
            let implicit_c0 = match obj.get("implicit_c0") {
                Some(v) => parse_bool(v, &format!("pdf '{name}'.implicit_c0"))?,
                None => false,
            };
            RooPdfDef::Bernstein {
                x,
                coeffs,
                xmin,
                xmax,
                squared,
                implicit_c0,
            }
        }
        "chebychev" | "chebyshev" => {
            let x = req_arg_field(obj, &["x"], &name, "x", graph)?;
            let coeffs_val = obj
                .get("coeffs")
                .or_else(|| obj.get("coefficients"))
                .ok_or_else(|| format!("chebychev pdf '{name}' missing 'coeffs'"))?;
            let coeffs = resolve_real_ref_list(coeffs_val, &format!("{name}_c"), graph)?;
            RooPdfDef::Chebychev { x, coeffs }
        }
        "polynomial" | "poly" => {
            let x = req_arg_field(obj, &["x"], &name, "x", graph)?;
            let coeffs_val = obj
                .get("coeffs")
                .or_else(|| obj.get("coefficients"))
                .ok_or_else(|| format!("polynomial pdf '{name}' missing 'coeffs'"))?;
            let coeffs = resolve_real_ref_list(coeffs_val, &format!("{name}_c"), graph)?;
            let lowest_order = match obj.get("lowest_order") {
                Some(v) => parse_i32(v, &format!("pdf '{name}'.lowest_order"))?,
                None => 1,
            };
            RooPdfDef::Polynomial {
                x,
                coeffs,
                lowest_order,
            }
        }
        "generic" | "generic_pdf" => {
            let raw_expr = opt_string(obj, "formula")?
                .or_else(|| opt_string(obj, "expr").ok().flatten())
                .or_else(|| opt_string(obj, "expression").ok().flatten())
                .ok_or_else(|| format!("generic pdf '{name}' missing 'formula' / 'expr'"))?;
            let explicit_deps = match obj
                .get("dependents")
                .or_else(|| obj.get("args"))
                .or_else(|| obj.get("vars"))
            {
                Some(v) => Some(resolve_real_ref_list(v, &format!("{name}_dep"), graph)?),
                None => None,
            };
            let (formula, dependents) = rewrite_named_formula(&name, &raw_expr, explicit_deps)?;
            RooPdfDef::GenericPdf {
                formula,
                dependents,
            }
        }
        "hist" | "hist_pdf" => {
            let observables = if let Some(v) = obj.get("observables") {
                parse_string_list(v, &format!("hist pdf '{name}'.observables"))?
            } else if let Some(s) = opt_string(obj, "observable")?
                .or_else(|| opt_string(obj, "x").ok().flatten())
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
                Some(v) => parse_i32(v, &format!("hist pdf '{name}'.interpolation_order"))?,
                None => 0,
            };
            RooPdfDef::HistPdf {
                observables,
                data_hist,
                interpolation_order,
            }
        }
        "parametric_shape_bin" | "parametric_shape_bin_pdf" => {
            let inner = req_nonempty_string(obj, "pdf", &format!("parametric_shape_bin '{name}'"))?;
            let observable = opt_string(obj, "observable")?
                .or_else(|| opt_string(obj, "x").ok().flatten())
                .ok_or_else(|| {
                    format!("parametric_shape_bin pdf '{name}' missing 'observable' (or 'x')")
                })?;
            let bin_edges = if let Some(v) = obj.get("bin_edges").or_else(|| obj.get("edges")) {
                let edges = parse_f64_list(v, &format!("parametric_shape_bin '{name}'.bin_edges"))?;
                validate_strictly_increasing(
                    &edges,
                    &format!("parametric_shape_bin '{name}'.bin_edges"),
                )?;
                edges
            } else if let Some(var) = graph.variables.get(&observable) {
                var.bins
                    .as_ref()
                    .map(RooBinning::edges)
                    .ok_or_else(|| {
                        format!(
                            "parametric_shape_bin '{name}': 'bin_edges' omitted and observable '{observable}' has no binning"
                        )
                    })?
            } else {
                return Err(format!(
                    "parametric_shape_bin '{name}' missing 'bin_edges' (and unknown observable '{observable}')"
                ));
            };
            RooPdfDef::ParametricShapeBinPdf {
                pdf: inner,
                observable,
                bin_edges,
            }
        }
        "add" | "add_pdf" | "sum" => {
            let pdfs_val = obj
                .get("pdfs")
                .or_else(|| obj.get("summands"))
                .ok_or_else(|| format!("add pdf '{name}' missing 'pdfs'"))?;
            let pdfs = parse_string_list(pdfs_val, &format!("add pdf '{name}'.pdfs"))?;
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
                Some(v) => resolve_real_ref_list(v, &format!("{name}_c"), graph)?,
                None => Vec::new(),
            };
            let recursive = match obj.get("recursive") {
                Some(v) => parse_bool(v, &format!("add pdf '{name}'.recursive"))?,
                None => false,
            };
            let extended = match obj.get("extended") {
                Some(v) => parse_bool(v, &format!("add pdf '{name}'.extended"))?,
                None => {
                    used_yields_key
                        || coeffs.is_empty()
                        || (!recursive && coeffs.len() == pdfs.len())
                }
            };
            RooPdfDef::AddPdf {
                pdfs,
                coeffs,
                recursive,
                extended,
            }
        }
        "extend" | "extend_pdf" | "extended" => {
            let inner = req_nonempty_string(obj, "pdf", &format!("extend pdf '{name}'"))?;
            let norm = req_arg_field(obj, &["norm", "yield", "n"], &name, "norm", graph)?;
            RooPdfDef::ExtendPdf { pdf: inner, norm }
        }
        "prod" | "prod_pdf" | "product" => {
            let pdfs_val = obj
                .get("pdfs")
                .or_else(|| obj.get("factors"))
                .ok_or_else(|| format!("prod pdf '{name}' missing 'pdfs'"))?;
            let pdfs = parse_string_list(pdfs_val, &format!("prod pdf '{name}'.pdfs"))?;
            if pdfs.is_empty() {
                return Err(format!("prod pdf '{name}': 'pdfs' cannot be empty"));
            }
            let conditional_obs = match obj
                .get("conditional_obs")
                .or_else(|| obj.get("conditional_observables"))
            {
                Some(v) => parse_conditional_obs(v, &name)?,
                None => Vec::new(),
            };
            RooPdfDef::ProdPdf {
                pdfs,
                conditional_obs,
            }
        }
        "simultaneous" | "simul" => {
            let index_cat = opt_string(obj, "index_cat")?
                .or_else(|| opt_string(obj, "category").ok().flatten())
                .or_else(|| opt_string(obj, "cat").ok().flatten())
                .ok_or_else(|| format!("simultaneous pdf '{name}' missing 'index_cat'"))?;
            let ch_val = obj
                .get("channels")
                .or_else(|| obj.get("channel_pdfs"))
                .ok_or_else(|| format!("simultaneous pdf '{name}' missing 'channels'"))?;
            let channel_pdfs = parse_channel_pdfs(ch_val, &name)?;
            RooPdfDef::Simultaneous {
                index_cat,
                channel_pdfs,
            }
        }
        "multi_pdf" | "multipdf" => {
            let cat = opt_string(obj, "cat")?
                .or_else(|| opt_string(obj, "category").ok().flatten())
                .or_else(|| opt_string(obj, "index_cat").ok().flatten())
                .ok_or_else(|| format!("multi_pdf '{name}' missing 'cat' / 'category'"))?;
            let pdfs_val = obj
                .get("pdfs")
                .ok_or_else(|| format!("multi_pdf '{name}' missing 'pdfs'"))?;
            let pdfs = parse_string_list(pdfs_val, &format!("multi_pdf '{name}'.pdfs"))?;
            if pdfs.is_empty() {
                return Err(format!("multi_pdf '{name}': 'pdfs' cannot be empty"));
            }
            let correction = match obj
                .get("correction")
                .or_else(|| obj.get("c_factor"))
                .or_else(|| obj.get("penalty"))
            {
                Some(v) => parse_finite_f64(v, &format!("multi_pdf '{name}'.correction"))?,
                None => 0.5,
            };
            let per_pdf_corrections = match obj
                .get("per_pdf_corrections")
                .or_else(|| obj.get("corrections"))
                .or_else(|| obj.get("ndof"))
            {
                Some(v) => {
                    let vals =
                        parse_f64_list(v, &format!("multi_pdf '{name}'.per_pdf_corrections"))?;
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
            RooPdfDef::MultiPdf {
                cat,
                pdfs,
                correction,
                per_pdf_corrections,
            }
        }
        "fft_conv" | "fft_conv_pdf" | "roofftconv" => {
            let x = req_arg_field(obj, &["x", "observable"], &name, "x", graph)?;
            let pdf1 = opt_string(obj, "pdf1")?
                .or_else(|| opt_string(obj, "physics").ok().flatten())
                .ok_or_else(|| format!("fft_conv pdf '{name}' missing 'pdf1' (or 'physics')"))?;
            let pdf2 = opt_string(obj, "pdf2")?
                .or_else(|| opt_string(obj, "resolution").ok().flatten())
                .ok_or_else(|| format!("fft_conv pdf '{name}' missing 'pdf2' (or 'resolution')"))?;
            let buffer_fraction = match obj
                .get("buffer_fraction")
                .or_else(|| obj.get("buf_frac"))
            {
                Some(v) => parse_finite_f64(v, &format!("fft_conv '{name}'.buffer_fraction"))?,
                None => crate::pdfs::DEFAULT_BUFFER_FRACTION,
            };
            let buffer_strategy = match obj
                .get("buffer_strategy")
                .or_else(|| obj.get("buf_strat"))
            {
                Some(v) => parse_i32(v, &format!("fft_conv '{name}'.buffer_strategy"))?,
                None => 0,
            };
            let n_bins = match obj.get("n_bins").or_else(|| obj.get("bins")) {
                Some(v) if !v.is_null() => {
                    let raw = parse_i32(v, &format!("fft_conv '{name}'.n_bins"))?;
                    let nb = usize::try_from(raw)
                        .map_err(|_| format!("fft_conv '{name}'.n_bins must be >= 0"))?;
                    Some(crate::pdfs::normalize_fft_bins(nb)?)
                }
                _ => None,
            };
            let shift1 = match obj.get("shift1") {
                Some(v) => parse_finite_f64(v, &format!("fft_conv '{name}'.shift1"))?,
                None => 0.0,
            };
            let shift2 = match obj.get("shift2") {
                Some(v) => parse_finite_f64(v, &format!("fft_conv '{name}'.shift2"))?,
                None => 0.0,
            };
            let cache_obs = match obj.get("cache_obs") {
                Some(v) => parse_string_list(v, &format!("fft_conv '{name}'.cache_obs"))?,
                None => Vec::new(),
            };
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
            }
        }
        "fast_vertical_interp_hist_2d" | "fast_vertical_interp_hist_pdf_2d" | "morph_hist_2d" => {
            let x = req_arg_field(obj, &["x"], &name, "x", graph)?;
            let y = req_arg_field(obj, &["y"], &name, "y", graph)?;
            let coefs = match obj.get("coefs").or_else(|| obj.get("coeffs")) {
                Some(v) => resolve_real_ref_list(v, &format!("{name}_c"), graph)?,
                None => Vec::new(),
            };
            let funcs = match obj.get("funcs").or_else(|| obj.get("pdfs")) {
                Some(v) => parse_string_list(v, &format!("fast_vertical_interp_hist_2d '{name}'.funcs"))?,
                None => Vec::new(),
            };
            let smooth_region = match obj.get("smooth_region") {
                Some(v) => parse_finite_f64(
                    v,
                    &format!("fast_vertical_interp_hist_2d '{name}'.smooth_region"),
                )?,
                None => 1.0,
            };
            let smooth_algo = match obj.get("smooth_algo") {
                Some(v) => parse_i32(
                    v,
                    &format!("fast_vertical_interp_hist_2d '{name}'.smooth_algo"),
                )?,
                None => 1,
            };
            let conditional = match obj.get("conditional") {
                Some(v) => parse_bool(
                    v,
                    &format!("fast_vertical_interp_hist_2d '{name}'.conditional"),
                )?,
                None => false,
            };
            let inline_x_edges = match obj.get("x_edges") {
                Some(v) => parse_f64_list(v, &format!("fast_vertical_interp_hist_2d '{name}'.x_edges"))?,
                None => Vec::new(),
            };
            let inline_y_edges = match obj.get("y_edges") {
                Some(v) => parse_f64_list(v, &format!("fast_vertical_interp_hist_2d '{name}'.y_edges"))?,
                None => Vec::new(),
            };
            let inline_nominal = match obj.get("nominal") {
                Some(v) => parse_f64_list(v, &format!("fast_vertical_interp_hist_2d '{name}'.nominal"))?,
                None => Vec::new(),
            };
            let parse_nested_f64 = |key: &str| -> Result<Vec<Vec<f64>>, String> {
                match obj.get(key) {
                    Some(JsonValue::Array(rows)) => {
                        let mut out = Vec::with_capacity(rows.len());
                        for (i, row) in rows.iter().enumerate() {
                            out.push(parse_f64_list(
                                row,
                                &format!("fast_vertical_interp_hist_2d '{name}'.{key}[{i}]"),
                            )?);
                        }
                        Ok(out)
                    }
                    None => Ok(Vec::new()),
                    _ => Err(format!(
                        "fast_vertical_interp_hist_2d '{name}'.{key} must be an array of float arrays"
                    )),
                }
            };
            let inline_morph_diffs = parse_nested_f64("morph_diffs")?;
            let inline_morph_sums = parse_nested_f64("morph_sums")?;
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
            }
        }
        "mod_z" | "modz" | "roomodz" | "bwz" | "bwz_redux" => {
            let x = req_arg_field(obj, &["x"], &name, "x", graph)?;
            let a = req_arg_field(obj, &["a"], &name, "a", graph)?;
            let opt_arg = |key: &str, graph: &mut RooWorkspaceGraph| -> Result<Option<String>, String> {
                match obj.get(key) {
                    Some(v) if !v.is_null() => {
                        Ok(Some(resolve_real_ref(v, &format!("{name}_{key}"), graph)?))
                    }
                    _ => Ok(None),
                }
            };
            let b = opt_arg("b", graph)?;
            let c = opt_arg("c", graph)?;
            let m = opt_arg("m", graph)?;
            let w = opt_arg("w", graph)?;
            let bern_coeffs = match obj
                .get("bern_coeffs")
                .or_else(|| obj.get("coefficients"))
            {
                Some(v) => resolve_real_ref_list(v, &format!("{name}_bc"), graph)?,
                None => Vec::new(),
            };
            let xmin = match obj.get("xmin") {
                Some(v) if !v.is_null() => Some(parse_finite_f64(v, &format!("mod_z '{name}'.xmin"))?),
                _ => None,
            };
            let xmax = match obj.get("xmax") {
                Some(v) if !v.is_null() => Some(parse_finite_f64(v, &format!("mod_z '{name}'.xmax"))?),
                _ => None,
            };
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
            }
        }
        "sum_two_exp" | "sum_two_exp_pdf" | "roosumtwoexp" => {
            let x = req_arg_field(obj, &["x"], &name, "x", graph)?;
            let a1 = req_arg_field(obj, &["a1"], &name, "a1", graph)?;
            let a2 = req_arg_field(obj, &["a2"], &name, "a2", graph)?;
            let f = req_arg_field(obj, &["f", "frac", "fraction"], &name, "f", graph)?;
            let m = match obj.get("m") {
                Some(v) if !v.is_null() => {
                    Some(resolve_real_ref(v, &format!("{name}_m"), graph)?)
                }
                _ => None,
            };
            let offset = match obj.get("offset") {
                Some(v) => parse_bool(v, &format!("sum_two_exp '{name}'.offset"))?,
                None => true,
            };
            RooPdfDef::SumTwoExp {
                x,
                a1,
                a2,
                f,
                m,
                offset,
            }
        }
        other => {
            return Err(format!("pdf '{name}': unsupported pdf kind '{other}'"));
        }
    };

    graph.pdfs.insert(name, pdf);
    Ok(())
}

fn parse_sum_exp_terms(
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
            let c = resolve_real_ref(&pair[0], &format!("{owner}_c{i}"), graph)?;
            let l = resolve_real_ref(&pair[1], &format!("{owner}_l{i}"), graph)?;
            out.push((c, l));
        } else if let Some(o) = item.as_object() {
            let c_val = o.get("coeff").or_else(|| o.get("c")).ok_or_else(|| {
                format!("sum_exp pdf '{owner}': terms[{i}] missing 'coeff' / 'c'")
            })?;
            let l_val = o.get("lambda").or_else(|| o.get("slope")).ok_or_else(|| {
                format!("sum_exp pdf '{owner}': terms[{i}] missing 'lambda'")
            })?;
            let c = resolve_real_ref(c_val, &format!("{owner}_c{i}"), graph)?;
            let l = resolve_real_ref(l_val, &format!("{owner}_l{i}"), graph)?;
            out.push((c, l));
        } else {
            return Err(format!("sum_exp pdf '{owner}': invalid terms[{i}] entry"));
        }
    }
    Ok(out)
}

fn parse_laurent_terms(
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
            let c = resolve_real_ref(&pair[0], &format!("{owner}_c{i}"), graph)?;
            let p = parse_finite_f64(&pair[1], &format!("laurent '{owner}'.terms[{i}][1]"))?;
            out.push((c, p));
        } else if let Some(o) = item.as_object() {
            let c_val = o.get("coeff").or_else(|| o.get("c")).ok_or_else(|| {
                format!("laurent pdf '{owner}': terms[{i}] missing 'coeff' / 'c'")
            })?;
            let p_val = o.get("power").or_else(|| o.get("p")).ok_or_else(|| {
                format!("laurent pdf '{owner}': terms[{i}] missing 'power'")
            })?;
            let c = resolve_real_ref(c_val, &format!("{owner}_c{i}"), graph)?;
            let p = parse_finite_f64(p_val, &format!("laurent '{owner}'.terms[{i}].power"))?;
            out.push((c, p));
        } else {
            return Err(format!("laurent pdf '{owner}': invalid terms[{i}] entry"));
        }
    }
    Ok(out)
}

fn parse_conditional_obs(
    val: &JsonValue,
    owner: &str,
) -> Result<Vec<(String, Vec<String>)>, String> {
    if let Some(map) = val.as_object() {
        let mut out = Vec::with_capacity(map.len());
        for (pdf_name, obs_v) in map {
            let obs = parse_string_list(obs_v, &format!("prod pdf '{owner}'.conditional_obs.{pdf_name}"))?;
            out.push((pdf_name.clone(), obs));
        }
        return Ok(out);
    }
    if let Some(arr) = val.as_array() {
        let mut out = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            if let Some(o) = item.as_object() {
                let pdf = req_nonempty_string(
                    o,
                    "pdf",
                    &format!("prod pdf '{owner}'.conditional_obs[{i}]"),
                )?;
                let obs_v = o.get("observables").or_else(|| o.get("obs")).ok_or_else(|| {
                    format!("prod pdf '{owner}'.conditional_obs[{i}] missing 'observables'")
                })?;
                let obs = parse_string_list(
                    obs_v,
                    &format!("prod pdf '{owner}'.conditional_obs[{i}].observables"),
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
                    &format!("prod pdf '{owner}'.conditional_obs[{i}][1]"),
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

fn parse_channel_pdfs(val: &JsonValue, owner: &str) -> Result<Vec<(String, String)>, String> {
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
        for (i, item) in arr.iter().enumerate() {
            if let Some(pair) = item.as_array() {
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
                out.push((ch, pdf));
            } else if let Some(o) = item.as_object() {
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
                    &format!("simultaneous pdf '{owner}'.channels[{i}]"),
                )?;
                out.push((ch, pdf));
            } else {
                return Err(format!(
                    "simultaneous pdf '{owner}': invalid channels[{i}] entry"
                ));
            }
        }
        return Ok(out);
    }
    Err(format!(
        "simultaneous pdf '{owner}': channels must be a map or array"
    ))
}

// =============================================================================
// Datasets (Inline, CSV/TSV, ROOT TTree) & Binned DataHists
// =============================================================================

fn parse_decl_dataset(
    val: &JsonValue,
    base_dir: Option<&Path>,
    graph: &RooWorkspaceGraph,
) -> Result<RooDataSetDef, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "[[dataset]] entry must be a table / object".to_string())?;
    let name = req_nonempty_string(obj, "name", "[[dataset]]")?;

    // Mode 1: External ROOT TTree
    if let Some(root_rel) = opt_string(obj, "root_file")? {
        return load_root_tree_dataset(&name, &root_rel, obj, base_dir);
    }

    // Mode 2: External CSV / TSV file
    if let Some(csv_rel) = opt_string(obj, "csv")? {
        let delim = parse_delimiter(obj, &csv_rel, ',')?;
        return load_csv_dataset(&name, &csv_rel, delim, obj, base_dir, graph);
    }
    if let Some(tsv_rel) = opt_string(obj, "tsv")? {
        let delim = parse_delimiter(obj, &tsv_rel, '\t')?;
        return load_csv_dataset(&name, &tsv_rel, delim, obj, base_dir, graph);
    }

    // Mode 3: Inline rows or columnar columns
    let (observables, columns) = if let Some(rows_val) = obj.get("rows") {
        let obs_val = obj
            .get("observables")
            .or_else(|| obj.get("columns"))
            .ok_or_else(|| {
                format!("dataset '{name}' with 'rows' requires 'observables' list")
            })?;
        let obs = parse_string_list(obs_val, &format!("dataset '{name}'.observables"))?;
        let cols = parse_row_matrix(rows_val, obs.len(), &format!("dataset '{name}'.rows"))?;
        (obs, cols)
    } else if let Some(cols_val) = obj.get("columns") {
        let col_map = cols_val.as_object().ok_or_else(|| {
            format!("dataset '{name}': inline 'columns' must be a table/map of column -> [f64]")
        })?;
        let obs: Vec<String> = match obj.get("observables") {
            Some(ov) => parse_string_list(ov, &format!("dataset '{name}'.observables"))?,
            None => col_map.keys().cloned().collect(),
        };
        let mut cols = Vec::with_capacity(obs.len());
        for o in &obs {
            let cv = col_map.get(o).ok_or_else(|| {
                format!("dataset '{name}': observable '{o}' missing from inline 'columns'")
            })?;
            cols.push(parse_f64_list(cv, &format!("dataset '{name}'.columns.{o}"))?);
        }
        (obs, cols)
    } else {
        (Vec::new(), Vec::new())
    };

    let cat_columns = match obj
        .get("category_columns")
        .or_else(|| obj.get("cat_columns"))
    {
        Some(v) => parse_inline_cat_columns(v, &name, graph)?,
        None => Vec::new(),
    };

    let weights = match obj.get("weights") {
        Some(v) if !v.is_null() => Some(parse_f64_list(v, &format!("dataset '{name}'.weights"))?),
        _ => None,
    };

    finalize_dataset(name, observables, columns, cat_columns, weights)
}

fn finalize_dataset(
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

fn parse_inline_cat_columns(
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
                indices.push(parse_i32(
                    item,
                    &format!("dataset '{ds_name}'.category_columns.{cat_name}[{i}]"),
                )?);
            }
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

fn load_csv_dataset(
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

    let mut lines = content
        .lines()
        .enumerate()
        .filter(|(_, line)| {
            let t = line.trim();
            !t.is_empty() && !t.starts_with('#')
        });

    let (_, header_line) = lines.next().ok_or_else(|| {
        format!(
            "dataset '{ds_name}': CSV file {} is empty",
            path.display()
        )
    })?;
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
        Some(v) => parse_column_mapping(v, &format!("dataset '{ds_name}'.category_columns"))?,
        None => Vec::new(),
    };
    let cat_src_set: HashSet<&str> = cat_specs.iter().map(|(_, src)| src.as_str()).collect();

    let col_specs: Vec<(String, String)> = if let Some(cv) = obj.get("columns") {
        let src_cols = parse_column_mapping(cv, &format!("dataset '{ds_name}'.columns"))?;
        if let Some(ov) = obj.get("observables") {
            let obs_names = parse_string_list(ov, &format!("dataset '{ds_name}'.observables"))?;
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
        parse_string_list(ov, &format!("dataset '{ds_name}'.observables"))?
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
            let raw = fields
                .get(ci)
                .map(|s| s.trim())
                .ok_or_else(|| {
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
            let raw = fields
                .get(*ci)
                .map(|s| s.trim())
                .ok_or_else(|| {
                    format!(
                        "dataset '{ds_name}': {}:{lineno} missing category column '{cat_name}'",
                        path.display()
                    )
                })?;
            let val = if let Ok(i) = raw.parse::<i32>() {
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

    finalize_dataset(ds_name.to_string(), observables, columns, cat_columns, weights)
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

fn load_root_tree_dataset(
    ds_name: &str,
    rel_path: &str,
    obj: &JsonMap<String, JsonValue>,
    base_dir: Option<&Path>,
) -> Result<RooDataSetDef, String> {
    let path = resolve_external_path(rel_path, base_dir);
    let tree_path = req_nonempty_string(obj, "tree", &format!("dataset '{ds_name}'"))?;

    let branch_specs: Vec<(String, String)> = if let Some(bv) = obj.get("branches") {
        let raw = parse_column_mapping(bv, &format!("dataset '{ds_name}'.branches"))?;
        if let Some(ov) = obj.get("observables") {
            let obs_names = parse_string_list(ov, &format!("dataset '{ds_name}'.observables"))?;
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
        parse_string_list(ov, &format!("dataset '{ds_name}'.observables"))?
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
        Some(v) => parse_column_mapping(v, &format!("dataset '{ds_name}'.category_branches"))?,
        None => Vec::new(),
    };
    let weight_branch = opt_string(obj, "weight_branch")?;

    let source = LocalFile::open(&path).map_err(|e| {
        format!(
            "dataset '{ds_name}': failed to open ROOT file {}: {e}",
            path.display()
        )
    })?;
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
            format!(
                "dataset '{ds_name}': missing branch '{br_name}' in TTree '{tree_path}'"
            )
        })?;
        let col = if n_entries == 0 {
            Vec::new()
        } else {
            let vals = root_file.read_range(branch, 0, tree.entries).map_err(|e| {
                format!("dataset '{ds_name}': reading branch '{br_name}': {e}")
            })?;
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
                format!(
                    "dataset '{ds_name}': missing weight branch '{wb}' in TTree '{tree_path}'"
                )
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

    finalize_dataset(ds_name.to_string(), observables, columns, cat_columns, weights)
}

fn parse_column_mapping(val: &JsonValue, ctx: &str) -> Result<Vec<(String, String)>, String> {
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
    let name = req_nonempty_string(obj, "name", "[[data_hist]]")?;
    let observables = if let Some(v) = obj.get("observables") {
        parse_string_list(v, &format!("data_hist '{name}'.observables"))?
    } else if let Some(s) = opt_string(obj, "observable")? {
        vec![s]
    } else {
        return Err(format!("data_hist '{name}' missing 'observables'"));
    };
    if observables.is_empty() {
        return Err(format!("data_hist '{name}': 'observables' cannot be empty"));
    }

    let bin_edges: Vec<Vec<f64>> = if let Some(be_val) = obj.get("bin_edges") {
        parse_nested_edges(be_val, observables.len(), &format!("data_hist '{name}'.bin_edges"))?
    } else if let Some(e_val) = obj.get("edges") {
        let arr = e_val
            .as_array()
            .ok_or_else(|| format!("data_hist '{name}'.edges must be an array"))?;
        if arr.first().is_some_and(JsonValue::is_array) {
            parse_nested_edges(e_val, observables.len(), &format!("data_hist '{name}'.edges"))?
        } else {
            if observables.len() != 1 {
                return Err(format!(
                    "data_hist '{name}': 1D 'edges' provided for {} observables (use 'bin_edges')",
                    observables.len()
                ));
            }
            let e = parse_f64_list(e_val, &format!("data_hist '{name}'.edges"))?;
            validate_strictly_increasing(&e, &format!("data_hist '{name}'.edges"))?;
            vec![e]
        }
    } else if let Some(nb_val) = obj.get("nbins").or_else(|| obj.get("bins")) {
        if observables.len() != 1 {
            return Err(format!(
                "data_hist '{name}': scalar 'nbins' only applies to 1D data_hist"
            ));
        }
        let nbins = parse_usize(nb_val, &format!("data_hist '{name}'.nbins"))?;
        if nbins == 0 {
            return Err(format!("data_hist '{name}': nbins must be >= 1"));
        }
        let (lo, hi) = if let Some(bv) = obj.get("bounds") {
            parse_bounds_pair(bv, &format!("data_hist '{name}'.bounds"))?
        } else if obj.contains_key("min") && obj.contains_key("max") {
            (
                req_f64_field(obj, "min", &format!("data_hist '{name}'"))?,
                req_f64_field(obj, "max", &format!("data_hist '{name}'"))?,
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
        // Inherit binning from workspace observables / categories.
        let mut inherited = Vec::with_capacity(observables.len());
        for obs in &observables {
            if let Some(v) = graph.variables.get(obs) {
                let edges = v.bins.as_ref().map(RooBinning::edges).ok_or_else(|| {
                    format!(
                        "data_hist '{name}': no edges provided and observable '{obs}' has no binning"
                    )
                })?;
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
        validate_strictly_increasing(edges, &format!("data_hist '{name}' edges({obs})"))?;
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
    let weights = parse_f64_list(weights_val, &format!("data_hist '{name}'.counts"))?;
    if weights.len() != expected_bins {
        return Err(format!(
            "data_hist '{name}': counts length {} does not match product of bin counts {expected_bins}",
            weights.len()
        ));
    }

    let sumw2 = match obj.get("sumw2") {
        Some(v) if !v.is_null() => {
            let s = parse_f64_list(v, &format!("data_hist '{name}'.sumw2"))?;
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
        let edges = parse_f64_list(item, &format!("{ctx}[{d}]"))?;
        validate_strictly_increasing(&edges, &format!("{ctx}[{d}]"))?;
        out.push(edges);
    }
    Ok(out)
}

fn parse_decl_snapshot(
    val: &JsonValue,
    graph: &RooWorkspaceGraph,
) -> Result<(String, Vec<RooVarDef>), String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "[[snapshot]] entry must be a table / object".to_string())?;
    let name = req_nonempty_string(obj, "name", "[[snapshot]]")?;
    let vars_val = obj
        .get("values")
        .or_else(|| obj.get("parameters"))
        .ok_or_else(|| format!("snapshot '{name}' missing 'values' / 'parameters'"))?;
    let mut vars = Vec::new();
    if let Some(map) = vars_val.as_object() {
        for (vname, vval) in map {
            let num = parse_finite_f64(vval, &format!("snapshot '{name}'.{vname}"))?;
            let mut vdef = graph.variables.get(vname).cloned().unwrap_or(RooVarDef {
                name: vname.clone(),
                title: String::new(),
                value: num,
                min: UNBOUNDED_MIN,
                max: UNBOUNDED_MAX,
                error: 0.0,
                constant: false,
                bins: None,
            });
            vdef.value = num;
            vars.push(vdef);
        }
    } else if let Some(arr) = vars_val.as_array() {
        for item in arr {
            let p_obj = item
                .as_object()
                .ok_or_else(|| format!("snapshot '{name}' parameter entry must be an object"))?;
            let (vdef, _) = parse_decl_parameter(p_obj)?;
            vars.push(vdef);
        }
    } else {
        return Err(format!("snapshot '{name}': 'values' must be a table or array"));
    }
    Ok((name, vars))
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
        Some(v) => parse_string_list(v, &format!("model '{name}'.observables"))?,
        None => {
            let mut obs = declared_observables.to_vec();
            // Include Simultaneous index categories referenced by the model PDF if not already listed.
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
    let mut pois = match obj.get("pois").or_else(|| obj.get("parameters_of_interest")) {
        Some(v) => parse_string_list(v, &format!("model '{name}'.pois"))?,
        None => declared_pois.to_vec(),
    };
    let mut nuisances = match obj.get("nuisances") {
        Some(v) => parse_string_list(v, &format!("model '{name}'.nuisances"))?,
        None => Vec::new(),
    };
    let mut global_observables = match obj.get("global_observables") {
        Some(v) => parse_string_list(v, &format!("model '{name}'.global_observables"))?,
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
// HS3 v0.2 JSON Parser (`parse_hs3_json`)
// =============================================================================

fn parse_hs3_value(
    root: &JsonValue,
    base_dir: Option<&Path>,
) -> Result<RooWorkspaceGraph, String> {
    let obj = root
        .as_object()
        .ok_or_else(|| "HS3 document must be a JSON object".to_string())?;

    // 1. Metadata & version check.
    let (ws_name, ws_title) = if let Some(meta_v) = obj.get("metadata") {
        let meta = meta_v
            .as_object()
            .ok_or_else(|| "HS3 'metadata' must be a JSON object".to_string())?;
        if let Some(ver_v) = meta.get("hs3_version") {
            let ver = ver_v
                .as_str()
                .ok_or_else(|| "HS3 'metadata.hs3_version' must be a string".to_string())?;
            if !(ver.starts_with("0.2") || ver.starts_with("0.1")) {
                return Err(format!(
                    "unsupported HS3 version '{ver}' (expected '0.2')"
                ));
            }
        }
        let name = opt_string(meta, "name")?.unwrap_or_else(|| "w".to_string());
        let title = opt_string(meta, "title")?.unwrap_or_default();
        (name, title)
    } else {
        ("w".to_string(), String::new())
    };

    let mut graph = empty_graph(ws_name, ws_title);
    let misc_obj = obj.get("misc").and_then(JsonValue::as_object);
    let has_misc_discrete = misc_obj.is_some_and(|m| m.contains_key("discrete_params"));

    // 2. Domains -> variable bounds & binnings.
    let mut domain_bounds: HashMap<String, (f64, f64, Option<RooBinning>)> = HashMap::new();
    let mut domain_order: Vec<String> = Vec::new();
    if let Some(domains_v) = obj.get("domains") {
        let domains = domains_v
            .as_array()
            .ok_or_else(|| "HS3 'domains' must be an array".to_string())?;
        for (di, d_val) in domains.iter().enumerate() {
            let d_obj = d_val
                .as_object()
                .ok_or_else(|| format!("HS3 domains[{di}] must be an object"))?;
            let Some(axes_v) = d_obj.get("axes") else {
                continue;
            };
            let axes = axes_v
                .as_array()
                .ok_or_else(|| format!("HS3 domains[{di}].axes must be an array"))?;
            for (ai, ax_val) in axes.iter().enumerate() {
                let ax = ax_val
                    .as_object()
                    .ok_or_else(|| format!("HS3 domains[{di}].axes[{ai}] must be an object"))?;
                let aname =
                    req_nonempty_string(ax, "name", &format!("HS3 domains[{di}].axes[{ai}]"))?;
                let min = match ax.get("min") {
                    Some(v) if !v.is_null() => {
                        parse_f64_bound(v, UNBOUNDED_MIN, &format!("HS3 axis '{aname}'.min"))?
                    }
                    _ => UNBOUNDED_MIN,
                };
                let max = match ax.get("max") {
                    Some(v) if !v.is_null() => {
                        parse_f64_bound(v, UNBOUNDED_MAX, &format!("HS3 axis '{aname}'.max"))?
                    }
                    _ => UNBOUNDED_MAX,
                };
                let bins = if let Some(ev) = ax.get("edges") {
                    let edges = parse_f64_list(ev, &format!("HS3 axis '{aname}'.edges"))?;
                    validate_strictly_increasing(&edges, &format!("HS3 axis '{aname}'.edges"))?;
                    Some(RooBinning::Variable { edges })
                } else if let Some(nbv) = ax.get("nbins") {
                    let nbins = parse_usize(nbv, &format!("HS3 axis '{aname}'.nbins"))?;
                    let blo = match ax.get("binning_min") {
                        Some(v) => parse_f64_bound(v, min, &format!("HS3 axis '{aname}'.binning_min"))?,
                        None => min,
                    };
                    let bhi = match ax.get("binning_max") {
                        Some(v) => parse_f64_bound(v, max, &format!("HS3 axis '{aname}'.binning_max"))?,
                        None => max,
                    };
                    Some(RooBinning::Uniform {
                        nbins,
                        lo: blo,
                        hi: bhi,
                    })
                } else {
                    None
                };
                if !domain_bounds.contains_key(&aname) {
                    domain_order.push(aname.clone());
                }
                domain_bounds.insert(aname, (min, max, bins));
            }
        }
    }

    // 3. Parameter points -> live RooVarDefs + snapshots.
    // Identify primary init point from `analyses[0].init` or `"default_values"`, or first non-snapshot point.
    let preferred_init = obj
        .get("analyses")
        .and_then(JsonValue::as_array)
        .and_then(|arr| arr.first())
        .and_then(JsonValue::as_object)
        .and_then(|a| a.get("init"))
        .and_then(JsonValue::as_str)
        .map(ToString::to_string);

    if let Some(pp_v) = obj.get("parameter_points") {
        let pps = pp_v
            .as_array()
            .ok_or_else(|| "HS3 'parameter_points' must be an array".to_string())?;
        let mut primary_idx: Option<usize> = None;
        for (i, pp_val) in pps.iter().enumerate() {
            let Some(pp_obj) = pp_val.as_object() else {
                continue;
            };
            let is_snap = pp_obj
                .get("is_snapshot")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            if is_snap {
                continue;
            }
            let pname = pp_obj.get("name").and_then(JsonValue::as_str).unwrap_or("");
            if preferred_init.as_deref() == Some(pname) || pname == "default_values" {
                primary_idx = Some(i);
                break;
            }
            if primary_idx.is_none() {
                primary_idx = Some(i);
            }
        }

        for (i, pp_val) in pps.iter().enumerate() {
            let pp_obj = pp_val
                .as_object()
                .ok_or_else(|| format!("HS3 parameter_points[{i}] must be an object"))?;
            let pp_name = opt_string(pp_obj, "name")?
                .unwrap_or_else(|| format!("point_{i}"));
            let params_arr = pp_obj
                .get("parameters")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| {
                    format!("HS3 parameter_points[{i}] ('{pp_name}') missing 'parameters' array")
                })?;

            let is_primary = primary_idx == Some(i);
            let mut snap_vars = Vec::with_capacity(params_arr.len());
            for (pi, p_val) in params_arr.iter().enumerate() {
                let vdef = parse_hs3_param(
                    p_val,
                    &domain_bounds,
                    &format!("HS3 parameter_points[{i}].parameters[{pi}]"),
                )?;
                if is_primary {
                    graph.variables.insert(vdef.name.clone(), vdef);
                } else {
                    snap_vars.push(vdef);
                }
            }
            if !is_primary {
                graph.snapshots.insert(pp_name, snap_vars);
            }
        }
    }

    // Ensure every domain axis not present in `parameter_points` becomes a RooVarDef.
    for aname in domain_order {
        if !graph.variables.contains_key(&aname) {
            if let Some((min, max, bins)) = domain_bounds.remove(&aname) {
                let value = if min.is_finite()
                    && max.is_finite()
                    && min > UNBOUNDED_MIN * 0.5
                    && max < UNBOUNDED_MAX * 0.5
                {
                    0.5 * (min + max)
                } else {
                    0.0
                };
                graph.variables.insert(
                    aname.clone(),
                    RooVarDef {
                        name: aname,
                        title: String::new(),
                        value,
                        min,
                        max,
                        error: 0.0,
                        constant: false,
                        bins,
                    },
                );
            }
        }
    }

    // 4. Categories (from `misc.categories` or top-level `categories`).
    let cat_sources: Vec<&JsonValue> = [
        misc_obj.and_then(|m| m.get("categories")),
        obj.get("categories"),
    ]
    .into_iter()
    .flatten()
    .collect();
    for cats_v in cat_sources {
        let arr = cats_v
            .as_array()
            .ok_or_else(|| "HS3 'categories' must be an array".to_string())?;
        for c_val in arr {
            let (cat, _) = parse_decl_category(c_val)?;
            graph.categories.insert(cat.name.clone(), cat);
        }
    }

    // 5. Named sets & discrete_params from `misc`.
    if let Some(m) = misc_obj {
        if let Some(ns_v) = m.get("named_sets") {
            let ns_obj = ns_v
                .as_object()
                .ok_or_else(|| "HS3 misc.named_sets must be an object".to_string())?;
            for (k, v) in ns_obj {
                graph
                    .named_sets
                    .insert(k.clone(), parse_string_list(v, &format!("HS3 misc.named_sets.{k}"))?);
            }
        }
        if let Some(dp_v) = m.get("discrete_params") {
            for p in parse_string_list(dp_v, "HS3 misc.discrete_params")? {
                push_unique(&mut graph.discrete_params, p);
            }
        }
    }

    // 6. Functions.
    if let Some(fns_v) = obj.get("functions") {
        let fns = fns_v
            .as_array()
            .ok_or_else(|| "HS3 'functions' must be an array".to_string())?;
        for f_val in fns {
            parse_hs3_function(f_val, &mut graph)?;
        }
    }

    // 7. Data (`unbinned`, `binned`, `point`).
    if let Some(data_v) = obj.get("data") {
        let data_arr = data_v
            .as_array()
            .ok_or_else(|| "HS3 'data' must be an array".to_string())?;
        for d_val in data_arr {
            parse_hs3_data(d_val, base_dir, &mut graph)?;
        }
    }

    // 8. Distributions -> PDFs.
    if let Some(dists_v) = obj.get("distributions") {
        let dists = dists_v
            .as_array()
            .ok_or_else(|| "HS3 'distributions' must be an array".to_string())?;
        for dist_val in dists {
            parse_hs3_distribution(dist_val, !has_misc_discrete, &mut graph)?;
        }
    }

    // 9. Likelihoods & Analyses -> ModelConfigs.
    struct Hs3Likelihood {
        name: String,
        distributions: Vec<String>,
        data: Vec<String>,
        aux_distributions: Vec<String>,
    }
    let mut likelihoods: HashMap<String, Hs3Likelihood> = HashMap::new();
    let mut likelihood_order: Vec<String> = Vec::new();
    if let Some(lhs_v) = obj.get("likelihoods") {
        let lhs = lhs_v
            .as_array()
            .ok_or_else(|| "HS3 'likelihoods' must be an array".to_string())?;
        for (i, lh_val) in lhs.iter().enumerate() {
            let lh_obj = lh_val
                .as_object()
                .ok_or_else(|| format!("HS3 likelihoods[{i}] must be an object"))?;
            let lh_name = opt_string(lh_obj, "name")?.unwrap_or_else(|| format!("likelihood_{i}"));
            let distributions = match lh_obj.get("distributions") {
                Some(v) => parse_string_list(v, &format!("HS3 likelihood '{lh_name}'.distributions"))?,
                None => Vec::new(),
            };
            let data = match lh_obj.get("data") {
                Some(v) => parse_string_list(v, &format!("HS3 likelihood '{lh_name}'.data"))?,
                None => Vec::new(),
            };
            let aux_distributions = match lh_obj.get("aux_distributions") {
                Some(v) => parse_string_list(
                    v,
                    &format!("HS3 likelihood '{lh_name}'.aux_distributions"),
                )?,
                None => Vec::new(),
            };
            likelihood_order.push(lh_name.clone());
            likelihoods.insert(
                lh_name.clone(),
                Hs3Likelihood {
                    name: lh_name,
                    distributions,
                    data,
                    aux_distributions,
                },
            );
        }
    }

    let resolve_lh_pdf = |lh: &Hs3Likelihood, graph: &mut RooWorkspaceGraph| -> Option<String> {
        let mut all_pdfs = lh.distributions.clone();
        for aux in &lh.aux_distributions {
            push_unique(&mut all_pdfs, aux.clone());
        }
        match all_pdfs.as_slice() {
            [] => None,
            [only] => Some(only.clone()),
            _ => {
                let mut prod_name = format!("{}_pdf", lh.name);
                let mut k = 1usize;
                while graph.pdfs.contains_key(&prod_name) {
                    prod_name = format!("{}_pdf_{k}", lh.name);
                    k += 1;
                }
                graph.pdfs.insert(
                    prod_name.clone(),
                    RooPdfDef::ProdPdf {
                        pdfs: all_pdfs,
                        conditional_obs: Vec::new(),
                    },
                );
                Some(prod_name)
            }
        }
    };

    let infer_obs_from_data = |data_names: &[String], graph: &RooWorkspaceGraph| -> Vec<String> {
        let mut out = Vec::new();
        for dn in data_names {
            if let Some(ds) = graph.datasets.get(dn) {
                for o in &ds.observables {
                    push_unique(&mut out, o.clone());
                }
                for (c, _) in &ds.cat_columns {
                    push_unique(&mut out, c.clone());
                }
            } else if let Some(dh) = graph.data_hists.get(dn) {
                for o in &dh.observables {
                    push_unique(&mut out, o.clone());
                }
            }
        }
        out
    };

    if let Some(analyses_v) = obj.get("analyses") {
        let analyses = analyses_v
            .as_array()
            .ok_or_else(|| "HS3 'analyses' must be an array".to_string())?;
        for (i, an_val) in analyses.iter().enumerate() {
            let an_obj = an_val
                .as_object()
                .ok_or_else(|| format!("HS3 analyses[{i}] must be an object"))?;
            let an_name = opt_string(an_obj, "name")?.unwrap_or_else(|| {
                if i == 0 {
                    "ModelConfig".to_string()
                } else {
                    format!("ModelConfig_{i}")
                }
            });
            let lh = match opt_string(an_obj, "likelihood")? {
                Some(lh_name) => Some(likelihoods.get(&lh_name).ok_or_else(|| {
                    format!("HS3 analysis '{an_name}' references unknown likelihood '{lh_name}'")
                })?),
                None => None,
            };
            let pdf = if let Some(p) = opt_string(an_obj, "pdf")? {
                Some(p)
            } else {
                lh.and_then(|l| resolve_lh_pdf(l, &mut graph))
            };
            let pois = match an_obj
                .get("parameters_of_interest")
                .or_else(|| an_obj.get("pois"))
            {
                Some(v) => parse_string_list(v, &format!("HS3 analysis '{an_name}'.pois"))?,
                None => Vec::new(),
            };
            let observables = match an_obj.get("observables") {
                Some(v) => parse_string_list(v, &format!("HS3 analysis '{an_name}'.observables"))?,
                None => lh
                    .map(|l| infer_obs_from_data(&l.data, &graph))
                    .unwrap_or_default(),
            };
            let nuisances = match an_obj.get("nuisances") {
                Some(v) => parse_string_list(v, &format!("HS3 analysis '{an_name}'.nuisances"))?,
                None => Vec::new(),
            };
            let global_observables = match an_obj.get("global_observables") {
                Some(v) => parse_string_list(
                    v,
                    &format!("HS3 analysis '{an_name}'.global_observables"),
                )?,
                None => Vec::new(),
            };
            if let Some(l) = lh {
                let data_key = format!("{an_name}_data");
                if !l.data.is_empty() && !graph.named_sets.contains_key(&data_key) {
                    graph.named_sets.insert(data_key, l.data.clone());
                }
            }
            graph.model_configs.push(RooModelConfigDef {
                name: an_name,
                pdf,
                observables,
                pois,
                nuisances,
                global_observables,
            });
        }
    } else if !likelihood_order.is_empty() {
        for (i, lh_name) in likelihood_order.iter().enumerate() {
            if let Some(lh) = likelihoods.get(lh_name) {
                let pdf = resolve_lh_pdf(lh, &mut graph);
                let observables = infer_obs_from_data(&lh.data, &graph);
                let mc_name = if i == 0 {
                    "ModelConfig".to_string()
                } else {
                    lh.name.clone()
                };
                graph.model_configs.push(RooModelConfigDef {
                    name: mc_name,
                    pdf,
                    observables,
                    pois: Vec::new(),
                    nuisances: Vec::new(),
                    global_observables: Vec::new(),
                });
            }
        }
    }

    validate_workspace(&graph)?;
    Ok(graph)
}

fn parse_hs3_param(
    val: &JsonValue,
    domain_bounds: &HashMap<String, (f64, f64, Option<RooBinning>)>,
    ctx: &str,
) -> Result<RooVarDef, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| format!("{ctx} must be an object"))?;
    let name = req_nonempty_string(obj, "name", ctx)?;
    let title = opt_string(obj, "title")?.unwrap_or_default();
    let value = req_f64_field(obj, "value", &format!("{ctx} ('{name}')"))?;
    let constant = match obj.get("const").or_else(|| obj.get("constant")) {
        Some(v) => parse_bool(v, &format!("{ctx} ('{name}').const"))?,
        None => false,
    };
    let error = match obj.get("error") {
        Some(v) => parse_finite_f64(v, &format!("{ctx} ('{name}').error"))?,
        None => 0.0,
    };
    let dom = domain_bounds.get(&name);
    let min = match obj.get("min") {
        Some(v) if !v.is_null() => parse_f64_bound(v, UNBOUNDED_MIN, &format!("{ctx}.min"))?,
        _ => dom.map_or(UNBOUNDED_MIN, |(lo, _, _)| *lo),
    };
    let max = match obj.get("max") {
        Some(v) if !v.is_null() => parse_f64_bound(v, UNBOUNDED_MAX, &format!("{ctx}.max"))?,
        _ => dom.map_or(UNBOUNDED_MAX, |(_, hi, _)| *hi),
    };
    let bins = if let Some(ev) = obj.get("edges") {
        let edges = parse_f64_list(ev, &format!("{ctx}.edges"))?;
        validate_strictly_increasing(&edges, &format!("{ctx}.edges"))?;
        Some(RooBinning::Variable { edges })
    } else if let Some(nbv) = obj.get("nbins") {
        let nbins = parse_usize(nbv, &format!("{ctx}.nbins"))?;
        let blo = match obj.get("binning_min") {
            Some(v) => parse_f64_bound(v, min, &format!("{ctx}.binning_min"))?,
            None => min,
        };
        let bhi = match obj.get("binning_max") {
            Some(v) => parse_f64_bound(v, max, &format!("{ctx}.binning_max"))?,
            None => max,
        };
        Some(RooBinning::Uniform {
            nbins,
            lo: blo,
            hi: bhi,
        })
    } else {
        dom.and_then(|(_, _, b)| b.clone())
    };

    Ok(RooVarDef {
        name,
        title,
        value,
        min,
        max,
        error,
        constant,
        bins,
    })
}

fn parse_hs3_function(val: &JsonValue, graph: &mut RooWorkspaceGraph) -> Result<(), String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "HS3 function entry must be an object".to_string())?;
    let name = req_nonempty_string(obj, "name", "HS3 function")?;
    let ftype = req_nonempty_string(obj, "type", &format!("HS3 function '{name}'"))?
        .to_ascii_lowercase();

    let func = match ftype.as_str() {
        "constant" | "const" => {
            let v = req_f64_field(obj, "value", &format!("HS3 constant '{name}'"))?;
            RooFuncDef::Const(v)
        }
        "generic_function" | "formula" => {
            let raw = opt_string(obj, "expression")?
                .or_else(|| opt_string(obj, "formula").ok().flatten())
                .ok_or_else(|| format!("HS3 generic_function '{name}' missing 'expression'"))?;
            let explicit_deps = match obj.get("dependents").or_else(|| obj.get("args")) {
                Some(v) => Some(resolve_real_ref_list(v, &format!("{name}_dep"), graph)?),
                None => None,
            };
            let (expression, dependents) = rewrite_named_formula(&name, &raw, explicit_deps)?;
            graph.formulas.insert(
                name.clone(),
                RooFormulaDef {
                    name: name.clone(),
                    expression: expression.clone(),
                    dependents: dependents.clone(),
                },
            );
            RooFuncDef::Formula {
                expression,
                dependents,
            }
        }
        "product" => {
            let fv = obj
                .get("factors")
                .or_else(|| obj.get("args"))
                .ok_or_else(|| format!("HS3 product function '{name}' missing 'factors'"))?;
            RooFuncDef::Product(resolve_real_ref_list(fv, &format!("{name}_f"), graph)?)
        }
        "sum" | "addition" => {
            let sv = obj
                .get("summands")
                .or_else(|| obj.get("terms"))
                .ok_or_else(|| format!("HS3 sum function '{name}' missing 'summands'"))?;
            RooFuncDef::Addition(resolve_real_ref_list(sv, &format!("{name}_s"), graph)?)
        }
        "linear" | "linear_var" => RooFuncDef::LinearVar {
            var: req_arg_field(obj, &["x", "var"], &name, "var", graph)?,
            slope: req_arg_field(obj, &["slope"], &name, "slope", graph)?,
            offset: req_arg_field(obj, &["offset"], &name, "offset", graph)?,
        },
        "recursive_fraction" => {
            let cv = obj
                .get("coeffs")
                .or_else(|| obj.get("coefficients"))
                .ok_or_else(|| format!("HS3 recursive_fraction '{name}' missing 'coeffs'"))?;
            RooFuncDef::RecursiveFraction(resolve_real_ref_list(cv, &format!("{name}_rf"), graph)?)
        }
        "process_normalization" | "process_norm" => {
            let nominal = match obj.get("nominal") {
                Some(v) => parse_finite_f64(v, &format!("HS3 process_normalization '{name}'.nominal"))?,
                None => 1.0,
            };
            let sym_log_kappas = match obj.get("sym_log_kappas") {
                Some(v) => parse_sym_log_kappas(v, &name)?,
                None => Vec::new(),
            };
            let asym_log_kappas = match obj.get("asym_log_kappas") {
                Some(v) => parse_asym_log_kappas(v, &name)?,
                None => Vec::new(),
            };
            let other_factors = match obj.get("other_factors") {
                Some(v) => resolve_real_ref_list(v, &format!("{name}_other"), graph)?,
                None => Vec::new(),
            };
            RooFuncDef::ProcessNormalization {
                nominal,
                sym_log_kappas,
                asym_log_kappas,
                other_factors,
            }
        }
        "asym_pow" => RooFuncDef::AsymPow {
            kappa_low: req_arg_field(obj, &["kappa_low"], &name, "kappa_low", graph)?,
            kappa_high: req_arg_field(obj, &["kappa_high"], &name, "kappa_high", graph)?,
            theta: req_arg_field(obj, &["theta"], &name, "theta", graph)?,
        },
        "unsupported" => {
            let class_name = req_nonempty_string(
                obj,
                "class_name",
                &format!("HS3 unsupported function '{name}'"),
            )?;
            let servers = match obj.get("servers") {
                Some(v) => parse_string_list(v, &format!("HS3 unsupported function '{name}'.servers"))?,
                None => Vec::new(),
            };
            RooFuncDef::Unsupported {
                class_name,
                servers,
            }
        }
        other => {
            return Err(format!(
                "HS3 function '{name}': unsupported function type '{other}'"
            ));
        }
    };

    graph.functions.insert(name, func);
    Ok(())
}

fn parse_hs3_distribution(
    val: &JsonValue,
    auto_register_discrete: bool,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "HS3 distribution entry must be an object".to_string())?;
    let name = req_nonempty_string(obj, "name", "HS3 distribution")?;
    let dtype = req_nonempty_string(obj, "type", &format!("HS3 distribution '{name}'"))?
        .to_ascii_lowercase();

    let pdf = match dtype.as_str() {
        "gaussian_dist" => RooPdfDef::Gaussian {
            x: req_arg_field(obj, &["x"], &name, "x", graph)?,
            mean: req_arg_field(obj, &["mean", "mu"], &name, "mean", graph)?,
            sigma: req_arg_field(obj, &["sigma"], &name, "sigma", graph)?,
        },
        "crystalball_dist" => RooPdfDef::CrystalBall {
            x: req_arg_field(obj, &["x", "m"], &name, "x", graph)?,
            mean: req_arg_field(obj, &["mean", "m0", "mu"], &name, "mean", graph)?,
            sigma: req_arg_field(obj, &["sigma"], &name, "sigma", graph)?,
            alpha: req_arg_field(obj, &["alpha"], &name, "alpha", graph)?,
            n: req_arg_field(obj, &["n"], &name, "n", graph)?,
        },
        "double_crystalball_dist" | "crystalball_double_sided_dist" => {
            let sigma_r = match obj.get("sigma_r").or_else(|| obj.get("sigma_R")) {
                Some(v) if !v.is_null() => {
                    Some(resolve_real_ref(v, &format!("{name}_sigma_r"), graph)?)
                }
                _ => None,
            };
            RooPdfDef::DoubleCrystalBall {
                x: req_arg_field(obj, &["x", "m"], &name, "x", graph)?,
                mean: req_arg_field(obj, &["mean", "m0", "x0", "mu"], &name, "mean", graph)?,
                sigma: req_arg_field(
                    obj,
                    &["sigma", "sigma_l", "sigma_L", "width"],
                    &name,
                    "sigma",
                    graph,
                )?,
                sigma_r,
                alpha_l: req_arg_field(
                    obj,
                    &["alpha_l", "alpha_L", "alpha1"],
                    &name,
                    "alpha_l",
                    graph,
                )?,
                n_l: req_arg_field(obj, &["n_l", "n_L", "n1"], &name, "n_l", graph)?,
                alpha_r: req_arg_field(
                    obj,
                    &["alpha_r", "alpha_R", "alpha2"],
                    &name,
                    "alpha_r",
                    graph,
                )?,
                n_r: req_arg_field(obj, &["n_r", "n_R", "n2"], &name, "n_r", graph)?,
            }
        }
        "voigtian_dist" => RooPdfDef::Voigtian {
            x: req_arg_field(obj, &["x"], &name, "x", graph)?,
            mean: req_arg_field(obj, &["mean", "mu"], &name, "mean", graph)?,
            width: req_arg_field(obj, &["width", "gamma"], &name, "width", graph)?,
            sigma: req_arg_field(obj, &["sigma"], &name, "sigma", graph)?,
        },
        "breitwigner_dist" => RooPdfDef::BreitWigner {
            x: req_arg_field(obj, &["x"], &name, "x", graph)?,
            mean: req_arg_field(obj, &["mean", "mu"], &name, "mean", graph)?,
            width: req_arg_field(obj, &["width", "gamma"], &name, "width", graph)?,
        },
        "landau_dist" => RooPdfDef::Landau {
            x: req_arg_field(obj, &["x"], &name, "x", graph)?,
            mean: req_arg_field(obj, &["mean", "mu"], &name, "mean", graph)?,
            sigma: req_arg_field(obj, &["sigma"], &name, "sigma", graph)?,
        },
        "argus_dist" => {
            let p = match obj.get("p") {
                Some(v) => resolve_real_ref(v, &format!("{name}_p"), graph)?,
                None => alloc_const_ref(0.5, &format!("{name}_p"), graph),
            };
            RooPdfDef::Argus {
                x: req_arg_field(obj, &["x", "m"], &name, "x", graph)?,
                m0: req_arg_field(obj, &["m0"], &name, "m0", graph)?,
                c: req_arg_field(obj, &["c"], &name, "c", graph)?,
                p,
            }
        }
        "exponential_dist" => {
            let negate = match obj.get("negate") {
                Some(v) => parse_bool(v, &format!("HS3 exponential_dist '{name}'.negate"))?,
                None => false,
            };
            RooPdfDef::Exponential {
                x: req_arg_field(obj, &["x"], &name, "x", graph)?,
                lambda: req_arg_field(obj, &["c", "lambda"], &name, "lambda", graph)?,
                negate,
            }
        }
        "sum_exp_dist" => {
            let x = req_arg_field(obj, &["x"], &name, "x", graph)?;
            let tv = obj
                .get("terms")
                .ok_or_else(|| format!("HS3 sum_exp_dist '{name}' missing 'terms'"))?;
            RooPdfDef::SumExp {
                x,
                terms: parse_sum_exp_terms(tv, &name, graph)?,
            }
        }
        "power_law_dist" | "power_dist" => RooPdfDef::PowerLaw {
            x: req_arg_field(obj, &["x"], &name, "x", graph)?,
            exponent: req_arg_field(obj, &["exponent", "c", "alpha"], &name, "exponent", graph)?,
        },
        "laurent_dist" => {
            let x = req_arg_field(obj, &["x"], &name, "x", graph)?;
            let tv = obj
                .get("terms")
                .ok_or_else(|| format!("HS3 laurent_dist '{name}' missing 'terms'"))?;
            RooPdfDef::Laurent {
                x,
                terms: parse_laurent_terms(tv, &name, graph)?,
            }
        }
        "dijet_dist" => {
            let x = req_arg_field(obj, &["x"], &name, "x", graph)?;
            let sqrt_s = req_f64_field(obj, "sqrt_s", &format!("HS3 dijet_dist '{name}'"))?;
            let pv = obj
                .get("params")
                .or_else(|| obj.get("coefficients"))
                .ok_or_else(|| format!("HS3 dijet_dist '{name}' missing 'params'"))?;
            RooPdfDef::Dijet {
                x,
                sqrt_s,
                params: resolve_real_ref_list(pv, &format!("{name}_p"), graph)?,
            }
        }
        "bernstein_poly_dist" => {
            let x = req_arg_field(obj, &["x"], &name, "x", graph)?;
            let cv = obj
                .get("coefficients")
                .or_else(|| obj.get("coeffs"))
                .ok_or_else(|| format!("HS3 bernstein_poly_dist '{name}' missing 'coefficients'"))?;
            let coeffs = resolve_real_ref_list(cv, &format!("{name}_c"), graph)?;
            let xmin = match obj.get("xmin") {
                Some(v) if !v.is_null() => Some(parse_finite_f64(v, &format!("HS3 '{name}'.xmin"))?),
                _ => None,
            };
            let xmax = match obj.get("xmax") {
                Some(v) if !v.is_null() => Some(parse_finite_f64(v, &format!("HS3 '{name}'.xmax"))?),
                _ => None,
            };
            let squared = match obj.get("squared") {
                Some(v) => parse_bool(v, &format!("HS3 '{name}'.squared"))?,
                None => false,
            };
            let implicit_c0 = match obj.get("implicit_c0") {
                Some(v) => parse_bool(v, &format!("HS3 '{name}'.implicit_c0"))?,
                None => false,
            };
            RooPdfDef::Bernstein {
                x,
                coeffs,
                xmin,
                xmax,
                squared,
                implicit_c0,
            }
        }
        "chebyshev_poly_dist" | "chebychev_poly_dist" => {
            let x = req_arg_field(obj, &["x"], &name, "x", graph)?;
            let cv = obj
                .get("coefficients")
                .or_else(|| obj.get("coeffs"))
                .ok_or_else(|| format!("HS3 chebyshev_poly_dist '{name}' missing 'coefficients'"))?;
            RooPdfDef::Chebychev {
                x,
                coeffs: resolve_real_ref_list(cv, &format!("{name}_c"), graph)?,
            }
        }
        "polynomial_dist" => {
            let x = req_arg_field(obj, &["x"], &name, "x", graph)?;
            let cv = obj
                .get("coefficients")
                .or_else(|| obj.get("coeffs"))
                .ok_or_else(|| format!("HS3 polynomial_dist '{name}' missing 'coefficients'"))?;
            let lowest_order = match obj.get("lowest_order") {
                Some(v) => parse_i32(v, &format!("HS3 polynomial_dist '{name}'.lowest_order"))?,
                None => 1,
            };
            RooPdfDef::Polynomial {
                x,
                coeffs: resolve_real_ref_list(cv, &format!("{name}_c"), graph)?,
                lowest_order,
            }
        }
        "generic_dist" => {
            let raw = opt_string(obj, "expression")?
                .or_else(|| opt_string(obj, "formula").ok().flatten())
                .ok_or_else(|| format!("HS3 generic_dist '{name}' missing 'expression'"))?;
            let explicit_deps = match obj.get("dependents").or_else(|| obj.get("args")) {
                Some(v) => Some(resolve_real_ref_list(v, &format!("{name}_dep"), graph)?),
                None => None,
            };
            let (formula, dependents) = rewrite_named_formula(&name, &raw, explicit_deps)?;
            RooPdfDef::GenericPdf {
                formula,
                dependents,
            }
        }
        "hist_dist" | "histogram_dist" => {
            let interpolation_order = match obj.get("interpolation_order") {
                Some(v) => parse_i32(v, &format!("HS3 hist_dist '{name}'.interpolation_order"))?,
                None => 0,
            };
            // Support both reference (`"data": "data_hist"`) and inline HS3 histogram object.
            let (observables, data_hist) = match obj.get("data").or_else(|| obj.get("data_hist")) {
                Some(JsonValue::String(dh_name)) => {
                    let obs = if let Some(ov) = obj.get("observables") {
                        parse_string_list(ov, &format!("HS3 hist_dist '{name}'.observables"))?
                    } else if let Some(av) = obj.get("axes") {
                        parse_hs3_axis_names(av, &format!("HS3 hist_dist '{name}'.axes"))?
                    } else if let Some(x) = opt_string(obj, "x")? {
                        vec![x]
                    } else if let Some(dh) = graph.data_hists.get(dh_name) {
                        dh.observables.clone()
                    } else {
                        return Err(format!(
                            "HS3 hist_dist '{name}' missing 'observables' / 'axes'"
                        ));
                    };
                    (obs, dh_name.clone())
                }
                Some(JsonValue::Object(inline_dh)) => {
                    let dh_name = format!("{name}_hist");
                    let dh = parse_hs3_binned_object(&dh_name, inline_dh)?;
                    let obs = dh.observables.clone();
                    graph.data_hists.insert(dh_name.clone(), dh);
                    (obs, dh_name)
                }
                _ => {
                    return Err(format!(
                        "HS3 hist_dist '{name}' missing 'data' (or 'data_hist')"
                    ))
                }
            };
            RooPdfDef::HistPdf {
                observables,
                data_hist,
                interpolation_order,
            }
        }
        "parametric_shape_bin_dist" => {
            let inner = req_nonempty_string(
                obj,
                "pdf",
                &format!("HS3 parametric_shape_bin_dist '{name}'"),
            )?;
            let observable = opt_string(obj, "observable")?
                .or_else(|| opt_string(obj, "x").ok().flatten())
                .ok_or_else(|| {
                    format!("HS3 parametric_shape_bin_dist '{name}' missing 'observable'")
                })?;
            let ev = obj
                .get("bin_edges")
                .or_else(|| obj.get("edges"))
                .ok_or_else(|| {
                    format!("HS3 parametric_shape_bin_dist '{name}' missing 'bin_edges'")
                })?;
            let bin_edges =
                parse_f64_list(ev, &format!("HS3 parametric_shape_bin_dist '{name}'.bin_edges"))?;
            RooPdfDef::ParametricShapeBinPdf {
                pdf: inner,
                observable,
                bin_edges,
            }
        }
        "sum_dist" | "mixture_dist" => {
            let sv = obj
                .get("summands")
                .or_else(|| obj.get("pdfs"))
                .ok_or_else(|| format!("HS3 sum_dist '{name}' missing 'summands'"))?;
            let pdfs = parse_string_list(sv, &format!("HS3 sum_dist '{name}'.summands"))?;
            let coeffs = match obj.get("coefficients").or_else(|| obj.get("coeffs")) {
                Some(v) => resolve_real_ref_list(v, &format!("{name}_c"), graph)?,
                None => Vec::new(),
            };
            let recursive = match obj.get("recursive") {
                Some(v) => parse_bool(v, &format!("HS3 sum_dist '{name}'.recursive"))?,
                None => false,
            };
            let extended = match obj.get("extended") {
                Some(v) => parse_bool(v, &format!("HS3 sum_dist '{name}'.extended"))?,
                None => coeffs.is_empty() || (!recursive && coeffs.len() == pdfs.len()),
            };
            RooPdfDef::AddPdf {
                pdfs,
                coeffs,
                recursive,
                extended,
            }
        }
        "extended_dist" | "extend_dist" => {
            let inner = req_nonempty_string(obj, "pdf", &format!("HS3 extended_dist '{name}'"))?;
            let norm = req_arg_field(obj, &["norm", "yield", "n"], &name, "norm", graph)?;
            RooPdfDef::ExtendPdf { pdf: inner, norm }
        }
        "product_dist" => {
            let fv = obj
                .get("factors")
                .or_else(|| obj.get("pdfs"))
                .ok_or_else(|| format!("HS3 product_dist '{name}' missing 'factors'"))?;
            let pdfs = parse_string_list(fv, &format!("HS3 product_dist '{name}'.factors"))?;
            let conditional_obs = match obj
                .get("conditional_observables")
                .or_else(|| obj.get("conditional_obs"))
            {
                Some(v) => parse_conditional_obs(v, &name)?,
                None => Vec::new(),
            };
            RooPdfDef::ProdPdf {
                pdfs,
                conditional_obs,
            }
        }
        "simultaneous_dist" => {
            let index_cat = opt_string(obj, "index_cat")?
                .or_else(|| opt_string(obj, "category").ok().flatten())
                .unwrap_or_else(|| format!("{name}_cat"));
            let ch_val = obj
                .get("channels")
                .or_else(|| obj.get("channel_pdfs"))
                .ok_or_else(|| format!("HS3 simultaneous_dist '{name}' missing 'channels'"))?;
            let channel_pdfs = parse_channel_pdfs(ch_val, &name)?;
            // Auto-create category if not explicitly declared in `misc.categories`.
            if !graph.categories.contains_key(&index_cat) {
                let states: Vec<(String, i32)> = channel_pdfs
                    .iter()
                    .enumerate()
                    .map(|(i, (lbl, _))| (lbl.clone(), i as i32))
                    .collect();
                graph.categories.insert(
                    index_cat.clone(),
                    RooCatDef {
                        name: index_cat.clone(),
                        states,
                        index: 0,
                    },
                );
            }
            RooPdfDef::Simultaneous {
                index_cat,
                channel_pdfs,
            }
        }
        "multi_pdf_dist" => {
            let cat = opt_string(obj, "category")?
                .or_else(|| opt_string(obj, "cat").ok().flatten())
                .or_else(|| opt_string(obj, "index_cat").ok().flatten())
                .ok_or_else(|| format!("HS3 multi_pdf_dist '{name}' missing 'category'"))?;
            let pv = obj
                .get("pdfs")
                .or_else(|| obj.get("summands"))
                .ok_or_else(|| format!("HS3 multi_pdf_dist '{name}' missing 'pdfs'"))?;
            let pdfs = parse_string_list(pv, &format!("HS3 multi_pdf_dist '{name}'.pdfs"))?;
            let correction = match obj.get("correction").or_else(|| obj.get("c_factor")) {
                Some(v) => parse_finite_f64(v, &format!("HS3 multi_pdf_dist '{name}'.correction"))?,
                None => 0.5,
            };
            let per_pdf_corrections = match obj.get("per_pdf_corrections") {
                Some(v) => {
                    parse_f64_list(v, &format!("HS3 multi_pdf_dist '{name}'.per_pdf_corrections"))?
                }
                None => Vec::new(),
            };
            if !graph.categories.contains_key(&cat) {
                let states: Vec<(String, i32)> = pdfs
                    .iter()
                    .enumerate()
                    .map(|(i, p)| (p.clone(), i as i32))
                    .collect();
                graph.categories.insert(
                    cat.clone(),
                    RooCatDef {
                        name: cat.clone(),
                        states,
                        index: 0,
                    },
                );
            }
            if auto_register_discrete {
                push_unique(&mut graph.discrete_params, cat.clone());
            }
            RooPdfDef::MultiPdf {
                cat,
                pdfs,
                correction,
                per_pdf_corrections,
            }
        }
        "fft_conv_dist" => {
            let x = req_arg_field(obj, &["x", "observable"], &name, "x", graph)?;
            let pdf1 = opt_string(obj, "pdf1")?
                .or_else(|| opt_string(obj, "physics").ok().flatten())
                .ok_or_else(|| format!("HS3 fft_conv_dist '{name}' missing 'pdf1'"))?;
            let pdf2 = opt_string(obj, "pdf2")?
                .or_else(|| opt_string(obj, "resolution").ok().flatten())
                .ok_or_else(|| format!("HS3 fft_conv_dist '{name}' missing 'pdf2'"))?;
            let buffer_fraction = match obj.get("buffer_fraction") {
                Some(v) => parse_finite_f64(v, &format!("HS3 fft_conv_dist '{name}'.buffer_fraction"))?,
                None => crate::pdfs::DEFAULT_BUFFER_FRACTION,
            };
            let buffer_strategy = match obj.get("buffer_strategy") {
                Some(v) => parse_i32(v, &format!("HS3 fft_conv_dist '{name}'.buffer_strategy"))?,
                None => 0,
            };
            let n_bins = match obj.get("n_bins") {
                Some(v) if !v.is_null() => {
                    let raw = parse_i32(v, &format!("HS3 fft_conv_dist '{name}'.n_bins"))?;
                    let nb = usize::try_from(raw)
                        .map_err(|_| format!("HS3 fft_conv_dist '{name}'.n_bins must be >= 0"))?;
                    Some(crate::pdfs::normalize_fft_bins(nb)?)
                }
                _ => None,
            };
            let shift1 = match obj.get("shift1") {
                Some(v) => parse_finite_f64(v, &format!("HS3 fft_conv_dist '{name}'.shift1"))?,
                None => 0.0,
            };
            let shift2 = match obj.get("shift2") {
                Some(v) => parse_finite_f64(v, &format!("HS3 fft_conv_dist '{name}'.shift2"))?,
                None => 0.0,
            };
            let cache_obs = match obj.get("cache_obs") {
                Some(v) => parse_string_list(v, &format!("HS3 fft_conv_dist '{name}'.cache_obs"))?,
                None => Vec::new(),
            };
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
            }
        }
        "fast_vertical_interp_hist_2d_dist" => {
            let x = req_arg_field(obj, &["x"], &name, "x", graph)?;
            let y = req_arg_field(obj, &["y"], &name, "y", graph)?;
            let coefs = match obj.get("coefs").or_else(|| obj.get("coefficients")) {
                Some(v) => resolve_real_ref_list(v, &format!("{name}_c"), graph)?,
                None => Vec::new(),
            };
            let funcs = match obj.get("funcs").or_else(|| obj.get("pdfs")) {
                Some(v) => parse_string_list(
                    v,
                    &format!("HS3 fast_vertical_interp_hist_2d_dist '{name}'.funcs"),
                )?,
                None => Vec::new(),
            };
            let smooth_region = match obj.get("smooth_region") {
                Some(v) => parse_finite_f64(
                    v,
                    &format!("HS3 fast_vertical_interp_hist_2d_dist '{name}'.smooth_region"),
                )?,
                None => 1.0,
            };
            let smooth_algo = match obj.get("smooth_algo") {
                Some(v) => parse_i32(
                    v,
                    &format!("HS3 fast_vertical_interp_hist_2d_dist '{name}'.smooth_algo"),
                )?,
                None => 1,
            };
            let conditional = match obj.get("conditional") {
                Some(v) => parse_bool(
                    v,
                    &format!("HS3 fast_vertical_interp_hist_2d_dist '{name}'.conditional"),
                )?,
                None => false,
            };
            let inline_x_edges = match obj.get("x_edges") {
                Some(v) => parse_f64_list(v, &format!("HS3 '{name}'.x_edges"))?,
                None => Vec::new(),
            };
            let inline_y_edges = match obj.get("y_edges") {
                Some(v) => parse_f64_list(v, &format!("HS3 '{name}'.y_edges"))?,
                None => Vec::new(),
            };
            let inline_nominal = match obj.get("nominal") {
                Some(v) => parse_f64_list(v, &format!("HS3 '{name}'.nominal"))?,
                None => Vec::new(),
            };
            let parse_nested_f64 = |key: &str| -> Result<Vec<Vec<f64>>, String> {
                match obj.get(key) {
                    Some(JsonValue::Array(rows)) => {
                        let mut out = Vec::with_capacity(rows.len());
                        for (i, row) in rows.iter().enumerate() {
                            out.push(parse_f64_list(row, &format!("HS3 '{name}'.{key}[{i}]"))?);
                        }
                        Ok(out)
                    }
                    None => Ok(Vec::new()),
                    _ => Err(format!("HS3 '{name}'.{key} must be an array of float arrays")),
                }
            };
            let inline_morph_diffs = parse_nested_f64("morph_diffs")?;
            let inline_morph_sums = parse_nested_f64("morph_sums")?;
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
            }
        }
        "mod_z_dist" => {
            let x = req_arg_field(obj, &["x"], &name, "x", graph)?;
            let a = req_arg_field(obj, &["a"], &name, "a", graph)?;
            let opt_arg = |key: &str, graph: &mut RooWorkspaceGraph| -> Result<Option<String>, String> {
                match obj.get(key) {
                    Some(v) if !v.is_null() => {
                        Ok(Some(resolve_real_ref(v, &format!("{name}_{key}"), graph)?))
                    }
                    _ => Ok(None),
                }
            };
            let b = opt_arg("b", graph)?;
            let c = opt_arg("c", graph)?;
            let m = opt_arg("m", graph)?;
            let w = opt_arg("w", graph)?;
            let bern_coeffs = match obj
                .get("bern_coeffs")
                .or_else(|| obj.get("coefficients"))
            {
                Some(v) => resolve_real_ref_list(v, &format!("{name}_bc"), graph)?,
                None => Vec::new(),
            };
            let xmin = match obj.get("xmin") {
                Some(v) if !v.is_null() => Some(parse_finite_f64(v, &format!("HS3 mod_z_dist '{name}'.xmin"))?),
                _ => None,
            };
            let xmax = match obj.get("xmax") {
                Some(v) if !v.is_null() => Some(parse_finite_f64(v, &format!("HS3 mod_z_dist '{name}'.xmax"))?),
                _ => None,
            };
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
            }
        }
        "sum_two_exp_dist" => {
            let x = req_arg_field(obj, &["x"], &name, "x", graph)?;
            let a1 = req_arg_field(obj, &["a1"], &name, "a1", graph)?;
            let a2 = req_arg_field(obj, &["a2"], &name, "a2", graph)?;
            let f = req_arg_field(obj, &["f", "fraction"], &name, "f", graph)?;
            let m = match obj.get("m") {
                Some(v) if !v.is_null() => {
                    Some(resolve_real_ref(v, &format!("{name}_m"), graph)?)
                }
                _ => None,
            };
            let offset = match obj.get("offset") {
                Some(v) => parse_bool(v, &format!("HS3 sum_two_exp_dist '{name}'.offset"))?,
                None => true,
            };
            RooPdfDef::SumTwoExp {
                x,
                a1,
                a2,
                f,
                m,
                offset,
            }
        }
        "unsupported_dist" => {
            let class_name = req_nonempty_string(
                obj,
                "class_name",
                &format!("HS3 unsupported_dist '{name}'"),
            )?;
            let servers = match obj.get("servers") {
                Some(v) => parse_string_list(v, &format!("HS3 unsupported_dist '{name}'.servers"))?,
                None => Vec::new(),
            };
            RooPdfDef::Unsupported {
                class_name,
                servers,
            }
        }
        other => {
            return Err(format!(
                "HS3 distribution '{name}': unsupported distribution type '{other}'"
            ));
        }
    };

    graph.pdfs.insert(name, pdf);
    Ok(())
}

fn parse_hs3_data(
    val: &JsonValue,
    base_dir: Option<&Path>,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "HS3 data entry must be an object".to_string())?;
    let name = req_nonempty_string(obj, "name", "HS3 data")?;
    let dtype = req_nonempty_string(obj, "type", &format!("HS3 data '{name}'"))?
        .to_ascii_lowercase();

    match dtype.as_str() {
        "unbinned" => {
            if opt_string(obj, "root_file")?.is_some()
                || opt_string(obj, "csv")?.is_some()
                || opt_string(obj, "tsv")?.is_some()
            {
                let ds = parse_decl_dataset(val, base_dir, graph)?;
                graph.datasets.insert(ds.name.clone(), ds);
                return Ok(());
            }
            let observables = if let Some(av) = obj.get("axes") {
                parse_hs3_axis_names(av, &format!("HS3 data '{name}'.axes"))?
            } else if let Some(ov) = obj.get("observables") {
                parse_string_list(ov, &format!("HS3 data '{name}'.observables"))?
            } else {
                Vec::new()
            };
            // Ensure any axes declared inline with min/max exist in graph.variables if missing.
            if let Some(axes_arr) = obj.get("axes").and_then(JsonValue::as_array) {
                for ax_val in axes_arr {
                    if let Some(ax) = ax_val.as_object() {
                        if let Some(aname) = opt_string(ax, "name")? {
                            if !graph.variables.contains_key(&aname) {
                                let lo = match ax.get("min") {
                                    Some(v) if !v.is_null() => {
                                        parse_f64_bound(v, UNBOUNDED_MIN, "HS3 data axis min")?
                                    }
                                    _ => UNBOUNDED_MIN,
                                };
                                let hi = match ax.get("max") {
                                    Some(v) if !v.is_null() => {
                                        parse_f64_bound(v, UNBOUNDED_MAX, "HS3 data axis max")?
                                    }
                                    _ => UNBOUNDED_MAX,
                                };
                                graph.variables.insert(
                                    aname.clone(),
                                    RooVarDef {
                                        name: aname,
                                        title: String::new(),
                                        value: if lo > UNBOUNDED_MIN * 0.5 && hi < UNBOUNDED_MAX * 0.5
                                        {
                                            0.5 * (lo + hi)
                                        } else {
                                            0.0
                                        },
                                        min: lo,
                                        max: hi,
                                        error: 0.0,
                                        constant: false,
                                        bins: None,
                                    },
                                );
                            }
                        }
                    }
                }
            }
            let columns = if let Some(ev) = obj.get("entries") {
                parse_row_matrix(ev, observables.len(), &format!("HS3 data '{name}'.entries"))?
            } else if let Some(cv) = obj.get("columns") {
                let cmap = cv.as_object().ok_or_else(|| {
                    format!("HS3 data '{name}'.columns must be a map")
                })?;
                let mut cols = Vec::with_capacity(observables.len());
                for o in &observables {
                    let v = cmap.get(o).ok_or_else(|| {
                        format!("HS3 data '{name}': missing column '{o}'")
                    })?;
                    cols.push(parse_f64_list(v, &format!("HS3 data '{name}'.columns.{o}"))?);
                }
                cols
            } else {
                vec![Vec::new(); observables.len()]
            };
            let cat_columns = match obj
                .get("cat_columns")
                .or_else(|| obj.get("category_columns"))
            {
                Some(v) => parse_inline_cat_columns(v, &name, graph)?,
                None => Vec::new(),
            };
            let weights = match obj.get("weights") {
                Some(v) if !v.is_null() => {
                    Some(parse_f64_list(v, &format!("HS3 data '{name}'.weights"))?)
                }
                _ => None,
            };
            let ds = finalize_dataset(name.clone(), observables, columns, cat_columns, weights)?;
            graph.datasets.insert(name, ds);
        }
        "binned" => {
            let dh = parse_hs3_binned_object(&name, obj)?;
            // Ensure binned data axes exist as variables/categories if not already declared.
            for (obs, edges) in dh.observables.iter().zip(dh.bin_edges.iter()) {
                if !graph.variables.contains_key(obs) && !graph.categories.contains_key(obs) {
                    let lo = edges.first().copied().unwrap_or(0.0);
                    let hi = edges.last().copied().unwrap_or(lo + 1.0);
                    graph.variables.insert(
                        obs.clone(),
                        RooVarDef {
                            name: obs.clone(),
                            title: String::new(),
                            value: 0.5 * (lo + hi),
                            min: lo,
                            max: hi,
                            error: 0.0,
                            constant: false,
                            bins: Some(RooBinning::Variable {
                                edges: edges.clone(),
                            }),
                        },
                    );
                }
            }
            graph.data_hists.insert(name, dh);
        }
        "point" => {
            let (observables, values) = if let Some(val_v) = obj.get("value") {
                let x = parse_finite_f64(val_v, &format!("HS3 point data '{name}'.value"))?;
                let obs_name = if let Some(av) = obj.get("axes") {
                    let names = parse_hs3_axis_names(av, &format!("HS3 point data '{name}'.axes"))?;
                    names.into_iter().next().unwrap_or_else(|| name.clone())
                } else if let Some(o) = opt_string(obj, "observable")? {
                    o
                } else {
                    name.clone()
                };
                (vec![obs_name], vec![x])
            } else if let Some(vals_v) = obj.get("values") {
                let vals = parse_f64_list(vals_v, &format!("HS3 point data '{name}'.values"))?;
                let obs = if let Some(av) = obj.get("axes") {
                    parse_hs3_axis_names(av, &format!("HS3 point data '{name}'.axes"))?
                } else {
                    return Err(format!(
                        "HS3 point data '{name}' with 'values' requires 'axes'"
                    ));
                };
                if obs.len() != vals.len() {
                    return Err(format!(
                        "HS3 point data '{name}': axes length {} != values length {}",
                        obs.len(),
                        vals.len()
                    ));
                }
                (obs, vals)
            } else {
                return Err(format!(
                    "HS3 point data '{name}' missing 'value' (or 'values')"
                ));
            };
            for (o, &v) in observables.iter().zip(values.iter()) {
                if let Some(existing) = graph.variables.get_mut(o) {
                    existing.value = v;
                } else {
                    graph.variables.insert(
                        o.clone(),
                        RooVarDef {
                            name: o.clone(),
                            title: String::new(),
                            value: v,
                            min: UNBOUNDED_MIN,
                            max: UNBOUNDED_MAX,
                            error: 0.0,
                            constant: true,
                            bins: None,
                        },
                    );
                }
            }
            let columns: Vec<Vec<f64>> = values.into_iter().map(|v| vec![v]).collect();
            let ds = finalize_dataset(name.clone(), observables, columns, Vec::new(), None)?;
            graph.datasets.insert(name, ds);
        }
        other => {
            return Err(format!(
                "HS3 data '{name}': unsupported data type '{other}' (expected 'unbinned', 'binned', or 'point')"
            ));
        }
    }
    Ok(())
}

fn parse_hs3_binned_object(
    name: &str,
    obj: &JsonMap<String, JsonValue>,
) -> Result<RooDataHistDef, String> {
    let axes_arr = obj
        .get("axes")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("HS3 binned data '{name}' missing 'axes' array"))?;
    if axes_arr.is_empty() {
        return Err(format!("HS3 binned data '{name}': 'axes' cannot be empty"));
    }
    let mut observables = Vec::with_capacity(axes_arr.len());
    let mut bin_edges = Vec::with_capacity(axes_arr.len());
    let mut expected_bins: usize = 1;
    for (ai, ax_val) in axes_arr.iter().enumerate() {
        let ax = ax_val
            .as_object()
            .ok_or_else(|| format!("HS3 binned data '{name}'.axes[{ai}] must be an object"))?;
        let aname = req_nonempty_string(ax, "name", &format!("HS3 binned data '{name}'.axes[{ai}]"))?;
        let edges = if let Some(ev) = ax.get("edges") {
            let e = parse_f64_list(ev, &format!("HS3 binned data '{name}'.axes[{ai}].edges"))?;
            validate_strictly_increasing(
                &e,
                &format!("HS3 binned data '{name}'.axes[{ai}].edges"),
            )?;
            e
        } else if let Some(nbv) = ax.get("nbins") {
            let nbins = parse_usize(nbv, &format!("HS3 binned data '{name}'.axes[{ai}].nbins"))?;
            if nbins == 0 {
                return Err(format!("HS3 binned data '{name}'.axes[{ai}]: nbins must be >= 1"));
            }
            let lo = req_f64_field(ax, "min", &format!("HS3 binned data '{name}'.axes[{ai}]"))?;
            let hi = req_f64_field(ax, "max", &format!("HS3 binned data '{name}'.axes[{ai}]"))?;
            if lo >= hi {
                return Err(format!(
                    "HS3 binned data '{name}'.axes[{ai}]: min ({lo}) must be < max ({hi})"
                ));
            }
            RooBinning::Uniform { nbins, lo, hi }.edges()
        } else {
            return Err(format!(
                "HS3 binned data '{name}'.axes[{ai}] ('{aname}') requires 'edges' or 'nbins'/'min'/'max'"
            ));
        };
        let nb = edges.len().saturating_sub(1);
        expected_bins = expected_bins
            .checked_mul(nb)
            .ok_or_else(|| format!("HS3 binned data '{name}': bin count overflow"))?;
        observables.push(aname);
        bin_edges.push(edges);
    }

    let contents_v = obj
        .get("contents")
        .or_else(|| obj.get("weights"))
        .or_else(|| obj.get("counts"))
        .ok_or_else(|| format!("HS3 binned data '{name}' missing 'contents'"))?;
    let weights = parse_f64_list(contents_v, &format!("HS3 binned data '{name}'.contents"))?;
    if weights.len() != expected_bins {
        return Err(format!(
            "HS3 binned data '{name}': contents length {} != expected bin count {expected_bins}",
            weights.len()
        ));
    }

    let sumw2 = if let Some(sw2_v) = obj.get("sumw2") {
        let s = parse_f64_list(sw2_v, &format!("HS3 binned data '{name}'.sumw2"))?;
        if s.len() != weights.len() {
            return Err(format!(
                "HS3 binned data '{name}': sumw2 length {} != contents length {}",
                s.len(),
                weights.len()
            ));
        }
        s
    } else if let Some(err_v) = obj.get("errors") {
        let errs = parse_f64_list(err_v, &format!("HS3 binned data '{name}'.errors"))?;
        if errs.len() != weights.len() {
            return Err(format!(
                "HS3 binned data '{name}': errors length {} != contents length {}",
                errs.len(),
                weights.len()
            ));
        }
        errs.into_iter().map(|e| e * e).collect()
    } else {
        weights.clone()
    };

    let sum_entries = kahan_sum(&weights);
    Ok(RooDataHistDef {
        name: name.to_string(),
        observables,
        bin_edges,
        weights,
        sumw2,
        sum_entries,
    })
}

fn parse_hs3_axis_names(val: &JsonValue, ctx: &str) -> Result<Vec<String>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx} must be an array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        if let Some(s) = item.as_str() {
            out.push(s.to_string());
        } else if let Some(o) = item.as_object() {
            out.push(req_nonempty_string(o, "name", &format!("{ctx}[{i}]"))?);
        } else {
            return Err(format!("{ctx}[{i}] must be an axis object or name string"));
        }
    }
    Ok(out)
}

// =============================================================================
// HS3 v0.2 JSON Exporter (`export_hs3_json`)
// =============================================================================

fn build_hs3_json_value(graph: &RooWorkspaceGraph) -> Result<JsonValue, String> {
    let mut root = JsonMap::new();

    // 1. metadata
    let mut meta = JsonMap::new();
    meta.insert("hs3_version".to_string(), JsonValue::String("0.2".to_string()));
    meta.insert("name".to_string(), JsonValue::String(graph.name.clone()));
    if !graph.title.is_empty() {
        meta.insert("title".to_string(), JsonValue::String(graph.title.clone()));
    }
    root.insert("metadata".to_string(), JsonValue::Object(meta));

    // 2. domains (all variable bounds & binnings)
    let mut axes = Vec::with_capacity(graph.variables.len());
    for var in graph.variables.values() {
        let mut ax = JsonMap::new();
        ax.insert("name".to_string(), JsonValue::String(var.name.clone()));
        ax.insert("min".to_string(), json_f64(var.min)?);
        ax.insert("max".to_string(), json_f64(var.max)?);
        match &var.bins {
            Some(RooBinning::Uniform { nbins, lo, hi }) => {
                ax.insert("nbins".to_string(), JsonValue::Number(JsonNumber::from(*nbins)));
                if (*lo - var.min).abs() > 0.0 {
                    ax.insert("binning_min".to_string(), json_f64(*lo)?);
                }
                if (*hi - var.max).abs() > 0.0 {
                    ax.insert("binning_max".to_string(), json_f64(*hi)?);
                }
            }
            Some(RooBinning::Variable { edges }) => {
                ax.insert("edges".to_string(), json_f64_vec(edges)?);
            }
            None => {}
        }
        axes.push(JsonValue::Object(ax));
    }
    let mut default_domain = JsonMap::new();
    default_domain.insert(
        "name".to_string(),
        JsonValue::String("default_domain".to_string()),
    );
    default_domain.insert(
        "type".to_string(),
        JsonValue::String("product_domain".to_string()),
    );
    default_domain.insert("axes".to_string(), JsonValue::Array(axes));
    root.insert(
        "domains".to_string(),
        JsonValue::Array(vec![JsonValue::Object(default_domain)]),
    );

    // 3. parameter_points (live values + snapshots)
    let mut param_points = Vec::new();
    let mut live_params = Vec::with_capacity(graph.variables.len());
    for var in graph.variables.values() {
        live_params.push(export_hs3_var_param(var, false)?);
    }
    let mut default_pp = JsonMap::new();
    default_pp.insert(
        "name".to_string(),
        JsonValue::String("default_values".to_string()),
    );
    default_pp.insert("parameters".to_string(), JsonValue::Array(live_params));
    param_points.push(JsonValue::Object(default_pp));

    for (snap_name, snap_vars) in &graph.snapshots {
        let mut sp = Vec::with_capacity(snap_vars.len());
        for var in snap_vars {
            sp.push(export_hs3_var_param(var, true)?);
        }
        let mut pp = JsonMap::new();
        pp.insert("name".to_string(), JsonValue::String(snap_name.clone()));
        pp.insert("is_snapshot".to_string(), JsonValue::Bool(true));
        pp.insert("parameters".to_string(), JsonValue::Array(sp));
        param_points.push(JsonValue::Object(pp));
    }
    root.insert("parameter_points".to_string(), JsonValue::Array(param_points));

    // 4. functions (also emit any formula present in graph.formulas but missing from graph.functions)
    let mut funcs = Vec::new();
    for (fname, fdef) in &graph.functions {
        funcs.push(export_hs3_function(fname, fdef)?);
    }
    for (fname, form) in &graph.formulas {
        if !graph.functions.contains_key(fname) {
            let fdef = RooFuncDef::Formula {
                expression: form.expression.clone(),
                dependents: form.dependents.clone(),
            };
            funcs.push(export_hs3_function(fname, &fdef)?);
        }
    }
    root.insert("functions".to_string(), JsonValue::Array(funcs));

    // 5. distributions (PDFs)
    let mut dists = Vec::with_capacity(graph.pdfs.len());
    for (pname, pdef) in &graph.pdfs {
        dists.push(export_hs3_pdf(pname, pdef)?);
    }
    root.insert("distributions".to_string(), JsonValue::Array(dists));

    // 6. data (unbinned RooDataSets + binned RooDataHists)
    let mut data_items = Vec::with_capacity(graph.datasets.len() + graph.data_hists.len());
    for ds in graph.datasets.values() {
        data_items.push(export_hs3_dataset(ds, graph)?);
    }
    for dh in graph.data_hists.values() {
        data_items.push(export_hs3_data_hist(dh)?);
    }
    root.insert("data".to_string(), JsonValue::Array(data_items));

    // 7. likelihoods & analyses (ModelConfigs)
    let mut likelihoods = Vec::with_capacity(graph.model_configs.len());
    let mut analyses = Vec::with_capacity(graph.model_configs.len());
    for mc in &graph.model_configs {
        let lh_name = format!("{}_likelihood", mc.name);
        let mut lh = JsonMap::new();
        lh.insert("name".to_string(), JsonValue::String(lh_name.clone()));
        let dists_vec: Vec<JsonValue> = mc
            .pdf
            .iter()
            .map(|p| JsonValue::String(p.clone()))
            .collect();
        lh.insert("distributions".to_string(), JsonValue::Array(dists_vec));
        let data_key = format!("{}_data", mc.name);
        let data_vec: Vec<JsonValue> = graph
            .named_sets
            .get(&data_key)
            .map(|list| list.iter().map(|d| JsonValue::String(d.clone())).collect())
            .unwrap_or_default();
        lh.insert("data".to_string(), JsonValue::Array(data_vec));
        likelihoods.push(JsonValue::Object(lh));

        let mut an = JsonMap::new();
        an.insert("name".to_string(), JsonValue::String(mc.name.clone()));
        an.insert("likelihood".to_string(), JsonValue::String(lh_name));
        an.insert(
            "domains".to_string(),
            JsonValue::Array(vec![JsonValue::String("default_domain".to_string())]),
        );
        an.insert(
            "init".to_string(),
            JsonValue::String("default_values".to_string()),
        );
        an.insert(
            "parameters_of_interest".to_string(),
            json_string_vec(&mc.pois),
        );
        an.insert("observables".to_string(), json_string_vec(&mc.observables));
        an.insert("nuisances".to_string(), json_string_vec(&mc.nuisances));
        an.insert(
            "global_observables".to_string(),
            json_string_vec(&mc.global_observables),
        );
        analyses.push(JsonValue::Object(an));
    }
    root.insert("likelihoods".to_string(), JsonValue::Array(likelihoods));
    root.insert("analyses".to_string(), JsonValue::Array(analyses));

    // 8. misc (categories, named_sets, discrete_params for exact lossless round-trip)
    let mut misc = JsonMap::new();
    let mut cats = Vec::with_capacity(graph.categories.len());
    for cat in graph.categories.values() {
        let mut cobj = JsonMap::new();
        cobj.insert("name".to_string(), JsonValue::String(cat.name.clone()));
        let states: Vec<JsonValue> = cat
            .states
            .iter()
            .map(|(lbl, idx)| {
                JsonValue::Array(vec![
                    JsonValue::String(lbl.clone()),
                    JsonValue::Number(JsonNumber::from(*idx)),
                ])
            })
            .collect();
        cobj.insert("states".to_string(), JsonValue::Array(states));
        cobj.insert("index".to_string(), JsonValue::Number(JsonNumber::from(cat.index)));
        cats.push(JsonValue::Object(cobj));
    }
    if !cats.is_empty() {
        misc.insert("categories".to_string(), JsonValue::Array(cats));
    }
    if !graph.named_sets.is_empty() {
        let mut ns = JsonMap::new();
        for (k, v) in &graph.named_sets {
            ns.insert(k.clone(), json_string_vec(v));
        }
        misc.insert("named_sets".to_string(), JsonValue::Object(ns));
    }
    misc.insert(
        "discrete_params".to_string(),
        json_string_vec(&graph.discrete_params),
    );
    root.insert("misc".to_string(), JsonValue::Object(misc));

    Ok(JsonValue::Object(root))
}

fn export_hs3_var_param(var: &RooVarDef, include_bounds: bool) -> Result<JsonValue, String> {
    let mut p = JsonMap::new();
    p.insert("name".to_string(), JsonValue::String(var.name.clone()));
    if !var.title.is_empty() {
        p.insert("title".to_string(), JsonValue::String(var.title.clone()));
    }
    p.insert("value".to_string(), json_f64(var.value)?);
    p.insert("const".to_string(), JsonValue::Bool(var.constant));
    if var.error > 0.0 {
        p.insert("error".to_string(), json_f64(var.error)?);
    }
    if include_bounds {
        p.insert("min".to_string(), json_f64(var.min)?);
        p.insert("max".to_string(), json_f64(var.max)?);
        match &var.bins {
            Some(RooBinning::Uniform { nbins, lo, hi }) => {
                p.insert("nbins".to_string(), JsonValue::Number(JsonNumber::from(*nbins)));
                if (*lo - var.min).abs() > 0.0 {
                    p.insert("binning_min".to_string(), json_f64(*lo)?);
                }
                if (*hi - var.max).abs() > 0.0 {
                    p.insert("binning_max".to_string(), json_f64(*hi)?);
                }
            }
            Some(RooBinning::Variable { edges }) => {
                p.insert("edges".to_string(), json_f64_vec(edges)?);
            }
            None => {}
        }
    }
    Ok(JsonValue::Object(p))
}

fn export_hs3_function(name: &str, fdef: &RooFuncDef) -> Result<JsonValue, String> {
    let mut o = JsonMap::new();
    o.insert("name".to_string(), JsonValue::String(name.to_string()));
    match fdef {
        RooFuncDef::Const(v) => {
            o.insert("type".to_string(), JsonValue::String("constant".to_string()));
            o.insert("value".to_string(), json_f64(*v)?);
        }
        RooFuncDef::Formula {
            expression,
            dependents,
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("generic_function".to_string()),
            );
            o.insert(
                "expression".to_string(),
                JsonValue::String(expression.clone()),
            );
            o.insert("dependents".to_string(), json_string_vec(dependents));
        }
        RooFuncDef::Product(factors) => {
            o.insert("type".to_string(), JsonValue::String("product".to_string()));
            o.insert("factors".to_string(), json_string_vec(factors));
        }
        RooFuncDef::Addition(terms) => {
            o.insert("type".to_string(), JsonValue::String("sum".to_string()));
            o.insert("summands".to_string(), json_string_vec(terms));
        }
        RooFuncDef::LinearVar { var, slope, offset } => {
            o.insert("type".to_string(), JsonValue::String("linear".to_string()));
            o.insert("x".to_string(), JsonValue::String(var.clone()));
            o.insert("slope".to_string(), JsonValue::String(slope.clone()));
            o.insert("offset".to_string(), JsonValue::String(offset.clone()));
        }
        RooFuncDef::RecursiveFraction(items) => {
            o.insert(
                "type".to_string(),
                JsonValue::String("recursive_fraction".to_string()),
            );
            o.insert("coeffs".to_string(), json_string_vec(items));
        }
        RooFuncDef::ProcessNormalization {
            nominal,
            sym_log_kappas,
            asym_log_kappas,
            other_factors,
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("process_normalization".to_string()),
            );
            o.insert("nominal".to_string(), json_f64(*nominal)?);
            let mut syms = Vec::with_capacity(sym_log_kappas.len());
            for (p, lk) in sym_log_kappas {
                syms.push(JsonValue::Array(vec![
                    JsonValue::String(p.clone()),
                    json_f64(*lk)?,
                ]));
            }
            o.insert("sym_log_kappas".to_string(), JsonValue::Array(syms));
            let mut asyms = Vec::with_capacity(asym_log_kappas.len());
            for (p, lo, hi) in asym_log_kappas {
                asyms.push(JsonValue::Array(vec![
                    JsonValue::String(p.clone()),
                    json_f64(*lo)?,
                    json_f64(*hi)?,
                ]));
            }
            o.insert("asym_log_kappas".to_string(), JsonValue::Array(asyms));
            o.insert("other_factors".to_string(), json_string_vec(other_factors));
        }
        RooFuncDef::AsymPow {
            kappa_low,
            kappa_high,
            theta,
        } => {
            o.insert("type".to_string(), JsonValue::String("asym_pow".to_string()));
            o.insert("kappa_low".to_string(), JsonValue::String(kappa_low.clone()));
            o.insert(
                "kappa_high".to_string(),
                JsonValue::String(kappa_high.clone()),
            );
            o.insert("theta".to_string(), JsonValue::String(theta.clone()));
        }
        RooFuncDef::Spline1D {
            x,
            xs,
            ys,
            interp_type,
        } => {
            o.insert("type".to_string(), JsonValue::String("spline_1d".to_string()));
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("xs".to_string(), json_f64_vec(xs)?);
            o.insert("ys".to_string(), json_f64_vec(ys)?);
            o.insert(
                "interp_type".to_string(),
                JsonValue::String(interp_type.clone()),
            );
        }
        RooFuncDef::HistFunc {
            observables,
            data_hist,
            interpolation_order,
            cdf_boundaries,
        } => {
            o.insert("type".to_string(), JsonValue::String("hist_func".to_string()));
            o.insert("observables".to_string(), json_string_vec(observables));
            o.insert("data_hist".to_string(), JsonValue::String(data_hist.clone()));
            o.insert(
                "interpolation_order".to_string(),
                JsonValue::from(*interpolation_order),
            );
            o.insert(
                "cdf_boundaries".to_string(),
                JsonValue::Bool(*cdf_boundaries),
            );
        }
        RooFuncDef::CmsHistFunc {
            x,
            bin_edges,
            bin_widths,
            nominal,
            bin_errors,
            vmorphs,
            vtype,
            vsmooth_par,
            divide_by_width,
            ..
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("cms_hist_func".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("bin_edges".to_string(), json_f64_vec(bin_edges)?);
            o.insert("bin_widths".to_string(), json_f64_vec(bin_widths)?);
            o.insert("nominal".to_string(), json_f64_vec(nominal)?);
            o.insert("bin_errors".to_string(), json_f64_vec(bin_errors)?);
            o.insert("vmorphs".to_string(), json_string_vec(vmorphs));
            o.insert("vtype".to_string(), JsonValue::from(*vtype));
            o.insert("vsmooth_par".to_string(), json_f64(*vsmooth_par)?);
            o.insert(
                "divide_by_width".to_string(),
                JsonValue::Bool(*divide_by_width),
            );
        }
        RooFuncDef::CmsHistFuncWrapper { x, func, err, idx } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("cms_hist_func_wrapper".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("func".to_string(), JsonValue::String(func.clone()));
            o.insert("err".to_string(), JsonValue::String(err.clone()));
            o.insert("idx".to_string(), JsonValue::from(*idx as u64));
        }
        RooFuncDef::CmsHistErrorPropagator {
            x,
            funcs,
            coeffs,
            binpars,
            bintypes,
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("cms_hist_error_propagator".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("funcs".to_string(), json_string_vec(funcs));
            o.insert("coeffs".to_string(), json_string_vec(coeffs));
            o.insert("binpars".to_string(), json_string_vec(binpars));
            let bt = bintypes
                .iter()
                .map(|row| JsonValue::Array(row.iter().map(|&u| JsonValue::from(u as u64)).collect()))
                .collect();
            o.insert("bintypes".to_string(), JsonValue::Array(bt));
        }
        RooFuncDef::Unsupported {
            class_name,
            servers,
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("unsupported".to_string()),
            );
            o.insert(
                "class_name".to_string(),
                JsonValue::String(class_name.clone()),
            );
            o.insert("servers".to_string(), json_string_vec(servers));
        }
    }
    Ok(JsonValue::Object(o))
}

fn export_hs3_pdf(name: &str, pdef: &RooPdfDef) -> Result<JsonValue, String> {
    let mut o = JsonMap::new();
    o.insert("name".to_string(), JsonValue::String(name.to_string()));
    match pdef {
        RooPdfDef::Gaussian { x, mean, sigma } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("gaussian_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("mean".to_string(), JsonValue::String(mean.clone()));
            o.insert("sigma".to_string(), JsonValue::String(sigma.clone()));
        }
        RooPdfDef::CrystalBall {
            x,
            mean,
            sigma,
            alpha,
            n,
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("crystalball_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("mean".to_string(), JsonValue::String(mean.clone()));
            o.insert("sigma".to_string(), JsonValue::String(sigma.clone()));
            o.insert("alpha".to_string(), JsonValue::String(alpha.clone()));
            o.insert("n".to_string(), JsonValue::String(n.clone()));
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
            o.insert(
                "type".to_string(),
                JsonValue::String("double_crystalball_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("mean".to_string(), JsonValue::String(mean.clone()));
            o.insert("sigma".to_string(), JsonValue::String(sigma.clone()));
            if let Some(sr) = sigma_r {
                o.insert("sigma_r".to_string(), JsonValue::String(sr.clone()));
            }
            o.insert("alpha_l".to_string(), JsonValue::String(alpha_l.clone()));
            o.insert("n_l".to_string(), JsonValue::String(n_l.clone()));
            o.insert("alpha_r".to_string(), JsonValue::String(alpha_r.clone()));
            o.insert("n_r".to_string(), JsonValue::String(n_r.clone()));
        }
        RooPdfDef::Voigtian {
            x,
            mean,
            width,
            sigma,
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("voigtian_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("mean".to_string(), JsonValue::String(mean.clone()));
            o.insert("width".to_string(), JsonValue::String(width.clone()));
            o.insert("sigma".to_string(), JsonValue::String(sigma.clone()));
        }
        RooPdfDef::BreitWigner { x, mean, width } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("breitwigner_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("mean".to_string(), JsonValue::String(mean.clone()));
            o.insert("width".to_string(), JsonValue::String(width.clone()));
        }
        RooPdfDef::Landau { x, mean, sigma } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("landau_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("mean".to_string(), JsonValue::String(mean.clone()));
            o.insert("sigma".to_string(), JsonValue::String(sigma.clone()));
        }
        RooPdfDef::Argus { x, m0, c, p } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("argus_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("m0".to_string(), JsonValue::String(m0.clone()));
            o.insert("c".to_string(), JsonValue::String(c.clone()));
            o.insert("p".to_string(), JsonValue::String(p.clone()));
        }
        RooPdfDef::Exponential { x, lambda, negate } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("exponential_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("c".to_string(), JsonValue::String(lambda.clone()));
            if *negate {
                o.insert("negate".to_string(), JsonValue::Bool(true));
            }
        }
        RooPdfDef::SumExp { x, terms } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("sum_exp_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            let arr: Vec<JsonValue> = terms
                .iter()
                .map(|(c, l)| {
                    JsonValue::Array(vec![
                        JsonValue::String(c.clone()),
                        JsonValue::String(l.clone()),
                    ])
                })
                .collect();
            o.insert("terms".to_string(), JsonValue::Array(arr));
        }
        RooPdfDef::PowerLaw { x, exponent } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("power_law_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("exponent".to_string(), JsonValue::String(exponent.clone()));
        }
        RooPdfDef::Laurent { x, terms } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("laurent_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            let mut arr = Vec::with_capacity(terms.len());
            for (c, p) in terms {
                arr.push(JsonValue::Array(vec![
                    JsonValue::String(c.clone()),
                    json_f64(*p)?,
                ]));
            }
            o.insert("terms".to_string(), JsonValue::Array(arr));
        }
        RooPdfDef::Dijet { x, sqrt_s, params } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("dijet_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("sqrt_s".to_string(), json_f64(*sqrt_s)?);
            o.insert("params".to_string(), json_string_vec(params));
        }
        RooPdfDef::Bernstein {
            x,
            coeffs,
            xmin,
            xmax,
            squared,
            implicit_c0,
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("bernstein_poly_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("coefficients".to_string(), json_string_vec(coeffs));
            if let Some(lo) = xmin {
                o.insert("xmin".to_string(), json_f64(*lo)?);
            }
            if let Some(hi) = xmax {
                o.insert("xmax".to_string(), json_f64(*hi)?);
            }
            if *squared {
                o.insert("squared".to_string(), JsonValue::Bool(true));
            }
            if *implicit_c0 {
                o.insert("implicit_c0".to_string(), JsonValue::Bool(true));
            }
        }
        RooPdfDef::Chebychev { x, coeffs } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("chebyshev_poly_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("coefficients".to_string(), json_string_vec(coeffs));
        }
        RooPdfDef::Polynomial {
            x,
            coeffs,
            lowest_order,
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("polynomial_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("coefficients".to_string(), json_string_vec(coeffs));
            o.insert(
                "lowest_order".to_string(),
                JsonValue::Number(JsonNumber::from(*lowest_order)),
            );
        }
        RooPdfDef::GenericPdf {
            formula,
            dependents,
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("generic_dist".to_string()),
            );
            o.insert("expression".to_string(), JsonValue::String(formula.clone()));
            o.insert("dependents".to_string(), json_string_vec(dependents));
        }
        RooPdfDef::HistPdf {
            observables,
            data_hist,
            interpolation_order,
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("hist_dist".to_string()),
            );
            o.insert("observables".to_string(), json_string_vec(observables));
            o.insert("data".to_string(), JsonValue::String(data_hist.clone()));
            o.insert(
                "interpolation_order".to_string(),
                JsonValue::Number(JsonNumber::from(*interpolation_order)),
            );
        }
        RooPdfDef::ParametricShapeBinPdf {
            pdf,
            observable,
            bin_edges,
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("parametric_shape_bin_dist".to_string()),
            );
            o.insert("pdf".to_string(), JsonValue::String(pdf.clone()));
            o.insert(
                "observable".to_string(),
                JsonValue::String(observable.clone()),
            );
            o.insert("bin_edges".to_string(), json_f64_vec(bin_edges)?);
        }
        RooPdfDef::AddPdf {
            pdfs,
            coeffs,
            recursive,
            extended,
        } => {
            o.insert("type".to_string(), JsonValue::String("sum_dist".to_string()));
            o.insert("summands".to_string(), json_string_vec(pdfs));
            o.insert("coefficients".to_string(), json_string_vec(coeffs));
            o.insert("recursive".to_string(), JsonValue::Bool(*recursive));
            o.insert("extended".to_string(), JsonValue::Bool(*extended));
        }
        RooPdfDef::ExtendPdf { pdf, norm } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("extended_dist".to_string()),
            );
            o.insert("pdf".to_string(), JsonValue::String(pdf.clone()));
            o.insert("norm".to_string(), JsonValue::String(norm.clone()));
        }
        RooPdfDef::ProdPdf {
            pdfs,
            conditional_obs,
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("product_dist".to_string()),
            );
            o.insert("factors".to_string(), json_string_vec(pdfs));
            if !conditional_obs.is_empty() {
                let mut cmap = JsonMap::new();
                for (p, obs) in conditional_obs {
                    cmap.insert(p.clone(), json_string_vec(obs));
                }
                o.insert(
                    "conditional_observables".to_string(),
                    JsonValue::Object(cmap),
                );
            }
        }
        RooPdfDef::Simultaneous {
            index_cat,
            channel_pdfs,
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("simultaneous_dist".to_string()),
            );
            o.insert("index_cat".to_string(), JsonValue::String(index_cat.clone()));
            let mut ch_map = JsonMap::new();
            for (lbl, p) in channel_pdfs {
                ch_map.insert(lbl.clone(), JsonValue::String(p.clone()));
            }
            o.insert("channels".to_string(), JsonValue::Object(ch_map));
        }
        RooPdfDef::MultiPdf {
            cat,
            pdfs,
            correction,
            per_pdf_corrections,
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("multi_pdf_dist".to_string()),
            );
            o.insert("category".to_string(), JsonValue::String(cat.clone()));
            o.insert("pdfs".to_string(), json_string_vec(pdfs));
            o.insert("correction".to_string(), json_f64(*correction)?);
            o.insert(
                "per_pdf_corrections".to_string(),
                json_f64_vec(per_pdf_corrections)?,
            );
        }
        RooPdfDef::BifurGauss {
            x,
            mean,
            sigma_l,
            sigma_r,
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("bifur_gauss_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("mean".to_string(), JsonValue::String(mean.clone()));
            o.insert("sigma_l".to_string(), JsonValue::String(sigma_l.clone()));
            o.insert("sigma_r".to_string(), JsonValue::String(sigma_r.clone()));
        }
        RooPdfDef::Uniform { observables } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("uniform_dist".to_string()),
            );
            o.insert("observables".to_string(), json_string_vec(observables));
        }
        RooPdfDef::Gamma { x, gamma, beta, mu } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("gamma_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("gamma".to_string(), JsonValue::String(gamma.clone()));
            o.insert("beta".to_string(), JsonValue::String(beta.clone()));
            o.insert("mu".to_string(), JsonValue::String(mu.clone()));
        }
        RooPdfDef::Poisson {
            x,
            mean,
            no_rounding,
            protect_negative,
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("poisson_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("mean".to_string(), JsonValue::String(mean.clone()));
            o.insert("no_rounding".to_string(), JsonValue::Bool(*no_rounding));
            o.insert(
                "protect_negative".to_string(),
                JsonValue::Bool(*protect_negative),
            );
        }
        RooPdfDef::ParametricHist {
            x,
            pars,
            bin_edges,
            morph_coeffs,
            smooth_region,
            ..
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("parametric_hist_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("pars".to_string(), json_string_vec(pars));
            o.insert("bin_edges".to_string(), json_f64_vec(bin_edges)?);
            if !morph_coeffs.is_empty() {
                o.insert("morph_coeffs".to_string(), json_string_vec(morph_coeffs));
                o.insert("smooth_region".to_string(), json_f64(*smooth_region)?);
            }
        }
        RooPdfDef::RealSumPdf {
            funcs,
            coeffs,
            extended,
            do_floor,
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("real_sum_dist".to_string()),
            );
            o.insert("funcs".to_string(), json_string_vec(funcs));
            o.insert("coeffs".to_string(), json_string_vec(coeffs));
            o.insert("extended".to_string(), JsonValue::Bool(*extended));
            o.insert("do_floor".to_string(), JsonValue::Bool(*do_floor));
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
            o.insert(
                "type".to_string(),
                JsonValue::String("fft_conv_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("pdf1".to_string(), JsonValue::String(pdf1.clone()));
            o.insert("pdf2".to_string(), JsonValue::String(pdf2.clone()));
            o.insert(
                "buffer_fraction".to_string(),
                json_f64(*buffer_fraction)?,
            );
            if *buffer_strategy != 0 {
                o.insert(
                    "buffer_strategy".to_string(),
                    JsonValue::Number(serde_json::Number::from(*buffer_strategy)),
                );
            }
            if let Some(nb) = n_bins {
                o.insert(
                    "n_bins".to_string(),
                    JsonValue::Number(serde_json::Number::from(*nb as u64)),
                );
            }
            if *shift1 != 0.0 {
                o.insert("shift1".to_string(), json_f64(*shift1)?);
            }
            if *shift2 != 0.0 {
                o.insert("shift2".to_string(), json_f64(*shift2)?);
            }
            if !cache_obs.is_empty() {
                o.insert("cache_obs".to_string(), json_string_vec(cache_obs));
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
            o.insert(
                "type".to_string(),
                JsonValue::String("fast_vertical_interp_hist_2d_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("y".to_string(), JsonValue::String(y.clone()));
            o.insert("coefs".to_string(), json_string_vec(coefs));
            if !funcs.is_empty() {
                o.insert("funcs".to_string(), json_string_vec(funcs));
            }
            o.insert("smooth_region".to_string(), json_f64(*smooth_region)?);
            o.insert(
                "smooth_algo".to_string(),
                JsonValue::Number(serde_json::Number::from(*smooth_algo)),
            );
            o.insert("conditional".to_string(), JsonValue::Bool(*conditional));
            if !inline_nominal.is_empty() {
                o.insert("x_edges".to_string(), json_f64_vec(inline_x_edges)?);
                o.insert("y_edges".to_string(), json_f64_vec(inline_y_edges)?);
                o.insert("nominal".to_string(), json_f64_vec(inline_nominal)?);
                let mut diffs_arr = Vec::with_capacity(inline_morph_diffs.len());
                for d in inline_morph_diffs {
                    diffs_arr.push(json_f64_vec(d)?);
                }
                let mut sums_arr = Vec::with_capacity(inline_morph_sums.len());
                for s in inline_morph_sums {
                    sums_arr.push(json_f64_vec(s)?);
                }
                o.insert("morph_diffs".to_string(), JsonValue::Array(diffs_arr));
                o.insert("morph_sums".to_string(), JsonValue::Array(sums_arr));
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
            o.insert(
                "type".to_string(),
                JsonValue::String("mod_z_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("a".to_string(), JsonValue::String(a.clone()));
            if let Some(bv) = b {
                o.insert("b".to_string(), JsonValue::String(bv.clone()));
            }
            if let Some(cv) = c {
                o.insert("c".to_string(), JsonValue::String(cv.clone()));
            }
            if let Some(mv) = m {
                o.insert("m".to_string(), JsonValue::String(mv.clone()));
            }
            if let Some(wv) = w {
                o.insert("w".to_string(), JsonValue::String(wv.clone()));
            }
            if !bern_coeffs.is_empty() {
                o.insert("bern_coeffs".to_string(), json_string_vec(bern_coeffs));
            }
            if let Some(lo) = xmin {
                o.insert("xmin".to_string(), json_f64(*lo)?);
            }
            if let Some(hi) = xmax {
                o.insert("xmax".to_string(), json_f64(*hi)?);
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
            o.insert(
                "type".to_string(),
                JsonValue::String("sum_two_exp_dist".to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("a1".to_string(), JsonValue::String(a1.clone()));
            o.insert("a2".to_string(), JsonValue::String(a2.clone()));
            o.insert("f".to_string(), JsonValue::String(f.clone()));
            if let Some(mv) = m {
                o.insert("m".to_string(), JsonValue::String(mv.clone()));
            }
            o.insert("offset".to_string(), JsonValue::Bool(*offset));
        }
        RooPdfDef::Unsupported {
            class_name,
            servers,
        } => {
            o.insert(
                "type".to_string(),
                JsonValue::String("unsupported_dist".to_string()),
            );
            o.insert(
                "class_name".to_string(),
                JsonValue::String(class_name.clone()),
            );
            o.insert("servers".to_string(), json_string_vec(servers));
        }
    }
    Ok(JsonValue::Object(o))
}

fn export_hs3_dataset(
    ds: &RooDataSetDef,
    graph: &RooWorkspaceGraph,
) -> Result<JsonValue, String> {
    let mut o = JsonMap::new();
    o.insert("name".to_string(), JsonValue::String(ds.name.clone()));
    o.insert("type".to_string(), JsonValue::String("unbinned".to_string()));

    let mut axes = Vec::with_capacity(ds.observables.len());
    for obs in &ds.observables {
        let mut ax = JsonMap::new();
        ax.insert("name".to_string(), JsonValue::String(obs.clone()));
        if let Some(v) = graph.variables.get(obs) {
            ax.insert("min".to_string(), json_f64(v.min)?);
            ax.insert("max".to_string(), json_f64(v.max)?);
        }
        axes.push(JsonValue::Object(ax));
    }
    o.insert("axes".to_string(), JsonValue::Array(axes));

    let mut entries = Vec::with_capacity(ds.num_entries);
    if !ds.observables.is_empty() {
        for row_idx in 0..ds.num_entries {
            let mut row = Vec::with_capacity(ds.observables.len());
            for col in &ds.columns {
                let v = col.get(row_idx).copied().ok_or_else(|| {
                    format!(
                        "dataset '{}': column shorter than num_entries ({})",
                        ds.name, ds.num_entries
                    )
                })?;
                row.push(json_f64(v)?);
            }
            entries.push(JsonValue::Array(row));
        }
    }
    o.insert("entries".to_string(), JsonValue::Array(entries));

    if let Some(ref w) = ds.weights {
        o.insert("weights".to_string(), json_f64_vec(w)?);
    }
    if !ds.cat_columns.is_empty() {
        let mut cmap = JsonMap::new();
        for (cname, vals) in &ds.cat_columns {
            let arr: Vec<JsonValue> = vals
                .iter()
                .map(|&i| JsonValue::Number(JsonNumber::from(i)))
                .collect();
            cmap.insert(cname.clone(), JsonValue::Array(arr));
        }
        o.insert("cat_columns".to_string(), JsonValue::Object(cmap));
    }

    Ok(JsonValue::Object(o))
}

fn export_hs3_data_hist(dh: &RooDataHistDef) -> Result<JsonValue, String> {
    let mut o = JsonMap::new();
    o.insert("name".to_string(), JsonValue::String(dh.name.clone()));
    o.insert("type".to_string(), JsonValue::String("binned".to_string()));

    let mut axes = Vec::with_capacity(dh.observables.len());
    for (obs, edges) in dh.observables.iter().zip(dh.bin_edges.iter()) {
        let mut ax = JsonMap::new();
        ax.insert("name".to_string(), JsonValue::String(obs.clone()));
        ax.insert("edges".to_string(), json_f64_vec(edges)?);
        axes.push(JsonValue::Object(ax));
    }
    o.insert("axes".to_string(), JsonValue::Array(axes));
    o.insert("contents".to_string(), json_f64_vec(&dh.weights)?);
    o.insert("sumw2".to_string(), json_f64_vec(&dh.sumw2)?);
    Ok(JsonValue::Object(o))
}

// =============================================================================
// Reference & DAG Validation (`validate_workspace`)
// =============================================================================

/// Validate all internal variable, category, function, PDF, dataset, `RooDataHist`,
/// `ModelConfig`, and DAG acyclicity invariants of a [`RooWorkspaceGraph`].
pub fn validate_workspace(graph: &RooWorkspaceGraph) -> Result<(), String> {
    let is_real_arg = |name: &str| -> bool {
        graph.variables.contains_key(name)
            || graph.functions.contains_key(name)
            || graph.formulas.contains_key(name)
            || graph.pdfs.contains_key(name)
    };
    let is_any_arg = |name: &str| -> bool {
        is_real_arg(name) || graph.categories.contains_key(name)
    };

    // 1. Variables & binnings.
    for (vname, v) in &graph.variables {
        if !v.value.is_finite() {
            return Err(format!("variable '{vname}': non-finite value {}", v.value));
        }
        if v.min > v.max {
            return Err(format!(
                "variable '{vname}': min ({}) > max ({})",
                v.min, v.max
            ));
        }
        if v.error < 0.0 || !v.error.is_finite() {
            return Err(format!("variable '{vname}': invalid error {}", v.error));
        }
        if let Some(ref b) = v.bins {
            match b {
                RooBinning::Uniform { nbins, lo, hi } => {
                    // ROOT attaches a default RooUniformBinning(100, -inf, +inf) to unbounded
                    // RooRealVars, so allow infinite bounds while rejecting NaN or lo >= hi.
                    if *nbins == 0 || lo.is_nan() || hi.is_nan() || lo >= hi {
                        return Err(format!(
                            "variable '{vname}': invalid uniform binning (nbins={nbins}, [{lo}, {hi}])"
                        ));
                    }
                }
                RooBinning::Variable { edges } => {
                    validate_strictly_increasing(edges, &format!("variable '{vname}'.bins"))?;
                }
            }
        }
    }

    // 2. Categories.
    for (cname, cat) in &graph.categories {
        let mut seen_labels = HashSet::new();
        for (lbl, _) in &cat.states {
            if !seen_labels.insert(lbl.as_str()) {
                return Err(format!("category '{cname}': duplicate state label '{lbl}'"));
            }
        }
    }

    // 3. Functions & formulas.
    for (fname, fdef) in &graph.functions {
        match fdef {
            RooFuncDef::Const(v) => {
                if !v.is_finite() {
                    return Err(format!("function '{fname}': non-finite Const({v})"));
                }
            }
            RooFuncDef::Formula {
                expression,
                dependents,
            } => {
                if expression.trim().is_empty() {
                    return Err(format!("formula '{fname}': empty expression"));
                }
                for dep in dependents {
                    if !is_any_arg(dep) {
                        return Err(format!(
                            "formula '{fname}': references unknown dependent '{dep}'"
                        ));
                    }
                }
            }
            RooFuncDef::Product(args)
            | RooFuncDef::Addition(args)
            | RooFuncDef::RecursiveFraction(args) => {
                for a in args {
                    if !is_real_arg(a) {
                        return Err(format!(
                            "function '{fname}': references unknown variable/function '{a}'"
                        ));
                    }
                }
            }
            RooFuncDef::LinearVar { var, slope, offset } => {
                for (lbl, a) in [("var", var), ("slope", slope), ("offset", offset)] {
                    if !is_real_arg(a) {
                        return Err(format!(
                            "linear function '{fname}': {lbl} references unknown variable/function '{a}'"
                        ));
                    }
                }
            }
            RooFuncDef::ProcessNormalization {
                nominal,
                sym_log_kappas,
                asym_log_kappas,
                other_factors,
            } => {
                if !nominal.is_finite() {
                    return Err(format!("process_norm '{fname}': non-finite nominal"));
                }
                for (theta, lk) in sym_log_kappas {
                    if !is_real_arg(theta) {
                        return Err(format!(
                            "process_norm '{fname}': sym_log_kappas references unknown parameter '{theta}'"
                        ));
                    }
                    if !lk.is_finite() {
                        return Err(format!("process_norm '{fname}': non-finite log_kappa"));
                    }
                }
                for (theta, lo, hi) in asym_log_kappas {
                    if !is_real_arg(theta) {
                        return Err(format!(
                            "process_norm '{fname}': asym_log_kappas references unknown parameter '{theta}'"
                        ));
                    }
                    if !lo.is_finite() || !hi.is_finite() {
                        return Err(format!("process_norm '{fname}': non-finite asym log_kappa"));
                    }
                }
                for fac in other_factors {
                    if !is_real_arg(fac) {
                        return Err(format!(
                            "process_norm '{fname}': other_factors references unknown variable/function '{fac}'"
                        ));
                    }
                }
            }
            RooFuncDef::AsymPow {
                kappa_low,
                kappa_high,
                theta,
            } => {
                for (lbl, a) in [
                    ("kappa_low", kappa_low),
                    ("kappa_high", kappa_high),
                    ("theta", theta),
                ] {
                    if !is_real_arg(a) {
                        return Err(format!(
                            "asym_pow '{fname}': {lbl} references unknown variable/function '{a}'"
                        ));
                    }
                }
            }
            RooFuncDef::Spline1D { x, xs, ys, .. } => {
                if !is_real_arg(x) {
                    return Err(format!(
                        "spline_1d '{fname}': x references unknown variable/function '{x}'"
                    ));
                }
                if xs.len() != ys.len() || xs.len() < 2 {
                    return Err(format!(
                        "spline_1d '{fname}': need matching knot arrays with >= 2 points (got {} and {})",
                        xs.len(),
                        ys.len()
                    ));
                }
                if xs.iter().any(|v| !v.is_finite()) || ys.iter().any(|v| !v.is_finite()) {
                    return Err(format!("spline_1d '{fname}': non-finite knot value"));
                }
            }
            RooFuncDef::HistFunc {
                observables,
                data_hist,
                ..
            } => {
                for obs in observables {
                    if !is_any_arg(obs) {
                        return Err(format!(
                            "hist_func '{fname}': unknown observable '{obs}'"
                        ));
                    }
                }
                if !data_hist.is_empty() && !graph.data_hists.contains_key(data_hist) {
                    return Err(format!(
                        "hist_func '{fname}': unknown data_hist '{data_hist}'"
                    ));
                }
            }
            RooFuncDef::CmsHistFunc { x, vmorphs, .. } => {
                if !is_real_arg(x) {
                    return Err(format!("cms_hist_func '{fname}': unknown observable '{x}'"));
                }
                for m in vmorphs {
                    if !is_real_arg(m) {
                        return Err(format!(
                            "cms_hist_func '{fname}': unknown vmorph parameter '{m}'"
                        ));
                    }
                }
            }
            RooFuncDef::CmsHistFuncWrapper { x, func, err, .. } => {
                for (lbl, a) in [("x", x), ("func", func), ("err", err)] {
                    if !is_real_arg(a) {
                        return Err(format!(
                            "cms_hist_func_wrapper '{fname}': unknown {lbl} '{a}'"
                        ));
                    }
                }
            }
            RooFuncDef::CmsHistErrorPropagator {
                x,
                funcs,
                coeffs,
                binpars,
                ..
            } => {
                if !is_real_arg(x) {
                    return Err(format!(
                        "cms_hist_error_propagator '{fname}': unknown observable '{x}'"
                    ));
                }
                for f in funcs {
                    if !is_real_arg(f) {
                        return Err(format!(
                            "cms_hist_error_propagator '{fname}': unknown func '{f}'"
                        ));
                    }
                }
                for c in coeffs {
                    if !is_real_arg(c) {
                        return Err(format!(
                            "cms_hist_error_propagator '{fname}': unknown coeff '{c}'"
                        ));
                    }
                }
                for bp in binpars {
                    if !is_real_arg(bp) {
                        return Err(format!(
                            "cms_hist_error_propagator '{fname}': unknown binpar '{bp}'"
                        ));
                    }
                }
            }
            RooFuncDef::Unsupported { .. } => {}
        }
    }
    for (fname, form) in &graph.formulas {
        for dep in &form.dependents {
            if !is_any_arg(dep) {
                return Err(format!(
                    "formula '{fname}': references unknown dependent '{dep}'"
                ));
            }
        }
    }

    // 4. PDFs.
    let check_real = |pdf_name: &str, field: &str, target: &str| -> Result<(), String> {
        if !is_real_arg(target) {
            return Err(format!(
                "pdf '{pdf_name}': field '{field}' references unknown variable/function '{target}'"
            ));
        }
        Ok(())
    };
    let check_pdf = |pdf_name: &str, field: &str, target: &str| -> Result<(), String> {
        if !graph.pdfs.contains_key(target) {
            return Err(format!(
                "pdf '{pdf_name}': field '{field}' references unknown pdf '{target}'"
            ));
        }
        Ok(())
    };

    for (pname, pdef) in &graph.pdfs {
        match pdef {
            RooPdfDef::Gaussian { x, mean, sigma } | RooPdfDef::Landau { x, mean, sigma } => {
                check_real(pname, "x", x)?;
                check_real(pname, "mean", mean)?;
                check_real(pname, "sigma", sigma)?;
            }
            RooPdfDef::CrystalBall {
                x,
                mean,
                sigma,
                alpha,
                n,
            } => {
                check_real(pname, "x", x)?;
                check_real(pname, "mean", mean)?;
                check_real(pname, "sigma", sigma)?;
                check_real(pname, "alpha", alpha)?;
                check_real(pname, "n", n)?;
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
                check_real(pname, "x", x)?;
                check_real(pname, "mean", mean)?;
                check_real(pname, "sigma", sigma)?;
                if let Some(sr) = sigma_r {
                    check_real(pname, "sigma_r", sr)?;
                }
                check_real(pname, "alpha_l", alpha_l)?;
                check_real(pname, "n_l", n_l)?;
                check_real(pname, "alpha_r", alpha_r)?;
                check_real(pname, "n_r", n_r)?;
            }
            RooPdfDef::Voigtian {
                x,
                mean,
                width,
                sigma,
            } => {
                check_real(pname, "x", x)?;
                check_real(pname, "mean", mean)?;
                check_real(pname, "width", width)?;
                check_real(pname, "sigma", sigma)?;
            }
            RooPdfDef::BreitWigner { x, mean, width } => {
                check_real(pname, "x", x)?;
                check_real(pname, "mean", mean)?;
                check_real(pname, "width", width)?;
            }
            RooPdfDef::Argus { x, m0, c, p } => {
                check_real(pname, "x", x)?;
                check_real(pname, "m0", m0)?;
                check_real(pname, "c", c)?;
                check_real(pname, "p", p)?;
            }
            RooPdfDef::Exponential { x, lambda, .. } => {
                check_real(pname, "x", x)?;
                check_real(pname, "lambda", lambda)?;
            }
            RooPdfDef::SumExp { x, terms } => {
                check_real(pname, "x", x)?;
                if terms.is_empty() {
                    return Err(format!("sum_exp pdf '{pname}': empty terms"));
                }
                for (c, l) in terms {
                    check_real(pname, "terms.coeff", c)?;
                    check_real(pname, "terms.lambda", l)?;
                }
            }
            RooPdfDef::PowerLaw { x, exponent } => {
                check_real(pname, "x", x)?;
                check_real(pname, "exponent", exponent)?;
            }
            RooPdfDef::Laurent { x, terms } => {
                check_real(pname, "x", x)?;
                if terms.is_empty() {
                    return Err(format!("laurent pdf '{pname}': empty terms"));
                }
                for (c, p) in terms {
                    check_real(pname, "terms.coeff", c)?;
                    if !p.is_finite() {
                        return Err(format!("laurent pdf '{pname}': non-finite power {p}"));
                    }
                }
            }
            RooPdfDef::Dijet { x, sqrt_s, params } => {
                check_real(pname, "x", x)?;
                if !sqrt_s.is_finite() || *sqrt_s <= 0.0 {
                    return Err(format!("dijet pdf '{pname}': invalid sqrt_s {sqrt_s}"));
                }
                if params.is_empty() {
                    return Err(format!("dijet pdf '{pname}': empty params"));
                }
                for p in params {
                    check_real(pname, "params", p)?;
                }
            }
            RooPdfDef::Bernstein {
                x,
                coeffs,
                xmin,
                xmax,
                ..
            } => {
                check_real(pname, "x", x)?;
                if coeffs.is_empty() {
                    return Err(format!("bernstein pdf '{pname}': empty coeffs"));
                }
                for c in coeffs {
                    check_real(pname, "coeffs", c)?;
                }
                if let (Some(lo), Some(hi)) = (xmin, xmax) {
                    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                        return Err(format!(
                            "bernstein pdf '{pname}': invalid [xmin, xmax] = [{lo}, {hi}]"
                        ));
                    }
                }
            }
            RooPdfDef::Chebychev { x, coeffs } | RooPdfDef::Polynomial { x, coeffs, .. } => {
                check_real(pname, "x", x)?;
                for c in coeffs {
                    check_real(pname, "coeffs", c)?;
                }
            }
            RooPdfDef::GenericPdf {
                formula,
                dependents,
            } => {
                if formula.trim().is_empty() {
                    return Err(format!("generic pdf '{pname}': empty formula"));
                }
                for dep in dependents {
                    if !is_any_arg(dep) {
                        return Err(format!(
                            "generic pdf '{pname}': references unknown dependent '{dep}'"
                        ));
                    }
                }
            }
            RooPdfDef::HistPdf {
                observables,
                data_hist,
                ..
            } => {
                for o in observables {
                    if !is_any_arg(o) {
                        return Err(format!(
                            "hist pdf '{pname}': references unknown observable '{o}'"
                        ));
                    }
                }
                if !graph.data_hists.contains_key(data_hist) {
                    return Err(format!(
                        "hist pdf '{pname}': references unknown data_hist '{data_hist}'"
                    ));
                }
            }
            RooPdfDef::ParametricShapeBinPdf {
                pdf,
                observable,
                bin_edges,
            } => {
                check_pdf(pname, "pdf", pdf)?;
                check_real(pname, "observable", observable)?;
                validate_strictly_increasing(
                    bin_edges,
                    &format!("parametric_shape_bin pdf '{pname}'.bin_edges"),
                )?;
            }
            RooPdfDef::AddPdf {
                pdfs,
                coeffs,
                extended,
                ..
            } => {
                if pdfs.is_empty() {
                    return Err(format!("add pdf '{pname}': empty pdf list"));
                }
                for p in pdfs {
                    check_pdf(pname, "pdfs", p)?;
                }
                for c in coeffs {
                    check_real(pname, "coeffs", c)?;
                }
                if *extended {
                    if !coeffs.is_empty() && coeffs.len() != pdfs.len() {
                        return Err(format!(
                            "add pdf '{pname}': extended mode requires 0 or {} coeffs, got {}",
                            pdfs.len(),
                            coeffs.len()
                        ));
                    }
                } else if pdfs.len() > 1
                    && coeffs.len() + 1 != pdfs.len()
                    && coeffs.len() != pdfs.len()
                {
                    return Err(format!(
                        "add pdf '{pname}': fractional mode with {} pdfs requires {} (or {}) coeffs, got {}",
                        pdfs.len(),
                        pdfs.len() - 1,
                        pdfs.len(),
                        coeffs.len()
                    ));
                }
            }
            RooPdfDef::ExtendPdf { pdf, norm } => {
                check_pdf(pname, "pdf", pdf)?;
                check_real(pname, "norm", norm)?;
            }
            RooPdfDef::ProdPdf {
                pdfs,
                conditional_obs,
            } => {
                // Note: empty ProdPdf is valid in CMS Combine `text2workspace.py` workspaces
                // (e.g. `pdfbins_bin*` when a channel has no autoMCStats bins) and denotes unity.
                for p in pdfs {
                    check_pdf(pname, "pdfs", p)?;
                }
                for (p, obs) in conditional_obs {
                    if !pdfs.iter().any(|x| x == p) {
                        return Err(format!(
                            "prod pdf '{pname}': conditional_obs references factor '{p}' not in pdfs"
                        ));
                    }
                    for o in obs {
                        if !is_any_arg(o) {
                            return Err(format!(
                                "prod pdf '{pname}': conditional_obs({p}) references unknown observable '{o}'"
                            ));
                        }
                    }
                }
            }
            RooPdfDef::Simultaneous {
                index_cat,
                channel_pdfs,
            } => {
                if !graph.categories.contains_key(index_cat) {
                    return Err(format!(
                        "simultaneous pdf '{pname}': references unknown index category '{index_cat}'"
                    ));
                }
                for (ch, p) in channel_pdfs {
                    check_pdf(pname, &format!("channels.{ch}"), p)?;
                }
            }
            RooPdfDef::MultiPdf {
                cat,
                pdfs,
                correction,
                per_pdf_corrections,
            } => {
                if !graph.categories.contains_key(cat) {
                    return Err(format!(
                        "multi_pdf '{pname}': references unknown category '{cat}'"
                    ));
                }
                if pdfs.is_empty() {
                    return Err(format!("multi_pdf '{pname}': empty pdf list"));
                }
                if !correction.is_finite() {
                    return Err(format!("multi_pdf '{pname}': non-finite correction"));
                }
                if !per_pdf_corrections.is_empty() && per_pdf_corrections.len() != pdfs.len() {
                    return Err(format!(
                        "multi_pdf '{pname}': per_pdf_corrections length {} != pdfs length {}",
                        per_pdf_corrections.len(),
                        pdfs.len()
                    ));
                }
                for p in pdfs {
                    check_pdf(pname, "pdfs", p)?;
                }
            }
            RooPdfDef::BifurGauss {
                x,
                mean,
                sigma_l,
                sigma_r,
            } => {
                check_real(pname, "x", x)?;
                check_real(pname, "mean", mean)?;
                check_real(pname, "sigma_l", sigma_l)?;
                check_real(pname, "sigma_r", sigma_r)?;
            }
            RooPdfDef::Uniform { observables } => {
                if observables.is_empty() {
                    return Err(format!("uniform pdf '{pname}': empty observables list"));
                }
                for obs in observables {
                    check_real(pname, "observables", obs)?;
                }
            }
            RooPdfDef::Gamma { x, gamma, beta, mu } => {
                check_real(pname, "x", x)?;
                check_real(pname, "gamma", gamma)?;
                check_real(pname, "beta", beta)?;
                check_real(pname, "mu", mu)?;
            }
            RooPdfDef::Poisson { x, mean, .. } => {
                check_real(pname, "x", x)?;
                check_real(pname, "mean", mean)?;
            }
            RooPdfDef::ParametricHist {
                x,
                pars,
                bin_edges,
                morph_coeffs,
                ..
            } => {
                check_real(pname, "x", x)?;
                for p in pars {
                    check_real(pname, "pars", p)?;
                }
                for m in morph_coeffs {
                    check_real(pname, "morph_coeffs", m)?;
                }
                if !bin_edges.is_empty() {
                    validate_strictly_increasing(bin_edges, &format!("parametric_hist '{pname}'.bin_edges"))?;
                }
            }
            RooPdfDef::RealSumPdf { funcs, coeffs, .. } => {
                if funcs.is_empty() {
                    return Err(format!("real_sum pdf '{pname}': empty funcs list"));
                }
                for f in funcs {
                    check_real(pname, "funcs", f)?;
                }
                for c in coeffs {
                    check_real(pname, "coeffs", c)?;
                }
            }
            RooPdfDef::FftConv {
                x,
                pdf1,
                pdf2,
                buffer_fraction,
                n_bins,
                shift1,
                shift2,
                cache_obs,
                ..
            } => {
                check_real(pname, "x", x)?;
                check_pdf(pname, "pdf1", pdf1)?;
                check_pdf(pname, "pdf2", pdf2)?;
                for co in cache_obs {
                    check_real(pname, "cache_obs", co)?;
                }
                if !buffer_fraction.is_finite()
                    || *buffer_fraction < 0.0
                    || *buffer_fraction > crate::pdfs::MAX_BUFFER_FRACTION
                {
                    return Err(format!(
                        "fft_conv pdf '{pname}': invalid buffer_fraction {buffer_fraction}"
                    ));
                }
                if !shift1.is_finite() || !shift2.is_finite() {
                    return Err(format!(
                        "fft_conv pdf '{pname}': non-finite shifts ({shift1}, {shift2})"
                    ));
                }
                if let Some(nb) = n_bins {
                    let _ = crate::pdfs::normalize_fft_bins(*nb)?;
                }
            }
            RooPdfDef::FastVerticalInterpHistPdf2D {
                x,
                y,
                coefs,
                funcs,
                smooth_region,
                inline_x_edges,
                inline_y_edges,
                inline_nominal,
                ..
            } => {
                check_real(pname, "x", x)?;
                check_real(pname, "y", y)?;
                for c in coefs {
                    check_real(pname, "coefs", c)?;
                }
                if !smooth_region.is_finite() {
                    return Err(format!(
                        "fast_vertical_interp_hist_2d '{pname}': non-finite smooth_region"
                    ));
                }
                if !inline_nominal.is_empty() {
                    validate_strictly_increasing(
                        inline_x_edges,
                        &format!("fast_vertical_interp_hist_2d '{pname}'.x_edges"),
                    )?;
                    validate_strictly_increasing(
                        inline_y_edges,
                        &format!("fast_vertical_interp_hist_2d '{pname}'.y_edges"),
                    )?;
                } else {
                    if funcs.len() != 2 * coefs.len() + 1 {
                        return Err(format!(
                            "fast_vertical_interp_hist_2d '{pname}': funcs length ({}) != 1 + 2 * coefs ({})",
                            funcs.len(),
                            2 * coefs.len() + 1
                        ));
                    }
                    for f in funcs {
                        check_pdf(pname, "funcs", f)?;
                    }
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
                ..
            } => {
                check_real(pname, "x", x)?;
                check_real(pname, "a", a)?;
                if let Some(bv) = b {
                    check_real(pname, "b", bv)?;
                }
                if let Some(cv) = c {
                    check_real(pname, "c", cv)?;
                }
                if let Some(mv) = m {
                    check_real(pname, "m", mv)?;
                }
                if let Some(wv) = w {
                    check_real(pname, "w", wv)?;
                }
                for bc in bern_coeffs {
                    check_real(pname, "bern_coeffs", bc)?;
                }
            }
            RooPdfDef::SumTwoExp {
                x, a1, a2, f, m, ..
            } => {
                check_real(pname, "x", x)?;
                check_real(pname, "a1", a1)?;
                check_real(pname, "a2", a2)?;
                check_real(pname, "f", f)?;
                if let Some(mv) = m {
                    check_real(pname, "m", mv)?;
                }
            }
            RooPdfDef::Unsupported { .. } => {}
        }
    }

    // 5. Check PDF DAG acyclicity.
    check_pdf_dag_acyclic(&graph.pdfs)?;

    // 6. Datasets & DataHists.
    for (dname, ds) in &graph.datasets {
        if ds.observables.len() != ds.columns.len() {
            return Err(format!(
                "dataset '{dname}': observables count {} != columns count {}",
                ds.observables.len(),
                ds.columns.len()
            ));
        }
        for (obs, col) in ds.observables.iter().zip(ds.columns.iter()) {
            if !graph.variables.contains_key(obs) {
                return Err(format!(
                    "dataset '{dname}': references unknown observable variable '{obs}'"
                ));
            }
            if col.len() != ds.num_entries {
                return Err(format!(
                    "dataset '{dname}': column '{obs}' length {} != num_entries {}",
                    col.len(),
                    ds.num_entries
                ));
            }
        }
        for (cat, col) in &ds.cat_columns {
            if !graph.categories.contains_key(cat) {
                return Err(format!(
                    "dataset '{dname}': references unknown category '{cat}'"
                ));
            }
            if col.len() != ds.num_entries {
                return Err(format!(
                    "dataset '{dname}': category column '{cat}' length {} != num_entries {}",
                    col.len(),
                    ds.num_entries
                ));
            }
        }
        if let Some(ref w) = ds.weights {
            if w.len() != ds.num_entries {
                return Err(format!(
                    "dataset '{dname}': weights length {} != num_entries {}",
                    w.len(),
                    ds.num_entries
                ));
            }
        }
    }
    for (hname, dh) in &graph.data_hists {
        if dh.observables.len() != dh.bin_edges.len() {
            return Err(format!(
                "data_hist '{hname}': observables count {} != bin_edges count {}",
                dh.observables.len(),
                dh.bin_edges.len()
            ));
        }
        let mut expected_bins: usize = 1;
        for (obs, edges) in dh.observables.iter().zip(dh.bin_edges.iter()) {
            if !graph.variables.contains_key(obs) && !graph.categories.contains_key(obs) {
                return Err(format!(
                    "data_hist '{hname}': references unknown observable '{obs}'"
                ));
            }
            validate_strictly_increasing(edges, &format!("data_hist '{hname}' edges({obs})"))?;
            expected_bins = expected_bins
                .checked_mul(edges.len().saturating_sub(1))
                .ok_or_else(|| format!("data_hist '{hname}': bin count overflow"))?;
        }
        if dh.weights.len() != expected_bins {
            return Err(format!(
                "data_hist '{hname}': weights length {} != expected bin count {expected_bins}",
                dh.weights.len()
            ));
        }
        if dh.sumw2.len() != expected_bins {
            return Err(format!(
                "data_hist '{hname}': sumw2 length {} != expected bin count {expected_bins}",
                dh.sumw2.len()
            ));
        }
    }

    // 7. ModelConfigs & discrete_params.
    for mc in &graph.model_configs {
        if let Some(ref p) = mc.pdf {
            if !graph.pdfs.contains_key(p) {
                return Err(format!(
                    "ModelConfig '{}': references unknown pdf '{p}'",
                    mc.name
                ));
            }
        }
        for obs in &mc.observables {
            if !is_any_arg(obs) {
                return Err(format!(
                    "ModelConfig '{}': references unknown observable '{obs}'",
                    mc.name
                ));
            }
        }
        for poi in &mc.pois {
            if !is_any_arg(poi) {
                return Err(format!(
                    "ModelConfig '{}': references unknown POI '{poi}'",
                    mc.name
                ));
            }
        }
        for nuis in &mc.nuisances {
            if !is_any_arg(nuis) {
                return Err(format!(
                    "ModelConfig '{}': references unknown nuisance '{nuis}'",
                    mc.name
                ));
            }
        }
        for gobs in &mc.global_observables {
            if !is_any_arg(gobs) {
                return Err(format!(
                    "ModelConfig '{}': references unknown global observable '{gobs}'",
                    mc.name
                ));
            }
        }
    }
    for dp in &graph.discrete_params {
        if !graph.categories.contains_key(dp) && !graph.variables.contains_key(dp) {
            return Err(format!(
                "discrete_params references unknown category/variable '{dp}'"
            ));
        }
    }

    Ok(())
}

fn pdf_children(pdef: &RooPdfDef) -> Vec<&str> {
    match pdef {
        RooPdfDef::AddPdf { pdfs, .. }
        | RooPdfDef::ProdPdf { pdfs, .. }
        | RooPdfDef::MultiPdf { pdfs, .. } => pdfs.iter().map(String::as_str).collect(),
        RooPdfDef::ExtendPdf { pdf, .. } | RooPdfDef::ParametricShapeBinPdf { pdf, .. } => {
            vec![pdf.as_str()]
        }
        RooPdfDef::Simultaneous { channel_pdfs, .. } => {
            channel_pdfs.iter().map(|(_, p)| p.as_str()).collect()
        }
        RooPdfDef::RealSumPdf { funcs, .. } => funcs.iter().map(String::as_str).collect(),
        RooPdfDef::FftConv { pdf1, pdf2, .. } => vec![pdf1.as_str(), pdf2.as_str()],
        RooPdfDef::FastVerticalInterpHistPdf2D { funcs, .. } => {
            funcs.iter().map(String::as_str).collect()
        }
        _ => Vec::new(),
    }
}

fn reachable_pdfs(root: &str, pdfs: &BTreeMap<String, RooPdfDef>) -> HashSet<String> {
    let mut visited = HashSet::new();
    let mut stack = vec![root.to_string()];
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur.clone()) {
            continue;
        }
        if let Some(pdef) = pdfs.get(&cur) {
            for child in pdf_children(pdef) {
                stack.push(child.to_string());
            }
        }
    }
    visited
}

fn check_pdf_dag_acyclic(pdfs: &BTreeMap<String, RooPdfDef>) -> Result<(), String> {
    // 0 = unvisited, 1 = visiting (on stack), 2 = done
    let mut state: HashMap<&str, u8> = HashMap::with_capacity(pdfs.len());
    fn dfs<'a>(
        node: &'a str,
        pdfs: &'a BTreeMap<String, RooPdfDef>,
        state: &mut HashMap<&'a str, u8>,
        path: &mut Vec<&'a str>,
    ) -> Result<(), String> {
        state.insert(node, 1);
        path.push(node);
        if let Some(pdef) = pdfs.get(node) {
            for child in pdf_children(pdef) {
                match state.get(child).copied().unwrap_or(0) {
                    1 => {
                        return Err(format!(
                            "cycle detected in PDF DAG: {} -> {child}",
                            path.join(" -> ")
                        ));
                    }
                    0 => dfs(child, pdfs, state, path)?,
                    _ => {}
                }
            }
        }
        path.pop();
        state.insert(node, 2);
        Ok(())
    }

    let mut path = Vec::new();
    for name in pdfs.keys() {
        if state.get(name.as_str()).copied().unwrap_or(0) == 0 {
            dfs(name.as_str(), pdfs, &mut state, &mut path)?;
        }
    }
    Ok(())
}

// =============================================================================
// Human-Readable Workspace Inspector (`summarize_workspace`)
// =============================================================================

/// Render a clean, multi-section terminal summary of a [`RooWorkspaceGraph`]:
/// workspace header, `ModelConfig` metadata, formatted variable table, categories,
/// functions/formulas, PDF DAG overview, `RooMultiPdf` families & penalties,
/// datasets / `RooDataHist` event counts, and prominently flagged `Unsupported` C++ classes.
pub fn summarize_workspace(graph: &RooWorkspaceGraph) -> String {
    let mut out = String::new();

    // 1. Header.
    if graph.title.is_empty() {
        let _ = writeln!(out, "=== RooWorkspace '{}' ===", graph.name);
    } else {
        let _ = writeln!(
            out,
            "=== RooWorkspace '{}' ({}) ===",
            graph.name, graph.title
        );
    }
    let _ = writeln!(
        out,
        "Counts: {} variables | {} categories | {} functions | {} PDFs | {} datasets | {} data_hists | {} model_configs",
        graph.variables.len(),
        graph.categories.len(),
        graph.functions.len(),
        graph.pdfs.len(),
        graph.datasets.len(),
        graph.data_hists.len(),
        graph.model_configs.len()
    );

    // 2. ModelConfigs & discrete parameters.
    if !graph.model_configs.is_empty() || !graph.discrete_params.is_empty() {
        let _ = writeln!(out, "\n[ModelConfig]");
        for mc in &graph.model_configs {
            let _ = writeln!(
                out,
                "  {} (pdf: {})",
                mc.name,
                mc.pdf.as_deref().unwrap_or("<none>")
            );
            let _ = writeln!(out, "    POIs               : {}", fmt_list(&mc.pois));
            let _ = writeln!(out, "    Observables        : {}", fmt_list(&mc.observables));
            let _ = writeln!(out, "    Nuisances          : {}", fmt_list(&mc.nuisances));
            let _ = writeln!(
                out,
                "    Global observables : {}",
                fmt_list(&mc.global_observables)
            );
        }
        if !graph.discrete_params.is_empty() {
            let _ = writeln!(
                out,
                "  Discrete parameters  : {}",
                fmt_list(&graph.discrete_params)
            );
        }
    }

    // 3. Variable table.
    if !graph.variables.is_empty() {
        let _ = writeln!(out, "\n[Variables] ({})", graph.variables.len());
        let name_w = graph
            .variables
            .keys()
            .map(String::len)
            .max()
            .unwrap_or(4)
            .clamp(4, 36);
        let _ = writeln!(
            out,
            "  {:<name_w$}  {:>12}  {:>25}  {:>6}  Binning",
            "Name", "Value", "Range", "State"
        );
        let _ = writeln!(
            out,
            "  {:-<name_w$}  {:-<12}  {:-<25}  {:-<6}  {:-<16}",
            "", "", "", "", ""
        );
        for v in graph.variables.values() {
            let range = if v.min <= UNBOUNDED_MIN * 0.5 && v.max >= UNBOUNDED_MAX * 0.5 {
                "(-inf, +inf)".to_string()
            } else {
                format!("[{}, {}]", fmt_compact(v.min), fmt_compact(v.max))
            };
            let state = if v.constant { "const" } else { "float" };
            let binning = match &v.bins {
                Some(RooBinning::Uniform { nbins, lo, hi }) => {
                    format!(
                        "uniform({nbins}, [{}, {}])",
                        fmt_compact(*lo),
                        fmt_compact(*hi)
                    )
                }
                Some(RooBinning::Variable { edges }) => {
                    format!("variable({} bins)", edges.len().saturating_sub(1))
                }
                None => "-".to_string(),
            };
            let _ = writeln!(
                out,
                "  {:<name_w$}  {:>12}  {:>25}  {:>6}  {}",
                v.name,
                fmt_compact(v.value),
                range,
                state,
                binning
            );
        }
    }

    // 4. Categories.
    if !graph.categories.is_empty() {
        let _ = writeln!(out, "\n[Categories] ({})", graph.categories.len());
        for c in graph.categories.values() {
            let states: Vec<String> = c
                .states
                .iter()
                .map(|(lbl, idx)| format!("{lbl}={idx}"))
                .collect();
            let _ = writeln!(
                out,
                "  {} (active={}): [{}]",
                c.name,
                c.index,
                states.join(", ")
            );
        }
    }

    // 5. Functions & Formulas.
    if !graph.functions.is_empty() {
        let _ = writeln!(out, "\n[Functions] ({})", graph.functions.len());
        for (fname, fdef) in &graph.functions {
            let _ = writeln!(out, "  {fname}: {}", describe_func(fdef));
        }
    }

    // 6. PDF DAG Overview.
    if !graph.pdfs.is_empty() {
        let _ = writeln!(out, "\n[PDF DAG] ({})", graph.pdfs.len());
        let mut rendered = HashSet::new();
        for mc in &graph.model_configs {
            if let Some(ref root_pdf) = mc.pdf {
                if graph.pdfs.contains_key(root_pdf) {
                    let _ = writeln!(out, "  Root ({}):", mc.name);
                    write_pdf_tree(root_pdf, &graph.pdfs, 2, &mut rendered, &mut out);
                }
            }
        }
        let unrendered: Vec<&String> = graph
            .pdfs
            .keys()
            .filter(|k| !rendered.contains(k.as_str()))
            .collect();
        if !unrendered.is_empty() {
            if !rendered.is_empty() {
                let _ = writeln!(out, "  Other PDFs:");
            }
            for pname in unrendered {
                if let Some(pdef) = graph.pdfs.get(pname) {
                    let _ = writeln!(out, "  - {pname}: {}", describe_pdf(pdef));
                }
            }
        }
    }

    // 7. RooMultiPdf Families & Penalties.
    let multipdfs: Vec<(&String, &RooPdfDef)> = graph
        .pdfs
        .iter()
        .filter(|(_, p)| matches!(p, RooPdfDef::MultiPdf { .. }))
        .collect();
    if !multipdfs.is_empty() {
        let _ = writeln!(out, "\n[RooMultiPdf Families] ({})", multipdfs.len());
        for (mname, pdef) in multipdfs {
            if let RooPdfDef::MultiPdf {
                cat,
                pdfs,
                correction,
                per_pdf_corrections,
            } = pdef
            {
                let _ = writeln!(
                    out,
                    "  {mname} (cat={cat}, cFactor={correction}, {} PDFs):",
                    pdfs.len()
                );
                for (i, sub) in pdfs.iter().enumerate() {
                    if let Some(&corr) = per_pdf_corrections.get(i) {
                        let _ = writeln!(
                            out,
                            "    [{i}] {sub} (corr={corr:.3}, penalty={:.3})",
                            correction * corr
                        );
                    } else {
                        let _ = writeln!(out, "    [{i}] {sub}");
                    }
                }
            }
        }
    }

    // 8. Datasets & DataHists.
    if !graph.datasets.is_empty() || !graph.data_hists.is_empty() {
        let _ = writeln!(
            out,
            "\n[Datasets & DataHists] ({} unbinned, {} binned)",
            graph.datasets.len(),
            graph.data_hists.len()
        );
        for ds in graph.datasets.values() {
            let cat_names: Vec<String> = ds.cat_columns.iter().map(|(c, _)| c.clone()).collect();
            let weighted = if ds.weights.is_some() { "yes" } else { "no" };
            let _ = writeln!(
                out,
                "  [unbinned] {}: {} entries, sum_w={}, weighted={}, obs=[{}], cats=[{}]",
                ds.name,
                ds.num_entries,
                fmt_compact(ds.sum_weights),
                weighted,
                ds.observables.join(", "),
                cat_names.join(", ")
            );
        }
        for dh in graph.data_hists.values() {
            let _ = writeln!(
                out,
                "  [binned]   {}: {} bins, sum_entries={}, obs=[{}]",
                dh.name,
                dh.weights.len(),
                fmt_compact(dh.sum_entries),
                dh.observables.join(", ")
            );
        }
    }

    // 9. Unsupported Custom C++ Classes.
    let mut unsupported: Vec<(&str, &str, &str, &[String])> = Vec::new();
    for (name, pdef) in &graph.pdfs {
        if let RooPdfDef::Unsupported {
            class_name,
            servers,
        } = pdef
        {
            unsupported.push(("PDF", name.as_str(), class_name.as_str(), servers.as_slice()));
        }
    }
    for (name, fdef) in &graph.functions {
        if let RooFuncDef::Unsupported {
            class_name,
            servers,
        } = fdef
        {
            unsupported.push((
                "Function",
                name.as_str(),
                class_name.as_str(),
                servers.as_slice(),
            ));
        }
    }
    if !unsupported.is_empty() {
        let _ = writeln!(
            out,
            "\n[WARNING: Unsupported Custom C++ Classes] ({})",
            unsupported.len()
        );
        for (kind, name, cls, servers) in unsupported {
            let _ = writeln!(
                out,
                "  ! [{kind}] {name}: C++ class '{cls}' (servers: [{}])",
                servers.join(", ")
            );
        }
    }

    out
}

fn fmt_compact(x: f64) -> String {
    if !x.is_finite() {
        return format!("{x}");
    }
    let ax = x.abs();
    if ax == 0.0 {
        return "0".to_string();
    }
    if !(1e-3..1e6).contains(&ax) {
        return format!("{x:.4e}");
    }
    let s = format!("{x:.5}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    trimmed.to_string()
}

fn fmt_list(items: &[String]) -> String {
    if items.is_empty() {
        "<none>".to_string()
    } else {
        items.join(", ")
    }
}

fn write_pdf_tree(
    name: &str,
    pdfs: &BTreeMap<String, RooPdfDef>,
    depth: usize,
    rendered: &mut HashSet<String>,
    out: &mut String,
) {
    let indent = "  ".repeat(depth);
    let already = !rendered.insert(name.to_string());
    let Some(pdef) = pdfs.get(name) else {
        let _ = writeln!(out, "{indent}- {name}: <missing>");
        return;
    };
    if already {
        let _ = writeln!(out, "{indent}- {name} (see above)");
        return;
    }
    let _ = writeln!(out, "{indent}- {name}: {}", describe_pdf(pdef));
    if depth < 16 {
        for child in pdf_children(pdef) {
            write_pdf_tree(child, pdfs, depth + 1, rendered, out);
        }
    }
}

fn describe_pdf(pdef: &RooPdfDef) -> String {
    match pdef {
        RooPdfDef::Gaussian { x, mean, sigma } => format!("Gaussian(x={x}, mean={mean}, sigma={sigma})"),
        RooPdfDef::CrystalBall {
            x,
            mean,
            sigma,
            alpha,
            n,
        } => format!("CrystalBall(x={x}, mean={mean}, sigma={sigma}, alpha={alpha}, n={n})"),
        RooPdfDef::DoubleCrystalBall {
            x,
            mean,
            sigma,
            sigma_r,
            alpha_l,
            n_l,
            alpha_r,
            n_r,
        } => match sigma_r {
            Some(sr) => format!(
                "DoubleCrystalBall(x={x}, mean={mean}, sigmaL={sigma}, sigmaR={sr}, aL={alpha_l}, nL={n_l}, aR={alpha_r}, nR={n_r})"
            ),
            None => format!(
                "DoubleCrystalBall(x={x}, mean={mean}, sigma={sigma}, aL={alpha_l}, nL={n_l}, aR={alpha_r}, nR={n_r})"
            ),
        },
        RooPdfDef::Voigtian {
            x,
            mean,
            width,
            sigma,
        } => format!("Voigtian(x={x}, mean={mean}, width={width}, sigma={sigma})"),
        RooPdfDef::BreitWigner { x, mean, width } => {
            format!("BreitWigner(x={x}, mean={mean}, width={width})")
        }
        RooPdfDef::Landau { x, mean, sigma } => format!("Landau(x={x}, mean={mean}, sigma={sigma})"),
        RooPdfDef::Argus { x, m0, c, p } => format!("Argus(x={x}, m0={m0}, c={c}, p={p})"),
        RooPdfDef::Exponential { x, lambda, negate } => {
            if *negate {
                format!("Exponential(x={x}, lambda=-{lambda})")
            } else {
                format!("Exponential(x={x}, lambda={lambda})")
            }
        }
        RooPdfDef::SumExp { x, terms } => format!("SumExp(x={x}, {} terms)", terms.len()),
        RooPdfDef::PowerLaw { x, exponent } => format!("PowerLaw(x={x}, exponent={exponent})"),
        RooPdfDef::Laurent { x, terms } => format!("Laurent(x={x}, {} terms)", terms.len()),
        RooPdfDef::Dijet { x, sqrt_s, params } => {
            format!("Dijet(x={x}, sqrt_s={sqrt_s}, params=[{}])", params.join(", "))
        }
        RooPdfDef::Bernstein {
            x,
            coeffs,
            squared,
            implicit_c0,
            ..
        } => format!(
            "Bernstein(x={x}, deg={}, squared={squared}, implicit_c0={implicit_c0})",
            if *implicit_c0 {
                coeffs.len()
            } else {
                coeffs.len().saturating_sub(1)
            }
        ),
        RooPdfDef::Chebychev { x, coeffs } => {
            format!("Chebychev(x={x}, order={})", coeffs.len())
        }
        RooPdfDef::Polynomial {
            x,
            coeffs,
            lowest_order,
        } => format!(
            "Polynomial(x={x}, {} coeffs, lowest_order={lowest_order})",
            coeffs.len()
        ),
        RooPdfDef::GenericPdf {
            formula,
            dependents,
        } => format!("GenericPdf(\"{formula}\", deps=[{}])", dependents.join(", ")),
        RooPdfDef::HistPdf {
            observables,
            data_hist,
            interpolation_order,
        } => format!(
            "HistPdf(obs=[{}], hist={data_hist}, order={interpolation_order})",
            observables.join(", ")
        ),
        RooPdfDef::ParametricShapeBinPdf {
            pdf,
            observable,
            bin_edges,
        } => format!(
            "ParametricShapeBinPdf(pdf={pdf}, obs={observable}, {} bins)",
            bin_edges.len().saturating_sub(1)
        ),
        RooPdfDef::AddPdf {
            pdfs,
            coeffs,
            recursive,
            extended,
        } => format!(
            "AddPdf(pdfs=[{}], coeffs=[{}], extended={extended}, recursive={recursive})",
            pdfs.join(", "),
            coeffs.join(", ")
        ),
        RooPdfDef::ExtendPdf { pdf, norm } => format!("ExtendPdf(pdf={pdf}, norm={norm})"),
        RooPdfDef::ProdPdf {
            pdfs,
            conditional_obs,
        } => {
            if conditional_obs.is_empty() {
                format!("ProdPdf([{}])", pdfs.join(", "))
            } else {
                format!(
                    "ProdPdf([{}], {} conditional)",
                    pdfs.join(", "),
                    conditional_obs.len()
                )
            }
        }
        RooPdfDef::Simultaneous {
            index_cat,
            channel_pdfs,
        } => {
            let pairs: Vec<String> = channel_pdfs
                .iter()
                .map(|(ch, p)| format!("{ch}=>{p}"))
                .collect();
            format!("Simultaneous(cat={index_cat}, [{}])", pairs.join(", "))
        }
        RooPdfDef::MultiPdf {
            cat,
            pdfs,
            correction,
            ..
        } => format!(
            "MultiPdf(cat={cat}, cFactor={correction}, pdfs=[{}])",
            pdfs.join(", ")
        ),
        RooPdfDef::BifurGauss {
            x,
            mean,
            sigma_l,
            sigma_r,
        } => format!("BifurGauss(x={x}, mean={mean}, sigmaL={sigma_l}, sigmaR={sigma_r})"),
        RooPdfDef::Uniform { observables } => {
            format!("Uniform(x=[{}])", observables.join(", "))
        }
        RooPdfDef::Gamma { x, gamma, beta, mu } => {
            format!("Gamma(x={x}, gamma={gamma}, beta={beta}, mu={mu})")
        }
        RooPdfDef::Poisson {
            x,
            mean,
            no_rounding,
            ..
        } => format!("Poisson(x={x}, mean={mean}, no_rounding={no_rounding})"),
        RooPdfDef::ParametricHist {
            x,
            pars,
            morph_coeffs,
            ..
        } => format!(
            "ParametricHist(x={x}, bins={}, morphs={})",
            pars.len(),
            morph_coeffs.len()
        ),
        RooPdfDef::RealSumPdf {
            funcs,
            coeffs,
            extended,
            ..
        } => format!(
            "RealSumPdf(funcs=[{}], coeffs=[{}], extended={extended})",
            funcs.join(", "),
            coeffs.join(", ")
        ),
        RooPdfDef::FftConv {
            x,
            pdf1,
            pdf2,
            buffer_fraction,
            n_bins,
            ..
        } => format!(
            "FftConv(x={x}, pdf1={pdf1}, pdf2={pdf2}, bufFrac={buffer_fraction}, nBins={:?})",
            n_bins
        ),
        RooPdfDef::FastVerticalInterpHistPdf2D {
            x,
            y,
            coefs,
            funcs,
            smooth_region,
            smooth_algo,
            conditional,
            ..
        } => format!(
            "FastVerticalInterpHistPdf2D(x={x}, y={y}, morphs={}, funcs={}, smooth={smooth_region}, algo={smooth_algo}, cond={conditional})",
            coefs.len(),
            funcs.len()
        ),
        RooPdfDef::ModZ {
            x,
            a,
            b,
            c,
            bern_coeffs,
            ..
        } => format!(
            "ModZ(x={x}, a={a}, b={:?}, c={:?}, bern={})",
            b,
            c,
            bern_coeffs.len()
        ),
        RooPdfDef::SumTwoExp {
            x,
            a1,
            a2,
            f,
            offset,
            ..
        } => format!("SumTwoExp(x={x}, a1={a1}, a2={a2}, f={f}, offset={offset})"),
        RooPdfDef::Unsupported {
            class_name,
            servers,
        } => format!(
            "UNSUPPORTED C++ '{class_name}' (servers=[{}])",
            servers.join(", ")
        ),
    }
}

fn describe_func(fdef: &RooFuncDef) -> String {
    match fdef {
        RooFuncDef::Const(v) => format!("Const({v})"),
        RooFuncDef::Formula {
            expression,
            dependents,
        } => format!("Formula(\"{expression}\", deps=[{}])", dependents.join(", ")),
        RooFuncDef::Product(args) => format!("Product([{}])", args.join(", ")),
        RooFuncDef::Addition(args) => format!("Addition([{}])", args.join(", ")),
        RooFuncDef::LinearVar { var, slope, offset } => {
            format!("LinearVar({slope} * {var} + {offset})")
        }
        RooFuncDef::RecursiveFraction(args) => {
            format!("RecursiveFraction([{}])", args.join(", "))
        }
        RooFuncDef::ProcessNormalization {
            nominal,
            sym_log_kappas,
            asym_log_kappas,
            other_factors,
        } => format!(
            "ProcessNormalization(nom={nominal}, sym={}, asym={}, other=[{}])",
            sym_log_kappas.len(),
            asym_log_kappas.len(),
            other_factors.join(", ")
        ),
        RooFuncDef::AsymPow {
            kappa_low,
            kappa_high,
            theta,
        } => format!("AsymPow(lo={kappa_low}, hi={kappa_high}, theta={theta})"),
        RooFuncDef::Spline1D {
            x,
            xs,
            interp_type,
            ..
        } => format!("Spline1D(x={x}, knots={}, type={interp_type})", xs.len()),
        RooFuncDef::HistFunc {
            observables,
            data_hist,
            interpolation_order,
            ..
        } => format!(
            "HistFunc(obs=[{}], hist={data_hist}, order={interpolation_order})",
            observables.join(", ")
        ),
        RooFuncDef::CmsHistFunc {
            x,
            nominal,
            vmorphs,
            vtype,
            ..
        } => format!(
            "CMSHistFunc(x={x}, bins={}, vmorphs={}, vtype={vtype})",
            nominal.len(),
            vmorphs.len()
        ),
        RooFuncDef::CmsHistFuncWrapper { x, func, err, idx } => {
            format!("CMSHistFuncWrapper(x={x}, func={func}, err={err}, idx={idx})")
        }
        RooFuncDef::CmsHistErrorPropagator {
            x,
            funcs,
            binpars,
            ..
        } => format!(
            "CMSHistErrorPropagator(x={x}, funcs={}, binpars={})",
            funcs.len(),
            binpars.len()
        ),
        RooFuncDef::Unsupported {
            class_name,
            servers,
        } => format!(
            "UNSUPPORTED C++ '{class_name}' (servers=[{}])",
            servers.join(", ")
        ),
    }
}

// =============================================================================
// Named-Variable Formula Rewriter & Inline Numeric Literal Shorthand
// =============================================================================

/// Rewrite a formula string supporting `@0`/`@1`, `x[0]`/`x[1]`, AND named variable identifiers
/// into canonical `@k` form with an ordered `dependents` vector.
///
/// Function calls (identifiers followed by `(`, including `TMath::Power(...)`, `exp(...)`, etc.)
/// and scientific-notation numbers (`1.5e-3`, `2E+4`) are preserved verbatim.
fn rewrite_named_formula(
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
                format!("formula '{owner}': invalid positional index '@{}'", &trimmed[start..end])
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
        if b.is_ascii_digit()
            || (b == b'.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit))
        {
            let start = i;
            i += 1;
            while i < len {
                let c = bytes[i];
                let exp_sign = (c == b'+' || c == b'-')
                    && i > start
                    && matches!(bytes[i - 1], b'e' | b'E');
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
            i += 1;
            while i < len {
                let c = bytes[i];
                if c.is_ascii_alphanumeric() || c == b'_' {
                    i += 1;
                } else if c == b':' && bytes.get(i + 1) == Some(&b':') {
                    i += 2;
                } else {
                    break;
                }
            }
            let ident = &trimmed[start..i];

            // Look ahead past whitespace to distinguish function calls `fn(...)` and ROOT `x[k]`.
            let mut look = i;
            while look < len && bytes[look].is_ascii_whitespace() {
                look += 1;
            }
            if look < len && bytes[look] == b'(' {
                // Function call: preserve verbatim!
                out.push_str(ident);
                continue;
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

fn alloc_const_ref(val: f64, hint: &str, graph: &mut RooWorkspaceGraph) -> String {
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

fn resolve_real_ref(
    val: &JsonValue,
    hint: &str,
    graph: &mut RooWorkspaceGraph,
) -> Result<String, String> {
    if let Some(s) = val.as_str() {
        if s.is_empty() {
            return Err(format!("parameter reference '{hint}' cannot be empty"));
        }
        return Ok(s.to_string());
    }
    if let Some(n) = val.as_f64() {
        if !n.is_finite() {
            return Err(format!("inline numeric constant '{hint}' must be finite"));
        }
        return Ok(alloc_const_ref(n, hint, graph));
    }
    Err(format!(
        "parameter reference '{hint}' must be a variable/function name string or numeric literal"
    ))
}

fn resolve_real_ref_list(
    val: &JsonValue,
    hint_prefix: &str,
    graph: &mut RooWorkspaceGraph,
) -> Result<Vec<String>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("'{hint_prefix}' must be an array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        out.push(resolve_real_ref(item, &format!("{hint_prefix}_{i}"), graph)?);
    }
    Ok(out)
}

fn req_arg_field(
    obj: &JsonMap<String, JsonValue>,
    keys: &[&str],
    owner: &str,
    canonical: &str,
    graph: &mut RooWorkspaceGraph,
) -> Result<String, String> {
    for k in keys {
        if let Some(v) = obj.get(*k) {
            return resolve_real_ref(v, &format!("{owner}_{canonical}"), graph);
        }
    }
    Err(format!(
        "'{owner}' missing required field '{canonical}' (aliases: {})",
        keys.join("/")
    ))
}

// =============================================================================
// Low-Level JSON / Numeric / Bulk TTree Helpers
// =============================================================================

fn req_nonempty_string(
    obj: &JsonMap<String, JsonValue>,
    key: &str,
    ctx: &str,
) -> Result<String, String> {
    let s = opt_string(obj, key)?
        .ok_or_else(|| format!("{ctx} missing required string field '{key}'"))?;
    if s.is_empty() {
        return Err(format!("{ctx}: field '{key}' cannot be empty"));
    }
    Ok(s)
}

fn opt_string(obj: &JsonMap<String, JsonValue>, key: &str) -> Result<Option<String>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(format!("field '{key}' must be a string")),
    }
}

fn parse_finite_f64(val: &JsonValue, ctx: &str) -> Result<f64, String> {
    let n = val
        .as_f64()
        .ok_or_else(|| format!("{ctx} must be a number"))?;
    if !n.is_finite() {
        return Err(format!("{ctx} must be finite (got {n})"));
    }
    Ok(n)
}

fn parse_f64_bound(val: &JsonValue, default_inf: f64, ctx: &str) -> Result<f64, String> {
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
    parse_finite_f64(val, ctx)
}

fn req_f64_field(
    obj: &JsonMap<String, JsonValue>,
    key: &str,
    ctx: &str,
) -> Result<f64, String> {
    let v = obj
        .get(key)
        .ok_or_else(|| format!("{ctx} missing required numeric field '{key}'"))?;
    parse_finite_f64(v, &format!("{ctx}.{key}"))
}

fn parse_bool(val: &JsonValue, ctx: &str) -> Result<bool, String> {
    val.as_bool()
        .ok_or_else(|| format!("{ctx} must be a boolean"))
}

fn parse_usize(val: &JsonValue, ctx: &str) -> Result<usize, String> {
    let u = val
        .as_u64()
        .ok_or_else(|| format!("{ctx} must be a non-negative integer"))?;
    usize::try_from(u).map_err(|_| format!("{ctx}: integer {u} out of range"))
}

fn parse_i32(val: &JsonValue, ctx: &str) -> Result<i32, String> {
    let i = val
        .as_i64()
        .ok_or_else(|| format!("{ctx} must be an integer"))?;
    i32::try_from(i).map_err(|_| format!("{ctx}: integer {i} out of i32 range"))
}

fn parse_bounds_pair(val: &JsonValue, ctx: &str) -> Result<(f64, f64), String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx} must be a 2-element [min, max] array"))?;
    if arr.len() != 2 {
        return Err(format!("{ctx} must have exactly 2 elements [min, max]"));
    }
    Ok((
        parse_finite_f64(&arr[0], &format!("{ctx}[0]"))?,
        parse_finite_f64(&arr[1], &format!("{ctx}[1]"))?,
    ))
}

fn parse_bounds_pair_unbounded(val: &JsonValue, ctx: &str) -> Result<(f64, f64), String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx} must be a 2-element [min, max] array"))?;
    if arr.len() != 2 {
        return Err(format!("{ctx} must have exactly 2 elements [min, max]"));
    }
    Ok((
        parse_f64_bound(&arr[0], UNBOUNDED_MIN, &format!("{ctx}[0]"))?,
        parse_f64_bound(&arr[1], UNBOUNDED_MAX, &format!("{ctx}[1]"))?,
    ))
}

fn parse_string_list(val: &JsonValue, ctx: &str) -> Result<Vec<String>, String> {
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

fn parse_f64_list(val: &JsonValue, ctx: &str) -> Result<Vec<f64>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx} must be an array of numbers"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        out.push(parse_finite_f64(item, &format!("{ctx}[{i}]"))?);
    }
    Ok(out)
}

fn parse_row_matrix(
    val: &JsonValue,
    ncols: usize,
    ctx: &str,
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
                cols[ci].push(parse_finite_f64(item, &format!("{ctx}[{ri}][{ci}]"))?);
            }
        } else if ncols == 1 && row_val.is_number() {
            cols[0].push(parse_finite_f64(row_val, &format!("{ctx}[{ri}]"))?);
        } else {
            return Err(format!("{ctx}[{ri}] must be an array of {ncols} numbers"));
        }
    }
    Ok(cols)
}

fn validate_strictly_increasing(edges: &[f64], ctx: &str) -> Result<(), String> {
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

fn json_f64(v: f64) -> Result<JsonValue, String> {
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

fn json_f64_vec(xs: &[f64]) -> Result<JsonValue, String> {
    let mut arr = Vec::with_capacity(xs.len());
    for &x in xs {
        arr.push(json_f64(x)?);
    }
    Ok(JsonValue::Array(arr))
}

fn json_string_vec(xs: &[String]) -> JsonValue {
    JsonValue::Array(xs.iter().map(|s| JsonValue::String(s.clone())).collect())
}

fn push_unique(vec: &mut Vec<String>, item: String) {
    if !vec.iter().any(|x| x == &item) {
        vec.push(item);
    }
}

fn dedup_in_place(vec: &mut Vec<String>) {
    let mut seen = HashSet::new();
    vec.retain(|x| seen.insert(x.clone()));
}

/// Compensated (Kahan) sum matching `ROOT::Math::KahanSum<double, 1>` and `graph.rs`.
fn kahan_sum(xs: &[f64]) -> f64 {
    let (mut sum, mut carry) = (0.0f64, 0.0f64);
    for &x in xs {
        let y = x - carry;
        let t = sum + y;
        carry = (t - sum) - y;
        sum = t;
    }
    0.0 + sum
}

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
