//! Parametric HS3 `v0.2` JSON importer and lossless exporter driven by [`super::schema`].
//!
//! Enforces strict schema-driven unknown-key rejection and duplicate-definition parity with
//! [`super::toml_io`], shares the canonical HS3 distribution registry with [`crate::hs3`], and
//! applies `#[deny(clippy::wildcard_enum_match_arm)]` on every exhaustive `RooPdfDef` and
//! `RooFuncDef` dispatch.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde_json::{json, Map as JsonMap, Value as JsonValue};

use crate::workspace::graph::{
    RooBinning, RooCatDef, RooDataHistDef, RooDataSetDef, RooFuncDef, RooModelConfigDef, RooPdfDef,
    RooVarDef, RooWorkspaceGraph,
};

use super::read_nodes::{parse_hs3_axis_names, read_function, read_pdf};
use super::schema::{resolve_hs3_dist_kind, Dialect, FuncKind, Hs3DistKind, PdfKind, HS3_VERSION};
use super::toml_io::{
    finalize_dataset, load_csv_dataset, load_root_tree_dataset, parse_decl_category,
    parse_delimiter, parse_fit_ranges_spec, parse_inline_cat_columns, parse_named_ranges_map,
};
use super::validate::validate_workspace;
use super::write_nodes::{
    is_written_with_model, put_fit_ranges, put_named_ranges, write_function, write_functions,
    write_pdf, TableWriter,
};
use super::{
    check_allowed_keys, empty_graph, json_f64, kahan_sum, opt_string, parse_bool, parse_f64_bound,
    parse_f64_list, parse_finite_f64, parse_row_matrix, parse_string_list, parse_usize,
    push_unique, req_f64_field, req_nonempty_string, validate_strictly_increasing, UNBOUNDED_MAX,
    UNBOUNDED_MIN,
};

// =============================================================================
// Public Entry Points
// =============================================================================

/// Parse an HS3 `v0.2`-compatible JSON workspace into a [`RooWorkspaceGraph`].
pub fn parse_hs3_json(text: &str, base_dir: Option<&Path>) -> Result<RooWorkspaceGraph, String> {
    let root: JsonValue =
        serde_json::from_str(text).map_err(|e| format!("failed to parse HS3 JSON: {e}"))?;
    parse_hs3_value(&root, base_dir)
}

/// Typed variant of [`export_hs3_json`] returning [`crate::error::EngineResult`].
pub fn export_hs3_json_typed(graph: &RooWorkspaceGraph) -> crate::error::EngineResult<String> {
    export_hs3_json(graph).map_err(|e| crate::error::EngineError::workspace("hs3_export", e))
}

/// Export any [`RooWorkspaceGraph`] into pretty-printed HS3 `v0.2`-compatible JSON.
///
/// The emitted JSON carries `"hs3_version": "0.2"` and round-trips losslessly through
/// [`parse_hs3_json`].
pub fn export_hs3_json(graph: &RooWorkspaceGraph) -> Result<String, String> {
    let value = build_hs3_json_value(graph)?;
    serde_json::to_string_pretty(&value).map_err(|e| format!("failed to serialize HS3 JSON: {e}"))
}

// =============================================================================
// HS3 v0.2 JSON Parser (`parse_hs3_value`)
// =============================================================================

const ALLOWED_HS3_TOP_KEYS: &[&str] = &[
    "metadata",
    "domains",
    "parameter_points",
    "distributions",
    "functions",
    "data",
    "likelihoods",
    "analyses",
    "misc",
    "categories",
    "variables",
];

pub(super) fn parse_hs3_value(
    root: &JsonValue,
    base_dir: Option<&Path>,
) -> Result<RooWorkspaceGraph, String> {
    let obj = root
        .as_object()
        .ok_or_else(|| "HS3 document must be a JSON object".to_string())?;
    check_allowed_keys(obj, ALLOWED_HS3_TOP_KEYS, format_args!("HS3 document"))?;

    // 1. Metadata & version check (PAR-04: require metadata.hs3_version).
    let meta = obj
        .get("metadata")
        .ok_or_else(|| {
            "HS3 document missing required 'metadata' object (with 'hs3_version')".to_string()
        })?
        .as_object()
        .ok_or_else(|| "HS3 'metadata' must be a JSON object".to_string())?;
    let ver = meta
        .get("hs3_version")
        .ok_or_else(|| "HS3 document missing required 'metadata.hs3_version' field".to_string())?
        .as_str()
        .ok_or_else(|| "HS3 'metadata.hs3_version' must be a string".to_string())?;
    if !(ver.starts_with(HS3_VERSION) || ver.starts_with("0.1")) {
        return Err(format!(
            "unsupported HS3 version '{ver}' (expected '{HS3_VERSION}')"
        ));
    }
    let ws_name = opt_string(meta, "name")?.unwrap_or_else(|| "w".to_string());
    let ws_title = opt_string(meta, "title")?.unwrap_or_default();

    let mut graph = empty_graph(ws_name, ws_title);
    let misc_obj = obj.get("misc").and_then(JsonValue::as_object);
    let has_misc_discrete = misc_obj.is_some_and(|m| m.contains_key("discrete_params"));

    // 2. Domains -> variable bounds, binnings & named ranges.
    let (mut domain_bounds, domain_order, domain_named_ranges) = parse_hs3_domains(obj)?;
    for (vname, rname, lo, hi) in domain_named_ranges {
        graph.add_named_range(&vname, &rname, lo, hi);
    }

    // 3. Parameter points -> live RooVarDefs + snapshots.
    parse_hs3_parameter_points(obj, &domain_bounds, &mut graph)?;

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
            if graph.categories.contains_key(&cat.name) {
                return Err(format!("HS3: duplicate category '{}'", cat.name));
            }
            graph.categories.insert(cat.name.clone(), cat);
        }
    }

    // 5. Named sets, discrete_params, & snapshot_categories from `misc`.
    if let Some(m) = misc_obj {
        parse_hs3_misc(m, &mut graph)?;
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

    // Canonicalize single-use synthetic `__hs3_neg_*` negation formulas emitted by
    // `export_hs3_json` for `Exponential { negate: false }` back to `negate: false`.
    unwrap_hs3_neg_exponential_helpers(&mut graph);

    // 9. Likelihoods & Analyses -> ModelConfigs.
    parse_hs3_likelihoods_and_analyses(obj, &mut graph)?;

    validate_workspace(&graph)?;
    Ok(graph)
}

type DomainBoundsMap = HashMap<String, (f64, f64, Option<RooBinning>)>;

type DomainNamedRanges = Vec<(String, String, f64, f64)>;

fn parse_hs3_domains(
    obj: &JsonMap<String, JsonValue>,
) -> Result<(DomainBoundsMap, Vec<String>, DomainNamedRanges), String> {
    let mut domain_bounds: DomainBoundsMap = HashMap::new();
    let mut domain_order: Vec<String> = Vec::new();
    let mut named_ranges: DomainNamedRanges = Vec::new();
    let Some(domains_v) = obj.get("domains") else {
        return Ok((domain_bounds, domain_order, named_ranges));
    };
    let domains = domains_v
        .as_array()
        .ok_or_else(|| "HS3 'domains' must be an array".to_string())?;
    let mut seen_domains: HashSet<String> = HashSet::new();
    for (di, d_val) in domains.iter().enumerate() {
        let d_obj = d_val
            .as_object()
            .ok_or_else(|| format!("HS3 domains[{di}] must be an object"))?;
        check_allowed_keys(
            d_obj,
            &["name", "type", "axes"],
            format_args!("HS3 domains[{di}]"),
        )?;
        if let Some(dname) = opt_string(d_obj, "name")? {
            if !seen_domains.insert(dname.clone()) {
                return Err(format!("HS3: duplicate domain '{dname}'"));
            }
        }
        let Some(axes_v) = d_obj.get("axes") else {
            continue;
        };
        let axes = axes_v
            .as_array()
            .ok_or_else(|| format!("HS3 domains[{di}].axes must be an array"))?;
        let mut seen_axes: HashSet<String> = HashSet::new();
        for (ai, ax_val) in axes.iter().enumerate() {
            let ax = ax_val
                .as_object()
                .ok_or_else(|| format!("HS3 domains[{di}].axes[{ai}] must be an object"))?;
            check_allowed_keys(
                ax,
                &[
                    "name",
                    "min",
                    "max",
                    "nbins",
                    "edges",
                    "binning_min",
                    "binning_max",
                    "unsupported_binning",
                    "value",
                    "ranges",
                    "named_ranges",
                ],
                format_args!("HS3 domains[{di}].axes[{ai}]"),
            )?;
            let aname =
                req_nonempty_string(ax, "name", format_args!("HS3 domains[{di}].axes[{ai}]"))?;
            if !seen_axes.insert(aname.clone()) {
                return Err(format!("HS3 domains[{di}]: duplicate axis '{aname}'"));
            }
            let min = match ax.get("min") {
                Some(v) if !v.is_null() => {
                    parse_f64_bound(v, UNBOUNDED_MIN, format_args!("HS3 axis '{aname}'.min"))?
                }
                _ => UNBOUNDED_MIN,
            };
            let max = match ax.get("max") {
                Some(v) if !v.is_null() => {
                    parse_f64_bound(v, UNBOUNDED_MAX, format_args!("HS3 axis '{aname}'.max"))?
                }
                _ => UNBOUNDED_MAX,
            };
            let bins = if let Some(ev) = ax.get("edges") {
                let edges = parse_f64_list(ev, format_args!("HS3 axis '{aname}'.edges"))?;
                validate_strictly_increasing(&edges, format_args!("HS3 axis '{aname}'.edges"))?;
                Some(RooBinning::Variable { edges })
            } else if let Some(nbv) = ax.get("nbins") {
                let nbins = parse_usize(nbv, format_args!("HS3 axis '{aname}'.nbins"))?;
                let blo = match ax.get("binning_min") {
                    Some(v) => {
                        parse_f64_bound(v, min, format_args!("HS3 axis '{aname}'.binning_min"))?
                    }
                    None => min,
                };
                let bhi = match ax.get("binning_max") {
                    Some(v) => {
                        parse_f64_bound(v, max, format_args!("HS3 axis '{aname}'.binning_max"))?
                    }
                    None => max,
                };
                Some(RooBinning::Uniform {
                    nbins,
                    lo: blo,
                    hi: bhi,
                })
            } else {
                opt_string(ax, "unsupported_binning")?.map(RooBinning::Unsupported)
            };
            if let Some(rv) = ax.get("ranges").or_else(|| ax.get("named_ranges")) {
                for (rname, lo, hi) in
                    parse_named_ranges_map(rv, format_args!("HS3 axis '{aname}'.ranges"))?
                {
                    named_ranges.push((aname.clone(), rname, lo, hi));
                }
            }
            if !domain_bounds.contains_key(&aname) {
                domain_order.push(aname.clone());
            }
            domain_bounds.insert(aname, (min, max, bins));
        }
    }
    Ok((domain_bounds, domain_order, named_ranges))
}

fn parse_hs3_parameter_points(
    obj: &JsonMap<String, JsonValue>,
    domain_bounds: &DomainBoundsMap,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
    let preferred_init = obj
        .get("analyses")
        .and_then(JsonValue::as_array)
        .and_then(|arr| arr.first())
        .and_then(JsonValue::as_object)
        .and_then(|a| a.get("init"))
        .and_then(JsonValue::as_str)
        .map(ToString::to_string);

    let Some(pp_v) = obj.get("parameter_points") else {
        return Ok(());
    };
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

    let mut seen_pp_names: HashSet<String> = HashSet::new();
    for (i, pp_val) in pps.iter().enumerate() {
        let pp_obj = pp_val
            .as_object()
            .ok_or_else(|| format!("HS3 parameter_points[{i}] must be an object"))?;
        check_allowed_keys(
            pp_obj,
            &["name", "parameters", "is_snapshot"],
            format_args!("HS3 parameter_points[{i}]"),
        )?;
        let pp_name = opt_string(pp_obj, "name")?.unwrap_or_else(|| format!("point_{i}"));
        if !seen_pp_names.insert(pp_name.clone()) {
            return Err(format!("HS3: duplicate parameter_point '{pp_name}'"));
        }
        let params_arr = pp_obj
            .get("parameters")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                format!("HS3 parameter_points[{i}] ('{pp_name}') missing 'parameters' array")
            })?;

        let is_primary = primary_idx == Some(i);
        let mut snap_vars = Vec::with_capacity(params_arr.len());
        let mut seen_in_point: HashSet<String> = HashSet::with_capacity(params_arr.len());
        for (pi, p_val) in params_arr.iter().enumerate() {
            let vdef = parse_hs3_param(
                p_val,
                domain_bounds,
                &format!("HS3 parameter_points[{i}].parameters[{pi}]"),
            )?;
            if !seen_in_point.insert(vdef.name.clone()) {
                return Err(format!(
                    "HS3 parameter_points[{i}] ('{pp_name}'): duplicate parameter '{}'",
                    vdef.name
                ));
            }
            if is_primary {
                if graph.variables.contains_key(&vdef.name) {
                    return Err(format!(
                        "HS3 parameter_points[{i}] ('{pp_name}'): duplicate parameter '{}'",
                        vdef.name
                    ));
                }
                graph.variables.insert(vdef.name.clone(), vdef);
            } else {
                snap_vars.push(vdef);
            }
        }
        if !is_primary {
            if graph.snapshots.contains_key(&pp_name) {
                return Err(format!("HS3: duplicate snapshot '{pp_name}'"));
            }
            graph.snapshots.insert(pp_name, snap_vars);
        }
    }
    Ok(())
}

fn parse_hs3_misc(
    m: &JsonMap<String, JsonValue>,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
    if let Some(ns_v) = m.get("named_sets") {
        let ns_obj = ns_v
            .as_object()
            .ok_or_else(|| "HS3 misc.named_sets must be an object".to_string())?;
        for (k, v) in ns_obj {
            graph.named_sets.insert(
                k.clone(),
                parse_string_list(v, format_args!("HS3 misc.named_sets.{k}"))?,
            );
        }
    }
    if let Some(dp_v) = m.get("discrete_params") {
        for p in parse_string_list(dp_v, format_args!("HS3 misc.discrete_params"))? {
            push_unique(&mut graph.discrete_params, p);
        }
    }
    if let Some(sc_v) = m.get("snapshot_categories") {
        let sc_obj = sc_v
            .as_object()
            .ok_or_else(|| "HS3 misc.snapshot_categories must be an object".to_string())?;
        for (snap_name, cats_arr_v) in sc_obj {
            let cats_arr = cats_arr_v.as_array().ok_or_else(|| {
                format!("HS3 misc.snapshot_categories.{snap_name} must be an array")
            })?;
            let mut cats_vec = Vec::with_capacity(cats_arr.len());
            for c_val in cats_arr {
                let (cat, _) = parse_decl_category(c_val)?;
                cats_vec.push(cat);
            }
            graph
                .snapshot_categories
                .insert(snap_name.clone(), cats_vec);
        }
    }
    Ok(())
}

fn parse_hs3_likelihoods_and_analyses(
    obj: &JsonMap<String, JsonValue>,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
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
            check_allowed_keys(
                lh_obj,
                &["name", "distributions", "data", "aux_distributions"],
                format_args!("HS3 likelihoods[{i}]"),
            )?;
            let lh_name = opt_string(lh_obj, "name")?.unwrap_or_else(|| format!("likelihood_{i}"));
            if likelihoods.contains_key(&lh_name) {
                return Err(format!("HS3: duplicate likelihood '{lh_name}'"));
            }
            let distributions = match lh_obj.get("distributions") {
                Some(v) => {
                    parse_string_list(v, format_args!("HS3 likelihood '{lh_name}'.distributions"))?
                }
                None => Vec::new(),
            };
            let data = match lh_obj.get("data") {
                Some(v) => parse_string_list(v, format_args!("HS3 likelihood '{lh_name}'.data"))?,
                None => Vec::new(),
            };
            let aux_distributions = match lh_obj.get("aux_distributions") {
                Some(v) => parse_string_list(
                    v,
                    format_args!("HS3 likelihood '{lh_name}'.aux_distributions"),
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
        let mut seen_analyses: HashSet<String> = HashSet::new();
        for (i, an_val) in analyses.iter().enumerate() {
            let an_obj = an_val
                .as_object()
                .ok_or_else(|| format!("HS3 analyses[{i}] must be an object"))?;
            check_allowed_keys(
                an_obj,
                &[
                    "name",
                    "likelihood",
                    "pdf",
                    "domains",
                    "init",
                    "parameters_of_interest",
                    "pois",
                    "observables",
                    "nuisances",
                    "global_observables",
                    "prior",
                    "fit_ranges",
                    "fit_range",
                    "range",
                ],
                format_args!("HS3 analyses[{i}]"),
            )?;
            if let Some(fr_val) = an_obj
                .get("fit_ranges")
                .or_else(|| an_obj.get("fit_range"))
                .or_else(|| an_obj.get("range"))
            {
                parse_fit_ranges_spec(fr_val, format_args!("HS3 analyses[{i}].fit_ranges"), graph)?;
            }
            let an_name = opt_string(an_obj, "name")?.unwrap_or_else(|| {
                if i == 0 {
                    "ModelConfig".to_string()
                } else {
                    format!("ModelConfig_{i}")
                }
            });
            if !seen_analyses.insert(an_name.clone()) {
                return Err(format!("HS3: duplicate analysis '{an_name}'"));
            }
            let lh = match opt_string(an_obj, "likelihood")? {
                Some(lh_name) => Some(likelihoods.get(&lh_name).ok_or_else(|| {
                    format!("HS3 analysis '{an_name}' references unknown likelihood '{lh_name}'")
                })?),
                None => None,
            };
            let pdf = if let Some(p) = opt_string(an_obj, "pdf")? {
                Some(p)
            } else {
                lh.and_then(|l| resolve_lh_pdf(l, graph))
            };
            let pois = match an_obj
                .get("parameters_of_interest")
                .or_else(|| an_obj.get("pois"))
            {
                Some(v) => parse_string_list(v, format_args!("HS3 analysis '{an_name}'.pois"))?,
                None => Vec::new(),
            };
            let observables = match an_obj.get("observables") {
                Some(v) => {
                    parse_string_list(v, format_args!("HS3 analysis '{an_name}'.observables"))?
                }
                None => lh
                    .map(|l| infer_obs_from_data(&l.data, graph))
                    .unwrap_or_default(),
            };
            let nuisances = match an_obj.get("nuisances") {
                Some(v) => {
                    parse_string_list(v, format_args!("HS3 analysis '{an_name}'.nuisances"))?
                }
                None => Vec::new(),
            };
            let global_observables = match an_obj.get("global_observables") {
                Some(v) => parse_string_list(
                    v,
                    format_args!("HS3 analysis '{an_name}'.global_observables"),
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
                let pdf = resolve_lh_pdf(lh, graph);
                let observables = infer_obs_from_data(&lh.data, graph);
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
    Ok(())
}

fn parse_hs3_param(
    val: &JsonValue,
    domain_bounds: &DomainBoundsMap,
    ctx: &str,
) -> Result<RooVarDef, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| format!("{ctx} must be an object"))?;
    check_allowed_keys(
        obj,
        &[
            "name",
            "title",
            "value",
            "const",
            "constant",
            "error",
            "min",
            "max",
            "nbins",
            "edges",
            "binning_min",
            "binning_max",
            "unsupported_binning",
            "parameter",
            "bounds",
        ],
        format_args!("{ctx}"),
    )?;
    let name = req_nonempty_string(obj, "name", format_args!("{ctx}"))?;
    let title = opt_string(obj, "title")?.unwrap_or_default();
    let value = req_f64_field(obj, "value", format_args!("{ctx} ('{name}')"))?;
    let constant = match obj.get("const").or_else(|| obj.get("constant")) {
        Some(v) => parse_bool(v, format_args!("{ctx} ('{name}').const"))?,
        None => false,
    };
    let error = match obj.get("error") {
        Some(v) => parse_finite_f64(v, format_args!("{ctx} ('{name}').error"))?,
        None => 0.0,
    };
    let dom = domain_bounds.get(&name);
    let min = match obj.get("min") {
        Some(v) if !v.is_null() => parse_f64_bound(v, UNBOUNDED_MIN, format_args!("{ctx}.min"))?,
        _ => dom.map_or(UNBOUNDED_MIN, |(lo, _, _)| *lo),
    };
    let max = match obj.get("max") {
        Some(v) if !v.is_null() => parse_f64_bound(v, UNBOUNDED_MAX, format_args!("{ctx}.max"))?,
        _ => dom.map_or(UNBOUNDED_MAX, |(_, hi, _)| *hi),
    };
    let bins = if let Some(ev) = obj.get("edges") {
        let edges = parse_f64_list(ev, format_args!("{ctx}.edges"))?;
        validate_strictly_increasing(&edges, format_args!("{ctx}.edges"))?;
        Some(RooBinning::Variable { edges })
    } else if let Some(nbv) = obj.get("nbins") {
        let nbins = parse_usize(nbv, format_args!("{ctx}.nbins"))?;
        let blo = match obj.get("binning_min") {
            Some(v) => parse_f64_bound(v, min, format_args!("{ctx}.binning_min"))?,
            None => min,
        };
        let bhi = match obj.get("binning_max") {
            Some(v) => parse_f64_bound(v, max, format_args!("{ctx}.binning_max"))?,
            None => max,
        };
        Some(RooBinning::Uniform {
            nbins,
            lo: blo,
            hi: bhi,
        })
    } else if let Some(ub) = opt_string(obj, "unsupported_binning")? {
        Some(RooBinning::Unsupported(ub))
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

// =============================================================================
// Schema-Driven HS3 Function Parsing (`#[deny(clippy::wildcard_enum_match_arm)]`)
// =============================================================================

fn parse_hs3_function(val: &JsonValue, graph: &mut RooWorkspaceGraph) -> Result<(), String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "HS3 function entry must be an object".to_string())?;
    let name = req_nonempty_string(obj, "name", format_args!("HS3 function"))?;
    if graph.functions.contains_key(&name) || graph.variables.contains_key(&name) {
        return Err(format!("HS3: duplicate function/variable '{name}'"));
    }
    let raw_type = req_nonempty_string(obj, "type", format_args!("HS3 function '{name}'"))?;
    let fkind = FuncKind::from_hs3_type(&raw_type)
        .ok_or_else(|| format!("HS3 function '{name}': unsupported function type '{raw_type}'"))?;
    read_function(fkind, Dialect::Hs3, name, obj, graph)
}

// =============================================================================
// Schema-Driven HS3 Distribution Parsing (`#[deny(clippy::wildcard_enum_match_arm)]`)
// =============================================================================

#[deny(clippy::wildcard_enum_match_arm)]
fn parse_hs3_distribution(
    val: &JsonValue,
    auto_register_discrete: bool,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "HS3 distribution entry must be an object".to_string())?;
    let name = req_nonempty_string(obj, "name", format_args!("HS3 distribution"))?;
    if graph.pdfs.contains_key(&name) {
        return Err(format!("HS3: duplicate distribution '{name}'"));
    }
    let raw_type = req_nonempty_string(obj, "type", format_args!("HS3 distribution '{name}'"))?;
    let resolved = resolve_hs3_dist_kind(&raw_type).ok_or_else(|| {
        format!("HS3 distribution '{name}': unsupported distribution type '{raw_type}'")
    })?;

    let pdf_kind = match resolved {
        Hs3DistKind::HistFactory => {
            return Err(format!(
                "HS3 distribution '{name}': 'histfactory_dist' belongs to the binned HistFactory HS3 dialect (use crate::hs3::import_model_from_hs3_json instead)"
            ));
        }
        Hs3DistKind::LogNormal => PdfKind::Lognormal,
        Hs3DistKind::Parametric(pk) => pk,
    };

    read_pdf(
        pdf_kind,
        Dialect::Hs3,
        name,
        obj,
        auto_register_discrete,
        graph,
    )
}

// =============================================================================
// HS3 Data Parsing (`unbinned`, `binned`, `point`)
// =============================================================================

fn parse_hs3_data(
    val: &JsonValue,
    base_dir: Option<&Path>,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "HS3 data entry must be an object".to_string())?;
    let name = req_nonempty_string(obj, "name", format_args!("HS3 data"))?;
    let dtype =
        req_nonempty_string(obj, "type", format_args!("HS3 data '{name}'"))?.to_ascii_lowercase();

    match dtype.as_str() {
        "unbinned" => {
            check_allowed_keys(
                obj,
                &[
                    "name",
                    "type",
                    "axes",
                    "observables",
                    "entries",
                    "columns",
                    "cat_columns",
                    "category_columns",
                    "weights",
                    "root_file",
                    "tree",
                    "branches",
                    "category_branches",
                    "cat_branches",
                    "weight_branch",
                    "csv",
                    "tsv",
                    "delimiter",
                    "weight_column",
                ],
                format_args!("HS3 unbinned data '{name}'"),
            )?;
            if graph.datasets.contains_key(&name) {
                return Err(format!("HS3: duplicate dataset '{name}'"));
            }
            if let Some(root_rel) = opt_string(obj, "root_file")? {
                let ds = load_root_tree_dataset(&name, &root_rel, obj, base_dir)?;
                graph.datasets.insert(ds.name.clone(), ds);
                return Ok(());
            }
            if let Some(csv_rel) = opt_string(obj, "csv")? {
                let delim = parse_delimiter(obj, &csv_rel, ',')?;
                let ds = load_csv_dataset(&name, &csv_rel, delim, obj, base_dir, graph)?;
                graph.datasets.insert(ds.name.clone(), ds);
                return Ok(());
            }
            if let Some(tsv_rel) = opt_string(obj, "tsv")? {
                let delim = parse_delimiter(obj, &tsv_rel, '\t')?;
                let ds = load_csv_dataset(&name, &tsv_rel, delim, obj, base_dir, graph)?;
                graph.datasets.insert(ds.name.clone(), ds);
                return Ok(());
            }
            let observables = if let Some(av) = obj.get("axes") {
                parse_hs3_axis_names(av, format_args!("HS3 data '{name}'.axes"))?
            } else if let Some(ov) = obj.get("observables") {
                parse_string_list(ov, format_args!("HS3 data '{name}'.observables"))?
            } else {
                Vec::new()
            };
            if let Some(axes_arr) = obj.get("axes").and_then(JsonValue::as_array) {
                for ax_val in axes_arr {
                    if let Some(ax) = ax_val.as_object() {
                        if let Some(aname) = opt_string(ax, "name")? {
                            if !graph.variables.contains_key(&aname) {
                                let lo = match ax.get("min") {
                                    Some(v) if !v.is_null() => parse_f64_bound(
                                        v,
                                        UNBOUNDED_MIN,
                                        format_args!("HS3 data axis min"),
                                    )?,
                                    _ => UNBOUNDED_MIN,
                                };
                                let hi = match ax.get("max") {
                                    Some(v) if !v.is_null() => parse_f64_bound(
                                        v,
                                        UNBOUNDED_MAX,
                                        format_args!("HS3 data axis max"),
                                    )?,
                                    _ => UNBOUNDED_MAX,
                                };
                                graph.variables.insert(
                                    aname.clone(),
                                    RooVarDef {
                                        name: aname,
                                        title: String::new(),
                                        value: if lo > UNBOUNDED_MIN * 0.5
                                            && hi < UNBOUNDED_MAX * 0.5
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
                parse_row_matrix(
                    ev,
                    observables.len(),
                    format_args!("HS3 data '{name}'.entries"),
                )?
            } else if let Some(cv) = obj.get("columns") {
                let cmap = cv
                    .as_object()
                    .ok_or_else(|| format!("HS3 data '{name}'.columns must be a map"))?;
                let mut cols = Vec::with_capacity(observables.len());
                for o in &observables {
                    let v = cmap
                        .get(o)
                        .ok_or_else(|| format!("HS3 data '{name}': missing column '{o}'"))?;
                    cols.push(parse_f64_list(
                        v,
                        format_args!("HS3 data '{name}'.columns.{o}"),
                    )?);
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
                Some(v) if !v.is_null() => Some(parse_f64_list(
                    v,
                    format_args!("HS3 data '{name}'.weights"),
                )?),
                _ => None,
            };
            let ds = finalize_dataset(name.clone(), observables, columns, cat_columns, weights)?;
            graph.datasets.insert(name, ds);
        }
        "binned" => {
            check_allowed_keys(
                obj,
                &[
                    "name", "type", "axes", "contents", "weights", "counts", "sumw2", "errors",
                ],
                format_args!("HS3 binned data '{name}'"),
            )?;
            if graph.data_hists.contains_key(&name) {
                return Err(format!("HS3: duplicate data_hist '{name}'"));
            }
            let dh = parse_hs3_binned_object(&name, obj)?;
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
            check_allowed_keys(
                obj,
                &["name", "type", "axes", "observable", "value", "values"],
                format_args!("HS3 point data '{name}'"),
            )?;
            if graph.datasets.contains_key(&name) {
                return Err(format!("HS3: duplicate dataset '{name}'"));
            }
            let (observables, values) = if let Some(val_v) = obj.get("value") {
                let x = parse_finite_f64(val_v, format_args!("HS3 point data '{name}'.value"))?;
                let obs_name = if let Some(av) = obj.get("axes") {
                    let names =
                        parse_hs3_axis_names(av, format_args!("HS3 point data '{name}'.axes"))?;
                    names.into_iter().next().unwrap_or_else(|| name.clone())
                } else if let Some(o) = opt_string(obj, "observable")? {
                    o
                } else {
                    name.clone()
                };
                (vec![obs_name], vec![x])
            } else if let Some(vals_v) = obj.get("values") {
                let vals = parse_f64_list(vals_v, format_args!("HS3 point data '{name}'.values"))?;
                let obs = if let Some(av) = obj.get("axes") {
                    parse_hs3_axis_names(av, format_args!("HS3 point data '{name}'.axes"))?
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

pub(super) fn parse_hs3_binned_object(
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
        let aname = req_nonempty_string(
            ax,
            "name",
            format_args!("HS3 binned data '{name}'.axes[{ai}]"),
        )?;
        let edges = if let Some(ev) = ax.get("edges") {
            let e = parse_f64_list(
                ev,
                format_args!("HS3 binned data '{name}'.axes[{ai}].edges"),
            )?;
            validate_strictly_increasing(
                &e,
                format_args!("HS3 binned data '{name}'.axes[{ai}].edges"),
            )?;
            e
        } else if let Some(nbv) = ax.get("nbins") {
            let nbins = parse_usize(
                nbv,
                format_args!("HS3 binned data '{name}'.axes[{ai}].nbins"),
            )?;
            if nbins == 0 {
                return Err(format!(
                    "HS3 binned data '{name}'.axes[{ai}]: nbins must be >= 1"
                ));
            }
            let lo = req_f64_field(
                ax,
                "min",
                format_args!("HS3 binned data '{name}'.axes[{ai}]"),
            )?;
            let hi = req_f64_field(
                ax,
                "max",
                format_args!("HS3 binned data '{name}'.axes[{ai}]"),
            )?;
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
    let weights = parse_f64_list(
        contents_v,
        format_args!("HS3 binned data '{name}'.contents"),
    )?;
    if weights.len() != expected_bins {
        return Err(format!(
            "HS3 binned data '{name}': contents length {} != expected bin count {expected_bins}",
            weights.len()
        ));
    }

    let sumw2 = if let Some(sw2_v) = obj.get("sumw2") {
        let s = parse_f64_list(sw2_v, format_args!("HS3 binned data '{name}'.sumw2"))?;
        if s.len() != weights.len() {
            return Err(format!(
                "HS3 binned data '{name}': sumw2 length {} != contents length {}",
                s.len(),
                weights.len()
            ));
        }
        s
    } else if let Some(err_v) = obj.get("errors") {
        let errs = parse_f64_list(err_v, format_args!("HS3 binned data '{name}'.errors"))?;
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

// =============================================================================
// Exponential Negation Helper Canonicalization (`PAR-02`)
// =============================================================================

#[deny(clippy::wildcard_enum_match_arm)]
fn func_references_name(fdef: &RooFuncDef, target: &str) -> bool {
    match fdef {
        RooFuncDef::Const(_) | RooFuncDef::Unsupported { .. } => false,
        RooFuncDef::Formula { dependents, .. }
        | RooFuncDef::Product(dependents)
        | RooFuncDef::Addition(dependents)
        | RooFuncDef::RecursiveFraction(dependents) => dependents.iter().any(|s| s == target),
        RooFuncDef::LinearVar { var, slope, offset } => {
            var == target || slope == target || offset == target
        }
        RooFuncDef::ProcessNormalization {
            sym_log_kappas,
            asym_log_kappas,
            other_factors,
            ..
        } => {
            sym_log_kappas.iter().any(|(p, _)| p == target)
                || asym_log_kappas.iter().any(|(p, _, _)| p == target)
                || other_factors.iter().any(|p| p == target)
        }
        RooFuncDef::AsymPow {
            kappa_low,
            kappa_high,
            theta,
        } => kappa_low == target || kappa_high == target || theta == target,
        RooFuncDef::Spline1D { x, .. } => x == target,
        RooFuncDef::HistFunc { observables, .. } => observables.iter().any(|s| s == target),
        RooFuncDef::CmsHistFunc { x, vmorphs, .. } => {
            x == target || vmorphs.iter().any(|s| s == target)
        }
        RooFuncDef::CmsHistFuncWrapper { x, func, err, .. } => {
            x == target || func == target || err == target
        }
        RooFuncDef::CmsHistErrorPropagator {
            x,
            funcs,
            coeffs,
            binpars,
            ..
        } => {
            x == target
                || funcs.iter().any(|s| s == target)
                || coeffs.iter().any(|s| s == target)
                || binpars.iter().any(|s| s == target)
        }
        RooFuncDef::CmsHistSum {
            x,
            morphpars,
            coeffpars,
            binpars,
            ..
        } => {
            x == target
                || morphpars.iter().any(|s| s == target)
                || coeffpars.iter().any(|s| s == target)
                || binpars.iter().any(|s| s == target)
        }
        RooFuncDef::CmsHistHorizontalMorph {
            x, hmorph, vmorphs, ..
        } => x == target || hmorph == target || vmorphs.iter().any(|s| s == target),
    }
}

#[deny(clippy::wildcard_enum_match_arm)]
fn pdf_references_real_name(pdef: &RooPdfDef, target: &str) -> bool {
    match pdef {
        RooPdfDef::Gaussian { x, mean, sigma } | RooPdfDef::Landau { x, mean, sigma } => {
            x == target || mean == target || sigma == target
        }
        RooPdfDef::CrystalBall {
            x,
            mean,
            sigma,
            alpha,
            n,
        } => x == target || mean == target || sigma == target || alpha == target || n == target,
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
            x == target
                || mean == target
                || sigma == target
                || sigma_r.as_deref() == Some(target)
                || alpha_l == target
                || n_l == target
                || alpha_r == target
                || n_r == target
        }
        RooPdfDef::Voigtian {
            x,
            mean,
            width,
            sigma,
        } => x == target || mean == target || width == target || sigma == target,
        RooPdfDef::BreitWigner { x, mean, width } => {
            x == target || mean == target || width == target
        }
        RooPdfDef::Argus { x, m0, c, p } => {
            x == target || m0 == target || c == target || p == target
        }
        RooPdfDef::Exponential { x, lambda, .. } => x == target || lambda == target,
        RooPdfDef::SumExp { x, terms } => {
            x == target || terms.iter().any(|(c, l)| c == target || l == target)
        }
        RooPdfDef::PowerLaw { x, exponent } => x == target || exponent == target,
        RooPdfDef::Laurent { x, terms } => x == target || terms.iter().any(|(c, _)| c == target),
        RooPdfDef::Dijet { x, params, .. } => x == target || params.iter().any(|p| p == target),
        RooPdfDef::Bernstein { x, coeffs, .. }
        | RooPdfDef::Chebychev { x, coeffs }
        | RooPdfDef::Polynomial { x, coeffs, .. } => {
            x == target || coeffs.iter().any(|c| c == target)
        }
        RooPdfDef::GenericPdf { dependents, .. } => dependents.iter().any(|d| d == target),
        RooPdfDef::HistPdf { observables, .. } => observables.iter().any(|o| o == target),
        RooPdfDef::ParametricShapeBinPdf { observable, .. } => observable == target,
        RooPdfDef::AddPdf { coeffs, .. } => coeffs.iter().any(|c| c == target),
        RooPdfDef::ExtendPdf { norm, .. } => norm == target,
        RooPdfDef::ProdPdf { .. }
        | RooPdfDef::Simultaneous { .. }
        | RooPdfDef::MultiPdf { .. }
        | RooPdfDef::Unsupported { .. } => false,
        RooPdfDef::BifurGauss {
            x,
            mean,
            sigma_l,
            sigma_r,
        } => x == target || mean == target || sigma_l == target || sigma_r == target,
        RooPdfDef::Uniform { observables } => observables.iter().any(|o| o == target),
        RooPdfDef::Gamma { x, gamma, beta, mu } => {
            x == target || gamma == target || beta == target || mu == target
        }
        RooPdfDef::Poisson { x, mean, .. } => x == target || mean == target,
        RooPdfDef::ParametricHist {
            x,
            pars,
            morph_coeffs,
            ..
        } => {
            x == target
                || pars.iter().any(|p| p == target)
                || morph_coeffs.iter().any(|m| m == target)
        }
        RooPdfDef::RealSumPdf { funcs, coeffs, .. } => {
            funcs.iter().any(|f| f == target) || coeffs.iter().any(|c| c == target)
        }
        RooPdfDef::FftConv { x, cache_obs, .. } => {
            x == target || cache_obs.iter().any(|c| c == target)
        }
        RooPdfDef::FastVerticalInterpHistPdf2D { x, y, coefs, .. } => {
            x == target || y == target || coefs.iter().any(|c| c == target)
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
            x == target
                || a == target
                || b.as_deref() == Some(target)
                || c.as_deref() == Some(target)
                || m.as_deref() == Some(target)
                || w.as_deref() == Some(target)
                || bern_coeffs.iter().any(|bc| bc == target)
        }
        RooPdfDef::SumTwoExp {
            x, a1, a2, f, m, ..
        } => {
            x == target
                || a1 == target
                || a2 == target
                || f == target
                || m.as_deref() == Some(target)
        }
        RooPdfDef::Lognormal { x, m0, k, .. } => x == target || m0 == target || k == target,
        RooPdfDef::Novosibirsk {
            x,
            peak,
            width,
            tail,
        } => x == target || peak == target || width == target || tail == target,
        RooPdfDef::Johnson {
            x,
            mu,
            lambda,
            gamma,
            delta,
            ..
        } => x == target || mu == target || lambda == target || gamma == target || delta == target,
        RooPdfDef::ExpPdf { x, a1, m, .. } => {
            x == target || a1 == target || m.as_deref() == Some(target)
        }
        RooPdfDef::PowerLawPdf { x, exponent, m, .. } => {
            x == target || exponent == target || m.as_deref() == Some(target)
        }
        RooPdfDef::FastVerticalInterpHistPdf { x, coefs, .. } => {
            x == target || coefs.iter().any(|c| c == target)
        }
        RooPdfDef::VerticalInterpPdf { coefs, .. } => coefs.iter().any(|c| c == target),
        RooPdfDef::MultiVarGaussian { x, mu, .. } => {
            x.iter().any(|s| s == target) || mu.iter().any(|s| s == target)
        }
    }
}

/// Canonicalize single-use synthetic `__hs3_neg_*` negation formulas emitted by `export_hs3_json`
/// for `RooPdfDef::Exponential { negate: false }` back into `negate: false` so HS3 round-trips
/// preserve exact graph structure while keeping exported JSON 100% standard `exp(-c * x)`.
fn unwrap_hs3_neg_exponential_helpers(graph: &mut RooWorkspaceGraph) {
    let mut candidates: Vec<(String, String, String)> = Vec::new();
    for (pname, pdef) in &graph.pdfs {
        if let RooPdfDef::Exponential {
            lambda,
            negate: true,
            ..
        } = pdef
        {
            if lambda.starts_with("__hs3_neg_") {
                if let Some(RooFuncDef::Formula {
                    expression,
                    dependents,
                }) = graph.functions.get(lambda)
                {
                    if expression.trim() == "-@0" && dependents.len() == 1 {
                        candidates.push((pname.clone(), lambda.clone(), dependents[0].clone()));
                    }
                }
            }
        }
    }
    if candidates.is_empty() {
        return;
    }

    let is_referenced_elsewhere =
        |helper: &str, owner_pdf: &str, graph: &RooWorkspaceGraph| -> bool {
            if graph.variables.contains_key(helper) {
                return true;
            }
            for (fname, fdef) in &graph.functions {
                if fname != helper && func_references_name(fdef, helper) {
                    return true;
                }
            }
            for (pname, pdef) in &graph.pdfs {
                if pname != owner_pdf && pdf_references_real_name(pdef, helper) {
                    return true;
                }
            }
            for members in graph.named_sets.values() {
                if members.iter().any(|m| m == helper) {
                    return true;
                }
            }
            false
        };

    for (pname, helper, orig) in candidates {
        if is_referenced_elsewhere(&helper, &pname, graph) {
            continue;
        }
        if let Some(RooPdfDef::Exponential { lambda, negate, .. }) = graph.pdfs.get_mut(&pname) {
            *lambda = orig;
            *negate = false;
        }
        graph.functions.remove(&helper);
        graph.formulas.remove(&helper);
    }
}

// =============================================================================
// HS3 v0.2 JSON Exporter (`export_hs3_json`)
// =============================================================================

fn build_hs3_json_value(graph: &RooWorkspaceGraph) -> Result<JsonValue, String> {
    let mut root = new_object();

    let mut metadata = new_object();
    metadata.put("hs3_version", HS3_VERSION);
    metadata.put("name", graph.name.as_str());
    if !graph.title.is_empty() {
        metadata.put("title", graph.title.as_str());
    }
    root.put("metadata", metadata.into_map());

    // One domain with the bounds and binnings of all variables.
    let mut axes = Vec::with_capacity(graph.variables.len());
    for var in graph.variables.values() {
        let mut axis = new_object();
        axis.put("name", var.name.as_str());
        put_bounds_and_binning(&mut axis, var)?;
        put_named_ranges(&mut axis, var, graph)?;
        axes.push(axis.into_value());
    }
    let mut domain = new_object();
    domain.put("name", "default_domain");
    domain.put("type", "product_domain");
    domain.put("axes", axes);
    root.put("domains", vec![domain.into_value()]);

    // The current values, then the snapshots.
    let mut current = new_object();
    current.put("name", "default_values");
    current.put(
        "parameters",
        write_parameters(graph.variables.values(), false)?,
    );
    let mut parameter_points = vec![current.into_value()];
    for (name, vars) in &graph.snapshots {
        let mut snapshot = new_object();
        snapshot.put("name", name.as_str());
        snapshot.put("is_snapshot", true);
        snapshot.put("parameters", write_parameters(vars, true)?);
        parameter_points.push(snapshot.into_value());
    }
    root.put("parameter_points", parameter_points);

    let mut functions = write_functions(graph, Dialect::Hs3)?;
    let mut distributions = Vec::with_capacity(graph.pdfs.len());
    // PAR-02: HS3 `exponential_dist` is `exp(-c * x)`. For `Exponential { negate: false }`
    // (`exp(+lambda * x)`), emit a standard HS3 `generic_function` `-@0` so exported JSON
    // has the exact right sign in both external HS3 consumers and round-trip imports.
    let mut negation_names: HashSet<String> = HashSet::new();
    for (name, pdf) in &graph.pdfs {
        let RooPdfDef::Exponential {
            x,
            lambda,
            negate: false,
        } = pdf
        else {
            distributions.push(write_pdf(name, pdf, Dialect::Hs3)?);
            continue;
        };
        let mut negated = format!("__hs3_neg_{name}");
        let mut suffix = 1usize;
        while graph.variables.contains_key(&negated)
            || graph.functions.contains_key(&negated)
            || graph.formulas.contains_key(&negated)
            || graph.pdfs.contains_key(&negated)
            || negation_names.contains(&negated)
        {
            negated = format!("__hs3_neg_{name}_{suffix}");
            suffix += 1;
        }
        let negation = RooFuncDef::Formula {
            expression: "-@0".to_string(),
            dependents: vec![lambda.clone()],
        };
        functions.push(write_function(&negated, &negation, Dialect::Hs3)?);
        let pdf = RooPdfDef::Exponential {
            x: x.clone(),
            lambda: negated.clone(),
            negate: true,
        };
        distributions.push(write_pdf(name, &pdf, Dialect::Hs3)?);
        negation_names.insert(negated);
    }
    root.put("functions", functions);
    root.put("distributions", distributions);

    let mut data = Vec::with_capacity(graph.datasets.len() + graph.data_hists.len());
    for ds in graph.datasets.values() {
        data.push(export_hs3_dataset(ds, graph)?);
    }
    for dh in graph.data_hists.values() {
        data.push(export_hs3_data_hist(dh)?);
    }
    root.put("data", data);

    let mut likelihoods = Vec::with_capacity(graph.model_configs.len());
    let mut analyses = Vec::with_capacity(graph.model_configs.len());
    for (i, mc) in graph.model_configs.iter().enumerate() {
        let likelihood_name = format!("{}_likelihood", mc.name);
        let data = graph.named_sets.get(&format!("{}_data", mc.name));
        likelihoods.push(json!({
            "name": likelihood_name,
            "distributions": mc.pdf.as_slice(),
            "data": data.map(Vec::as_slice).unwrap_or_default(),
        }));

        let mut analysis = new_object();
        analysis.put("name", mc.name.as_str());
        analysis.put("likelihood", likelihood_name);
        analysis.put("domains", vec!["default_domain"]);
        analysis.put("init", "default_values");
        analysis.put("parameters_of_interest", mc.pois.as_slice());
        analysis.put("observables", mc.observables.as_slice());
        analysis.put("nuisances", mc.nuisances.as_slice());
        analysis.put("global_observables", mc.global_observables.as_slice());
        if i == 0 {
            put_fit_ranges(&mut analysis, graph)?;
        }
        analyses.push(analysis.into_value());
    }
    root.put("likelihoods", likelihoods);
    root.put("analyses", analyses);

    // What HS3 has no place for, so that a round trip loses nothing.
    let mut misc = new_object();
    if !graph.categories.is_empty() {
        let categories: Vec<_> = graph.categories.values().map(export_hs3_category).collect();
        misc.put("categories", categories);
    }
    let mut named_sets = new_object();
    for (key, members) in &graph.named_sets {
        // Named ranges are written with their variable, and fit ranges with the first analysis.
        if !key.starts_with(RooWorkspaceGraph::NAMED_RANGE_PREFIX)
            && !is_written_with_model(key, graph)
        {
            named_sets.put(key, members.as_slice());
        }
    }
    let named_sets = named_sets.into_map();
    if !named_sets.is_empty() {
        misc.put("named_sets", named_sets);
    }
    misc.put("discrete_params", graph.discrete_params.as_slice());
    if !graph.snapshot_categories.is_empty() {
        let mut by_snapshot = new_object();
        for (name, cats) in &graph.snapshot_categories {
            let cats: Vec<_> = cats.iter().map(export_hs3_category).collect();
            by_snapshot.put(name, cats);
        }
        misc.put("snapshot_categories", by_snapshot.into_map());
    }
    root.put("misc", misc.into_map());
    Ok(root.into_value())
}

fn new_object() -> TableWriter {
    TableWriter::new(Dialect::Hs3)
}

fn export_hs3_category(cat: &RooCatDef) -> JsonValue {
    json!({"name": cat.name, "states": cat.states, "index": cat.index})
}

fn write_parameters<'v>(
    vars: impl IntoIterator<Item = &'v RooVarDef>,
    include_bounds: bool,
) -> Result<Vec<JsonValue>, String> {
    vars.into_iter()
        .map(|var| {
            let mut param = new_object();
            param.put("name", var.name.as_str());
            if !var.title.is_empty() {
                param.put("title", var.title.as_str());
            }
            param.float("value", var.value)?;
            param.put("const", var.constant);
            if var.error > 0.0 {
                param.float("error", var.error)?;
            }
            if include_bounds {
                put_bounds_and_binning(&mut param, var)?;
            }
            Ok(param.into_value())
        })
        .collect()
}

fn put_bounds_and_binning(object: &mut TableWriter, var: &RooVarDef) -> Result<(), String> {
    object.float("min", var.min)?;
    object.float("max", var.max)?;
    match &var.bins {
        Some(RooBinning::Uniform { nbins, lo, hi }) => {
            object.put("nbins", *nbins);
            if (*lo - var.min).abs() > 0.0 {
                object.float("binning_min", *lo)?;
            }
            if (*hi - var.max).abs() > 0.0 {
                object.float("binning_max", *hi)?;
            }
        }
        Some(RooBinning::Variable { edges }) => object.floats("edges", edges)?,
        Some(RooBinning::Unsupported(class)) => object.put("unsupported_binning", class.as_str()),
        None => {}
    }
    Ok(())
}

fn format_portable_expr_named(
    expr: &crate::formula::Expr,
    dependents: &[String],
) -> Option<String> {
    use crate::formula::{CmpOp, Expr, LogicOp};
    match expr {
        Expr::Number(v) => {
            if v.is_sign_negative() {
                Some(format!("({v})"))
            } else {
                Some(v.to_string())
            }
        }
        Expr::Arg(i) => dependents.get(*i).cloned(),
        Expr::Neg(e) => Some(format!(
            "(-({}))",
            format_portable_expr_named(e, dependents)?
        )),
        Expr::Not(e) => Some(format!(
            "(!({}))",
            format_portable_expr_named(e, dependents)?
        )),
        Expr::Binary('^', a, b) => Some(format!(
            "pow({}, {})",
            format_portable_expr_named(a, dependents)?,
            format_portable_expr_named(b, dependents)?
        )),
        Expr::Binary(op, a, b) => Some(format!(
            "({} {op} {})",
            format_portable_expr_named(a, dependents)?,
            format_portable_expr_named(b, dependents)?
        )),
        Expr::Compare(op, a, b) => {
            let sym = match op {
                CmpOp::Lt => "<",
                CmpOp::Le => "<=",
                CmpOp::Gt => ">",
                CmpOp::Ge => ">=",
                CmpOp::Eq => "==",
                CmpOp::Ne => "!=",
            };
            Some(format!(
                "({} {sym} {})",
                format_portable_expr_named(a, dependents)?,
                format_portable_expr_named(b, dependents)?
            ))
        }
        Expr::Logic(op, a, b) => {
            let sym = match op {
                LogicOp::And => "&&",
                LogicOp::Or => "||",
            };
            Some(format!(
                "({} {sym} {})",
                format_portable_expr_named(a, dependents)?,
                format_portable_expr_named(b, dependents)?
            ))
        }
        Expr::Ternary(c, t, f) => Some(format!(
            "(({}) ? ({}) : ({}))",
            format_portable_expr_named(c, dependents)?,
            format_portable_expr_named(t, dependents)?,
            format_portable_expr_named(f, dependents)?
        )),
        Expr::Call(name, args) => {
            let mut inner = Vec::with_capacity(args.len());
            for a in args {
                inner.push(format_portable_expr_named(a, dependents)?);
            }
            Some(format!("{name}({})", inner.join(", ")))
        }
    }
}

/// Rewrite positional `@0`, `@1`, ... placeholders to named dependent identifiers (and `^` to
/// `pow(a, b)` when present) for portable HS3 `v0.2` / `pyhs3` compatibility while preserving
/// exact round-trip idempotency for formulas without `^`.
pub(super) fn rewrite_positional_to_named_hs3(expr: &str, dependents: &[String]) -> String {
    if expr.contains('^') {
        if let Ok(ast) = crate::formula::parse(expr) {
            if let Some(rendered) = format_portable_expr_named(&ast, dependents) {
                return rendered;
            }
        }
    }
    if dependents.is_empty() || !expr.contains('@') {
        return expr.to_string();
    }
    let bytes = expr.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len + 16);
    let mut i = 0usize;
    while i < len {
        if bytes[i] == b'@' {
            let start = i + 1;
            let mut end = start;
            while end < len && bytes[end].is_ascii_digit() {
                end += 1;
            }
            if end > start {
                if let Ok(idx) = expr[start..end].parse::<usize>() {
                    if let Some(dep_name) = dependents.get(idx) {
                        out.push_str(dep_name);
                        i = end;
                        continue;
                    }
                }
            }
        }
        if let Some(ch) = expr[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn export_hs3_dataset(ds: &RooDataSetDef, graph: &RooWorkspaceGraph) -> Result<JsonValue, String> {
    let mut out = new_object();
    out.put("name", ds.name.as_str());
    out.put("type", "unbinned");

    let mut axes = Vec::with_capacity(ds.observables.len());
    for obs in &ds.observables {
        let mut axis = new_object();
        axis.put("name", obs.as_str());
        if let Some(var) = graph.variables.get(obs) {
            axis.float("min", var.min)?;
            axis.float("max", var.max)?;
        }
        axes.push(axis.into_value());
    }
    out.put("axes", axes);

    let mut entries = Vec::with_capacity(ds.num_entries);
    if !ds.observables.is_empty() {
        for i in 0..ds.num_entries {
            let mut row = Vec::with_capacity(ds.columns.len());
            for column in &ds.columns {
                let v = column.get(i).copied().ok_or_else(|| {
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
    out.put("entries", entries);

    if let Some(weights) = &ds.weights {
        out.floats("weights", weights)?;
    }
    if !ds.cat_columns.is_empty() {
        let mut cat_columns = new_object();
        for (cat, states) in &ds.cat_columns {
            cat_columns.put(cat, states.as_slice());
        }
        out.put("cat_columns", cat_columns.into_map());
    }
    Ok(out.into_value())
}

fn export_hs3_data_hist(dh: &RooDataHistDef) -> Result<JsonValue, String> {
    let mut out = new_object();
    out.put("name", dh.name.as_str());
    out.put("type", "binned");
    let mut axes = Vec::with_capacity(dh.observables.len());
    for (obs, edges) in dh.observables.iter().zip(&dh.bin_edges) {
        let mut axis = new_object();
        axis.put("name", obs.as_str());
        axis.floats("edges", edges)?;
        axes.push(axis.into_value());
    }
    out.put("axes", axes);
    out.floats("contents", &dh.weights)?;
    out.floats("sumw2", &dh.sumw2)?;
    Ok(out.into_value())
}
