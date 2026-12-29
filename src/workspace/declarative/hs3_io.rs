//! Parametric HS3 `v0.2` JSON importer and lossless exporter driven by [`super::schema`].
//!
//! Enforces strict schema-driven unknown-key rejection and duplicate-definition parity with
//! [`super::toml_io`], shares the canonical HS3 distribution registry with [`crate::hs3`], and
//! applies `#[deny(clippy::wildcard_enum_match_arm)]` on every exhaustive `RooPdfDef` and
//! `RooFuncDef` dispatch.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::Path;

use serde_json::{Map as JsonMap, Number as JsonNumber, Value as JsonValue};

use crate::workspace::graph::{
    RooBinning, RooCatDef, RooDataHistDef, RooFormulaDef, RooFuncDef, RooModelConfigDef, RooPdfDef,
    RooVarDef, RooWorkspaceGraph,
};

use super::schema::{
    resolve_hs3_dist_kind, FuncKind, Hs3DistKind, PdfKind, HS3_DIST_EXPONENTIAL, HS3_VERSION,
};
use super::toml_io::{
    finalize_dataset, load_csv_dataset, load_root_tree_dataset, parse_asym_log_kappas,
    parse_bintypes_matrix, parse_channel_pdfs, parse_conditional_obs, parse_decl_category,
    parse_delimiter, parse_fit_ranges_spec, parse_hmorph_vmorph_templates, parse_i32_list,
    parse_inline_cat_columns, parse_laurent_terms, parse_matrix_f64, parse_named_ranges_map,
    parse_sum_exp_terms, parse_sym_log_kappas, parse_vmorph_templates,
};
use super::validate::validate_workspace;
use super::{
    alloc_const_ref, check_allowed_keys, empty_graph, json_f64, json_f64_vec, json_string_vec,
    kahan_sum, opt_string, parse_bool, parse_f64_bound, parse_f64_list, parse_finite_f64,
    parse_i32, parse_nested_f64_list, parse_row_matrix, parse_string_list, parse_usize,
    push_unique, req_arg_field, req_f64_field, req_nonempty_string, resolve_real_ref,
    resolve_real_ref_list, rewrite_named_formula, validate_strictly_increasing, UNBOUNDED_MAX,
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
    check_allowed_keys(
        obj,
        &fkind.spec().hs3_allowed_keys.iter().collect::<Vec<_>>(),
        format_args!("HS3 {} '{name}'", fkind.spec().hs3_type),
    )?;

    let func = parse_hs3_function_by_kind(fkind, &name, obj, graph)?;
    graph.functions.insert(name, func);
    Ok(())
}

#[deny(clippy::wildcard_enum_match_arm)]
fn parse_hs3_function_by_kind(
    kind: FuncKind,
    name: &str,
    obj: &JsonMap<String, JsonValue>,
    graph: &mut RooWorkspaceGraph,
) -> Result<RooFuncDef, String> {
    match kind {
        FuncKind::Const => {
            let v = req_f64_field(obj, "value", format_args!("HS3 constant '{name}'"))?;
            Ok(RooFuncDef::Const(v))
        }
        FuncKind::Formula => {
            let raw = opt_string(obj, "expression")?
                .or_else(|| opt_string(obj, "formula").ok().flatten())
                .ok_or_else(|| format!("HS3 generic_function '{name}' missing 'expression'"))?;
            let explicit_deps = match obj
                .get("dependents")
                .or_else(|| obj.get("args"))
                .or_else(|| obj.get("parameters"))
            {
                Some(v) => Some(resolve_real_ref_list(v, format_args!("{name}_dep"), graph)?),
                None => None,
            };
            let (expression, dependents) = rewrite_named_formula(name, &raw, explicit_deps)?;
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
            let fv = obj
                .get("factors")
                .or_else(|| obj.get("args"))
                .ok_or_else(|| format!("HS3 product function '{name}' missing 'factors'"))?;
            Ok(RooFuncDef::Product(resolve_real_ref_list(
                fv,
                format_args!("{name}_f"),
                graph,
            )?))
        }
        FuncKind::Addition => {
            let sv = obj
                .get("summands")
                .or_else(|| obj.get("terms"))
                .or_else(|| obj.get("args"))
                .ok_or_else(|| format!("HS3 sum function '{name}' missing 'summands'"))?;
            Ok(RooFuncDef::Addition(resolve_real_ref_list(
                sv,
                format_args!("{name}_s"),
                graph,
            )?))
        }
        FuncKind::LinearVar => Ok(RooFuncDef::LinearVar {
            var: req_arg_field(obj, &["x", "var"], name, "var", graph)?,
            slope: req_arg_field(obj, &["slope"], name, "slope", graph)?,
            offset: req_arg_field(obj, &["offset"], name, "offset", graph)?,
        }),
        FuncKind::RecursiveFraction => {
            let cv = obj
                .get("coeffs")
                .or_else(|| obj.get("coefficients"))
                .or_else(|| obj.get("args"))
                .ok_or_else(|| format!("HS3 recursive_fraction '{name}' missing 'coeffs'"))?;
            Ok(RooFuncDef::RecursiveFraction(resolve_real_ref_list(
                cv,
                format_args!("{name}_rf"),
                graph,
            )?))
        }
        FuncKind::ProcessNormalization => {
            let nominal = match obj.get("nominal").or_else(|| obj.get("nominalValue")) {
                Some(v) => parse_finite_f64(
                    v,
                    format_args!("HS3 process_normalization '{name}'.nominal"),
                )?,
                None => 1.0,
            };
            let mut sym_log_kappas = match obj.get("sym_log_kappas") {
                Some(v) => parse_sym_log_kappas(v, name)?,
                None => Vec::new(),
            };
            if let Some(thetas_v) = obj.get("thetaList") {
                let thetas = parse_string_list(
                    thetas_v,
                    format_args!("HS3 process_normalization '{name}'.thetaList"),
                )?;
                let log_kappas = match obj.get("logKappa") {
                    Some(lk_v) => parse_f64_list(
                        lk_v,
                        format_args!("HS3 process_normalization '{name}'.logKappa"),
                    )?,
                    None => vec![0.0; thetas.len()],
                };
                if log_kappas.len() != thetas.len() {
                    return Err(format!(
                        "HS3 process_normalization '{name}': thetaList length {} != logKappa length {}",
                        thetas.len(),
                        log_kappas.len()
                    ));
                }
                for (th, lk) in thetas.into_iter().zip(log_kappas) {
                    sym_log_kappas.push((th, lk));
                }
            }
            let mut asym_log_kappas = match obj.get("asym_log_kappas") {
                Some(v) => parse_asym_log_kappas(v, name)?,
                None => Vec::new(),
            };
            if let Some(athe_v) = obj.get("asymmThetaList") {
                let athetas = parse_string_list(
                    athe_v,
                    format_args!("HS3 process_normalization '{name}'.asymmThetaList"),
                )?;
                let alks = parse_nested_f64_list(
                    obj,
                    "logAsymmKappa",
                    format_args!("HS3 process_normalization '{name}'"),
                )?;
                if alks.len() != athetas.len() {
                    return Err(format!(
                        "HS3 process_normalization '{name}': asymmThetaList length {} != logAsymmKappa length {}",
                        athetas.len(),
                        alks.len()
                    ));
                }
                for (th, pair) in athetas.into_iter().zip(alks) {
                    if pair.len() != 2 {
                        return Err(format!(
                            "HS3 process_normalization '{name}': logAsymmKappa entry for '{th}' must have length 2"
                        ));
                    }
                    asym_log_kappas.push((th, pair[0], pair[1]));
                }
            }
            let other_factors = match obj
                .get("other_factors")
                .or_else(|| obj.get("otherFactorList"))
            {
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
        FuncKind::AsymPow => Ok(RooFuncDef::AsymPow {
            kappa_low: req_arg_field(obj, &["kappa_low", "kappaLow"], name, "kappa_low", graph)?,
            kappa_high: req_arg_field(
                obj,
                &["kappa_high", "kappaHigh"],
                name,
                "kappa_high",
                graph,
            )?,
            theta: req_arg_field(obj, &["theta"], name, "theta", graph)?,
        }),
        FuncKind::Spline1D => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let xs = parse_f64_list(
                obj.get("xs")
                    .ok_or_else(|| format!("HS3 spline_1d '{name}' missing 'xs'"))?,
                format_args!("HS3 spline_1d '{name}'.xs"),
            )?;
            let ys = parse_f64_list(
                obj.get("ys")
                    .ok_or_else(|| format!("HS3 spline_1d '{name}' missing 'ys'"))?,
                format_args!("HS3 spline_1d '{name}'.ys"),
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
                parse_string_list(ov, format_args!("HS3 hist_func '{name}'.observables"))?
            } else if let Some(x) = opt_string(obj, "x")? {
                vec![x]
            } else {
                return Err(format!("HS3 hist_func '{name}' missing 'observables'"));
            };
            let data_hist = opt_string(obj, "data_hist")?
                .or_else(|| opt_string(obj, "data").ok().flatten())
                .ok_or_else(|| format!("HS3 hist_func '{name}' missing 'data_hist'"))?;
            let interpolation_order = match obj.get("interpolation_order") {
                Some(v) => parse_i32(
                    v,
                    format_args!("HS3 hist_func '{name}'.interpolation_order"),
                )?,
                None => 0,
            };
            let cdf_boundaries = match obj.get("cdf_boundaries") {
                Some(v) => parse_bool(v, format_args!("HS3 hist_func '{name}'.cdf_boundaries"))?,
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
                    .ok_or_else(|| format!("HS3 cms_hist_func '{name}' missing 'bin_edges'"))?,
                format_args!("HS3 cms_hist_func '{name}'.bin_edges"),
            )?;
            let bin_widths = match obj.get("bin_widths") {
                Some(v) => {
                    parse_f64_list(v, format_args!("HS3 cms_hist_func '{name}'.bin_widths"))?
                }
                None => bin_edges.windows(2).map(|w| w[1] - w[0]).collect(),
            };
            let nominal = parse_f64_list(
                obj.get("nominal")
                    .ok_or_else(|| format!("HS3 cms_hist_func '{name}' missing 'nominal'"))?,
                format_args!("HS3 cms_hist_func '{name}'.nominal"),
            )?;
            let bin_errors = match obj.get("bin_errors") {
                Some(v) => {
                    parse_f64_list(v, format_args!("HS3 cms_hist_func '{name}'.bin_errors"))?
                }
                None => vec![0.0; nominal.len()],
            };
            let vmorphs = match obj.get("vmorphs") {
                Some(v) => {
                    parse_string_list(v, format_args!("HS3 cms_hist_func '{name}'.vmorphs"))?
                }
                None => Vec::new(),
            };
            let vmorph_templates =
                parse_vmorph_templates(obj, format_args!("HS3 cms_hist_func '{name}'"))?;
            let vtype = match obj.get("vtype") {
                Some(v) => parse_i32(v, format_args!("HS3 cms_hist_func '{name}'.vtype"))?,
                None => 0,
            };
            let vsmooth_par = match obj.get("vsmooth_par") {
                Some(v) => {
                    parse_finite_f64(v, format_args!("HS3 cms_hist_func '{name}'.vsmooth_par"))?
                }
                None => 1.0,
            };
            let divide_by_width = match obj.get("divide_by_width") {
                Some(v) => parse_bool(
                    v,
                    format_args!("HS3 cms_hist_func '{name}'.divide_by_width"),
                )?,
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
            let func = req_nonempty_string(
                obj,
                "func",
                format_args!("HS3 cms_hist_func_wrapper '{name}'"),
            )?;
            let err = req_nonempty_string(
                obj,
                "err",
                format_args!("HS3 cms_hist_func_wrapper '{name}'"),
            )?;
            let idx = parse_usize(
                obj.get("idx")
                    .ok_or_else(|| format!("HS3 cms_hist_func_wrapper '{name}' missing 'idx'"))?,
                format_args!("HS3 cms_hist_func_wrapper '{name}'.idx"),
            )?;
            Ok(RooFuncDef::CmsHistFuncWrapper { x, func, err, idx })
        }
        FuncKind::CmsHistErrorPropagator => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let funcs = parse_string_list(
                obj.get("funcs").ok_or_else(|| {
                    format!("HS3 cms_hist_error_propagator '{name}' missing 'funcs'")
                })?,
                format_args!("HS3 cms_hist_error_propagator '{name}'.funcs"),
            )?;
            let coeffs = parse_string_list(
                obj.get("coeffs").ok_or_else(|| {
                    format!("HS3 cms_hist_error_propagator '{name}' missing 'coeffs'")
                })?,
                format_args!("HS3 cms_hist_error_propagator '{name}'.coeffs"),
            )?;
            let binpars = match obj.get("binpars") {
                Some(v) => parse_string_list(
                    v,
                    format_args!("HS3 cms_hist_error_propagator '{name}'.binpars"),
                )?,
                None => Vec::new(),
            };
            let bintypes =
                parse_bintypes_matrix(obj, format_args!("HS3 cms_hist_error_propagator '{name}'"))?;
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
            let ctx = format!("HS3 cms_hist_sum '{name}'");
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
            let ctx = format!("HS3 cms_hist_horizontal_morph '{name}'");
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
                format_args!("HS3 unsupported function '{name}'"),
            )?;
            let servers = match obj.get("servers") {
                Some(v) => {
                    parse_string_list(v, format_args!("HS3 unsupported function '{name}'.servers"))?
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

    check_allowed_keys(
        obj,
        &pdf_kind.spec().hs3_allowed_keys.iter().collect::<Vec<_>>(),
        format_args!("HS3 {} '{name}'", pdf_kind.spec().hs3_type),
    )?;

    let pdf = parse_hs3_distribution_by_kind(pdf_kind, &name, obj, auto_register_discrete, graph)?;
    graph.pdfs.insert(name, pdf);
    Ok(())
}

#[deny(clippy::wildcard_enum_match_arm)]
fn parse_hs3_distribution_by_kind(
    kind: PdfKind,
    name: &str,
    obj: &JsonMap<String, JsonValue>,
    auto_register_discrete: bool,
    graph: &mut RooWorkspaceGraph,
) -> Result<RooPdfDef, String> {
    match kind {
        PdfKind::Gaussian => Ok(RooPdfDef::Gaussian {
            x: req_arg_field(obj, &["x"], name, "x", graph)?,
            mean: req_arg_field(obj, &["mean", "mu"], name, "mean", graph)?,
            sigma: req_arg_field(obj, &["sigma"], name, "sigma", graph)?,
        }),
        PdfKind::CrystalBall => Ok(RooPdfDef::CrystalBall {
            x: req_arg_field(obj, &["x", "m"], name, "x", graph)?,
            mean: req_arg_field(obj, &["mean", "m0", "mu"], name, "mean", graph)?,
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
                mean: req_arg_field(obj, &["mean", "m0", "x0", "mu"], name, "mean", graph)?,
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
            // PAR-02: HS3 v0.2 & ROOT HS3 define exponential_dist as exp(-c * x).
            let negate = match obj.get("negate") {
                Some(v) => parse_bool(v, format_args!("HS3 exponential_dist '{name}'.negate"))?,
                None => true,
            };
            Ok(RooPdfDef::Exponential {
                x: req_arg_field(obj, &["x"], name, "x", graph)?,
                lambda: req_arg_field(obj, &["c", "lambda"], name, "lambda", graph)?,
                negate,
            })
        }
        PdfKind::SumExp => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let tv = obj
                .get("terms")
                .ok_or_else(|| format!("HS3 sum_exp_dist '{name}' missing 'terms'"))?;
            Ok(RooPdfDef::SumExp {
                x,
                terms: parse_sum_exp_terms(tv, name, graph)?,
            })
        }
        PdfKind::PowerLaw => Ok(RooPdfDef::PowerLaw {
            x: req_arg_field(obj, &["x"], name, "x", graph)?,
            exponent: req_arg_field(obj, &["exponent", "c", "alpha"], name, "exponent", graph)?,
        }),
        PdfKind::Laurent => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let tv = obj
                .get("terms")
                .ok_or_else(|| format!("HS3 laurent_dist '{name}' missing 'terms'"))?;
            Ok(RooPdfDef::Laurent {
                x,
                terms: parse_laurent_terms(tv, name, graph)?,
            })
        }
        PdfKind::Dijet => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let sqrt_s = req_f64_field(obj, "sqrt_s", format_args!("HS3 dijet_dist '{name}'"))?;
            let pv = obj
                .get("params")
                .or_else(|| obj.get("coefficients"))
                .ok_or_else(|| format!("HS3 dijet_dist '{name}' missing 'params'"))?;
            Ok(RooPdfDef::Dijet {
                x,
                sqrt_s,
                params: resolve_real_ref_list(pv, format_args!("{name}_p"), graph)?,
            })
        }
        PdfKind::Bernstein => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let cv = obj
                .get("coefficients")
                .or_else(|| obj.get("coeffs"))
                .ok_or_else(|| {
                    format!("HS3 bernstein_poly_dist '{name}' missing 'coefficients'")
                })?;
            let coeffs = resolve_real_ref_list(cv, format_args!("{name}_c"), graph)?;
            let xmin = match obj.get("xmin") {
                Some(v) if !v.is_null() => {
                    Some(parse_finite_f64(v, format_args!("HS3 '{name}'.xmin"))?)
                }
                _ => None,
            };
            let xmax = match obj.get("xmax") {
                Some(v) if !v.is_null() => {
                    Some(parse_finite_f64(v, format_args!("HS3 '{name}'.xmax"))?)
                }
                _ => None,
            };
            let squared = match obj.get("squared") {
                Some(v) => parse_bool(v, format_args!("HS3 '{name}'.squared"))?,
                None => false,
            };
            let implicit_c0 = match obj.get("implicit_c0") {
                Some(v) => parse_bool(v, format_args!("HS3 '{name}'.implicit_c0"))?,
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
            let cv = obj
                .get("coefficients")
                .or_else(|| obj.get("coeffs"))
                .ok_or_else(|| {
                    format!("HS3 chebyshev_poly_dist '{name}' missing 'coefficients'")
                })?;
            Ok(RooPdfDef::Chebychev {
                x,
                coeffs: resolve_real_ref_list(cv, format_args!("{name}_c"), graph)?,
            })
        }
        PdfKind::Polynomial => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let cv = obj
                .get("coefficients")
                .or_else(|| obj.get("coeffs"))
                .ok_or_else(|| format!("HS3 polynomial_dist '{name}' missing 'coefficients'"))?;
            let lowest_order = match obj.get("lowest_order") {
                Some(v) => parse_i32(v, format_args!("HS3 polynomial_dist '{name}'.lowest_order"))?,
                None => 1,
            };
            Ok(RooPdfDef::Polynomial {
                x,
                coeffs: resolve_real_ref_list(cv, format_args!("{name}_c"), graph)?,
                lowest_order,
            })
        }
        PdfKind::GenericPdf => {
            let raw_type = obj.get("type").and_then(JsonValue::as_str).unwrap_or("");
            if raw_type.eq_ignore_ascii_case("cms::ggzz_background_dist") {
                check_allowed_keys(
                    obj,
                    &["name", "type", "m4l", "a1", "a2", "a3"],
                    format_args!("HS3 CMS::ggZZ_background_dist '{name}'"),
                )?;
                let m4l = req_arg_field(obj, &["m4l"], name, "m4l", graph)?;
                let a1 = req_arg_field(obj, &["a1"], name, "a1", graph)?;
                let a2 = req_arg_field(obj, &["a2"], name, "a2", graph)?;
                let a3 = req_arg_field(obj, &["a3"], name, "a3", graph)?;
                return Ok(RooPdfDef::GenericPdf {
                    formula: "@1 * pow(@0, @2) * exp(-@3 * @0)".to_string(),
                    dependents: vec![m4l, a1, a2, a3],
                });
            }
            if raw_type.eq_ignore_ascii_case("cms::qqzz_background_dist") {
                check_allowed_keys(
                    obj,
                    &["name", "type", "m4l", "a1", "a2", "a3", "a4"],
                    format_args!("HS3 CMS::qqZZ_background_dist '{name}'"),
                )?;
                let m4l = req_arg_field(obj, &["m4l"], name, "m4l", graph)?;
                let a1 = req_arg_field(obj, &["a1"], name, "a1", graph)?;
                let a2 = req_arg_field(obj, &["a2"], name, "a2", graph)?;
                let a3 = req_arg_field(obj, &["a3"], name, "a3", graph)?;
                let a4 = req_arg_field(obj, &["a4"], name, "a4", graph)?;
                return Ok(RooPdfDef::GenericPdf {
                    formula: "@1 * pow(@0 + @2, @3) * exp(-@4 * @0)".to_string(),
                    dependents: vec![m4l, a1, a2, a3, a4],
                });
            }
            check_allowed_keys(
                obj,
                &[
                    "name",
                    "type",
                    "expression",
                    "formula",
                    "dependents",
                    "args",
                    "parameters",
                    "observables",
                ],
                format_args!("HS3 generic_dist '{name}'"),
            )?;
            let raw = opt_string(obj, "expression")?
                .or_else(|| opt_string(obj, "formula").ok().flatten())
                .ok_or_else(|| format!("HS3 generic_dist '{name}' missing 'expression'"))?;
            let explicit_deps = match obj
                .get("dependents")
                .or_else(|| obj.get("args"))
                .or_else(|| obj.get("parameters"))
            {
                Some(v) => Some(resolve_real_ref_list(v, format_args!("{name}_dep"), graph)?),
                None => None,
            };
            let (formula, dependents) = rewrite_named_formula(name, &raw, explicit_deps)?;
            Ok(RooPdfDef::GenericPdf {
                formula,
                dependents,
            })
        }
        PdfKind::HistPdf => {
            let interpolation_order = match obj.get("interpolation_order") {
                Some(v) => parse_i32(
                    v,
                    format_args!("HS3 hist_dist '{name}'.interpolation_order"),
                )?,
                None => 0,
            };
            let (observables, data_hist) = match obj.get("data").or_else(|| obj.get("data_hist")) {
                Some(JsonValue::String(dh_name)) => {
                    let obs = if let Some(ov) = obj.get("observables") {
                        parse_string_list(ov, format_args!("HS3 hist_dist '{name}'.observables"))?
                    } else if let Some(av) = obj.get("axes") {
                        parse_hs3_axis_names(av, format_args!("HS3 hist_dist '{name}'.axes"))?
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
            Ok(RooPdfDef::HistPdf {
                observables,
                data_hist,
                interpolation_order,
            })
        }
        PdfKind::ParametricShapeBinPdf => {
            let inner = req_nonempty_string(
                obj,
                "pdf",
                format_args!("HS3 parametric_shape_bin_dist '{name}'"),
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
            let bin_edges = parse_f64_list(
                ev,
                format_args!("HS3 parametric_shape_bin_dist '{name}'.bin_edges"),
            )?;
            Ok(RooPdfDef::ParametricShapeBinPdf {
                pdf: inner,
                observable,
                bin_edges,
            })
        }
        PdfKind::AddPdf => {
            let sv = obj
                .get("summands")
                .or_else(|| obj.get("pdfs"))
                .ok_or_else(|| format!("HS3 mixture_dist '{name}' missing 'summands'"))?;
            let pdfs = parse_string_list(sv, format_args!("HS3 mixture_dist '{name}'.summands"))?;
            let coeffs = match obj.get("coefficients").or_else(|| obj.get("coeffs")) {
                Some(v) => resolve_real_ref_list(v, format_args!("{name}_c"), graph)?,
                None => Vec::new(),
            };
            let recursive = match obj.get("recursive") {
                Some(v) => parse_bool(v, format_args!("HS3 mixture_dist '{name}'.recursive"))?,
                None => false,
            };
            let extended = match obj.get("extended") {
                Some(v) => parse_bool(v, format_args!("HS3 mixture_dist '{name}'.extended"))?,
                None => coeffs.is_empty() || (!recursive && coeffs.len() == pdfs.len()),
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
            let inner =
                req_nonempty_string(obj, "pdf", format_args!("HS3 extended_dist '{name}'"))?;
            let norm = req_arg_field(obj, &["norm", "yield", "n"], name, "norm", graph)?;
            let range_name = opt_string(obj, "range_name")?.filter(|s| !s.is_empty());
            Ok(RooPdfDef::ExtendPdf {
                pdf: inner,
                norm,
                range_name,
            })
        }
        PdfKind::ProdPdf => {
            let fv = obj
                .get("factors")
                .or_else(|| obj.get("pdfs"))
                .ok_or_else(|| format!("HS3 product_dist '{name}' missing 'factors'"))?;
            let pdfs = parse_string_list(fv, format_args!("HS3 product_dist '{name}'.factors"))?;
            let conditional_obs = match obj
                .get("conditional_observables")
                .or_else(|| obj.get("conditional_obs"))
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
                .unwrap_or_else(|| format!("{name}_cat"));
            let ch_val = obj
                .get("channels")
                .or_else(|| obj.get("channel_pdfs"))
                .ok_or_else(|| format!("HS3 simultaneous_dist '{name}' missing 'channels'"))?;
            let channel_pdfs = parse_channel_pdfs(ch_val, name)?;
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
            Ok(RooPdfDef::Simultaneous {
                index_cat,
                channel_pdfs,
            })
        }
        PdfKind::MultiPdf => {
            let cat = opt_string(obj, "category")?
                .or_else(|| opt_string(obj, "cat").ok().flatten())
                .or_else(|| opt_string(obj, "index_cat").ok().flatten())
                .ok_or_else(|| format!("HS3 multi_pdf_dist '{name}' missing 'category'"))?;
            let pv = obj
                .get("pdfs")
                .or_else(|| obj.get("summands"))
                .ok_or_else(|| format!("HS3 multi_pdf_dist '{name}' missing 'pdfs'"))?;
            let pdfs = parse_string_list(pv, format_args!("HS3 multi_pdf_dist '{name}'.pdfs"))?;
            let correction = match obj.get("correction").or_else(|| obj.get("c_factor")) {
                Some(v) => {
                    parse_finite_f64(v, format_args!("HS3 multi_pdf_dist '{name}'.correction"))?
                }
                None => 0.5,
            };
            let per_pdf_corrections = match obj.get("per_pdf_corrections") {
                Some(v) => parse_f64_list(
                    v,
                    format_args!("HS3 multi_pdf_dist '{name}'.per_pdf_corrections"),
                )?,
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
            Ok(RooPdfDef::MultiPdf {
                cat,
                pdfs,
                correction,
                per_pdf_corrections,
            })
        }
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
        PdfKind::Uniform => {
            let observables = if let Some(v) = obj.get("observables") {
                parse_string_list(v, format_args!("HS3 uniform_dist '{name}'.observables"))?
            } else if let Some(v) = obj.get("x") {
                if let Some(s) = v.as_str() {
                    vec![s.to_string()]
                } else {
                    parse_string_list(v, format_args!("HS3 uniform_dist '{name}'.x"))?
                }
            } else if let Some(s) = opt_string(obj, "observable")? {
                vec![s]
            } else {
                return Err(format!(
                    "HS3 uniform_dist '{name}' missing 'observables' (or 'x')"
                ));
            };
            Ok(RooPdfDef::Uniform { observables })
        }
        PdfKind::Gamma => Ok(RooPdfDef::Gamma {
            x: req_arg_field(obj, &["x"], name, "x", graph)?,
            gamma: req_arg_field(obj, &["gamma"], name, "gamma", graph)?,
            beta: req_arg_field(obj, &["beta"], name, "beta", graph)?,
            mu: req_arg_field(obj, &["mu", "mean"], name, "mu", graph)?,
        }),
        PdfKind::Poisson => {
            let no_rounding = match obj.get("no_rounding") {
                Some(v) => parse_bool(v, format_args!("HS3 poisson_dist '{name}'.no_rounding"))?,
                None => match obj.get("integer") {
                    Some(v) => !parse_bool(v, format_args!("HS3 poisson_dist '{name}'.integer"))?,
                    None => false,
                },
            };
            let protect_negative = match obj.get("protect_negative") {
                Some(v) => parse_bool(
                    v,
                    format_args!("HS3 poisson_dist '{name}'.protect_negative"),
                )?,
                None => false,
            };
            Ok(RooPdfDef::Poisson {
                x: req_arg_field(obj, &["x", "k", "n"], name, "x", graph)?,
                mean: req_arg_field(obj, &["mean", "rate", "lambda", "mu"], name, "mean", graph)?,
                no_rounding,
                protect_negative,
            })
        }
        PdfKind::ParametricHist => {
            let x = req_arg_field(obj, &["x"], name, "x", graph)?;
            let pv = obj
                .get("pars")
                .ok_or_else(|| format!("HS3 parametric_hist_dist '{name}' missing 'pars'"))?;
            let pars = resolve_real_ref_list(pv, format_args!("{name}_par"), graph)?;
            let bin_edges = match obj.get("bin_edges").or_else(|| obj.get("edges")) {
                Some(v) => parse_f64_list(
                    v,
                    format_args!("HS3 parametric_hist_dist '{name}'.bin_edges"),
                )?,
                None => Vec::new(),
            };
            let morph_coeffs = match obj.get("morph_coeffs") {
                Some(v) => resolve_real_ref_list(v, format_args!("{name}_mc"), graph)?,
                None => Vec::new(),
            };
            let smooth_region = match obj.get("smooth_region") {
                Some(v) => parse_finite_f64(
                    v,
                    format_args!("HS3 parametric_hist_dist '{name}'.smooth_region"),
                )?,
                None => 1.0,
            };
            let ctx = format!("HS3 parametric_hist_dist '{name}'");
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
                .ok_or_else(|| format!("HS3 real_sum_dist '{name}' missing 'funcs'"))?;
            let funcs = parse_string_list(fv, format_args!("HS3 real_sum_dist '{name}'.funcs"))?;
            let coeffs = match obj.get("coeffs").or_else(|| obj.get("coefficients")) {
                Some(v) => resolve_real_ref_list(v, format_args!("{name}_c"), graph)?,
                None => Vec::new(),
            };
            let extended = match obj.get("extended") {
                Some(v) => parse_bool(v, format_args!("HS3 real_sum_dist '{name}'.extended"))?,
                None => false,
            };
            let do_floor = match obj.get("do_floor") {
                Some(v) => parse_bool(v, format_args!("HS3 real_sum_dist '{name}'.do_floor"))?,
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
                .ok_or_else(|| format!("HS3 fft_conv_dist '{name}' missing 'pdf1'"))?;
            let pdf2 = opt_string(obj, "pdf2")?
                .or_else(|| opt_string(obj, "resolution").ok().flatten())
                .ok_or_else(|| format!("HS3 fft_conv_dist '{name}' missing 'pdf2'"))?;
            let buffer_fraction = match obj.get("buffer_fraction") {
                Some(v) => parse_finite_f64(
                    v,
                    format_args!("HS3 fft_conv_dist '{name}'.buffer_fraction"),
                )?,
                None => crate::pdfs::DEFAULT_BUFFER_FRACTION,
            };
            let buffer_strategy = match obj.get("buffer_strategy") {
                Some(v) => parse_i32(
                    v,
                    format_args!("HS3 fft_conv_dist '{name}'.buffer_strategy"),
                )?,
                None => 0,
            };
            let n_bins = match obj.get("n_bins") {
                Some(v) if !v.is_null() => {
                    let raw = parse_i32(v, format_args!("HS3 fft_conv_dist '{name}'.n_bins"))?;
                    let nb = usize::try_from(raw)
                        .map_err(|_| format!("HS3 fft_conv_dist '{name}'.n_bins must be >= 0"))?;
                    Some(crate::pdfs::normalize_fft_bins(nb)?)
                }
                _ => None,
            };
            let shift1 = match obj.get("shift1") {
                Some(v) => parse_finite_f64(v, format_args!("HS3 fft_conv_dist '{name}'.shift1"))?,
                None => 0.0,
            };
            let shift2 = match obj.get("shift2") {
                Some(v) => parse_finite_f64(v, format_args!("HS3 fft_conv_dist '{name}'.shift2"))?,
                None => 0.0,
            };
            let cache_obs = match obj.get("cache_obs") {
                Some(v) => {
                    parse_string_list(v, format_args!("HS3 fft_conv_dist '{name}'.cache_obs"))?
                }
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
            let coefs = match obj
                .get("coefs")
                .or_else(|| obj.get("coefficients"))
                .or_else(|| obj.get("coefList"))
            {
                Some(v) => resolve_real_ref_list(v, format_args!("{name}_c"), graph)?,
                None => Vec::new(),
            };
            let funcs = match obj.get("funcs").or_else(|| obj.get("pdfs")) {
                Some(v) => parse_string_list(
                    v,
                    format_args!("HS3 fast_vertical_interp_hist_2d_dist '{name}'.funcs"),
                )?,
                None => Vec::new(),
            };
            let smooth_region = match obj.get("smooth_region") {
                Some(v) => parse_finite_f64(
                    v,
                    format_args!("HS3 fast_vertical_interp_hist_2d_dist '{name}'.smooth_region"),
                )?,
                None => 1.0,
            };
            let smooth_algo = match obj.get("smooth_algo") {
                Some(v) => parse_i32(
                    v,
                    format_args!("HS3 fast_vertical_interp_hist_2d_dist '{name}'.smooth_algo"),
                )?,
                None => 1,
            };
            let conditional = match obj.get("conditional") {
                Some(v) => parse_bool(
                    v,
                    format_args!("HS3 fast_vertical_interp_hist_2d_dist '{name}'.conditional"),
                )?,
                None => false,
            };
            let inline_x_edges = match obj.get("x_edges") {
                Some(v) => parse_f64_list(v, format_args!("HS3 '{name}'.x_edges"))?,
                None => Vec::new(),
            };
            let inline_y_edges = match obj.get("y_edges") {
                Some(v) => parse_f64_list(v, format_args!("HS3 '{name}'.y_edges"))?,
                None => Vec::new(),
            };
            let inline_nominal = match obj.get("nominal") {
                Some(v) => parse_f64_list(v, format_args!("HS3 '{name}'.nominal"))?,
                None => Vec::new(),
            };
            let ctx = format!("HS3 '{name}'");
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
                Some(v) if !v.is_null() => Some(parse_finite_f64(
                    v,
                    format_args!("HS3 mod_z_dist '{name}'.xmin"),
                )?),
                _ => None,
            };
            let xmax = match obj.get("xmax") {
                Some(v) if !v.is_null() => Some(parse_finite_f64(
                    v,
                    format_args!("HS3 mod_z_dist '{name}'.xmax"),
                )?),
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
            let f = req_arg_field(obj, &["f", "fraction"], name, "f", graph)?;
            let m = match obj.get("m") {
                Some(v) if !v.is_null() => {
                    Some(resolve_real_ref(v, format_args!("{name}_m"), graph)?)
                }
                _ => None,
            };
            let offset = match obj.get("offset") {
                Some(v) => parse_bool(v, format_args!("HS3 sum_two_exp_dist '{name}'.offset"))?,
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
            let raw_type = obj.get("type").and_then(JsonValue::as_str).unwrap_or("");
            let default_std = raw_type.eq_ignore_ascii_case("lognormal_dist")
                || (obj.contains_key("mu")
                    && obj.contains_key("sigma")
                    && !obj.contains_key("m0")
                    && !obj.contains_key("k"));
            let use_standard_parametrization = match obj
                .get("use_standard_parametrization")
                .or_else(|| obj.get("standard"))
            {
                Some(v) => parse_bool(
                    v,
                    format_args!("HS3 lognormal '{name}'.use_standard_parametrization"),
                )?,
                None => default_std,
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
                    format_args!("HS3 johnson '{name}'.mass_threshold"),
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
                Some(v) => parse_bool(v, format_args!("HS3 exp_pdf '{name}'.offset"))?,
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
                Some(v) => parse_bool(v, format_args!("HS3 power_law_pdf '{name}'.offset"))?,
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
            let ctx = format!("HS3 fast_vertical_interp_hist '{name}'");
            let coefs = match obj
                .get("coefs")
                .or_else(|| obj.get("coefficients"))
                .or_else(|| obj.get("coefList"))
            {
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
            let ctx = format!("HS3 vertical_interp '{name}'");
            let fv = obj
                .get("funcs")
                .or_else(|| obj.get("pdfs"))
                .ok_or_else(|| format!("{ctx} missing 'funcs'"))?;
            let funcs = parse_string_list(fv, format_args!("{ctx}.funcs"))?;
            let coefs = match obj.get("coefs").or_else(|| obj.get("coefficients")) {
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
            let ctx = format!("HS3 multivar_gaussian '{name}'");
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
            let class_name = req_nonempty_string(
                obj,
                "class_name",
                format_args!("HS3 unsupported_dist '{name}'"),
            )?;
            let servers = match obj.get("servers") {
                Some(v) => {
                    parse_string_list(v, format_args!("HS3 unsupported_dist '{name}'.servers"))?
                }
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

fn parse_hs3_axis_names(val: &JsonValue, ctx: fmt::Arguments<'_>) -> Result<Vec<String>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx} must be an array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        if let Some(s) = item.as_str() {
            out.push(s.to_string());
        } else if let Some(o) = item.as_object() {
            out.push(req_nonempty_string(o, "name", format_args!("{ctx}[{i}]"))?);
        } else {
            return Err(format!("{ctx}[{i}] must be an axis object or name string"));
        }
    }
    Ok(out)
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
    let mut root = JsonMap::new();

    // 1. metadata
    let mut meta = JsonMap::new();
    meta.insert(
        "hs3_version".to_string(),
        JsonValue::String(HS3_VERSION.to_string()),
    );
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
                ax.insert(
                    "nbins".to_string(),
                    JsonValue::Number(JsonNumber::from(*nbins)),
                );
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
            Some(RooBinning::Unsupported(cls)) => {
                ax.insert(
                    "unsupported_binning".to_string(),
                    JsonValue::String(cls.clone()),
                );
            }
            None => {}
        }
        let nr = graph.var_named_ranges(&var.name);
        if !nr.is_empty() {
            let mut rmap = JsonMap::new();
            for (rname, (lo, hi)) in nr {
                rmap.insert(rname, json_f64_vec(&[lo, hi])?);
            }
            ax.insert("ranges".to_string(), JsonValue::Object(rmap));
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
    root.insert(
        "parameter_points".to_string(),
        JsonValue::Array(param_points),
    );

    // 4. functions (also emit any formula present in graph.formulas but missing from graph.functions)
    let mut funcs = Vec::new();
    let mut used_func_names: HashSet<String> = graph.variables.keys().cloned().collect();
    for (fname, fdef) in &graph.functions {
        used_func_names.insert(fname.clone());
        funcs.push(export_hs3_function(fname, fdef)?);
    }
    for (fname, form) in &graph.formulas {
        if !graph.functions.contains_key(fname) {
            used_func_names.insert(fname.clone());
            let fdef = RooFuncDef::Formula {
                expression: form.expression.clone(),
                dependents: form.dependents.clone(),
            };
            funcs.push(export_hs3_function(fname, &fdef)?);
        }
    }

    // 5. distributions (PDFs)
    // PAR-02: HS3 `exponential_dist` is `exp(-c * x)`. For `Exponential { negate: false }`
    // (`exp(+lambda * x)`), emit a standard HS3 `generic_function` `-@0` so exported JSON
    // has the exact right sign in both external HS3 consumers and round-trip imports.
    let mut dists = Vec::with_capacity(graph.pdfs.len());
    for (pname, pdef) in &graph.pdfs {
        if let RooPdfDef::Exponential {
            x,
            lambda,
            negate: false,
        } = pdef
        {
            let mut neg_name = format!("__hs3_neg_{pname}");
            let mut suffix = 1usize;
            while used_func_names.contains(&neg_name) || graph.pdfs.contains_key(&neg_name) {
                neg_name = format!("__hs3_neg_{pname}_{suffix}");
                suffix += 1;
            }
            used_func_names.insert(neg_name.clone());
            let neg_def = RooFuncDef::Formula {
                expression: "-@0".to_string(),
                dependents: vec![lambda.clone()],
            };
            funcs.push(export_hs3_function(&neg_name, &neg_def)?);

            let mut o = JsonMap::new();
            o.insert("name".to_string(), JsonValue::String(pname.clone()));
            o.insert(
                "type".to_string(),
                JsonValue::String(HS3_DIST_EXPONENTIAL.to_string()),
            );
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("c".to_string(), JsonValue::String(neg_name));
            dists.push(JsonValue::Object(o));
        } else {
            dists.push(export_hs3_pdf(pname, pdef)?);
        }
    }
    root.insert("functions".to_string(), JsonValue::Array(funcs));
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
    let fit_range_names = graph.fit_range_names();
    let fit_ranges = graph.fit_ranges();
    let mut likelihoods = Vec::with_capacity(graph.model_configs.len());
    let mut analyses = Vec::with_capacity(graph.model_configs.len());
    for (mc_idx, mc) in graph.model_configs.iter().enumerate() {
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
        if mc_idx == 0 {
            if !fit_range_names.is_empty() {
                an.insert("fit_ranges".to_string(), json_string_vec(&fit_range_names));
            } else if !fit_ranges.is_empty() {
                let mut arr = Vec::with_capacity(fit_ranges.len());
                for &(lo, hi) in &fit_ranges {
                    arr.push(json_f64_vec(&[lo, hi])?);
                }
                an.insert("fit_ranges".to_string(), JsonValue::Array(arr));
            }
        }
        analyses.push(JsonValue::Object(an));
    }
    root.insert("likelihoods".to_string(), JsonValue::Array(likelihoods));
    root.insert("analyses".to_string(), JsonValue::Array(analyses));

    // 8. misc (categories, named_sets, discrete_params for exact lossless round-trip)
    let mut misc = JsonMap::new();
    let mut cats = Vec::with_capacity(graph.categories.len());
    for cat in graph.categories.values() {
        cats.push(export_hs3_category(cat));
    }
    if !cats.is_empty() {
        misc.insert("categories".to_string(), JsonValue::Array(cats));
    }
    if !graph.named_sets.is_empty() {
        let mut ns = JsonMap::new();
        let has_models = !graph.model_configs.is_empty();
        for (k, v) in &graph.named_sets {
            if k.starts_with(RooWorkspaceGraph::NAMED_RANGE_PREFIX) {
                continue;
            }
            if has_models
                && (k == RooWorkspaceGraph::FIT_RANGES_KEY
                    || k == RooWorkspaceGraph::FIT_RANGE_NAMES_KEY)
            {
                continue;
            }
            ns.insert(k.clone(), json_string_vec(v));
        }
        if !ns.is_empty() {
            misc.insert("named_sets".to_string(), JsonValue::Object(ns));
        }
    }
    misc.insert(
        "discrete_params".to_string(),
        json_string_vec(&graph.discrete_params),
    );
    if !graph.snapshot_categories.is_empty() {
        let mut sc_map = JsonMap::new();
        for (snap_name, snap_cats) in &graph.snapshot_categories {
            let arr: Vec<JsonValue> = snap_cats.iter().map(export_hs3_category).collect();
            sc_map.insert(snap_name.clone(), JsonValue::Array(arr));
        }
        misc.insert("snapshot_categories".to_string(), JsonValue::Object(sc_map));
    }
    root.insert("misc".to_string(), JsonValue::Object(misc));

    Ok(JsonValue::Object(root))
}

fn export_hs3_category(cat: &RooCatDef) -> JsonValue {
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
    cobj.insert(
        "index".to_string(),
        JsonValue::Number(JsonNumber::from(cat.index)),
    );
    JsonValue::Object(cobj)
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
                p.insert(
                    "nbins".to_string(),
                    JsonValue::Number(JsonNumber::from(*nbins)),
                );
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
            Some(RooBinning::Unsupported(cls)) => {
                p.insert(
                    "unsupported_binning".to_string(),
                    JsonValue::String(cls.clone()),
                );
            }
            None => {}
        }
    }
    Ok(JsonValue::Object(p))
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
fn rewrite_positional_to_named_hs3(expr: &str, dependents: &[String]) -> String {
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

#[deny(clippy::wildcard_enum_match_arm)]
fn export_hs3_function(name: &str, fdef: &RooFuncDef) -> Result<JsonValue, String> {
    let mut o = JsonMap::new();
    o.insert("name".to_string(), JsonValue::String(name.to_string()));
    o.insert(
        "type".to_string(),
        JsonValue::String(FuncKind::of_def(fdef).spec().hs3_type.to_string()),
    );
    match fdef {
        RooFuncDef::Const(v) => {
            o.insert("value".to_string(), json_f64(*v)?);
        }
        RooFuncDef::Formula {
            expression,
            dependents,
        } => {
            o.insert(
                "expression".to_string(),
                JsonValue::String(rewrite_positional_to_named_hs3(expression, dependents)),
            );
            o.insert("dependents".to_string(), json_string_vec(dependents));
        }
        RooFuncDef::Product(factors) => {
            o.insert("factors".to_string(), json_string_vec(factors));
        }
        RooFuncDef::Addition(terms) => {
            o.insert("summands".to_string(), json_string_vec(terms));
        }
        RooFuncDef::LinearVar { var, slope, offset } => {
            o.insert("x".to_string(), JsonValue::String(var.clone()));
            o.insert("slope".to_string(), JsonValue::String(slope.clone()));
            o.insert("offset".to_string(), JsonValue::String(offset.clone()));
        }
        RooFuncDef::RecursiveFraction(items) => {
            o.insert("coeffs".to_string(), json_string_vec(items));
        }
        RooFuncDef::ProcessNormalization {
            nominal,
            sym_log_kappas,
            asym_log_kappas,
            other_factors,
        } => {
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
            o.insert(
                "kappa_low".to_string(),
                JsonValue::String(kappa_low.clone()),
            );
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
            o.insert("observables".to_string(), json_string_vec(observables));
            o.insert(
                "data_hist".to_string(),
                JsonValue::String(data_hist.clone()),
            );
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
            vmorph_templates,
            vtype,
            vsmooth_par,
            divide_by_width,
        } => {
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("bin_edges".to_string(), json_f64_vec(bin_edges)?);
            o.insert("bin_widths".to_string(), json_f64_vec(bin_widths)?);
            o.insert("nominal".to_string(), json_f64_vec(nominal)?);
            o.insert("bin_errors".to_string(), json_f64_vec(bin_errors)?);
            o.insert("vmorphs".to_string(), json_string_vec(vmorphs));
            if !vmorph_templates.is_empty() {
                let mut pairs = Vec::with_capacity(vmorph_templates.len());
                for (down, up) in vmorph_templates {
                    pairs.push(JsonValue::Array(vec![
                        json_f64_vec(down)?,
                        json_f64_vec(up)?,
                    ]));
                }
                o.insert("vmorph_templates".to_string(), JsonValue::Array(pairs));
            }
            o.insert("vtype".to_string(), JsonValue::from(*vtype));
            o.insert("vsmooth_par".to_string(), json_f64(*vsmooth_par)?);
            o.insert(
                "divide_by_width".to_string(),
                JsonValue::Bool(*divide_by_width),
            );
        }
        RooFuncDef::CmsHistFuncWrapper { x, func, err, idx } => {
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
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("funcs".to_string(), json_string_vec(funcs));
            o.insert("coeffs".to_string(), json_string_vec(coeffs));
            o.insert("binpars".to_string(), json_string_vec(binpars));
            let bt = bintypes
                .iter()
                .map(|row| {
                    JsonValue::Array(row.iter().map(|&u| JsonValue::from(u as u64)).collect())
                })
                .collect();
            o.insert("bintypes".to_string(), JsonValue::Array(bt));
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
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("bin_edges".to_string(), json_f64_vec(bin_edges)?);
            o.insert("bin_widths".to_string(), json_f64_vec(bin_widths)?);
            o.insert("morphpars".to_string(), json_string_vec(morphpars));
            o.insert("coeffpars".to_string(), json_string_vec(coeffpars));
            o.insert("binpars".to_string(), json_string_vec(binpars));
            o.insert("n_procs".to_string(), JsonValue::from(*n_procs as u64));
            o.insert("n_morphs".to_string(), JsonValue::from(*n_morphs as u64));
            let mut st_arr = Vec::with_capacity(storage.len());
            for row in storage {
                st_arr.push(json_f64_vec(row)?);
            }
            o.insert("storage".to_string(), JsonValue::Array(st_arr));
            o.insert(
                "process_fields".to_string(),
                JsonValue::Array(process_fields.iter().map(|&v| JsonValue::from(v)).collect()),
            );
            o.insert(
                "vmorph_fields".to_string(),
                JsonValue::Array(vmorph_fields.iter().map(|&v| JsonValue::from(v)).collect()),
            );
            if !bin_errors.is_empty() {
                let mut be_arr = Vec::with_capacity(bin_errors.len());
                for row in bin_errors {
                    be_arr.push(json_f64_vec(row)?);
                }
                o.insert("bin_errors".to_string(), JsonValue::Array(be_arr));
            }
            o.insert(
                "vtype".to_string(),
                JsonValue::Array(vtype.iter().map(|&v| JsonValue::from(v)).collect()),
            );
            o.insert("vsmooth_par".to_string(), json_f64_vec(vsmooth_par)?);
            if !bintypes.is_empty() {
                let bt = bintypes
                    .iter()
                    .map(|row| {
                        JsonValue::Array(row.iter().map(|&u| JsonValue::from(u as u64)).collect())
                    })
                    .collect();
                o.insert("bintypes".to_string(), JsonValue::Array(bt));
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
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("bin_edges".to_string(), json_f64_vec(bin_edges)?);
            o.insert("bin_widths".to_string(), json_f64_vec(bin_widths)?);
            o.insert("bin_errors".to_string(), json_f64_vec(bin_errors)?);
            o.insert("hmorph".to_string(), JsonValue::String(hmorph.clone()));
            o.insert("hpoints".to_string(), json_f64_vec(hpoints)?);
            let mut t_arr = Vec::with_capacity(templates.len());
            for row in templates {
                t_arr.push(json_f64_vec(row)?);
            }
            o.insert("templates".to_string(), JsonValue::Array(t_arr));
            if !vmorphs.is_empty() {
                o.insert("vmorphs".to_string(), json_string_vec(vmorphs));
            }
            if !vmorph_templates.is_empty() {
                let mut hps = Vec::with_capacity(vmorph_templates.len());
                for hp in vmorph_templates {
                    let mut pairs = Vec::with_capacity(hp.len());
                    for (dn, up) in hp {
                        pairs.push(JsonValue::Array(vec![json_f64_vec(dn)?, json_f64_vec(up)?]));
                    }
                    hps.push(JsonValue::Array(pairs));
                }
                o.insert("vmorph_templates".to_string(), JsonValue::Array(hps));
            }
            o.insert("htype".to_string(), JsonValue::from(*htype));
            o.insert("mtype".to_string(), JsonValue::from(*mtype));
            o.insert("vtype".to_string(), JsonValue::from(*vtype));
            o.insert("vsmooth_par".to_string(), json_f64(*vsmooth_par)?);
            o.insert(
                "divide_by_width".to_string(),
                JsonValue::Bool(*divide_by_width),
            );
        }
        RooFuncDef::Unsupported {
            class_name,
            servers,
        } => {
            o.insert(
                "class_name".to_string(),
                JsonValue::String(class_name.clone()),
            );
            o.insert("servers".to_string(), json_string_vec(servers));
        }
    }
    Ok(JsonValue::Object(o))
}

#[deny(clippy::wildcard_enum_match_arm)]
fn export_hs3_pdf(name: &str, pdef: &RooPdfDef) -> Result<JsonValue, String> {
    let mut o = JsonMap::new();
    o.insert("name".to_string(), JsonValue::String(name.to_string()));
    o.insert(
        "type".to_string(),
        JsonValue::String(PdfKind::of_def(pdef).spec().hs3_type.to_string()),
    );
    match pdef {
        RooPdfDef::Gaussian { x, mean, sigma } | RooPdfDef::Landau { x, mean, sigma } => {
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
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("mean".to_string(), JsonValue::String(mean.clone()));
            o.insert("width".to_string(), JsonValue::String(width.clone()));
            o.insert("sigma".to_string(), JsonValue::String(sigma.clone()));
        }
        RooPdfDef::BreitWigner { x, mean, width } => {
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("mean".to_string(), JsonValue::String(mean.clone()));
            o.insert("width".to_string(), JsonValue::String(width.clone()));
        }
        RooPdfDef::Argus { x, m0, c, p } => {
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("m0".to_string(), JsonValue::String(m0.clone()));
            o.insert("c".to_string(), JsonValue::String(c.clone()));
            o.insert("p".to_string(), JsonValue::String(p.clone()));
        }
        RooPdfDef::Exponential { x, lambda, negate } => {
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("c".to_string(), JsonValue::String(lambda.clone()));
            if !*negate {
                o.insert("negate".to_string(), JsonValue::Bool(false));
            }
        }
        RooPdfDef::SumExp { x, terms } => {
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
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("exponent".to_string(), JsonValue::String(exponent.clone()));
        }
        RooPdfDef::Laurent { x, terms } => {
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
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("coefficients".to_string(), json_string_vec(coeffs));
        }
        RooPdfDef::Polynomial {
            x,
            coeffs,
            lowest_order,
        } => {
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
                "expression".to_string(),
                JsonValue::String(rewrite_positional_to_named_hs3(formula, dependents)),
            );
            o.insert("dependents".to_string(), json_string_vec(dependents));
        }
        RooPdfDef::HistPdf {
            observables,
            data_hist,
            interpolation_order,
        } => {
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
            ref_coef_range_name,
        } => {
            o.insert("summands".to_string(), json_string_vec(pdfs));
            o.insert("coefficients".to_string(), json_string_vec(coeffs));
            o.insert("recursive".to_string(), JsonValue::Bool(*recursive));
            o.insert("extended".to_string(), JsonValue::Bool(*extended));
            if let Some(rn) = ref_coef_range_name {
                o.insert(
                    "ref_coef_range_name".to_string(),
                    JsonValue::String(rn.clone()),
                );
            }
        }
        RooPdfDef::ExtendPdf {
            pdf,
            norm,
            range_name,
        } => {
            o.insert("pdf".to_string(), JsonValue::String(pdf.clone()));
            o.insert("norm".to_string(), JsonValue::String(norm.clone()));
            if let Some(rn) = range_name {
                o.insert("range_name".to_string(), JsonValue::String(rn.clone()));
            }
        }
        RooPdfDef::ProdPdf {
            pdfs,
            conditional_obs,
        } => {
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
                "index_cat".to_string(),
                JsonValue::String(index_cat.clone()),
            );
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
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("mean".to_string(), JsonValue::String(mean.clone()));
            o.insert("sigma_l".to_string(), JsonValue::String(sigma_l.clone()));
            o.insert("sigma_r".to_string(), JsonValue::String(sigma_r.clone()));
        }
        RooPdfDef::Uniform { observables } => {
            o.insert("x".to_string(), json_string_vec(observables));
        }
        RooPdfDef::Gamma { x, gamma, beta, mu } => {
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
            morph_diffs,
            morph_sums,
        } => {
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("pars".to_string(), json_string_vec(pars));
            o.insert("bin_edges".to_string(), json_f64_vec(bin_edges)?);
            if !morph_coeffs.is_empty() {
                o.insert("morph_coeffs".to_string(), json_string_vec(morph_coeffs));
                o.insert("smooth_region".to_string(), json_f64(*smooth_region)?);
            }
            if !morph_diffs.is_empty() {
                let mut arr = Vec::with_capacity(morph_diffs.len());
                for row in morph_diffs {
                    arr.push(json_f64_vec(row)?);
                }
                o.insert("morph_diffs".to_string(), JsonValue::Array(arr));
            }
            if !morph_sums.is_empty() {
                let mut arr = Vec::with_capacity(morph_sums.len());
                for row in morph_sums {
                    arr.push(json_f64_vec(row)?);
                }
                o.insert("morph_sums".to_string(), JsonValue::Array(arr));
            }
        }
        RooPdfDef::RealSumPdf {
            funcs,
            coeffs,
            extended,
            do_floor,
        } => {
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
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("pdf1".to_string(), JsonValue::String(pdf1.clone()));
            o.insert("pdf2".to_string(), JsonValue::String(pdf2.clone()));
            o.insert("buffer_fraction".to_string(), json_f64(*buffer_fraction)?);
            if *buffer_strategy != 0 {
                o.insert(
                    "buffer_strategy".to_string(),
                    JsonValue::Number(JsonNumber::from(*buffer_strategy)),
                );
            }
            if let Some(nb) = n_bins {
                o.insert(
                    "n_bins".to_string(),
                    JsonValue::Number(JsonNumber::from(*nb as u64)),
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
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("y".to_string(), JsonValue::String(y.clone()));
            o.insert("coefs".to_string(), json_string_vec(coefs));
            if !funcs.is_empty() {
                o.insert("funcs".to_string(), json_string_vec(funcs));
            }
            o.insert("smooth_region".to_string(), json_f64(*smooth_region)?);
            o.insert(
                "smooth_algo".to_string(),
                JsonValue::Number(JsonNumber::from(*smooth_algo)),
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
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("a1".to_string(), JsonValue::String(a1.clone()));
            o.insert("a2".to_string(), JsonValue::String(a2.clone()));
            o.insert("f".to_string(), JsonValue::String(f.clone()));
            if let Some(mv) = m {
                o.insert("m".to_string(), JsonValue::String(mv.clone()));
            }
            o.insert("offset".to_string(), JsonValue::Bool(*offset));
        }
        RooPdfDef::Lognormal {
            x,
            m0,
            k,
            use_standard_parametrization,
        } => {
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("m0".to_string(), JsonValue::String(m0.clone()));
            o.insert("k".to_string(), JsonValue::String(k.clone()));
            if *use_standard_parametrization {
                o.insert(
                    "use_standard_parametrization".to_string(),
                    JsonValue::Bool(true),
                );
            }
        }
        RooPdfDef::Novosibirsk {
            x,
            peak,
            width,
            tail,
        } => {
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("peak".to_string(), JsonValue::String(peak.clone()));
            o.insert("width".to_string(), JsonValue::String(width.clone()));
            o.insert("tail".to_string(), JsonValue::String(tail.clone()));
        }
        RooPdfDef::Johnson {
            x,
            mu,
            lambda,
            gamma,
            delta,
            mass_threshold,
        } => {
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("mu".to_string(), JsonValue::String(mu.clone()));
            o.insert("lambda".to_string(), JsonValue::String(lambda.clone()));
            o.insert("gamma".to_string(), JsonValue::String(gamma.clone()));
            o.insert("delta".to_string(), JsonValue::String(delta.clone()));
            if let Some(thr) = mass_threshold {
                o.insert("mass_threshold".to_string(), json_f64(*thr)?);
            }
        }
        RooPdfDef::ExpPdf { x, a1, m, offset } => {
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("a1".to_string(), JsonValue::String(a1.clone()));
            if let Some(mv) = m {
                o.insert("m".to_string(), JsonValue::String(mv.clone()));
            }
            if *offset {
                o.insert("offset".to_string(), JsonValue::Bool(true));
            }
        }
        RooPdfDef::PowerLawPdf {
            x,
            exponent,
            m,
            offset,
        } => {
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("exponent".to_string(), JsonValue::String(exponent.clone()));
            if let Some(mv) = m {
                o.insert("m".to_string(), JsonValue::String(mv.clone()));
            }
            if *offset {
                o.insert("offset".to_string(), JsonValue::Bool(true));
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
            o.insert("x".to_string(), JsonValue::String(x.clone()));
            o.insert("coefs".to_string(), json_string_vec(coefs));
            if !funcs.is_empty() {
                o.insert("funcs".to_string(), json_string_vec(funcs));
            }
            o.insert("smooth_region".to_string(), json_f64(*smooth_region)?);
            o.insert("smooth_algo".to_string(), JsonValue::from(*smooth_algo));
            if !inline_nominal.is_empty() {
                o.insert("edges".to_string(), json_f64_vec(inline_edges)?);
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
        RooPdfDef::VerticalInterpPdf {
            funcs,
            coefs,
            quadratic_region,
            quadratic_algo,
            pdf_floor,
            integral_floor,
        } => {
            o.insert("funcs".to_string(), json_string_vec(funcs));
            o.insert("coefs".to_string(), json_string_vec(coefs));
            o.insert("quadratic_region".to_string(), json_f64(*quadratic_region)?);
            o.insert(
                "quadratic_algo".to_string(),
                JsonValue::from(*quadratic_algo),
            );
            o.insert("pdf_floor".to_string(), json_f64(*pdf_floor)?);
            o.insert("integral_floor".to_string(), json_f64(*integral_floor)?);
        }
        RooPdfDef::MultiVarGaussian {
            x,
            mu,
            cov,
            precision,
        } => {
            o.insert("x".to_string(), json_string_vec(x));
            o.insert("mu".to_string(), json_string_vec(mu));
            if !cov.is_empty() {
                o.insert("cov".to_string(), json_f64_vec(cov)?);
            }
            if !precision.is_empty() {
                o.insert("precision".to_string(), json_f64_vec(precision)?);
            }
        }
        RooPdfDef::Unsupported {
            class_name,
            servers,
        } => {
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
    ds: &crate::workspace::graph::RooDataSetDef,
    graph: &RooWorkspaceGraph,
) -> Result<JsonValue, String> {
    let mut o = JsonMap::new();
    o.insert("name".to_string(), JsonValue::String(ds.name.clone()));
    o.insert(
        "type".to_string(),
        JsonValue::String("unbinned".to_string()),
    );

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
