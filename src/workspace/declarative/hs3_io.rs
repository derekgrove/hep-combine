//! Parametric HS3 `v0.2` JSON importer and lossless exporter driven by [`super::schema`].
//!
//! Enforces strict schema-driven unknown-key rejection and duplicate-definition parity with
//! [`super::toml_io`], shares the canonical HS3 distribution registry with [`crate::hs3`], and
//! applies `#[deny(clippy::wildcard_enum_match_arm)]` on every exhaustive `RooPdfDef` and
//! `RooFuncDef` dispatch.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::Path;

use serde_json::{json, Map as JsonMap, Value as JsonValue};

use crate::workspace::graph::{
    RooBinning, RooCatDef, RooDataHistDef, RooDataSetDef, RooFuncDef, RooModelConfigDef, RooPdfDef,
    RooVarDef, RooWorkspaceGraph,
};

use super::node_args::{func_args, pdf_args, ArgKind};
use super::read_nodes::{parse_hs3_axis_names, read_function, read_pdf};
use super::schema::{resolve_hs3_dist_kind, Dialect, FuncKind, Hs3DistKind, PdfKind, HS3_VERSION};
use super::toml_io::{
    default_model_name, finalize_dataset, load_csv_dataset, load_root_tree_dataset,
    parse_decl_category, parse_inline_cat_columns, parse_named_ranges_map, read_fit_ranges,
    TEXT_FILE_KEYS,
};
use super::validate::validate_workspace;
use super::write_nodes::{
    is_written_with_model, put_fit_ranges, put_named_ranges, write_function, write_functions,
    write_pdf, TableWriter,
};
use super::{
    check_allowed_keys, dedup_in_place, empty_graph, first_of, is_bounded, json_f64, kahan_sum,
    opt_string, parse_bin_edges, parse_bool, parse_f64_bound, parse_f64_list, parse_finite_f64,
    parse_row_matrix, parse_string_list, parse_usize, plain_variable, push_unique, req_f64_field,
    req_nonempty_string, unused_name, Section, UNBOUNDED_MAX, UNBOUNDED_MIN,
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
    let (domains, axis_order) = parse_hs3_domains(obj, &mut graph)?;

    // 3. Parameter points -> live RooVarDefs + snapshots.
    parse_hs3_parameter_points(obj, &domains, &mut graph)?;

    // Every domain axis without a value in `parameter_points` is a variable too.
    for name in axis_order {
        if let (false, Some(domain)) = (graph.variables.contains_key(&name), domains.get(&name)) {
            let var = RooVarDef {
                bins: domain.bins.clone(),
                ..variable_at_center(&name, domain.min, domain.max)
            };
            graph.variables.insert(name, var);
        }
    }

    // 4. Categories (from `misc.categories` or top-level `categories`).
    for source in misc_obj.into_iter().chain([obj]) {
        for item in hs3_list(source, "categories")? {
            let (cat, _) = parse_decl_category(item)?;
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
    for item in hs3_list(obj, "functions")? {
        parse_hs3_function(item, &mut graph)?;
    }

    // 7. Data (`unbinned`, `binned`, `point`).
    for item in hs3_list(obj, "data")? {
        parse_hs3_data(item, base_dir, &mut graph)?;
    }

    // 8. Distributions -> PDFs.
    for item in hs3_list(obj, "distributions")? {
        parse_hs3_distribution(item, !has_misc_discrete, &mut graph)?;
    }

    // Canonicalize single-use synthetic `__hs3_neg_*` negation formulas emitted by
    // `export_hs3_json` for `Exponential { negate: false }` back to `negate: false`.
    unwrap_hs3_neg_exponential_helpers(&mut graph);

    // 9. Likelihoods & Analyses -> ModelConfigs.
    parse_hs3_likelihoods_and_analyses(obj, &mut graph)?;

    validate_workspace(&graph)?;
    Ok(graph)
}

/// The items of an optional top-level list.
fn hs3_list<'a>(obj: &'a JsonMap<String, JsonValue>, key: &str) -> Result<&'a [JsonValue], String> {
    match obj.get(key) {
        Some(list) => list
            .as_array()
            .map(Vec::as_slice)
            .ok_or_else(|| format!("HS3 '{key}' must be an array")),
        None => Ok(&[]),
    }
}

fn hs3_object<'a>(
    val: &'a JsonValue,
    what: fmt::Arguments<'_>,
) -> Result<&'a JsonMap<String, JsonValue>, String> {
    val.as_object()
        .ok_or_else(|| format!("{what} must be an object"))
}

/// A variable that is only known by its range starts at the center, or at 0 if unbounded.
fn variable_at_center(name: &str, min: f64, max: f64) -> RooVarDef {
    let value = if min.is_finite() && max.is_finite() && is_bounded(min, max) {
        0.5 * (min + max)
    } else {
        0.0
    };
    plain_variable(name, value, min, max)
}

/// The range and binning of a variable in the `domains` of the document.
struct AxisDomain {
    min: f64,
    max: f64,
    bins: Option<RooBinning>,
}

type AxisDomains = HashMap<String, AxisDomain>;

/// `min` and `max` of an axis or parameter; `default` where they are absent or `null`.
fn parse_hs3_bounds(
    obj: &JsonMap<String, JsonValue>,
    default: (f64, f64),
    ctx: fmt::Arguments<'_>,
) -> Result<(f64, f64), String> {
    let bound = |key: &str, default: f64, unbounded: f64| match obj.get(key) {
        Some(v) if !v.is_null() => parse_f64_bound(v, unbounded, format_args!("{ctx}{key}")),
        _ => Ok(default),
    };
    Ok((
        bound("min", default.0, UNBOUNDED_MIN)?,
        bound("max", default.1, UNBOUNDED_MAX)?,
    ))
}

/// The binning of an axis or parameter with range `[min, max]`.
fn parse_hs3_binning(
    obj: &JsonMap<String, JsonValue>,
    (min, max): (f64, f64),
    ctx: fmt::Arguments<'_>,
) -> Result<Option<RooBinning>, String> {
    if let Some(v) = obj.get("edges") {
        let edges = parse_bin_edges(v, format_args!("{ctx}.edges"))?;
        return Ok(Some(RooBinning::Variable { edges }));
    }
    let Some(v) = obj.get("nbins") else {
        return Ok(opt_string(obj, "unsupported_binning")?.map(RooBinning::Unsupported));
    };
    let bound = |key: &str, default: f64| match obj.get(key) {
        Some(v) => parse_f64_bound(v, default, format_args!("{ctx}.{key}")),
        None => Ok(default),
    };
    Ok(Some(RooBinning::Uniform {
        nbins: parse_usize(v, format_args!("{ctx}.nbins"))?,
        lo: bound("binning_min", min)?,
        hi: bound("binning_max", max)?,
    }))
}

/// Read all domain axes, with their names in document order. Named ranges go to the graph.
fn parse_hs3_domains(
    obj: &JsonMap<String, JsonValue>,
    graph: &mut RooWorkspaceGraph,
) -> Result<(AxisDomains, Vec<String>), String> {
    let mut axis_domains = AxisDomains::new();
    let mut axis_order: Vec<String> = Vec::new();
    let mut seen_domains: HashSet<String> = HashSet::new();
    for (di, item) in hs3_list(obj, "domains")?.iter().enumerate() {
        let domain = hs3_object(item, format_args!("HS3 domains[{di}]"))?;
        check_allowed_keys(
            domain,
            &["name", "type", "axes"],
            format_args!("HS3 domains[{di}]"),
        )?;
        if let Some(name) = opt_string(domain, "name")? {
            if let Some(name) = seen_domains.replace(name) {
                return Err(format!("HS3: duplicate domain '{name}'"));
            }
        }
        let Some(axes) = domain.get("axes") else {
            continue;
        };
        let axes = axes
            .as_array()
            .ok_or_else(|| format!("HS3 domains[{di}].axes must be an array"))?;
        let mut seen_axes: HashSet<String> = HashSet::new();
        for (ai, item) in axes.iter().enumerate() {
            let ctx = format!("HS3 domains[{di}].axes[{ai}]");
            let axis = hs3_object(item, format_args!("{ctx}"))?;
            check_allowed_keys(
                axis,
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
                format_args!("{ctx}"),
            )?;
            let name = req_nonempty_string(axis, "name", format_args!("{ctx}"))?;
            if !seen_axes.insert(name.clone()) {
                return Err(format!("HS3 domains[{di}]: duplicate axis '{name}'"));
            }
            let entry = Section {
                kind: "HS3 axis",
                name: &name,
                obj: axis,
            };
            let unbounded = (UNBOUNDED_MIN, UNBOUNDED_MAX);
            let (min, max) = parse_hs3_bounds(axis, unbounded, format_args!("{entry}."))?;
            let bins = parse_hs3_binning(axis, (min, max), format_args!("{entry}"))?;
            let ranges = entry.read(&["ranges", "named_ranges"], parse_named_ranges_map)?;
            for (range, lo, hi) in ranges.unwrap_or_default() {
                graph.add_named_range(&name, &range, lo, hi);
            }
            let domain = AxisDomain { min, max, bins };
            if axis_domains.insert(name.clone(), domain).is_none() {
                axis_order.push(name);
            }
        }
    }
    Ok((axis_domains, axis_order))
}

/// The parameter point with the current values: the one the first analysis starts from or
/// `default_values`, whichever comes first, or else the first one that is not a snapshot.
fn primary_parameter_point(
    obj: &JsonMap<String, JsonValue>,
    points: &[JsonValue],
) -> Option<usize> {
    let init = obj
        .get("analyses")
        .and_then(|analyses| analyses.get(0)?.get("init")?.as_str());
    let mut first = None;
    for (i, point) in points.iter().enumerate() {
        let is_snapshot = point.get("is_snapshot").and_then(JsonValue::as_bool);
        if !point.is_object() || is_snapshot == Some(true) {
            continue;
        }
        let name = point.get("name").and_then(JsonValue::as_str).unwrap_or("");
        if init == Some(name) || name == "default_values" {
            return Some(i);
        }
        first = first.or(Some(i));
    }
    first
}

fn parse_hs3_parameter_points(
    obj: &JsonMap<String, JsonValue>,
    domains: &AxisDomains,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
    let points = hs3_list(obj, "parameter_points")?;
    let primary = primary_parameter_point(obj, points);
    let mut seen_points: HashSet<String> = HashSet::new();
    for (i, item) in points.iter().enumerate() {
        let point = hs3_object(item, format_args!("HS3 parameter_points[{i}]"))?;
        check_allowed_keys(
            point,
            &["name", "parameters", "is_snapshot"],
            format_args!("HS3 parameter_points[{i}]"),
        )?;
        let name = opt_string(point, "name")?.unwrap_or_else(|| format!("point_{i}"));
        if !seen_points.insert(name.clone()) {
            return Err(format!("HS3: duplicate parameter_point '{name}'"));
        }
        let params = point
            .get("parameters")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                format!("HS3 parameter_points[{i}] ('{name}') missing 'parameters' array")
            })?;

        let mut vars = Vec::with_capacity(params.len());
        let mut seen_params: HashSet<String> = HashSet::with_capacity(params.len());
        for (pi, param) in params.iter().enumerate() {
            let ctx = format_args!("HS3 parameter_points[{i}].parameters[{pi}]");
            let var = parse_hs3_param(param, domains, ctx)?;
            if !seen_params.insert(var.name.clone()) {
                return Err(format!(
                    "HS3 parameter_points[{i}] ('{name}'): duplicate parameter '{}'",
                    var.name
                ));
            }
            vars.push(var);
        }
        // Names of points are unique, so there is no other snapshot of this name.
        if primary == Some(i) {
            graph.variables = vars.into_iter().map(|v| (v.name.clone(), v)).collect();
        } else {
            graph.snapshots.insert(name, vars);
        }
    }
    Ok(())
}

fn parse_hs3_misc(
    m: &JsonMap<String, JsonValue>,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
    if let Some(sets) = m.get("named_sets") {
        for (key, members) in hs3_object(sets, format_args!("HS3 misc.named_sets"))? {
            let members = parse_string_list(members, format_args!("HS3 misc.named_sets.{key}"))?;
            graph.named_sets.insert(key.clone(), members);
        }
    }
    if let Some(names) = m.get("discrete_params") {
        for p in parse_string_list(names, format_args!("HS3 misc.discrete_params"))? {
            push_unique(&mut graph.discrete_params, p);
        }
    }
    if let Some(snapshots) = m.get("snapshot_categories") {
        for (snapshot, cats) in hs3_object(snapshots, format_args!("HS3 misc.snapshot_categories"))?
        {
            let cats = cats.as_array().ok_or_else(|| {
                format!("HS3 misc.snapshot_categories.{snapshot} must be an array")
            })?;
            let cats: Result<Vec<_>, _> = cats
                .iter()
                .map(|cat| parse_decl_category(cat).map(|(cat, _)| cat))
                .collect();
            graph.snapshot_categories.insert(snapshot.clone(), cats?);
        }
    }
    Ok(())
}

struct Hs3Likelihood {
    name: String,
    distributions: Vec<String>,
    data: Vec<String>,
}

impl Hs3Likelihood {
    /// The PDF of the likelihood, a new `ProdPdf` if it has several distributions.
    fn pdf(&self, graph: &mut RooWorkspaceGraph) -> Option<String> {
        if let [] | [_] = self.distributions.as_slice() {
            return self.distributions.first().cloned();
        }
        let name = unused_name(format!("{}_pdf", self.name), |name| {
            graph.pdfs.contains_key(name)
        });
        graph.pdfs.insert(
            name.clone(),
            RooPdfDef::ProdPdf {
                pdfs: self.distributions.clone(),
                conditional_obs: Vec::new(),
            },
        );
        Some(name)
    }

    /// The observables and categories of the data.
    fn observables(&self, graph: &RooWorkspaceGraph) -> Vec<String> {
        let mut out = Vec::new();
        for name in &self.data {
            if let Some(ds) = graph.datasets.get(name) {
                out.extend(ds.observables.iter().cloned());
                out.extend(ds.cat_columns.iter().map(|(cat, _)| cat.clone()));
            } else if let Some(dh) = graph.data_hists.get(name) {
                out.extend(dh.observables.iter().cloned());
            }
        }
        dedup_in_place(&mut out);
        out
    }
}

fn parse_hs3_likelihoods(obj: &JsonMap<String, JsonValue>) -> Result<Vec<Hs3Likelihood>, String> {
    let mut likelihoods: Vec<Hs3Likelihood> = Vec::new();
    for (i, item) in hs3_list(obj, "likelihoods")?.iter().enumerate() {
        let obj = hs3_object(item, format_args!("HS3 likelihoods[{i}]"))?;
        check_allowed_keys(
            obj,
            &["name", "distributions", "data", "aux_distributions"],
            format_args!("HS3 likelihoods[{i}]"),
        )?;
        let name = opt_string(obj, "name")?.unwrap_or_else(|| format!("likelihood_{i}"));
        if likelihoods.iter().any(|lh| lh.name == name) {
            return Err(format!("HS3: duplicate likelihood '{name}'"));
        }
        let entry = Section {
            kind: "HS3 likelihood",
            name: &name,
            obj,
        };
        let mut distributions = entry.strings(&["distributions"])?;
        let data = entry.strings(&["data"])?;
        for aux in entry.strings(&["aux_distributions"])? {
            push_unique(&mut distributions, aux);
        }
        likelihoods.push(Hs3Likelihood {
            name,
            distributions,
            data,
        });
    }
    Ok(likelihoods)
}

fn parse_hs3_likelihoods_and_analyses(
    obj: &JsonMap<String, JsonValue>,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
    let likelihoods = parse_hs3_likelihoods(obj)?;
    if !obj.contains_key("analyses") {
        for (i, lh) in likelihoods.into_iter().enumerate() {
            let pdf = lh.pdf(graph);
            graph.model_configs.push(RooModelConfigDef {
                pdf,
                observables: lh.observables(graph),
                pois: Vec::new(),
                nuisances: Vec::new(),
                global_observables: Vec::new(),
                name: match i {
                    0 => default_model_name(i),
                    _ => lh.name,
                },
            });
        }
        return Ok(());
    }

    let mut seen_analyses: HashSet<String> = HashSet::new();
    for (i, item) in hs3_list(obj, "analyses")?.iter().enumerate() {
        let obj = hs3_object(item, format_args!("HS3 analyses[{i}]"))?;
        check_allowed_keys(
            obj,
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
        read_fit_ranges(obj, format_args!("HS3 analyses[{i}]"), graph)?;
        let name = opt_string(obj, "name")?.unwrap_or_else(|| default_model_name(i));
        if !seen_analyses.insert(name.clone()) {
            return Err(format!("HS3: duplicate analysis '{name}'"));
        }
        let entry = Section {
            kind: "HS3 analysis",
            name: &name,
            obj,
        };
        let likelihood = match opt_string(obj, "likelihood")? {
            Some(lh_name) => Some(
                likelihoods
                    .iter()
                    .find(|lh| lh.name == lh_name)
                    .ok_or_else(|| format!("{entry} references unknown likelihood '{lh_name}'"))?,
            ),
            None => None,
        };
        let pdf = opt_string(obj, "pdf")?.or_else(|| likelihood.and_then(|lh| lh.pdf(graph)));
        let pois = match entry.find(&["parameters_of_interest", "pois"]) {
            Some(v) => parse_string_list(v, format_args!("{entry}.pois"))?,
            None => Vec::new(),
        };
        let observables = entry
            .read(&["observables"], parse_string_list)?
            .or_else(|| likelihood.map(|lh| lh.observables(graph)))
            .unwrap_or_default();
        let nuisances = entry.strings(&["nuisances"])?;
        let global_observables = entry.strings(&["global_observables"])?;
        if let Some(lh) = likelihood.filter(|lh| !lh.data.is_empty()) {
            graph
                .named_sets
                .entry(format!("{name}_data"))
                .or_insert_with(|| lh.data.clone());
        }
        graph.model_configs.push(RooModelConfigDef {
            name,
            pdf,
            observables,
            pois,
            nuisances,
            global_observables,
        });
    }
    Ok(())
}

fn parse_hs3_param(
    val: &JsonValue,
    domains: &AxisDomains,
    ctx: fmt::Arguments<'_>,
) -> Result<RooVarDef, String> {
    let obj = hs3_object(val, ctx)?;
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
        ctx,
    )?;
    let name = req_nonempty_string(obj, "name", ctx)?;
    let title = opt_string(obj, "title")?.unwrap_or_default();
    let value = req_f64_field(obj, "value", format_args!("{ctx} ('{name}')"))?;
    let constant = match first_of(obj, &["const", "constant"]) {
        Some(v) => parse_bool(v, format_args!("{ctx} ('{name}').const"))?,
        None => false,
    };
    let error = match obj.get("error") {
        Some(v) => parse_finite_f64(v, format_args!("{ctx} ('{name}').error"))?,
        None => 0.0,
    };
    let domain = domains.get(&name);
    let domain_bounds = domain.map_or((UNBOUNDED_MIN, UNBOUNDED_MAX), |d| (d.min, d.max));
    let (min, max) = parse_hs3_bounds(obj, domain_bounds, format_args!("{ctx}."))?;
    let bins = parse_hs3_binning(obj, (min, max), ctx)?;
    Ok(RooVarDef {
        title,
        error,
        constant,
        bins: bins.or_else(|| domain?.bins.clone()),
        ..plain_variable(&name, value, min, max)
    })
}

// =============================================================================
// Schema-Driven HS3 Function & Distribution Parsing
// =============================================================================

fn parse_hs3_function(val: &JsonValue, graph: &mut RooWorkspaceGraph) -> Result<(), String> {
    let obj = hs3_object(val, format_args!("HS3 function entry"))?;
    let name = req_nonempty_string(obj, "name", format_args!("HS3 function"))?;
    if graph.functions.contains_key(&name) || graph.variables.contains_key(&name) {
        return Err(format!("HS3: duplicate function/variable '{name}'"));
    }
    let raw_type = req_nonempty_string(obj, "type", format_args!("HS3 function '{name}'"))?;
    let fkind = FuncKind::from_hs3_type(&raw_type)
        .ok_or_else(|| format!("HS3 function '{name}': unsupported function type '{raw_type}'"))?;
    read_function(fkind, Dialect::Hs3, name, obj, graph)
}

fn parse_hs3_distribution(
    val: &JsonValue,
    auto_register_discrete: bool,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
    let obj = hs3_object(val, format_args!("HS3 distribution entry"))?;
    let name = req_nonempty_string(obj, "name", format_args!("HS3 distribution"))?;
    if graph.pdfs.contains_key(&name) {
        return Err(format!("HS3: duplicate distribution '{name}'"));
    }
    let raw_type = req_nonempty_string(obj, "type", format_args!("HS3 distribution '{name}'"))?;
    let kind = match resolve_hs3_dist_kind(&raw_type) {
        Some(Hs3DistKind::Parametric(kind)) => kind,
        Some(Hs3DistKind::LogNormal) => PdfKind::Lognormal,
        Some(Hs3DistKind::HistFactory) => {
            return Err(format!(
                "HS3 distribution '{name}': 'histfactory_dist' belongs to the binned HistFactory HS3 dialect (use crate::hs3::import_model_from_hs3_json instead)"
            ));
        }
        None => {
            return Err(format!(
                "HS3 distribution '{name}': unsupported distribution type '{raw_type}'"
            ));
        }
    };
    read_pdf(kind, Dialect::Hs3, name, obj, auto_register_discrete, graph)
}

// =============================================================================
// HS3 Data Parsing (`unbinned`, `binned`, `point`)
// =============================================================================

fn parse_hs3_data(
    val: &JsonValue,
    base_dir: Option<&Path>,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
    let obj = hs3_object(val, format_args!("HS3 data entry"))?;
    let name = req_nonempty_string(obj, "name", format_args!("HS3 data"))?;
    let data_type =
        req_nonempty_string(obj, "type", format_args!("HS3 data '{name}'"))?.to_ascii_lowercase();
    match data_type.as_str() {
        "unbinned" => {
            let ds = parse_hs3_unbinned(&name, obj, base_dir, graph)?;
            graph.datasets.insert(name, ds);
        }
        "point" => {
            let ds = parse_hs3_point(&name, obj, graph)?;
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
            for (obs, edges) in dh.observables.iter().zip(&dh.bin_edges) {
                if graph.variables.contains_key(obs) || graph.categories.contains_key(obs) {
                    continue;
                }
                let lo = edges.first().copied().unwrap_or(0.0);
                let hi = edges.last().copied().unwrap_or(lo + 1.0);
                let var = RooVarDef {
                    bins: Some(RooBinning::Variable {
                        edges: edges.clone(),
                    }),
                    ..plain_variable(obs, 0.5 * (lo + hi), lo, hi)
                };
                graph.variables.insert(obs.clone(), var);
            }
            graph.data_hists.insert(name, dh);
        }
        other => {
            return Err(format!(
                "HS3 data '{name}': unsupported data type '{other}' (expected 'unbinned', 'binned', or 'point')"
            ));
        }
    }
    Ok(())
}

fn parse_hs3_unbinned(
    name: &str,
    obj: &JsonMap<String, JsonValue>,
    base_dir: Option<&Path>,
    graph: &mut RooWorkspaceGraph,
) -> Result<RooDataSetDef, String> {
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
    if graph.datasets.contains_key(name) {
        return Err(format!("HS3: duplicate dataset '{name}'"));
    }
    if let Some(file) = opt_string(obj, "root_file")? {
        return load_root_tree_dataset(name, &file, obj, base_dir);
    }
    for (key, delimiter) in TEXT_FILE_KEYS {
        if let Some(file) = opt_string(obj, key)? {
            return load_csv_dataset(name, &file, delimiter, obj, base_dir, graph);
        }
    }

    let entry = Section {
        kind: "HS3 data",
        name,
        obj,
    };
    let observables = match entry.read(&["axes"], parse_hs3_axis_names)? {
        Some(names) => names,
        None => entry.strings(&["observables"])?,
    };
    // Axes may introduce variables.
    let axes = obj.get("axes").and_then(JsonValue::as_array);
    for axis in axes.into_iter().flatten().filter_map(JsonValue::as_object) {
        let new_name = opt_string(axis, "name")?.filter(|n| !graph.variables.contains_key(n));
        if let Some(obs) = new_name {
            let unbounded = (UNBOUNDED_MIN, UNBOUNDED_MAX);
            let (min, max) = parse_hs3_bounds(axis, unbounded, format_args!("HS3 data axis "))?;
            let var = variable_at_center(&obs, min, max);
            graph.variables.insert(obs, var);
        }
    }

    let columns = if let Some(rows) = obj.get("entries") {
        parse_row_matrix(rows, observables.len(), format_args!("{entry}.entries"))?
    } else if let Some(columns) = obj.get("columns") {
        let by_name = columns
            .as_object()
            .ok_or_else(|| format!("{entry}.columns must be a map"))?;
        let mut columns = Vec::with_capacity(observables.len());
        for obs in &observables {
            let column = by_name
                .get(obs)
                .ok_or_else(|| format!("{entry}: missing column '{obs}'"))?;
            columns.push(parse_f64_list(
                column,
                format_args!("{entry}.columns.{obs}"),
            )?);
        }
        columns
    } else {
        vec![Vec::new(); observables.len()]
    };
    let cat_columns = parse_inline_cat_columns(
        entry.find(&["cat_columns", "category_columns"]),
        name,
        graph,
    )?;
    let weights = entry.read_non_null("weights", parse_f64_list)?;
    finalize_dataset(name.to_string(), observables, columns, cat_columns, weights)
}

/// One observation, for example of a constrained parameter. It also sets the observables.
fn parse_hs3_point(
    name: &str,
    obj: &JsonMap<String, JsonValue>,
    graph: &mut RooWorkspaceGraph,
) -> Result<RooDataSetDef, String> {
    let entry = Section {
        kind: "HS3 point data",
        name,
        obj,
    };
    entry.check_keys(&["name", "type", "axes", "observable", "value", "values"])?;
    if graph.datasets.contains_key(name) {
        return Err(format!("HS3: duplicate dataset '{name}'"));
    }
    let (observables, values) = if let Some(x) = entry.read(&["value"], parse_finite_f64)? {
        let obs = match entry.read(&["axes"], parse_hs3_axis_names)? {
            Some(names) => names.into_iter().next(),
            None => opt_string(obj, "observable")?,
        };
        (vec![obs.unwrap_or_else(|| name.to_string())], vec![x])
    } else if let Some(values) = entry.read(&["values"], parse_f64_list)? {
        let observables = entry
            .read(&["axes"], parse_hs3_axis_names)?
            .ok_or_else(|| format!("{entry} with 'values' requires 'axes'"))?;
        if observables.len() != values.len() {
            return Err(format!(
                "{entry}: axes length {} != values length {}",
                observables.len(),
                values.len()
            ));
        }
        (observables, values)
    } else {
        return Err(format!("{entry} missing 'value' (or 'values')"));
    };
    for (obs, &value) in observables.iter().zip(&values) {
        if let Some(var) = graph.variables.get_mut(obs) {
            var.value = value;
        } else {
            let var = RooVarDef {
                constant: true,
                ..plain_variable(obs, value, UNBOUNDED_MIN, UNBOUNDED_MAX)
            };
            graph.variables.insert(obs.clone(), var);
        }
    }
    let columns = values.into_iter().map(|v| vec![v]).collect();
    finalize_dataset(name.to_string(), observables, columns, Vec::new(), None)
}

pub(super) fn parse_hs3_binned_object(
    name: &str,
    obj: &JsonMap<String, JsonValue>,
) -> Result<RooDataHistDef, String> {
    let entry = Section {
        kind: "HS3 binned data",
        name,
        obj,
    };
    let axes = obj
        .get("axes")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("{entry} missing 'axes' array"))?;
    if axes.is_empty() {
        return Err(format!("{entry}: 'axes' cannot be empty"));
    }
    let mut observables = Vec::with_capacity(axes.len());
    let mut bin_edges = Vec::with_capacity(axes.len());
    let mut expected_bins: usize = 1;
    for (ai, item) in axes.iter().enumerate() {
        let ctx = format!("{entry}.axes[{ai}]");
        let axis = hs3_object(item, format_args!("{ctx}"))?;
        let obs = req_nonempty_string(axis, "name", format_args!("{ctx}"))?;
        let edges = if let Some(edges) = axis.get("edges") {
            parse_bin_edges(edges, format_args!("{ctx}.edges"))?
        } else if let Some(nbins) = axis.get("nbins") {
            let nbins = parse_usize(nbins, format_args!("{ctx}.nbins"))?;
            if nbins == 0 {
                return Err(format!("{ctx}: nbins must be >= 1"));
            }
            let lo = req_f64_field(axis, "min", format_args!("{ctx}"))?;
            let hi = req_f64_field(axis, "max", format_args!("{ctx}"))?;
            if lo >= hi {
                return Err(format!("{ctx}: min ({lo}) must be < max ({hi})"));
            }
            RooBinning::Uniform { nbins, lo, hi }.edges()
        } else {
            return Err(format!(
                "{ctx} ('{obs}') requires 'edges' or 'nbins'/'min'/'max'"
            ));
        };
        expected_bins = expected_bins
            .checked_mul(edges.len().saturating_sub(1))
            .ok_or_else(|| format!("{entry}: bin count overflow"))?;
        observables.push(obs);
        bin_edges.push(edges);
    }

    let weights = entry
        .read(&["contents", "weights", "counts"], parse_f64_list)?
        .ok_or_else(|| format!("{entry} missing 'contents'"))?;
    if weights.len() != expected_bins {
        return Err(format!(
            "{entry}: contents length {} != expected bin count {expected_bins}",
            weights.len()
        ));
    }
    let per_bin = |key: &str| -> Result<Option<Vec<f64>>, String> {
        let values = entry.read(&[key], parse_f64_list)?;
        if let Some(values) = values.as_ref().filter(|v| v.len() != weights.len()) {
            return Err(format!(
                "{entry}: {key} length {} != contents length {}",
                values.len(),
                weights.len()
            ));
        }
        Ok(values)
    };
    let sumw2 = if let Some(sumw2) = per_bin("sumw2")? {
        sumw2
    } else if let Some(errors) = per_bin("errors")? {
        errors.into_iter().map(|e| e * e).collect()
    } else {
        weights.clone()
    };

    Ok(RooDataHistDef {
        name: name.to_string(),
        observables,
        bin_edges,
        sum_entries: kahan_sum(&weights),
        weights,
        sumw2,
    })
}

// =============================================================================
// Exponential Negation Helper Canonicalization (`PAR-02`)
// =============================================================================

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
            if lambda.starts_with("__hs3_neg_") && !graph.variables.contains_key(lambda) {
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

    // A helper stays when anything but itself and the PDF it was written for refers to it.
    let mut use_counts: HashMap<&str, usize> = HashMap::new();
    let function_args = graph.functions.values().flat_map(func_args);
    let pdf_real_args = graph
        .pdfs
        .values()
        .flat_map(pdf_args)
        .filter(|arg| arg.kind != ArgKind::Pdf);
    let set_members = graph.named_sets.values().flatten().map(String::as_str);
    for name in function_args
        .chain(pdf_real_args)
        .map(|arg| arg.name)
        .chain(set_members)
    {
        *use_counts.entry(name).or_default() += 1;
    }
    candidates.retain(|(pname, helper, orig)| {
        let own_uses = usize::from(orig == helper)
            + graph.pdfs.get(pname).map_or(0, |pdef| {
                pdf_args(pdef)
                    .iter()
                    .filter(|arg| arg.name == helper)
                    .count()
            });
        use_counts.get(helper.as_str()) == Some(&own_uses)
    });

    for (pname, helper, orig) in candidates {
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
        let negated = unused_name(format!("__hs3_neg_{name}"), |name| {
            graph.variables.contains_key(name)
                || graph.functions.contains_key(name)
                || graph.formulas.contains_key(name)
                || graph.pdfs.contains_key(name)
                || negation_names.contains(name)
        });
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
