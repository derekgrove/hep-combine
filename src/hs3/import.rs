//! Import of binned HS3 `v0.2` documents.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::ops::Range;

use serde_json::Value;

use crate::error::{EngineError, EngineResult};
use crate::formula::Expr;
use crate::model::{
    CellStat, Formula, FormulaConstraint, Model, Morph, Template, YieldExpr, YieldScale,
};

use super::builder::{
    bin_param_name, morph_between, unit_gaussian, unnormalized_template, Bins, ModelBuilder,
    ParamNames,
};
use super::json::{
    as_index, by_name, check_len, find_field, first_field, items, owned_strings, parse_bound_pair,
    parse_bounds, parse_f64_vec, strings, NULL,
};
use super::snapshot::import_model_from_combine_snapshot;
use super::{
    classify_binned_dist_role, classify_hs3_dialect, fmt_portable_f64, hs3_normative_sha256,
    infer_expression_params, is_histfactory_dist, parse_template_mode, rewrite_named_to_positional,
    shift_histosys, visit_expr_idents, Hs3BinnedDistRole, Hs3Dialect, Hs3ModifierKind,
    HS3_DIST_BIFURCATED_GAUSSIAN, HS3_DIST_GAUSSIAN, HS3_DIST_GENERIC, HS3_DIST_HISTFACTORY,
    HS3_DIST_LOGNORMAL, HS3_DIST_POISSON, HS3_VERSION, NON_NEGATIVE, PORTABLE_UNIT_CONST_NAME,
};

/// The name of a channel. `unnamed` stands in for a missing name of its distribution.
fn channel_name<'a>(dist: &'a Value, unnamed: &'a str) -> &'a str {
    let name = dist["name"].as_str().unwrap_or(unnamed);
    dist["channel"]
        .as_str()
        .unwrap_or_else(|| name.strip_prefix("model_").unwrap_or(name))
}

/// The `histfactory_dist`s of the likelihood in the first analysis, or else of the first
/// likelihood, with their data. Without any likelihood, all distributions with data by the
/// name of the channel.
fn select_channels(root: &Value) -> Result<Vec<(&Value, &Value)>, String> {
    let distributions = items(&root["distributions"]);
    let dist_by_name = by_name(distributions);
    let data_by_name = by_name(items(&root["data"]));
    let likelihoods = items(&root["likelihoods"]);
    let selected = root["analyses"]
        .get(0)
        .and_then(|a| a["likelihood"].as_str());
    let likelihood = match selected {
        Some(name) => {
            let mut found = likelihoods.iter();
            Some(found.find(|l| l["name"].as_str() == Some(name)).ok_or_else(|| {
                format!("import_model_from_hs3_json: analysis references unknown likelihood '{name}'")
            })?)
        }
        None => likelihoods.first().filter(|l| l.is_object()),
    };

    let mut channels = Vec::new();
    if let Some(likelihood) = likelihood {
        let ctx = format!(
            "import_model_from_hs3_json: likelihood '{}'",
            likelihood["name"].as_str().unwrap_or("<unnamed>")
        );
        let data_names = items(&likelihood["data"]);
        for (i, name) in items(&likelihood["distributions"]).iter().enumerate() {
            let name = name
                .as_str()
                .ok_or_else(|| format!("{ctx} distributions[{i}] must be a string"))?;
            let &dist = dist_by_name
                .get(name)
                .ok_or_else(|| format!("{ctx} references missing distribution '{name}'"))?;
            if !is_histfactory_dist(dist) {
                continue;
            }
            let data_name = data_names.get(i).and_then(Value::as_str).ok_or_else(|| {
                format!("{ctx} missing data entry at index {i} for distribution '{name}'")
            })?;
            let &data = data_by_name.get(data_name).ok_or_else(|| {
                format!("{ctx} references missing dataset '{data_name}' for distribution '{name}'")
            })?;
            channels.push((dist, data));
        }
        for (i, name) in items(&likelihood["aux_distributions"]).iter().enumerate() {
            let name = name
                .as_str()
                .ok_or_else(|| format!("{ctx} aux_distributions[{i}] must be a string"))?;
            if !dist_by_name.contains_key(name) {
                return Err(format!(
                    "{ctx} references missing aux_distribution '{name}'"
                ));
            }
        }
    } else {
        for dist in distributions
            .iter()
            .filter(|dist| is_histfactory_dist(dist))
        {
            let channel = channel_name(dist, "");
            let &data = data_by_name
                .get(format!("data_{channel}").as_str())
                .or_else(|| data_by_name.get(channel))
                .ok_or_else(|| {
                    format!(
                        "import_model_from_hs3_json: missing observed dataset for histfactory_dist '{}' (channel '{channel}')",
                        dist["name"].as_str().unwrap_or("")
                    )
                })?;
            channels.push((dist, data));
        }
    }
    if !channels.is_empty() {
        return Ok(channels);
    }

    let mut message =
        "import_model_from_hs3_json: no 'histfactory_dist' channel distributions found".to_string();
    if classify_hs3_dialect(root) == Hs3Dialect::ParametricWorkspace {
        let found_types: Vec<&str> = distributions
            .iter()
            .filter_map(|dist| dist["type"].as_str())
            .collect();
        message += &format!(
            " (detected parametric HS3 workspace distributions: [{}]; use crate::workspace::parse_hs3_json instead)",
            found_types.join(", ")
        );
    }
    Err(message)
}

/// The bins of all channels, and those of each. `meta` is the metadata of the legacy profile.
fn read_hs3_bins(
    channels: &[(&Value, &Value)],
    meta: &Value,
) -> Result<(Bins, Vec<Range<usize>>), String> {
    let mut meta_of: HashMap<&str, Vec<&Value>> = HashMap::new();
    for entry in items(&meta["bin_meta"]) {
        if let Some(channel) = entry["channel"].as_str() {
            meta_of.entry(channel).or_default().push(entry);
        }
    }
    let mut bins = Bins::default();
    let mut bins_of_channel = Vec::with_capacity(channels.len());
    for (dist, data) in channels {
        let channel = channel_name(dist, "ch");
        let contents = data.get("contents").ok_or_else(|| {
            format!(
                "import_model_from_hs3_json: channel '{channel}' is missing observed binned data 'contents'"
            )
        })?;
        let n_obs = parse_f64_vec(contents, format_args!("data[{channel}].contents"))?;
        if n_obs.is_empty() {
            return Err(format!(
                "import_model_from_hs3_json: channel '{channel}' has 0 bins"
            ));
        }
        let channel_bins = bins.add_channel(channel, &n_obs);
        let entries = meta_of.get(channel).into_iter().flatten();
        for (bin, entry) in channel_bins.clone().zip(entries) {
            if let Some(name) = entry["bin"].as_str() {
                bins.names[bin] = name.to_string();
            }
            if let Some(name) = entry["bb_name"].as_str() {
                bins.bb_names[bin] = name.to_string();
            }
            bins.read_meta(bin, entry);
            let bounds = &entry["bb_bounds"];
            if bounds.is_array() {
                let ctx = format_args!(
                    "import_model_from_hs3_json: bin '{}'.bb_bounds",
                    bins.names[bin]
                );
                bins.bb_bounds[bin] = Some(parse_bound_pair(bounds, ctx)?);
            }
        }
        bins_of_channel.push(channel_bins);
    }
    Ok((bins, bins_of_channel))
}

struct Hs3Sample<'a> {
    process: &'a str,
    /// The bins of its channel in the model.
    bins: Range<usize>,
    contents: Vec<f64>,
    errors: Vec<f64>,
    modifiers: Vec<Cow<'a, Value>>,
    /// Whether the model has a cell for the sample in each bin.
    present: Vec<bool>,
    // Metadata of the legacy profile
    raw_rates: Option<Vec<f64>>,
    rel_err: Option<Vec<f64>>,
    is_signal: Option<Vec<bool>>,
    template: &'a Value,
}

fn read_hs3_samples<'a>(
    dist: &'a Value,
    bins: &Range<usize>,
) -> Result<Vec<Hs3Sample<'a>>, String> {
    let samples = dist["samples"].as_array().ok_or_else(|| {
        format!(
            "import_model_from_hs3_json: channel '{}' missing 'samples' array",
            channel_name(dist, "ch")
        )
    })?;
    samples.iter().map(|s| read_hs3_sample(s, bins)).collect()
}

fn read_hs3_sample<'a>(sample: &'a Value, bins: &Range<usize>) -> Result<Hs3Sample<'a>, String> {
    let nb = bins.len();
    let process = sample["name"]
        .as_str()
        .ok_or("import_model_from_hs3_json: sample missing 'name'")?;
    let missing = |what| format!("import_model_from_hs3_json: sample '{process}' missing '{what}'");
    let data = sample.get("data").ok_or_else(|| missing("data"))?;
    let contents = data
        .get("contents")
        .ok_or_else(|| missing("data.contents"))?;
    let contents = parse_f64_vec(contents, format_args!("sample[{process}].contents"))?;
    if contents.len() != nb {
        return Err(format!(
            "import_model_from_hs3_json: sample '{process}' has {} bins, expected {nb}",
            contents.len()
        ));
    }
    let errors = match data.get("errors") {
        Some(errors) => parse_f64_vec(errors, format_args!("sample[{process}].errors"))?,
        None => vec![0.0; nb],
    };
    let ctx = format_args!("import_model_from_hs3_json: sample '{process}': data.errors");
    check_len(errors.len(), nb, ctx)?;

    let meta = &sample["combine_sample"];
    let numbers = |key: &str| parse_f64_vec(&meta[key], format_args!("combine_sample.{key}")).ok();
    let flags = |key: &str, default: bool| -> Option<Vec<bool>> {
        let flags = meta[key].as_array()?.iter();
        Some(flags.map(|v| v.as_bool().unwrap_or(default)).collect())
    };
    let present = flags("present", true).filter(|present| present.len() == nb);
    Ok(Hs3Sample {
        process,
        bins: bins.clone(),
        contents,
        errors,
        modifiers: items(&sample["modifiers"])
            .iter()
            .map(Cow::Borrowed)
            .collect(),
        present: present.unwrap_or_else(|| vec![true; nb]),
        raw_rates: numbers("raw_rates"),
        rel_err: numbers("rel_err"),
        is_signal: flags("is_signal", false),
        template: &meta["template"],
    })
}

fn is_histosys(modifier: &Value) -> bool {
    modifier["type"].as_str() == Some("histosys")
}

/// Merge zero-nominal `{base}__shape` twin samples of a channel back into `{base}`, so that
/// `Template` morphing preserves exact negative deltas without hitting `Template`'s 1e-9 positive
/// floor on zero-nominal standalone templates.
fn merge_shape_twins(mut samples: Vec<Hs3Sample<'_>>) -> Vec<Hs3Sample<'_>> {
    let has_histosys = |s: &Hs3Sample<'_>| s.modifiers.iter().any(|m| is_histosys(m));
    let mut is_merged = vec![false; samples.len()];
    for twin in 0..samples.len() {
        let Some(base_name) = samples[twin].process.strip_suffix("__shape") else {
            continue;
        };
        let mut nominal = samples[twin].contents.iter().chain(&samples[twin].errors);
        if !nominal.all(|&v| v == 0.0) || !has_histosys(&samples[twin]) {
            continue;
        }
        let Some(base) = samples
            .iter()
            .position(|s| s.process == base_name && !has_histosys(s))
        else {
            continue;
        };
        let mut shifted = samples[twin].modifiers.clone();
        shifted.retain(|m| is_histosys(m));
        for modifier in &mut shifted {
            shift_histosys(modifier.to_mut(), &samples[base].contents, 1.0);
        }
        samples[base].modifiers.extend(shifted);
        is_merged[twin] = true;
    }
    let mut is_merged = is_merged.into_iter();
    samples.retain(|_| is_merged.next() == Some(false));
    samples
}

fn read_hs3_domains(domains: &[Value]) -> Result<HashMap<&str, (f64, f64)>, String> {
    let mut bounds = HashMap::new();
    for axis in domains.iter().flat_map(|domain| items(&domain["axes"])) {
        if let Some(name) = axis["name"].as_str() {
            let ctx = format_args!("import_model_from_hs3_json: domain axis '{name}'");
            let (min, max) = (axis.get("min"), axis.get("max"));
            bounds.insert(name, parse_bounds(min, max, [".min", ".max"], ctx)?);
        }
    }
    Ok(bounds)
}

/// The values that a document gives for its parameters and global observables.
#[derive(Default)]
struct Hs3Values<'a> {
    /// Parameters of the default point, in its order.
    params: Vec<&'a str>,
    initial: HashMap<&'a str, f64>,
    const_names: HashSet<&'a str>,
    /// Global observables, by the name of their parameter.
    gobs: HashMap<&'a str, f64>,
    gobs_bounds: HashMap<&'a str, (f64, f64)>,
    gobs_names: HashSet<&'a str>,
    /// All of the above by their own names.
    any: HashMap<&'a str, f64>,
}

impl<'a> Hs3Values<'a> {
    fn read(root: &'a Value) -> Result<Self, String> {
        let init_point = root["analyses"].get(0).and_then(|a| a["init"].as_str());
        let mut values = Self::default();
        for point in items(&root["parameter_points"]) {
            let point_name = point["name"].as_str().unwrap_or("");
            let entries = items(&point["parameters"]);
            if point_name == "default_values" || Some(point_name) == init_point {
                entries.iter().for_each(|entry| values.read_param(entry));
            } else if point_name == "global_observables" {
                for entry in entries {
                    values.read_gobs(entry)?;
                }
            }
        }
        for data in items(&root["data"]) {
            if data["type"].as_str() != Some("point") {
                continue;
            }
            if let (Some(name), Some(value)) = (data["name"].as_str(), data["value"].as_f64()) {
                values.any.entry(name).or_insert(value);
                if let Some(param) = name.strip_suffix("_obs") {
                    values.gobs.entry(param).or_insert(value);
                }
            }
        }
        Ok(values)
    }

    fn read_param(&mut self, entry: &'a Value) {
        let Some(name) = entry["name"].as_str() else {
            return;
        };
        self.params.push(name);
        if let Some(value) = entry["value"].as_f64() {
            self.initial.insert(name, value);
            self.any.insert(name, value);
        }
        if entry["const"].as_bool() == Some(true) {
            self.const_names.insert(name);
        }
    }

    fn read_gobs(&mut self, entry: &'a Value) -> Result<(), String> {
        let name = entry["name"].as_str();
        let value = entry["value"].as_f64();
        self.gobs_names.extend(name);
        self.any.extend(name.zip(value));
        let param = entry["parameter"]
            .as_str()
            .or_else(|| name?.strip_suffix("_obs"));
        let Some(param) = param else {
            return Ok(());
        };
        if let Some(value) = value {
            self.gobs.insert(param, value);
        }
        if let Some(bounds) = entry["bounds"].as_array() {
            let labels = [".bounds[0]", ".bounds[1]"];
            let ctx = format_args!("import_model_from_hs3_json: global_observables '{param}'");
            let bounds = parse_bounds(bounds.first(), bounds.get(1), labels, ctx)?;
            self.gobs_bounds.insert(param, bounds);
        }
        Ok(())
    }

    /// A number, given directly or by the name of a parameter or observable.
    fn number(&self, value: &Value) -> Option<f64> {
        match value {
            Value::String(name) => self.any.get(name.as_str()).copied(),
            _ => value.as_f64(),
        }
    }
}

/// The parameters of interest: the requested one, or those of the first analysis. Without any
/// analysis, the first parameter that is a `normfactor` (and not a function or the unit constant).
fn hs3_pois(
    root: &Value,
    poi_override: Option<&str>,
    samples: &[Hs3Sample<'_>],
    functions: &HashMap<&str, &Value>,
) -> Vec<String> {
    if let Some(poi) = poi_override {
        return vec![poi.to_string()];
    }
    if let Some(analysis) = root["analyses"].get(0) {
        return owned_strings(&analysis["parameters_of_interest"]);
    }
    let first_factor = samples
        .iter()
        .flat_map(|sample| &sample.modifiers)
        .filter(|m| m["type"].as_str() == Some("normfactor"))
        .map(|m| modifier_param(m))
        .find(|&name| {
            !name.is_empty() && name != PORTABLE_UNIT_CONST_NAME && !functions.contains_key(name)
        });
    first_factor.map(str::to_string).into_iter().collect()
}

/// The parameter or function that a modifier applies.
fn modifier_param(modifier: &Value) -> &str {
    let name = modifier["parameter"].as_str();
    name.or_else(|| modifier["name"].as_str()).unwrap_or("")
}

/// The bins in which a `shapesys` with uncertainties acts, with their effective MC event counts.
fn shapesys_effective_counts(
    modifier: &Value,
    contents: &[f64],
) -> Result<Vec<(usize, f64)>, String> {
    let vals = &modifier["data"]["vals"];
    if vals.is_null() {
        return Ok(Vec::new());
    }
    let name = modifier_param(modifier);
    let ctx = format_args!("import_model_from_hs3_json: shapesys '{name}': data.vals");
    let vals = parse_f64_vec(vals, ctx)?;
    check_len(vals.len(), contents.len(), ctx)?;
    let bins = contents.iter().zip(&vals).enumerate();
    Ok(bins
        .filter(|(_, (&content, &val))| val > 0.0 && content > 0.0)
        .map(|(loc, (&content, &val))| (loc, (content / val).powi(2)))
        .collect())
}

/// Pass each name in an HS3 `functions` entry that can be a parameter to `visit`, so that
/// parameters used only inside functions are found even without a `"parameters"` array.
fn visit_function_names(function: &Value, mut visit: impl FnMut(&str)) {
    const LISTS: [&str; 11] = [
        "factors",
        "summands",
        "terms",
        "args",
        "vars",
        "high",
        "low",
        "thetaList",
        "asymmThetaList",
        "otherFactorList",
        "other_factors",
    ];
    const SCALARS: [&str; 6] = [
        "nom",
        "kappaLow",
        "kappaHigh",
        "kappa_low",
        "kappa_high",
        "theta",
    ];
    strings(&function["parameters"]).for_each(&mut visit);
    if let Some(expression) = first_field(function, &["expression", "formula"]).as_str() {
        let _ = visit_expr_idents(expression, |ident, is_call, _| {
            if !is_call {
                visit(ident);
            }
        });
    }
    for list in LISTS {
        strings(&function[list]).for_each(&mut visit);
    }
    for list in ["sym_log_kappas", "asym_log_kappas"] {
        let entries = items(&function[list]).iter();
        entries
            .filter_map(|entry| entry.get(0)?.as_str())
            .for_each(&mut visit);
    }
    let scalars = SCALARS.iter().filter_map(|&key| function[key].as_str());
    scalars.for_each(visit);
}

/// Find the parameters of a model, and which lnN nuisances have a flat prior.
#[deny(clippy::wildcard_enum_match_arm)]
fn discover_hs3_params(
    root: &Value,
    meta: &Value,
    samples: &[Hs3Sample<'_>],
    functions: &HashMap<&str, &Value>,
    pois: &[String],
    values: &Hs3Values<'_>,
) -> Result<(ParamNames, HashSet<String>), String> {
    let mut params = ParamNames::default();
    strings(&meta["lnn_names"]).for_each(|name| params.lnn.push(name));
    strings(&meta["rp_names"]).for_each(|name| params.rate_params.push(name));
    for name in strings(&meta["param_names"]) {
        if !params.contains(name) {
            params.others.push(name);
        }
    }

    let is_poi = |name: &str| pois.iter().any(|poi| poi == name);
    let mut flat_lnn: HashSet<String> = HashSet::new();
    let mut staterror_gammas: HashSet<&str> = HashSet::new();
    for sample in samples {
        for m in &sample.modifiers {
            let name = modifier_param(m);
            let is_new = !name.is_empty() && !params.contains(name);
            let has_cell_stat = m.get("combine_cell_stat").is_some();
            match Hs3ModifierKind::parse(m["type"].as_str().unwrap_or(""), name, sample.process)? {
                Hs3ModifierKind::NormSys | Hs3ModifierKind::HistoSys => {
                    if !name.is_empty() {
                        params.lnn.add(name);
                    }
                    if m["constraint"].as_str() == Some("Uniform") {
                        flat_lnn.insert(name.to_string());
                    }
                }
                Hs3ModifierKind::NormFactor => {
                    let role = m["combine_role"].as_str().unwrap_or("");
                    let is_function = matches!(role, "formula" | "yield_scale_expr")
                        || functions.contains_key(name);
                    if is_new && !is_function && name != PORTABLE_UNIT_CONST_NAME {
                        if role == "yield_scale_param" || is_poi(name) {
                            params.others.push(name);
                        } else {
                            params.rate_params.push(name);
                        }
                    }
                }
                Hs3ModifierKind::ShapeFactor if m["parameters"].is_array() => {
                    for name in strings(&m["parameters"]) {
                        let is_unit = name.is_empty() || name == PORTABLE_UNIT_CONST_NAME;
                        if is_unit || functions.contains_key(name) || params.contains(name) {
                            continue;
                        }
                        if is_poi(name) {
                            params.others.push(name);
                        } else {
                            params.rate_params.push(name);
                        }
                    }
                }
                Hs3ModifierKind::ShapeFactor => {
                    for loc in 0..sample.contents.len() {
                        let name = bin_param_name(name, loc);
                        if !params.contains(&name) {
                            params.rate_params.push(&name);
                        }
                    }
                }
                Hs3ModifierKind::ShapeSys if m.get("combine_gmn").is_some() => {
                    if !name.is_empty() && !params.lnn.contains(name) {
                        params.rate_params.add(name);
                    }
                }
                Hs3ModifierKind::ShapeSys if has_cell_stat => {
                    if is_new {
                        params.others.push(name);
                    }
                }
                Hs3ModifierKind::ShapeSys => {
                    for (loc, _) in shapesys_effective_counts(m, &sample.contents)? {
                        let name = bin_param_name(name, loc);
                        if !params.contains(&name) {
                            params.others.push(&name);
                        }
                    }
                }
                Hs3ModifierKind::Lumi => {
                    if is_new {
                        params.rate_params.push(name);
                    }
                }
                Hs3ModifierKind::StatError => {
                    if has_cell_stat && is_new {
                        params.others.push(name);
                    } else {
                        staterror_gammas.extend(strings(&m["parameters"]));
                    }
                }
            }
        }
    }

    for poi in pois {
        if !params.contains(poi) {
            params.others.push(poi);
        }
    }
    for function in items(&root["functions"]) {
        visit_function_names(function, |name| {
            let is_other = name.is_empty()
                || matches!(name, "pi" | "e" | "inf" | "nan" | PORTABLE_UNIT_CONST_NAME)
                || functions.contains_key(name)
                || staterror_gammas.contains(name);
            if !is_other && !params.contains(name) {
                params.others.push(name);
            }
        });
    }

    let observables = hs3_aux_observables(root, functions, &params, values);
    for &name in &values.params {
        let is_unit_const = name == PORTABLE_UNIT_CONST_NAME && values.const_names.contains(name);
        let is_other =
            is_unit_const || observables.contains(name) || staterror_gammas.contains(name);
        if !is_other && !params.contains(name) {
            params.others.push(name);
        }
    }
    Ok((params, flat_lnn))
}

/// The observables of the ROOT/HS3 auxiliary distributions, which `parameter_points` declares like
/// parameters, so that they are NOT imported as phantom model parameters (`PHYS-02`).
#[deny(clippy::wildcard_enum_match_arm)]
fn hs3_aux_observables(
    root: &Value,
    functions: &HashMap<&str, &Value>,
    params: &ParamNames,
    values: &Hs3Values<'_>,
) -> HashSet<String> {
    let mut observables: HashSet<String> = HashSet::new();
    let mut add = |name: &str| {
        if !params.contains(name) {
            observables.insert(name.to_string());
        }
    };
    values.gobs_names.iter().for_each(|name| add(name));
    let is_named_as_observable = |name: &str| {
        name.ends_with("_obs")
            || name.starts_with("nom_")
            || name.starts_with("nominal")
            || values.gobs_names.contains(name)
    };
    for dist in items(&root["distributions"]) {
        match classify_binned_dist_role(dist["type"].as_str().unwrap_or("")) {
            Hs3BinnedDistRole::GaussianConstraint
            | Hs3BinnedDistRole::BifurGaussConstraint
            | Hs3BinnedDistRole::PoissonConstraint
            | Hs3BinnedDistRole::LogNormalConstraint => {
                let mean = first_field(dist, &["mean", "mu", "m0"]).as_str();
                let (Some(x), Some(mean)) = (dist["x"].as_str(), mean) else {
                    continue;
                };
                if functions.contains_key(x) || functions.contains_key(mean) {
                    continue;
                }
                // Prefer the non-parameter name, then the constant, then the observable-like name.
                let is_mean = [
                    (params.contains(x), params.contains(mean)),
                    (
                        values.const_names.contains(mean),
                        values.const_names.contains(x),
                    ),
                    (is_named_as_observable(mean), is_named_as_observable(x)),
                ]
                .into_iter()
                .find(|(for_mean, for_x)| for_mean != for_x)
                .is_some_and(|(for_mean, _)| for_mean);
                add(if is_mean { mean } else { x });
            }
            Hs3BinnedDistRole::GenericConstraint => {
                let expression = dist["expression"].as_str().unwrap_or("");
                if let Some((_, observable, _, _)) = parse_bifur_generic_dist_expr(expression) {
                    add(&observable);
                }
            }
            Hs3BinnedDistRole::HistFactoryChannel | Hs3BinnedDistRole::Unsupported => {}
        }
    }
    observables
}

// ============================================================================
// HS3 v0.2 Import: Constraints, Functions and Modifiers
// ============================================================================

/// Parse our portable branch-free bifurcated Gaussian `generic_dist` expression back into
/// `(param_name, obs_name, sigma_down, sigma_up)`.
fn parse_bifur_generic_dist_expr(expr_raw: &str) -> Option<(String, String, f64, f64)> {
    let s = expr_raw.trim();
    let rest = s.strip_prefix("exp(-0.5*(pow(0.5*((")?;
    let (lhs_diff, rest) = rest.split_once(")+abs(")?;
    let (p_name, gobs_name) = lhs_diff.split_once(" - ")?;
    let expected_abs = format!("{p_name} - {gobs_name}))/");
    let rest = rest.strip_prefix(&expected_abs)?;
    let (su_str, rest) = rest.split_once(", 2)+pow(0.5*((")?;
    let expected_rev = format!("{gobs_name} - {p_name})+abs({gobs_name} - {p_name}))/");
    let rest = rest.strip_prefix(&expected_rev)?;
    let sd_str = rest.strip_suffix(", 2)))")?;
    let parse_f = |tok: &str| -> Option<f64> {
        let trimmed = tok.trim().trim_start_matches('(').trim_end_matches(')');
        let v: f64 = trimmed.parse().ok()?;
        (v.is_finite() && v > 0.0).then_some(v)
    };
    let su = parse_f(su_str)?;
    let sd = parse_f(sd_str)?;
    Some((
        p_name.trim().to_string(),
        gobs_name.trim().to_string(),
        sd,
        su,
    ))
}

/// Compile an expression of named parameters, either the given ones or those that it contains.
///
/// Errors start with `ctx` for a syntax error and with `unknown_ctx` for an unknown parameter.
fn compile_hs3_expr(
    expression: &str,
    params: Option<Vec<String>>,
    param_index: &HashMap<String, usize>,
    ctx: fmt::Arguments<'_>,
    unknown_ctx: fmt::Arguments<'_>,
) -> Result<(Expr, Vec<usize>), String> {
    let params = params.unwrap_or_else(|| infer_expression_params(expression, param_index));
    let positional = rewrite_named_to_positional(expression, &params);
    let expr = crate::formula::parse(&positional).map_err(|e| format!("{ctx}: {e}"))?;
    let index_of = |name: &String| {
        let index = param_index.get(name).copied();
        index.ok_or_else(|| format!("{unknown_ctx} unknown param '{name}'"))
    };
    let args = params
        .iter()
        .map(index_of)
        .collect::<Result<Vec<usize>, _>>()?;
    let checked = expr.check().and_then(|()| expr.check_args(args.len()));
    checked.map_err(|e| format!("{ctx}: {e}"))?;
    Ok((expr, args))
}

/// The explicit `"parameters"` of a function.
fn function_params(function: &Value) -> Option<Vec<String>> {
    let params = &function["parameters"];
    params.is_array().then(|| owned_strings(params))
}

/// Builds a model from the nodes of an HS3 document.
struct Hs3Importer<'a> {
    values: Hs3Values<'a>,
    functions: HashMap<&'a str, &'a Value>,
    pois: Vec<String>,
    model: ModelBuilder,
    /// Indices of the formula rateParams and yield expressions that each function became.
    formulas_of: HashMap<&'a str, Vec<usize>>,
    yield_expr_of: HashMap<&'a str, usize>,
}

impl<'a> Hs3Importer<'a> {
    /// Set the initial values, bounds and global observables of all parameters.
    fn set_params(&mut self, bounds: &HashMap<&str, (f64, f64)>, flat_lnn: &HashSet<String>) {
        let n_lnn = self.model.structure.n_lnn;
        let overlay = &mut self.model.overlay;
        for (k, name) in overlay.names.iter().enumerate() {
            let is_lnn = k < n_lnn;
            let default_value = if is_lnn { 0.0 } else { 1.0 };
            let name = name.as_str();
            overlay.initial[k] = self
                .values
                .initial
                .get(name)
                .copied()
                .unwrap_or(default_value);
            if let Some(&bounds) = bounds.get(name) {
                overlay.bounds[k] = bounds;
            } else if is_lnn && flat_lnn.contains(name) {
                overlay.bounds[k] = (-1.0, 1.0);
            } else if self.pois.iter().any(|poi| poi == name) {
                overlay.bounds[k] = NON_NEGATIVE;
            }
            if let Some(&value) = self.values.gobs.get(name) {
                overlay.gobs[k] = value;
            }
            if let Some(&bounds) = self.values.gobs_bounds.get(name) {
                overlay.gobs_bounds[k] = bounds;
            }
            if self.values.const_names.contains(name) {
                overlay.constant.push(k);
            }
        }
    }

    fn add_constraints(
        &mut self,
        distributions: &[Value],
        meta: &Value,
        flat_lnn: &HashSet<String>,
    ) -> Result<(), String> {
        for name in strings(&meta["ignored_constraints"]) {
            if let Some(k) = self.model.param(name) {
                self.model.ignore_constraint(k);
            }
        }
        for dist in distributions {
            self.add_constraint(dist)?;
        }
        // Track constraints per parameter (`PHYS-02`): keep the default N(0,1) constraint for EVERY
        // non-flat normsys/histosys modifier not already covered by an explicit auxiliary distribution.
        let ModelBuilder {
            structure, overlay, ..
        } = &mut self.model;
        for (k, name) in structure.lnn_names.iter().enumerate() {
            if !flat_lnn.contains(name)
                && !overlay.constraints.iter().any(|c| c.index == k)
                && !overlay.poisson.contains(&k)
            {
                overlay.constraints.push(unit_gaussian(k));
            }
        }
        Ok(())
    }

    #[deny(clippy::wildcard_enum_match_arm)]
    fn add_constraint(&mut self, dist: &Value) -> Result<(), String> {
        let raw_type = dist["type"].as_str().unwrap_or("");
        let name = dist["name"].as_str().unwrap_or("<unnamed>");
        let no_param = |raw_type: &str, fields: &str| {
            format!(
                "import_model_from_hs3_json: auxiliary distribution '{name}' ({raw_type}) does not reference a known model parameter in {fields}"
            )
        };
        let role = classify_binned_dist_role(raw_type);
        match role {
            Hs3BinnedDistRole::HistFactoryChannel => {}
            Hs3BinnedDistRole::GaussianConstraint | Hs3BinnedDistRole::BifurGaussConstraint => {
                if let Some(function) = self.function_in(dist) {
                    return self.add_formula_constraint(dist, function);
                }
                let (param, observed) = self
                    .constrained_param(dist)
                    .ok_or_else(|| no_param(raw_type, "'x' or 'mean'"))?;
                let sigma =
                    |keys: &[&str]| self.values.number(first_field(dist, keys)).unwrap_or(1.0);
                let sigmas = if role == Hs3BinnedDistRole::BifurGaussConstraint {
                    (
                        sigma(&["sigma_down", "sigma_l", "sigma_L", "sigmaL"]),
                        sigma(&["sigma_up", "sigma_r", "sigma_R", "sigmaR"]),
                    )
                } else {
                    (sigma(&["sigma"]), sigma(&["sigma"]))
                };
                let is_valid = |sigma: f64| sigma.is_finite() && sigma > 0.0;
                if !(is_valid(sigmas.0) && is_valid(sigmas.1)) {
                    return Err(format!(
                        "import_model_from_hs3_json: constraint '{name}' has non-positive sigma ({}, {})",
                        sigmas.0, sigmas.1
                    ));
                }
                let is_lnn = param < self.model.structure.n_lnn;
                let default_mean = if is_lnn {
                    0.0
                } else {
                    self.model.overlay.initial[param]
                };
                let mean = dist["nominal_mean"].as_f64().or(observed);
                self.add_gaussian(param, mean, observed, default_mean, sigmas);
                self.read_ignored(dist, param);
            }
            Hs3BinnedDistRole::PoissonConstraint => {
                let (param, observed) = self
                    .constrained_param(dist)
                    .ok_or_else(|| no_param(HS3_DIST_POISSON, "'x' or 'mean'"))?;
                self.model.add_poisson_constraint(param);
                if let Some(observed) = observed {
                    self.set_default_gobs(param, observed);
                }
                self.read_ignored(dist, param);
            }
            Hs3BinnedDistRole::LogNormalConstraint => {
                let has_param = self.add_lognormal_constraint(name, dist)?;
                if !has_param {
                    return Err(no_param(raw_type, "'x' or 'mu'/'m0'"));
                }
            }
            Hs3BinnedDistRole::GenericConstraint => {
                let expression = dist["expression"].as_str().ok_or_else(|| {
                    format!(
                        "import_model_from_hs3_json: generic_dist auxiliary distribution '{name}' missing 'expression'"
                    )
                })?;
                let (param, observable, sigma_down, sigma_up) =
                    parse_bifur_generic_dist_expr(expression).ok_or_else(|| {
                        format!(
                            "import_model_from_hs3_json: unsupported generic_dist auxiliary distribution '{name}' (only bifurcated-Gaussian generic_dist constraints are supported in binned HistFactory models)"
                        )
                    })?;
                let k = self.model.param(&param).ok_or_else(|| {
                    format!(
                        "import_model_from_hs3_json: generic_dist '{name}' references unknown parameter '{param}'"
                    )
                })?;
                let observed = self.observed_value(&observable, &param);
                let default_mean = self.model.overlay.initial[k];
                let sigmas = (sigma_down, sigma_up);
                self.add_gaussian(k, observed, observed, default_mean, sigmas);
            }
            Hs3BinnedDistRole::Unsupported => {
                return Err(format!(
                    "import_model_from_hs3_json: unsupported auxiliary distribution '{name}' of type '{raw_type}' \
                     (supported: {HS3_DIST_HISTFACTORY}, {HS3_DIST_GAUSSIAN}, {HS3_DIST_BIFURCATED_GAUSSIAN}, {HS3_DIST_POISSON}, {HS3_DIST_LOGNORMAL}, {HS3_DIST_GENERIC})"
                ));
            }
        }
        Ok(())
    }

    /// The function that is the mean, or else the variable, of a Gaussian.
    fn function_in(&self, dist: &Value) -> Option<(&'a str, &'a Value)> {
        [first_field(dist, &["mean", "mu"]), &dist["x"]]
            .into_iter()
            .filter_map(Value::as_str)
            .find_map(|name| self.functions.get_key_value(name))
            .map(|(&name, &function)| (name, function))
    }

    fn add_formula_constraint(
        &mut self,
        dist: &Value,
        (function_name, function): (&str, &Value),
    ) -> Result<(), String> {
        let expression = first_field(function, &["expression", "formula"]).as_str();
        let expression = expression.ok_or_else(|| {
            format!(
                "import_model_from_hs3_json: formula constraint function '{function_name}' missing 'expression'"
            )
        })?;
        let (expr, args) = compile_hs3_expr(
            expression,
            function_params(function),
            &self.model.param_index,
            format_args!("import_model_from_hs3_json: formula constraint '{function_name}'"),
            format_args!("import_model_from_hs3_json: formula constraint"),
        )?;
        let name = dist["combine_formula_constraint_name"]
            .as_str()
            .or_else(|| dist["name"].as_str())
            .unwrap_or(function_name);
        let constraint = FormulaConstraint {
            name: name.to_string(),
            expr,
            args,
            sigma: dist["sigma"].as_f64().unwrap_or(1.0),
        };
        self.model.structure.formula_constraints.push(constraint);
        Ok(())
    }

    /// The parameter that a distribution of `x` and `mean` constrains, and its observed value if
    /// the document has one.
    fn constrained_param(&self, dist: &Value) -> Option<(usize, Option<f64>)> {
        let param = |name: &str| self.model.param(name);
        let is_const = |name: &str| self.values.const_names.contains(name);
        match (&dist["x"], first_field(dist, &["mean", "mu"])) {
            (Value::String(x), Value::String(mean)) => {
                let (name, k, observable) = match (param(x), param(mean)) {
                    (Some(k), None) => (x, k, mean),
                    (Some(k), Some(_)) if is_const(mean) && !is_const(x) => (x, k, mean),
                    (_, Some(k)) => (mean, k, x),
                    (None, None) => return None,
                };
                Some((k, self.observed_value(observable, name)))
            }
            (Value::String(name), Value::Number(value))
            | (Value::Number(value), Value::String(name)) => Some((param(name)?, value.as_f64())),
            _ => None,
        }
    }

    fn observed_value(&self, observable: &str, param: &str) -> Option<f64> {
        let by_name = self.values.any.get(observable);
        by_name.or_else(|| self.values.gobs.get(param)).copied()
    }

    /// Set the global observable of a parameter, unless the document gives its value.
    fn set_default_gobs(&mut self, param: usize, value: f64) {
        let overlay = &mut self.model.overlay;
        if !self.values.gobs.contains_key(overlay.names[param].as_str()) {
            overlay.gobs[param] = value;
        }
    }

    /// Constrain a parameter to `mean`, or else to its global observable, or else to
    /// `default_mean`.
    fn add_gaussian(
        &mut self,
        param: usize,
        mean: Option<f64>,
        observed: Option<f64>,
        default_mean: f64,
        sigmas: (f64, f64),
    ) {
        self.set_default_gobs(param, default_mean);
        let mean = mean.unwrap_or(self.model.overlay.gobs[param]);
        self.set_default_gobs(param, observed.unwrap_or(mean));
        self.model.set_constraint(param, mean, sigmas);
    }

    fn read_ignored(&mut self, dist: &Value, param: usize) {
        if dist["ignored"].as_bool() == Some(true) {
            self.model.ignore_constraint(param);
        }
    }

    /// Add a constraint from a standard HS3/pyhs3 `lognormal_dist(x, mu, sigma)` or a RooFit
    /// `roolognormal_dist(x, m0, k)`. Returns false if none of its fields is a parameter.
    fn add_lognormal_constraint(&mut self, name: &str, dist: &Value) -> Result<bool, String> {
        let ctx = format!("import_model_from_hs3_json: lognormal constraint '{name}'");
        let x = &dist["x"];
        let location = first_field(dist, &["mu", "mean", "m0"]);
        let is_roofit = dist.get("m0").is_some() || dist.get("k").is_some();
        let sigma = if is_roofit {
            let k = self.values.number(first_field(dist, &["k", "sigma"]));
            let k = k.ok_or_else(|| format!("{ctx} missing numeric 'k'/'sigma'"))?;
            if !(k.is_finite() && k > 0.0 && (k - 1.0).abs() > 1e-15) {
                return Err(format!("{ctx} has invalid k={k}"));
            }
            k.ln().abs()
        } else {
            let sigma = self.values.number(&dist["sigma"]).unwrap_or(1.0);
            if !(sigma.is_finite() && sigma > 0.0) {
                return Err(format!("{ctx} has non-positive sigma={sigma}"));
            }
            sigma
        };

        let param = |field: &Value| self.model.param(field.as_str()?);
        let is_const_x = x
            .as_str()
            .is_some_and(|x| self.values.const_names.contains(x));
        let (param, shift) = match (param(x), param(location)) {
            // `mu`/`m0` is the model parameter, `x` is the constant auxiliary observable `x_obs > 0`
            (x_param, Some(param)) if x_param.is_none() || is_const_x => {
                let gobs = || {
                    let gobs = &self.values.gobs;
                    gobs.get(location.as_str()?).copied()
                };
                let x_obs = self.values.number(x).or_else(gobs).unwrap_or(1.0);
                if !(x_obs.is_finite() && x_obs > 0.0) {
                    return Err(format!("{ctx} requires positive x_obs, got {x_obs}"));
                }
                let ln_x = x_obs.ln();
                if !is_roofit {
                    self.set_default_gobs(param, ln_x);
                    self.model.set_constraint(param, ln_x, (sigma, sigma));
                    return Ok(true);
                }
                (param, ln_x)
            }
            // `x` is the positive model parameter, `mu`/`m0` is the constant log-location
            (Some(param), _) => {
                let location = self.values.number(location).unwrap_or(0.0);
                let is_median = is_roofit && location > 0.0;
                (param, if is_median { location.ln() } else { location })
            }
            (None, _) => return Ok(false),
        };
        let expression = format!("log(@0) - ({})", fmt_portable_f64(shift));
        let constraint = FormulaConstraint {
            name: name.to_string(),
            expr: crate::formula::parse(&expression).map_err(|e| format!("{ctx}: {e}"))?,
            args: vec![param],
            sigma,
        };
        self.model.structure.formula_constraints.push(constraint);
        Ok(true)
    }
}

/// Substitute already-expanded helper function names inside an expression string with
/// parenthesized definitions, skipping function calls (`ident(...)`) and non-function variables.
fn inline_func_refs_in_expr(expr_text: &str, expanded_funcs: &HashMap<&str, String>) -> String {
    visit_expr_idents(expr_text, |ident, is_call, out| {
        match expanded_funcs.get(ident).filter(|_| !is_call) {
            Some(body) => {
                out.push('(');
                out.push_str(body);
                out.push(')');
            }
            None => out.push_str(ident),
        }
    })
}

/// If `s` is `exp(<inner>)` where `<inner>` is a top-level sum `t1 + t2 + ...` of >= 2 additive
/// terms (at parenthesis depth 0, ignoring scientific-notation exponents like `1e+5`), return
/// `Some(vec![t1, t2, ...])` so `exp(t1 + t2 + ...)` can be compiled as a product of compact
/// `Formula` factors `[exp(t1), exp(t2), ...]` without ever hitting `MAX_FORMULA_NODES`.
fn split_top_level_exp_sum(s: &str) -> Option<Vec<&str>> {
    let inner = s.trim().strip_prefix("exp(")?.strip_suffix(')')?;
    let bytes = inner.as_bytes();
    let mut terms = Vec::new();
    let mut start = 0;
    let mut depth = 0;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => depth += 1,
            // The parenthesis after `exp` ends before the end of the text.
            b')' if depth == 0 => return None,
            b')' => depth -= 1,
            b'+' if depth == 0 && i > start => {
                let is_exponent = i >= 2
                    && matches!(bytes[i - 1], b'e' | b'E')
                    && (bytes[i - 2].is_ascii_digit() || bytes[i - 2] == b'.');
                if !is_exponent {
                    terms.push(inner[start..i].trim());
                    start = i + 1;
                }
            }
            _ => {}
        }
    }
    terms.push(inner[start..].trim());
    let is_sum = depth == 0 && terms.len() >= 2 && terms.iter().all(|term| !term.is_empty());
    is_sum.then_some(terms)
}

fn hs3_expr_atom(value: &Value, ctx: fmt::Arguments<'_>) -> Result<String, String> {
    match value {
        Value::Number(n) => {
            let number = n
                .as_f64()
                .ok_or_else(|| format!("{ctx}: non-finite number"))?;
            Ok(fmt_portable_f64(number))
        }
        Value::String(name) if !name.trim().is_empty() => Ok(name.trim().to_string()),
        other => Err(format!(
            "{ctx}: expected number or parameter/function name, got {other}"
        )),
    }
}

/// The items of a list as operands in parentheses.
fn hs3_operands(list: &[Value], ctx: fmt::Arguments<'_>) -> Result<Vec<String>, String> {
    let operand = |(i, item)| {
        let atom = hs3_expr_atom(item, format_args!("{ctx}[{i}]"))?;
        Ok(format!("({atom})"))
    };
    list.iter().enumerate().map(operand).collect()
}

fn build_combine_smoothstep_expr(th: &str, lhi: f64, llo: f64) -> String {
    let avg = 0.5 * (lhi + llo);
    let hd = 0.5 * (lhi - llo);
    let avg_s = fmt_portable_f64(avg);
    if hd == 0.0 {
        format!("({th}*{avg_s})")
    } else {
        let hd_s = fmt_portable_f64(hd);
        let c = format!("(0.5*(abs(2*({th})+1)-abs(2*({th})-1)))");
        let sm = format!("(0.125*{c}*({c}*{c}*(3*{c}*{c}-10)+15))");
        format!("(({th})*({avg_s}+{hd_s}*{sm}))")
    }
}

/// Lower any supported HS3 `v0.2` function JSON node into its name and an expression string (still
/// referencing parameter or upstream function names), returning a hard `Err` on missing required
/// fields or unsupported function types (NEVER silently defaulting to `"1"`!).
fn lower_hs3_function_to_expr(function: &Value) -> Result<(&str, String), String> {
    let non_empty = |key: &str| function[key].as_str().filter(|s| !s.is_empty());
    let name = non_empty("name")
        .ok_or("import_model_from_hs3_json: function entry missing non-empty 'name'")?;
    let raw_type = non_empty("type").ok_or_else(|| {
        format!("import_model_from_hs3_json: function '{name}' missing non-empty 'type'")
    })?;
    let kind = raw_type.to_ascii_lowercase();
    // The error for a field without a usable value
    let missing = |kind: &str, what: &str| {
        format!("import_model_from_hs3_json: {kind} '{name}' missing {what}")
    };

    let expression = match kind.as_str() {
        "generic_function" | "formula" => {
            let expression = first_field(function, &["expression", "formula"]).as_str();
            expression
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| missing("generic_function", "required non-empty 'expression'"))?
                .to_string()
        }
        "constant" | "const" => {
            let value = function["value"].as_f64();
            fmt_portable_f64(value.ok_or_else(|| missing("constant function", "finite 'value'"))?)
        }
        "product" => {
            let factors = first_field(function, &["factors", "args"])
                .as_array()
                .ok_or_else(|| missing("product function", "'factors' array"))?;
            let ctx = format_args!("import_model_from_hs3_json: product '{name}'.factors");
            match hs3_operands(factors, ctx)?.as_slice() {
                [] => "1.0".to_string(),
                factors => factors.join(" * "),
            }
        }
        "sum" | "addition" => {
            let summands = first_field(function, &["summands", "terms", "args"])
                .as_array()
                .ok_or_else(|| missing("sum function", "'summands' array"))?;
            let ctx = format_args!("import_model_from_hs3_json: sum '{name}'.summands");
            match hs3_operands(summands, ctx)?.as_slice() {
                [] => "0.0".to_string(),
                summands => summands.join(" + "),
            }
        }
        "interpolation" => lower_hs3_interpolation(name, function)?,
        "cms::process_normalization" | "process_normalization" | "process_norm" => {
            lower_hs3_process_normalization(name, function)?
        }
        "cms::asympow" | "asym_pow" => {
            let atom = |keys: &[&str], what: &str| {
                let field =
                    find_field(function, keys).ok_or_else(|| missing("asympow function", what))?;
                let ctx = format_args!("import_model_from_hs3_json: asympow '{name}'.{}", keys[0]);
                hs3_expr_atom(field, ctx)
            };
            let kappa_low = atom(&["kappaLow", "kappa_low"], "'kappaLow'/'kappa_low'")?;
            let kappa_high = atom(&["kappaHigh", "kappa_high"], "'kappaHigh'/'kappa_high'")?;
            let theta = atom(&["theta"], "'theta'")?;
            format!(
                "((({theta}) < 0) ? pow(({kappa_low}), -({theta})) : pow(({kappa_high}), ({theta})))"
            )
        }
        other => {
            return Err(format!(
                "import_model_from_hs3_json: function '{name}' has unsupported type '{other}' \
                 (supported: generic_function, constant, product, sum, interpolation, \
                 CMS::process_normalization, CMS::asympow)"
            ));
        }
    };
    Ok((name, expression))
}

fn lower_hs3_interpolation(name: &str, function: &Value) -> Result<String, String> {
    let ctx = format!("import_model_from_hs3_json: interpolation '{name}'");
    let missing = |what: fmt::Arguments<'_>| {
        format!("import_model_from_hs3_json: interpolation function '{name}' missing {what}")
    };
    let list = |key: &str| {
        let list = function[key].as_array();
        list.ok_or_else(|| missing(format_args!("'{key}' array")))
    };
    let nominal = function
        .get("nom")
        .ok_or_else(|| missing(format_args!("'nom'")))?;
    let nom = hs3_expr_atom(nominal, format_args!("{ctx}.nom"))?;
    let highs = list("high")?;
    let lows = list("low")?;
    let vars = list("vars")?;
    let codes = list("interpolationCodes")?;
    let n = vars.len();
    if highs.len() != n || lows.len() != n || codes.len() != n {
        return Err(format!(
            "import_model_from_hs3_json: interpolation function '{name}' array length mismatch (vars={n}, high={}, low={}, codes={})",
            highs.len(),
            lows.len(),
            codes.len()
        ));
    }
    let mut add_terms: Vec<String> = Vec::new();
    let mut mult_terms: Vec<String> = Vec::new();
    for i in 0..n {
        let v = hs3_expr_atom(&vars[i], format_args!("{ctx}.vars[{i}]"))?;
        let hi = hs3_expr_atom(&highs[i], format_args!("{ctx}.high[{i}]"))?;
        let lo = hs3_expr_atom(&lows[i], format_args!("{ctx}.low[{i}]"))?;
        let code = match codes[i].as_str() {
            Some("code0") => Some(0),
            Some("code1") => Some(1),
            Some("code2") => Some(2),
            Some("code4") => Some(4),
            Some("code4p") => Some(6),
            _ => codes[i].as_i64(),
        };
        match code {
            // Piecewise linear additive
            Some(0) => add_terms.push(format!(
                "(({v} >= 0) ? (({v})*(({hi}) - ({nom}))) : (({v})*(({nom}) - ({lo}))))"
            )),
            // Piecewise exponential multiplicative
            Some(1) => mult_terms.push(format!(
                "(({v} >= 0) ? pow(({hi})/({nom}), {v}) : pow(({lo})/({nom}), -({v})))"
            )),
            // Quadratic interpolation for |v| < 1, linear outside
            Some(2) => add_terms.push(format!(
                "(({v} >= 1) ? (({v})*(({hi}) - ({nom}))) : \
                 (({v} <= -1) ? ((-({v}))*(({lo}) - ({nom}))) : \
                 (0.5*({v})*(({hi}) - ({lo})) + 0.5*({v})*({v})*(({hi}) + ({lo}) - 2.0*({nom})))))"
            )),
            // Poly6 log-interpolation in |v| < 1, exponential outside (multiplicative)
            Some(4) => mult_terms.push(format!(
                "(({v} >= 1) ? pow(({hi})/({nom}), {v}) : \
                 (({v} <= -1) ? pow(({lo})/({nom}), -({v})) : \
                 exp(({v})*(0.5*(log(({hi})/({nom})) - log(({lo})/({nom}))) + \
                 0.0625*({v})*(log(({hi})/({nom})) + log(({lo})/({nom})))*(15 + ({v})*({v})*(3*({v})*({v}) - 10))))))"
            )),
            // Poly6 linear-extrapolated additive (code4p / code6)
            Some(6) => add_terms.push(format!(
                "(({v} >= 1) ? (({v})*(({hi}) - ({nom}))) : \
                 (({v} <= -1) ? ((-({v}))*(({lo}) - ({nom}))) : \
                 (({v})*(0.5*(({hi}) - ({lo})) + 0.0625*({v})*(({hi}) + ({lo}) - 2.0*({nom}))*(15 + ({v})*({v})*(3*({v})*({v}) - 10))))))"
            )),
            _ => {
                return Err(format!(
                    "import_model_from_hs3_json: interpolation function '{name}' has unsupported interpolation code {}",
                    codes[i]
                ));
            }
        }
    }
    let mut result = format!("({nom})");
    if !add_terms.is_empty() {
        result = format!("({result} + {})", add_terms.join(" + "));
    }
    if !mult_terms.is_empty() {
        result = format!("({result} * {})", mult_terms.join(" * "));
    }
    if function["positiveDefinite"].as_bool() == Some(true) {
        result = format!("max({result}, 0.0)");
    }
    Ok(result)
}

fn lower_hs3_process_normalization(name: &str, function: &Value) -> Result<String, String> {
    let ctx = format!("import_model_from_hs3_json: process_normalization '{name}'");
    let text = |value: &Value, at: fmt::Arguments<'_>| {
        let text = value.as_str().map(str::to_string);
        text.ok_or_else(|| format!("{ctx}.{at} must be string"))
    };
    let number = |value: &Value, at: fmt::Arguments<'_>| {
        let number = value.as_f64();
        number.ok_or_else(|| format!("{ctx}.{at} must be number"))
    };
    let check_list = |value: &Value, at: fmt::Arguments<'_>, shape: &str| {
        let is_list = value.is_array().then_some(());
        is_list.ok_or_else(|| format!("{ctx}.{at} must be {shape}"))
    };
    let symmetric = |theta: &str, log_kappa| format!("(({theta})*{})", fmt_portable_f64(log_kappa));

    let mut exp_terms: Vec<String> = Vec::new();
    if let Some(thetas) = function["thetaList"].as_array() {
        let log_kappas = items(&function["logKappa"]);
        if !log_kappas.is_empty() && log_kappas.len() != thetas.len() {
            return Err(format!("{ctx} thetaList/logKappa length mismatch"));
        }
        for (i, theta) in thetas.iter().enumerate() {
            let theta = theta
                .as_str()
                .ok_or_else(|| format!("{ctx}.thetaList[{i}] must be a string"))?;
            let log_kappa = log_kappas.get(i).and_then(Value::as_f64);
            exp_terms.push(symmetric(theta, log_kappa.unwrap_or(0.0)));
        }
    }
    for (i, entry) in items(&function["sym_log_kappas"]).iter().enumerate() {
        let at = format!("sym_log_kappas[{i}]");
        check_list(entry, format_args!("{at}"), "[param, log_kappa]")?;
        let theta = text(&entry[0], format_args!("{at}[0]"))?;
        let log_kappa = number(&entry[1], format_args!("{at}[1]"))?;
        exp_terms.push(symmetric(&theta, log_kappa));
    }
    if let Some(thetas) = function["asymmThetaList"].as_array() {
        let log_kappas = function["logAsymmKappa"]
            .as_array()
            .ok_or_else(|| format!("{ctx} missing 'logAsymmKappa'"))?;
        if log_kappas.len() != thetas.len() {
            return Err(format!(
                "{ctx} asymmThetaList/logAsymmKappa length mismatch"
            ));
        }
        for (i, (theta, sides)) in thetas.iter().zip(log_kappas).enumerate() {
            let theta = text(theta, format_args!("asymmThetaList[{i}]"))?;
            let at = format!("logAsymmKappa[{i}]");
            check_list(sides, format_args!("{at}"), "[log_lo, log_hi]")?;
            let log_lo = number(&sides[0], format_args!("{at}[0]"))?;
            let log_hi = number(&sides[1], format_args!("{at}[1]"))?;
            exp_terms.push(build_combine_smoothstep_expr(&theta, log_hi, -log_lo));
        }
    }
    for (i, entry) in items(&function["asym_log_kappas"]).iter().enumerate() {
        let at = format!("asym_log_kappas[{i}]");
        check_list(entry, format_args!("{at}"), "[param, log_lo, log_hi]")?;
        let theta = text(&entry[0], format_args!("{at}[0]"))?;
        let log_lo = number(&entry[1], format_args!("{at}[1]"))?;
        let log_hi = number(&entry[2], format_args!("{at}[2]"))?;
        exp_terms.push(build_combine_smoothstep_expr(&theta, log_hi, -log_lo));
    }

    let nominal = first_field(function, &["nominalValue", "nominal"]);
    let mut factors = vec![fmt_portable_f64(nominal.as_f64().unwrap_or(1.0))];
    if !exp_terms.is_empty() {
        factors.push(format!("exp({})", exp_terms.join(" + ")));
    }
    let others = items(first_field(function, &["otherFactorList", "other_factors"]));
    factors.extend(hs3_operands(others, format_args!("{ctx}.otherFactorList"))?);
    Ok(factors.join(" * "))
}

struct Hs3Function<'a> {
    name: &'a str,
    expression: String,
    node: &'a Value,
    /// Indices of the functions that the expression uses.
    uses: Vec<usize>,
}

/// Validate and lower all functions (P0 fix: NEVER default missing expression or unknown type to
/// `"1"`!), and order them such that each comes after those that it uses.
fn sorted_hs3_functions(nodes: &[Value]) -> Result<Vec<Hs3Function<'_>>, String> {
    let mut functions: Vec<Hs3Function<'_>> = Vec::with_capacity(nodes.len());
    let mut index_of: HashMap<&str, usize> = HashMap::with_capacity(nodes.len());
    for node in nodes {
        if node.get("combine_formula_constraint").is_some() {
            continue;
        }
        let (name, expression) = lower_hs3_function_to_expr(node)?;
        if index_of.insert(name, functions.len()).is_some() {
            return Err(format!(
                "import_model_from_hs3_json: duplicate function name '{name}'"
            ));
        }
        functions.push(Hs3Function {
            name,
            expression,
            node,
            uses: Vec::new(),
        });
    }
    for function in &mut functions {
        let _ = visit_expr_idents(&function.expression, |ident, is_call, _| {
            if let Some(&used) = index_of.get(ident).filter(|_| !is_call) {
                if !function.uses.contains(&used) {
                    function.uses.push(used);
                }
            }
        });
    }

    #[derive(Clone, Copy, PartialEq)]
    enum State {
        New,
        Open,
        Done,
    }
    let mut state = vec![State::New; functions.len()];
    let mut order = Vec::with_capacity(functions.len());
    for start in 0..functions.len() {
        if state[start] != State::New {
            continue;
        }
        state[start] = State::Open;
        // Depth-first search; each entry is a function and how many of those it uses are done.
        let mut stack = vec![(start, 0)];
        while let Some((current, n_done)) = stack.pop() {
            let Some(&used) = functions[current].uses.get(n_done) else {
                state[current] = State::Done;
                order.push(current);
                continue;
            };
            stack.push((current, n_done + 1));
            match state[used] {
                State::New => {
                    state[used] = State::Open;
                    stack.push((used, 0));
                }
                State::Open => {
                    return Err(format!(
                        "import_model_from_hs3_json: cyclic function dependency involving '{}'",
                        functions[used].name
                    ));
                }
                State::Done => {}
            }
        }
    }
    let mut functions: Vec<Option<Hs3Function<'_>>> = functions.into_iter().map(Some).collect();
    Ok(order.iter().filter_map(|&i| functions[i].take()).collect())
}

impl<'a> Hs3Importer<'a> {
    /// Turn each function into formula rateParams or a yield expression of parameters only.
    fn add_functions(&mut self, nodes: &'a [Value]) -> Result<(), String> {
        let mut expanded: HashMap<&str, String> = HashMap::with_capacity(nodes.len());
        for function in sorted_hs3_functions(nodes)? {
            let Hs3Function {
                name,
                expression,
                node,
                uses,
            } = function;
            let params = function_params(node);
            let yield_expr_name = node["combine_yield_expr_name"].as_str();
            let is_yield_expr = node.get("combine_yield_expr_name").is_some();

            // If the expression is `exp(t1 + t2 + ...)` referencing helper functions (e.g. our grouped
            // smoothstep `lnN` functions), compile each `exp(t_j)` as an independent `Formula` factor
            // so `exp(t1) * exp(t2) * ...` stays compact and never hits `MAX_FORMULA_NODES`.
            let terms = Some(&expression)
                .filter(|_| !is_yield_expr && !uses.is_empty() && params.is_none())
                .and_then(|expression| split_top_level_exp_sum(expression));
            let inlined = inline_func_refs_in_expr(&expression, &expanded);
            if let Some(terms) = terms {
                for (i, term) in terms.iter().enumerate() {
                    let factor = format!("exp({})", inline_func_refs_in_expr(term, &expanded));
                    let label = format!("{name}#{i}");
                    let (expr, args) = self.compile_function(&label, &factor, None)?;
                    self.add_formula(name, format!("{name}_{i}"), expr, args);
                }
                expanded.insert(name, inlined);
                continue;
            }

            let (expr, args) = self.compile_function(name, &inlined, params)?;
            expanded.insert(name, inlined);
            if let Some(yield_expr_name) = yield_expr_name {
                let yield_exprs = &mut self.model.structure.yield_exprs;
                self.yield_expr_of.insert(name, yield_exprs.len());
                yield_exprs.push(YieldExpr {
                    name: yield_expr_name.to_string(),
                    expr,
                    args,
                });
            } else {
                let formula_name = node["combine_formula_name"].as_str().unwrap_or(name);
                self.add_formula(name, formula_name.to_string(), expr, args);
            }
        }
        Ok(())
    }

    fn compile_function(
        &self,
        name: &str,
        expression: &str,
        params: Option<Vec<String>>,
    ) -> Result<(Expr, Vec<usize>), String> {
        let ctx = format_args!("import_model_from_hs3_json: function '{name}'");
        compile_hs3_expr(expression, params, &self.model.param_index, ctx, ctx)
    }

    fn add_formula(&mut self, function: &'a str, name: String, expr: Expr, args: Vec<usize>) {
        let formulas = &mut self.model.structure.formulas;
        let indices = self.formulas_of.entry(function).or_default();
        indices.push(formulas.len());
        formulas.push(Formula {
            name,
            expr,
            args,
            cells: Vec::new(),
        });
    }

    fn scale_by_formulas(&mut self, function: &str, cell: usize) {
        for &i in self.formulas_of.get(function).into_iter().flatten() {
            self.model.structure.formulas[i].cells.push(cell);
        }
    }

    /// Let a parameter scale a cell: as its signal strength, or as a rateParam.
    fn scale_by_param(&mut self, param: usize, is_poi: bool, cell: usize, sample: &Hs3Sample<'_>) {
        if !is_poi {
            return self.model.scale_by_rate_param(cell, param);
        }
        let model = &mut self.model.structure;
        model.cell_yield_scale[cell] = YieldScale::Param(param);
        if sample.is_signal.is_none() {
            model.is_signal[cell] = true;
        }
    }

    /// Set the yields of a sample and apply its modifiers.
    fn add_sample(
        &mut self,
        sample: &Hs3Sample<'_>,
        cell_of: &HashMap<(usize, &str), usize>,
    ) -> Result<(), String> {
        let mut slots: Vec<Option<usize>> = vec![None; sample.bins.len()];
        let model = &mut self.model.structure;
        for (loc, bin) in sample.bins.clone().enumerate() {
            let cell = cell_of.get(&(bin, sample.process)).copied();
            let Some(cell) = cell.filter(|_| sample.present[loc]) else {
                continue;
            };
            slots[loc] = Some(cell);
            let content = sample.contents[loc];
            let from_meta = |values: &Option<Vec<f64>>| values.as_ref()?.get(loc).copied();
            model.rate[cell] = from_meta(&sample.raw_rates).unwrap_or(content);
            model.rel_err[cell] = from_meta(&sample.rel_err).unwrap_or_else(|| {
                if content > 0.0 {
                    sample.errors[loc] / content
                } else {
                    0.0
                }
            });
            if let Some(&is_signal) = sample.is_signal.as_ref().and_then(|flags| flags.get(loc)) {
                model.is_signal[cell] = is_signal;
            }
        }

        let mut histosys: Vec<&Value> = Vec::new();
        for modifier in &sample.modifiers {
            self.add_modifier(modifier, sample, &slots, &mut histosys)?;
        }
        if !sample.template.is_null() || !histosys.is_empty() {
            self.add_template(sample, &slots, &histosys)?;
        }
        Ok(())
    }

    /// Apply a modifier to the cells of its sample. Those that need a template go to `histosys`.
    #[deny(clippy::wildcard_enum_match_arm)]
    fn add_modifier<'m>(
        &mut self,
        modifier: &'m Value,
        sample: &Hs3Sample<'_>,
        slots: &[Option<usize>],
        histosys: &mut Vec<&'m Value>,
    ) -> Result<(), String> {
        let name = modifier_param(modifier);
        let raw_type = modifier["type"].as_str().unwrap_or("");
        let kind = Hs3ModifierKind::parse(raw_type, name, sample.process)?;
        let param = self.model.param(name);
        let cell_at = |loc: usize| slots.get(loc).copied().flatten();
        let cells = slots.iter().enumerate();
        let cells = cells.filter_map(|(loc, &slot)| Some((loc, slot?)));
        let locs_in = |list: &Value| -> Option<Vec<usize>> {
            Some(list.as_array()?.iter().filter_map(as_index).collect())
        };
        let active_locs = locs_in(&modifier["bins"]);
        let is_active = |loc: &usize| active_locs.as_ref().is_none_or(|locs| locs.contains(loc));
        let active_cells = cells.clone().filter(|(loc, _)| is_active(loc));

        match kind {
            Hs3ModifierKind::NormSys => {
                let Some(k) = param.filter(|&k| k < self.model.structure.n_lnn) else {
                    return Ok(());
                };
                let effect_in = normsys_effects(&modifier["data"]);
                for (loc, cell) in active_cells {
                    if let Some((log_hi, log_lo)) = effect_in(loc) {
                        self.model.lnn_entries[k].push((cell as u32, log_hi, log_lo));
                    }
                }
            }
            Hs3ModifierKind::HistoSys => histosys.push(modifier),
            Hs3ModifierKind::NormFactor => {
                let role = modifier["combine_role"].as_str().unwrap_or("");
                if role == "yield_scale_expr" {
                    if let Some(&e) = self.yield_expr_of.get(name) {
                        for (_, cell) in active_cells {
                            self.model.structure.cell_yield_scale[cell] = YieldScale::Expr(e);
                        }
                    }
                } else if role == "formula" || self.formulas_of.contains_key(name) {
                    active_cells.for_each(|(_, cell)| self.scale_by_formulas(name, cell));
                } else if let Some(k) = param {
                    let is_poi =
                        role == "yield_scale_param" || (role.is_empty() && self.is_poi(name));
                    for (_, cell) in active_cells {
                        self.scale_by_param(k, is_poi, cell, sample);
                    }
                }
            }
            Hs3ModifierKind::ShapeFactor => {
                let Some(names) = modifier["parameters"].as_array() else {
                    for (loc, cell) in cells {
                        if let Some(k) = self.model.param(&bin_param_name(name, loc)) {
                            self.model.scale_by_rate_param(cell, k);
                        }
                    }
                    return Ok(());
                };
                for (loc, cell) in cells {
                    let Some(name) = names.get(loc).and_then(Value::as_str) else {
                        continue;
                    };
                    if name.is_empty() || name == PORTABLE_UNIT_CONST_NAME {
                        continue;
                    }
                    if let Some(&e) = self.yield_expr_of.get(name) {
                        self.model.structure.cell_yield_scale[cell] = YieldScale::Expr(e);
                    } else if self.formulas_of.contains_key(name) {
                        self.scale_by_formulas(name, cell);
                    } else if let Some(k) = self.model.param(name) {
                        self.scale_by_param(k, self.is_poi(name), cell, sample);
                    }
                }
            }
            Hs3ModifierKind::ShapeSys if modifier["combine_gmn"].is_object() => {
                let locs = locs_in(&modifier["combine_gmn"]["bins"]);
                if let Some(k) = param {
                    for loc in locs.unwrap_or_else(|| (0..slots.len()).collect()) {
                        if let Some(cell) = cell_at(loc) {
                            self.model.scale_by_rate_param(cell, k);
                        }
                    }
                }
            }
            Hs3ModifierKind::ShapeSys | Hs3ModifierKind::StatError
                if modifier["combine_cell_stat"].is_object() =>
            {
                let stat = &modifier["combine_cell_stat"];
                let loc = as_index(&stat["bin"]).unwrap_or(0);
                let is_poisson = kind == Hs3ModifierKind::ShapeSys;
                if let (Some(cell), Some(param)) = (cell_at(loc), param) {
                    self.model.structure.cell_stats.push(CellStat {
                        param,
                        cell,
                        poisson: stat["poisson"].as_f64().filter(|_| is_poisson),
                    });
                }
            }
            Hs3ModifierKind::ShapeSys => {
                for (loc, n_eff) in shapesys_effective_counts(modifier, &sample.contents)? {
                    let param = self.model.param(&bin_param_name(name, loc));
                    if let (Some(cell), Some(param)) = (cell_at(loc), param) {
                        self.model.add_poisson_stat(param, cell, n_eff);
                    }
                }
            }
            Hs3ModifierKind::Lumi => {
                if let Some(k) = param {
                    for (_, cell) in active_cells {
                        self.model.scale_by_rate_param(cell, k);
                    }
                }
            }
            Hs3ModifierKind::StatError => {
                let explicit = match modifier["data"].get("uncertainties") {
                    Some(errors) => Some(parse_f64_vec(
                        errors,
                        format_args!("staterror.uncertainties"),
                    )?),
                    None => None,
                };
                let errors = explicit.as_ref().unwrap_or(&sample.errors);
                if errors.len() != slots.len() {
                    return Err(format!(
                        "import_model_from_hs3_json: staterror '{name}' has {} bins, expected {}",
                        errors.len(),
                        slots.len()
                    ));
                }
                for (loc, &error) in errors.iter().enumerate().filter(|(_, &error)| error > 0.0) {
                    self.model.overlay.bb[sample.bins.start + loc] = true;
                    let model = &mut self.model.structure;
                    if let Some(cell) = cell_at(loc).filter(|_| sample.rel_err.is_none()) {
                        if model.rate[cell] > 0.0 {
                            model.rel_err[cell] = error / model.rate[cell];
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn is_poi(&self, name: &str) -> bool {
        self.pois.iter().any(|poi| poi == name)
    }

    fn add_template(
        &mut self,
        sample: &Hs3Sample<'_>,
        slots: &[Option<usize>],
        histosys: &[&Value],
    ) -> Result<(), String> {
        let cells: Vec<usize> = slots.iter().copied().flatten().collect();
        let zeros = || vec![0.0; cells.len()];
        let numbers = |object: &Value, key: &str, ctx: &str| match object.get(key) {
            Some(values) => parse_f64_vec(values, format_args!("{ctx}.{key}")).map(Some),
            None => Ok(None),
        };
        let meta = sample.template;
        let mut template = if meta.is_null() {
            let model = &mut self.model.structure;
            let present = |values: &[f64]| -> Vec<f64> {
                let values = values.iter().zip(slots);
                values
                    .filter_map(|(&value, slot)| slot.map(|_| value))
                    .collect()
            };
            let h0 = present(&sample.contents);
            let total: f64 = h0.iter().sum();
            let integral = if total > 0.0 { total } else { 1.0 };
            let mut err = present(&sample.errors);
            for (&cell, error) in cells.iter().zip(&mut err) {
                model.rate[cell] = integral;
                let is_positive = *error > 0.0;
                *error /= integral;
                if is_positive {
                    model.rel_err[cell] = *error;
                }
            }
            unnormalized_template(cells.clone(), h0, integral, err)
        } else {
            let h0 = numbers(meta, "h0", "template")?.unwrap_or_else(|| sample.contents.clone());
            Template {
                cells: cells.clone(),
                morphs: Vec::new(),
                mode: parse_template_mode(meta["mode"].as_str().unwrap_or("Events")),
                log: meta["log"].as_bool().unwrap_or(false),
                integral: meta["integral"].as_f64().unwrap_or_else(|| h0.iter().sum()),
                err: numbers(meta, "err", "template")?.unwrap_or_else(zeros),
                h0,
            }
        };
        for modifier in histosys {
            let param_name = modifier_param(modifier);
            let Some(param) = self.model.param(param_name) else {
                continue;
            };
            let name = modifier["name"].as_str().unwrap_or(param_name);
            let morph = &modifier["combine_morph"];
            if morph.is_object() {
                template.morphs.push(Morph {
                    name: name.to_string(),
                    param,
                    scale: morph["scale"].as_f64().unwrap_or(1.0),
                    region: morph["region"].as_f64().unwrap_or(1.0),
                    diff: numbers(morph, "diff", "combine_morph")?.unwrap_or_else(zeros),
                    sum: numbers(morph, "sum", "combine_morph")?.unwrap_or_else(zeros),
                });
                continue;
            }
            let contents = |side: &str| {
                let shifted = modifier["data"].get(side).ok_or_else(|| {
                    format!("import_model_from_hs3_json: histosys '{name}' missing {side} contents")
                })?;
                Ok::<_, String>(shifted.get("contents").unwrap_or(shifted))
            };
            let (hi, lo) = (contents("hi")?, contents("lo")?);
            let hi = parse_f64_vec(hi, format_args!("histosys[{name}].hi"))?;
            let lo = parse_f64_vec(lo, format_args!("histosys[{name}].lo"))?;
            let h0 = &template.h0;
            if hi.len() != h0.len() || lo.len() != h0.len() {
                return Err(format!(
                    "import_model_from_hs3_json: histosys '{name}' length mismatch"
                ));
            }
            let morph = morph_between(name, param, h0, &hi, &lo);
            template.morphs.push(morph);
        }
        let morph_lists = template.morphs.iter().flat_map(|m| [&m.diff, &m.sum]);
        for list in [&template.h0, &template.err].into_iter().chain(morph_lists) {
            let process = sample.process;
            let ctx = format_args!("import_model_from_hs3_json: a template of sample '{process}'");
            check_len(list.len(), cells.len(), ctx)?;
        }
        self.model.structure.templates.push(template);
        Ok(())
    }
}

/// The function from a bin to the (log kappa up, -log kappa down) of a `normsys` there.
fn normsys_effects(data: &Value) -> impl Fn(usize) -> Option<(f64, f64)> + '_ {
    let from_kappas = |(hi, lo): (f64, f64)| (hi > 0.0 && lo > 0.0).then(|| (hi.ln(), -lo.ln()));
    let lists = |hi: &str, lo: &str| data[hi].as_array().zip(data[lo].as_array());
    let log_lists = lists("log_hi_bins", "log_lo_bins");
    let kappa_lists = lists("hi_bins", "lo_bins");
    let logs = data["log_hi"].as_f64().zip(data["log_lo"].as_f64());
    let kappa = |key: &str| data[key].as_f64().unwrap_or(1.0);
    let in_all_bins = logs.or_else(|| from_kappas((kappa("hi"), kappa("lo"))));
    move |loc| {
        let sides_at =
            |(hi, lo): (&Vec<Value>, &Vec<Value>)| hi.get(loc)?.as_f64().zip(lo.get(loc)?.as_f64());
        match (log_lists, kappa_lists) {
            (Some(logs), _) => sides_at(logs),
            (None, Some(kappas)) => sides_at(kappas).and_then(from_kappas),
            (None, None) => in_all_bins,
        }
    }
}
/// The cells of a model: in the order of the metadata, then those that are only in the samples.
///
/// Returns the names of the cells, their bins, and the cell of each bin and process.
#[allow(clippy::type_complexity)]
fn hs3_cells<'a>(
    meta: &'a Value,
    bin_names: &[String],
    samples: &[Hs3Sample<'a>],
) -> (
    Vec<(String, String)>,
    Vec<usize>,
    HashMap<(usize, &'a str), usize>,
) {
    let bin_index: HashMap<&str, usize> = bin_names.iter().map(String::as_str).zip(0..).collect();
    let mut cells: Vec<(String, String)> = Vec::new();
    let mut cell_bin = Vec::new();
    let mut cell_of = HashMap::new();
    for pair in items(&meta["cell_order"]) {
        if let (Some(bin), Some(process)) = (pair[0].as_str(), pair[1].as_str()) {
            if let Some(&b) = bin_index.get(bin) {
                cell_of.insert((b, process), cells.len());
                cells.push((bin.to_string(), process.to_string()));
                cell_bin.push(b);
            }
        }
    }
    for sample in samples {
        for (bin, _) in sample.bins.clone().zip(&sample.present).filter(|(_, &p)| p) {
            cell_of.entry((bin, sample.process)).or_insert_with(|| {
                cells.push((bin_names[bin].clone(), sample.process.to_string()));
                cell_bin.push(bin);
                cells.len() - 1
            });
        }
    }
    (cells, cell_bin, cell_of)
}

/// Import a binned [`Model`] from an HS3 `v0.2` JSON string, with an optional explicit POI
/// override (e.g. from CLI `--poi`) when `analyses` is omitted or overridden (`PROP-05`).
pub fn import_model_from_hs3_json_with_poi(
    json_str: &str,
    poi_override: Option<&str>,
) -> Result<Model, String> {
    let root: Value = serde_json::from_str(json_str)
        .map_err(|e| format!("import_model_from_hs3_json: invalid JSON: {e}"))?;
    if !root.is_object() {
        return Err("import_model_from_hs3_json: top-level JSON must be an object".into());
    }
    if let Some(version) = root["metadata"]["hs3_version"].as_str() {
        if !version.starts_with(HS3_VERSION) {
            return Err(format!(
                "import_model_from_hs3_json: unsupported hs3_version '{version}' (expected '{HS3_VERSION}')"
            ));
        }
    }

    // Check `misc.hep_combine`: if a `normative_sha256` digest is present, verify it against
    // the canonical normative JSON (excluding `misc`). Only trust `misc.hep_combine` when the
    // digest matches; on ANY mismatch, ignore `misc.hep_combine` and parse strictly from the
    // normative HS3 nodes!
    let mut meta = first_field(&root["misc"], &["hep_combine", "combine_fit"]);
    if let Some(expected_sha) = meta["normative_sha256"].as_str() {
        let actual_sha = hs3_normative_sha256(&root)?;
        if actual_sha.eq_ignore_ascii_case(expected_sha) {
            return import_model_from_combine_snapshot(meta, poi_override);
        }
        // Tampered or stale hash: fall back strictly to normative HS3 nodes!
        meta = &NULL;
    }
    // From here on, `meta` is that of a legacy v2.0.1 / LegacyInline file without
    // `normative_sha256`, or `Null`.
    let has_meta = meta.is_object();

    if !root["distributions"].is_array() {
        return Err("import_model_from_hs3_json: missing 'distributions' array".into());
    }
    let functions = by_name(items(&root["functions"]));
    let channels = select_channels(&root)?;
    let bounds = read_hs3_domains(items(&root["domains"]))?;
    let values = Hs3Values::read(&root)?;
    let (bins, bins_of_channel) = read_hs3_bins(&channels, meta)?;
    let mut samples = Vec::new();
    for ((dist, _), bins) in channels.iter().zip(&bins_of_channel) {
        let channel_samples = read_hs3_samples(dist, bins)?;
        samples.extend(if has_meta {
            channel_samples
        } else {
            merge_shape_twins(channel_samples)
        });
    }
    let pois = hs3_pois(&root, poi_override, &samples, &functions);
    let (cells, cell_bin, cell_of) = hs3_cells(meta, &bins.names, &samples);
    let (params, flat_lnn) =
        discover_hs3_params(&root, meta, &samples, &functions, &pois, &values)?;
    if pois.is_empty() {
        return Err(
            "import_model_from_hs3_json: no 'parameters_of_interest' declared in 'analyses'".into(),
        );
    }

    let mut importer = Hs3Importer {
        values,
        functions,
        pois,
        model: ModelBuilder::new(bins, cells, cell_bin, params),
        formulas_of: HashMap::new(),
        yield_expr_of: HashMap::new(),
    };
    importer.set_params(&bounds, &flat_lnn);
    importer.add_constraints(items(&root["distributions"]), meta, &flat_lnn)?;
    importer.add_functions(items(&root["functions"]))?;
    for sample in &samples {
        importer.add_sample(sample, &cell_of)?;
    }

    let Hs3Importer {
        mut model, pois, ..
    } = importer;
    model.read_fit_settings(meta);
    model.overlay.pois = pois.iter().filter_map(|name| model.param(name)).collect();
    let Some(&poi) = model.overlay.pois.first() else {
        return Err("import_model_from_hs3_json: failed to resolve any POI".into());
    };
    model.overlay.poi = model.overlay.names[poi].clone();
    Ok(model.finish())
}

/// Import a binned [`Model`] from an HS3 `v0.2` JSON string.
///
/// Supports both HS3 `v0.2` models exported by [`export_model_to_hs3_json`](super::export_model_to_hs3_json) (verifying the
/// `misc.hep_combine.normative_sha256` digest for exact `< 1e-11` self-round-trip parity and
/// falling back strictly to normative HS3 nodes on any tamper/edit) and pure external HS3 `v0.2`
/// workspaces (`pyhs3`, ROOT `RooJSONFactoryWSTool`, HEPData).
pub fn import_model_from_hs3_json(json_str: &str) -> Result<Model, String> {
    import_model_from_hs3_json_with_poi(json_str, None)
}

/// Typed variant of [`import_model_from_hs3_json`].
pub fn import_model_from_hs3_json_typed(json_str: &str) -> EngineResult<Model> {
    import_model_from_hs3_json(json_str).map_err(|e| EngineError::workspace("hs3_import", e))
}
