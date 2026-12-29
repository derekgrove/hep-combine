//! Import of pyhf workspaces.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use serde_json::Value;

use crate::model::{Model, Morph, YieldScale};

use super::builder::{
    bin_param_name, morph_between, unit_gaussian, unnormalized_template, Bins, ModelBuilder,
    NameList, ParamNames,
};
use super::json::{items, parse_f64_vec};
use super::{validate_bound_pair, Hs3ModifierKind, NON_NEGATIVE};

/// What a measurement says about a parameter, with one value for each bin that it acts on.
#[derive(Default)]
struct PyhfParamConfig {
    inits: Vec<f64>,
    bounds: Vec<(f64, f64)>,
    is_fixed: bool,
    auxdata: Option<Vec<f64>>,
    sigmas: Option<Vec<f64>>,
}

/// The value for a bin, or else the first one.
fn value_for_bin<T: Copy>(values: &[T], loc: usize) -> Option<T> {
    values.get(loc).or(values.first()).copied()
}

fn read_pyhf_param_config(name: &str, config: &Value) -> Result<PyhfParamConfig, String> {
    let ctx = format!("import_pyhf_json: parameter '{name}'");
    let numbers = |key: &str| {
        let values = config.get(key);
        let values = values.map(|values| parse_f64_vec(values, format_args!("{ctx}.{key}")));
        values.transpose()
    };
    let inits = numbers("inits")?.unwrap_or_default();
    let mut bounds = Vec::new();
    if let Some(pairs) = config.get("bounds") {
        let pairs = pairs
            .as_array()
            .ok_or_else(|| format!("{ctx}.bounds must be an array of [lo, hi] pairs"))?;
        for (i, pair) in pairs.iter().enumerate() {
            let at = format!("{ctx}.bounds[{i}]");
            let pair = pair
                .as_array()
                .ok_or_else(|| format!("{at} must be a [lo, hi] array"))?;
            if pair.len() != 2 {
                return Err(format!("{at} must have length 2, got {}", pair.len()));
            }
            let side = |side: usize| {
                let bound = pair[side].as_f64();
                bound.ok_or_else(|| format!("{at}[{side}] must be a finite number"))
            };
            bounds.push(validate_bound_pair(
                side(0)?,
                side(1)?,
                format_args!("{at}"),
            )?);
        }
    }
    let is_fixed = match config.get("fixed") {
        Some(fixed) => fixed
            .as_bool()
            .ok_or_else(|| format!("{ctx}.fixed must be a boolean"))?,
        None => false,
    };
    let auxdata = numbers("auxdata")?;
    let sigmas = numbers("sigmas")?;
    for (i, sigma) in sigmas.iter().flatten().enumerate() {
        if *sigma <= 0.0 {
            return Err(format!(
                "{ctx}.sigmas[{i}] must be finite and > 0, got {sigma}"
            ));
        }
    }
    Ok(PyhfParamConfig {
        inits,
        bounds,
        is_fixed,
        auxdata,
        sigmas,
    })
}

/// The name of the POI, and the configurations of the parameters in the first measurement.
fn read_pyhf_measurement(root: &Value) -> Result<(&str, HashMap<&str, PyhfParamConfig>), String> {
    let measurement = root["measurements"]
        .as_array()
        .ok_or("import_pyhf_json: missing 'measurements' array")?
        .first()
        .ok_or("import_pyhf_json: 'measurements' array is empty")?;
    let config = &measurement["config"];
    if !config.is_object() {
        return Err("import_pyhf_json: measurements[0] missing 'config' object".into());
    }
    let poi = match config.get("poi") {
        Some(Value::String(poi)) if !poi.trim().is_empty() => poi,
        Some(other) => {
            return Err(format!(
                "import_pyhf_json: measurements[0].config.poi must be a non-empty string, got {other}"
            ));
        }
        None => {
            return Err(
                "import_pyhf_json: measurements[0].config missing required 'poi' parameter name"
                    .into(),
            );
        }
    };
    let mut configs = HashMap::new();
    let entries = &config["parameters"];
    if config.get("parameters").is_some() && !entries.is_array() {
        return Err("import_pyhf_json: measurements[0].config.parameters must be an array".into());
    }
    for (i, entry) in items(entries).iter().enumerate() {
        let at = format!("import_pyhf_json: measurements[0].config.parameters[{i}]");
        if !entry.is_object() {
            return Err(format!("{at} must be an object"));
        }
        let name = entry["name"].as_str().filter(|name| !name.is_empty());
        let name = name.ok_or_else(|| format!("{at} missing non-empty string 'name'"))?;
        configs.insert(name, read_pyhf_param_config(name, entry)?);
    }
    Ok((poi, configs))
}

struct PyhfSample<'a> {
    channel: &'a str,
    /// The bins of its channel, and its cells in them.
    bins: Range<usize>,
    cells: Range<usize>,
    data: Vec<f64>,
    modifiers: Vec<(Hs3ModifierKind, &'a str, &'a Value)>,
}

/// The parameters that the modifiers of a pyhf workspace need.
struct PyhfParams<'a> {
    names: ParamNames,
    poi: &'a str,
    // Track per-modifier constraint categories (`PHYS-09`):
    /// Gaussian-constrained multiplicative scalars (default auxdata = 1.0)
    lumi: HashSet<&'a str>,
    /// `normfactor` / `shapefactor`, which NEVER receive a Gaussian constraint
    unconstrained: HashSet<String>,
}

impl<'a> PyhfParams<'a> {
    fn add_rate_param(&mut self, name: &str) {
        if !self.names.lnn.contains(name) {
            self.names.rate_params.add(name);
        }
    }

    fn add_modifier(
        &mut self,
        kind: Hs3ModifierKind,
        name: &'a str,
        modifier: &Value,
        contents: &[f64],
    ) -> Result<(), String> {
        match kind {
            Hs3ModifierKind::NormSys | Hs3ModifierKind::HistoSys => self.names.lnn.add(name),
            Hs3ModifierKind::NormFactor => {
                self.unconstrained.insert(name.to_string());
                if name != self.poi {
                    self.add_rate_param(name);
                }
            }
            Hs3ModifierKind::Lumi => {
                self.lumi.insert(name);
                self.add_rate_param(name);
            }
            Hs3ModifierKind::ShapeFactor => {
                for loc in 0..contents.len() {
                    let name = bin_param_name(name, loc);
                    self.add_rate_param(&name);
                    self.unconstrained.insert(name);
                }
            }
            Hs3ModifierKind::ShapeSys => {
                let deltas = pyhf_modifier_data("shapesys", name, modifier)?;
                for (loc, (&delta, &content)) in deltas.iter().zip(contents).enumerate() {
                    if delta > 0.0 && content > 0.0 {
                        self.names.others.add(&bin_param_name(name, loc));
                    }
                }
            }
            Hs3ModifierKind::StatError => {}
        }
        Ok(())
    }
}

/// The `data` of a modifier that has one number per bin.
fn pyhf_modifier_data(kind: &str, name: &str, modifier: &Value) -> Result<Vec<f64>, String> {
    let data = modifier
        .get("data")
        .ok_or_else(|| format!("import_pyhf_json: {kind} '{name}' missing 'data'"))?;
    parse_f64_vec(data, format_args!("{kind}[{name}].data"))
}

fn check_pyhf_bins(kind: &str, name: &str, n: usize, expected: usize) -> Result<(), String> {
    if n != expected {
        return Err(format!(
            "import_pyhf_json: {kind} '{name}' has {n} bins, expected {expected}"
        ));
    }
    Ok(())
}

impl<'a> PyhfSample<'a> {
    /// Read a sample of a channel whose bins are `bins`. Its cells come after `n_cells` others.
    fn read(
        sample: &'a Value,
        channel: &'a str,
        bins: &Range<usize>,
        n_cells: usize,
        params: &mut PyhfParams<'a>,
    ) -> Result<(&'a str, Self), String> {
        let nb = bins.len();
        let name = sample["name"]
            .as_str()
            .ok_or_else(|| format!("import_pyhf_json: sample in '{channel}' missing 'name'"))?;
        let ctx = format!("import_pyhf_json: sample '{name}' in '{channel}'");
        let data = sample
            .get("data")
            .ok_or_else(|| format!("{ctx} missing 'data'"))?;
        let data = parse_f64_vec(
            data,
            format_args!("channels[{channel}].samples[{name}].data"),
        )?;
        if data.len() != nb {
            return Err(format!(
                "{ctx} has {} bins, observation has {nb}",
                data.len()
            ));
        }
        let list = sample.get("modifiers");
        if list.is_some_and(|list| !list.is_array()) {
            return Err(format!("{ctx} field 'modifiers' must be an array"));
        }
        let mut modifiers = Vec::new();
        for (i, modifier) in list.into_iter().flat_map(items).enumerate() {
            let on_sample = format!("on sample '{name}' in '{channel}'");
            if !modifier.is_object() {
                return Err(format!(
                    "import_pyhf_json: modifier[{i}] {on_sample} must be an object"
                ));
            }
            let raw_type = modifier["type"].as_str().ok_or_else(|| {
                format!("import_pyhf_json: modifier[{i}] {on_sample} missing string 'type'")
            })?;
            let modifier_name = modifier["name"].as_str().filter(|name| !name.is_empty());
            let modifier_name = modifier_name.ok_or_else(|| {
                format!(
                    "import_pyhf_json: modifier[{i}] ('{raw_type}') {on_sample} missing non-empty string 'name'"
                )
            })?;
            let kind = Hs3ModifierKind::from_name(raw_type).ok_or_else(|| {
                format!("import_pyhf_json: unsupported modifier type '{raw_type}' on '{name}'")
            })?;
            params.add_modifier(kind, modifier_name, modifier, &data)?;
            modifiers.push((kind, modifier_name, modifier));
        }
        let sample = Self {
            channel,
            bins: bins.clone(),
            cells: n_cells..n_cells + nb,
            data,
            modifiers,
        };
        Ok((name, sample))
    }
}

/// Builds a model from the samples of a pyhf workspace.
struct PyhfImporter<'a> {
    configs: HashMap<&'a str, PyhfParamConfig>,
    poi: &'a str,
    poi_index: usize,
    model: ModelBuilder,
    /// The effective MC event count of each `shapesys` parameter.
    shapesys_counts: HashMap<usize, f64>,
    // Names for the approximation warnings
    asymmetric_normsys: NameList,
    staterror_channels: NameList,
    ignored_configs: NameList,
}

impl PyhfImporter<'_> {
    /// Set the default constraints, values and bounds of all parameters, and then what the
    /// measurement says about them, in the order of the parameters (REV-ARCH-15).
    fn set_params(&mut self, lumi: &HashSet<&str>, unconstrained: &HashSet<String>) {
        let n_lnn = self.model.structure.n_lnn;
        let first_other = n_lnn + self.model.structure.n_rp;
        self.model.overlay.constraints = (0..n_lnn).map(unit_gaussian).collect();
        for k in (n_lnn..first_other).chain([self.poi_index]) {
            self.model.overlay.initial[k] = 1.0;
            self.model.overlay.bounds[k] = NON_NEGATIVE;
        }
        for k in 0..self.model.overlay.names.len() {
            let name = self.model.overlay.names[k].clone();
            // Supports both scalar parameter names and per-bin vector configs (`<base>_bin<loc>`).
            let of_bin = || {
                let (base, loc) = name.rsplit_once("_bin")?;
                Some((self.configs.get(base)?, loc.parse().ok()?))
            };
            let config = self.configs.get(name.as_str()).map(|config| (config, 0));
            let Some((config, loc)) = config.or_else(of_bin) else {
                continue;
            };
            let overlay = &mut self.model.overlay;
            if let Some(value) = value_for_bin(&config.inits, loc) {
                overlay.initial[k] = value;
            }
            if let Some(bounds) = value_for_bin(&config.bounds, loc) {
                overlay.bounds[k] = bounds;
            }
            if config.is_fixed {
                overlay.constant.push(k);
            }

            // `PHYS-09`: Never attach a Gaussian constraint to unconstrained `normfactor`/`shapefactor`
            // modifiers (pyhf's unconstrained paramset ignores `auxdata`/`sigmas`), and default missing
            // `auxdata` per modifier type (0.0 for normsys/histosys, 1.0 for lumi/shapesys).
            if unconstrained.contains(&name) && !lumi.contains(name.as_str()) {
                if config.sigmas.is_some() || config.auxdata.is_some() {
                    self.ignored_configs.add(&name);
                }
                continue;
            }
            let value = |values: &Option<Vec<f64>>| value_for_bin(values.as_ref()?, loc);
            let observed = value(&config.auxdata);
            if let Some(observed) = observed {
                overlay.gobs[k] = observed;
                if let Some(constraint) = overlay.constraints.iter_mut().find(|c| c.index == k) {
                    constraint.mean = observed;
                }
            }
            let is_shapesys = k >= first_other && k != self.poi_index;
            if let Some(sigma) = value(&config.sigmas).filter(|_| !is_shapesys) {
                let mean = observed.unwrap_or(if k < n_lnn { 0.0 } else { 1.0 });
                overlay.gobs[k] = mean;
                self.model.set_constraint(k, mean, (sigma, sigma));
            }
        }
    }

    fn add_sample(&mut self, sample: &PyhfSample<'_>) -> Result<(), String> {
        let nb = sample.data.len();
        let mut morphs: Vec<Morph> = Vec::new();
        let mut staterror: Vec<f64> = Vec::new();
        for &(kind, name, modifier) in &sample.modifiers {
            let param = self.model.param(name);
            match kind {
                Hs3ModifierKind::NormFactor if name == self.poi => {
                    let scale = YieldScale::Param(self.poi_index);
                    self.model.structure.cell_yield_scale[sample.cells.clone()].fill(scale);
                }
                Hs3ModifierKind::NormFactor | Hs3ModifierKind::Lumi => {
                    let Some(k) = param else {
                        continue;
                    };
                    for cell in sample.cells.clone() {
                        self.model.scale_by_rate_param(cell, k);
                    }
                    if kind == Hs3ModifierKind::Lumi {
                        self.check_lumi(name, k)?;
                    }
                }
                Hs3ModifierKind::ShapeFactor => {
                    for (loc, cell) in sample.cells.clone().enumerate() {
                        if let Some(k) = self.model.param(&bin_param_name(name, loc)) {
                            self.model.scale_by_rate_param(cell, k);
                        }
                    }
                }
                Hs3ModifierKind::NormSys => {
                    if let Some(k) = param.filter(|&k| k < self.model.structure.n_lnn) {
                        self.add_normsys(sample, name, k, &modifier["data"])?;
                    }
                }
                Hs3ModifierKind::HistoSys => {
                    let (hi, lo) = read_pyhf_histosys(name, &modifier["data"], nb)?;
                    if let Some(k) = param {
                        morphs.push(morph_between(name, k, &sample.data, &hi, &lo));
                    }
                }
                Hs3ModifierKind::StatError => {
                    staterror = pyhf_modifier_data("staterror", name, modifier)?;
                    check_pyhf_bins("staterror", name, staterror.len(), nb)?;
                    if staterror.iter().any(|&error| error > 0.0) {
                        self.staterror_channels.add(sample.channel);
                    }
                }
                Hs3ModifierKind::ShapeSys => {
                    let deltas = pyhf_modifier_data("shapesys", name, modifier)?;
                    check_pyhf_bins("shapesys", name, deltas.len(), nb)?;
                    for (loc, (&delta, &content)) in deltas.iter().zip(&sample.data).enumerate() {
                        let param = self.model.param(&bin_param_name(name, loc));
                        if let Some(k) = param.filter(|_| delta > 0.0 && content > 0.0) {
                            let n_eff = (content / delta).powi(2);
                            let n_eff = *self.shapesys_counts.entry(k).or_insert(n_eff);
                            let cell = sample.cells.start + loc;
                            self.model.add_poisson_stat(k, cell, n_eff);
                        }
                    }
                }
            }
        }
        self.add_shape(sample, morphs, &staterror);
        Ok(())
    }

    /// Require explicit lumi constraint configuration (sigmas & auxdata) in measurements;
    /// never silently invent a default 0.017 uncertainty (EXT-37).
    fn check_lumi(&self, name: &str, param: usize) -> Result<(), String> {
        let model = &self.model;
        let rate_params = model.structure.n_lnn..model.structure.n_lnn + model.structure.n_rp;
        let has_values = |values: &Option<Vec<f64>>| values.as_ref().is_some_and(|v| !v.is_empty());
        let config = self.configs.get(name);
        let is_configured = config.is_some_and(|c| has_values(&c.sigmas) && has_values(&c.auxdata))
            && model.overlay.constraints.iter().any(|c| c.index == param);
        if rate_params.contains(&param) && !is_configured {
            return Err(format!(
                "import_pyhf_json: 'lumi' modifier '{name}' requires explicit 'sigmas' and 'auxdata' in measurements[0].config.parameters"
            ));
        }
        Ok(())
    }

    fn add_normsys(
        &mut self,
        sample: &PyhfSample<'_>,
        name: &str,
        param: usize,
        data: &Value,
    ) -> Result<(), String> {
        let missing = |what: &str| format!("import_pyhf_json: normsys '{name}' missing '{what}'");
        if !data.is_object() {
            return Err(missing("data"));
        }
        let hi = data["hi"].as_f64().ok_or_else(|| missing("hi"))?;
        let lo = data["lo"].as_f64().ok_or_else(|| missing("lo"))?;
        if !(hi > 0.0 && lo > 0.0) {
            return Err(format!(
                "import_pyhf_json: normsys '{name}' requires hi > 0 and lo > 0"
            ));
        }
        let (log_hi, log_lo) = (hi.ln(), -lo.ln());
        if (log_hi - log_lo).abs() > 1e-9 {
            self.asymmetric_normsys.add(name);
        }
        let entries = sample.cells.clone().map(|c| (c as u32, log_hi, log_lo));
        self.model.lnn_entries[param].extend(entries);
        Ok(())
    }

    /// Set the relative MC errors of a sample, and give it a template if it has shape variations or
    /// if its MC error in bins without yield would be lost.
    fn add_shape(&mut self, sample: &PyhfSample<'_>, morphs: Vec<Morph>, staterror: &[f64]) {
        let total: f64 = sample.data.iter().sum();
        let mut bins = staterror.iter().zip(&sample.data);
        let has_error_without_yield = bins.any(|(&error, &yield_)| error > 0.0 && yield_ <= 0.0);
        let model = &mut self.model.structure;
        let integral = if total > 0.0 { total } else { 1.0 };
        let needs_template = !morphs.is_empty() || (has_error_without_yield && total > 0.0);
        if needs_template {
            model.rate[sample.cells.clone()].fill(integral);
        }
        let mut rel_err = vec![0.0; sample.data.len()];
        for (loc, &error) in staterror.iter().enumerate().filter(|(_, &e)| e > 0.0) {
            self.model.overlay.bb[sample.bins.start + loc] = true;
            let cell = sample.cells.start + loc;
            if model.rate[cell] > 0.0 {
                rel_err[loc] = error / model.rate[cell];
                model.rel_err[cell] = rel_err[loc];
            }
        }
        if needs_template {
            let cells = sample.cells.clone().collect();
            let mut template = unnormalized_template(cells, sample.data.clone(), integral, rel_err);
            template.morphs = morphs;
            model.templates.push(template);
        }
    }

    fn warnings(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        let mut warn = |names: &NameList, before: &str, after: &str| {
            if !names.names.is_empty() {
                warnings.push(format!("{before} [{}] {after}", names.names.join(", ")));
            }
        };
        warn(
            &self.asymmetric_normsys,
            "pyhf import approximation: asymmetric normsys systematic(s)",
            "imported as Combine AsymPow lnN \
             (Combine uses log-normal smoothstep in |theta|<0.5 vs pyhf's code4 polynomial interpolation in |alpha|<1)",
        );
        warn(
            &self.staterror_channels,
            "pyhf import approximation: staterror in channel(s)",
            "imported as Combine Barlow-Beeston-lite autoMCStats \
             (Combine recomputes relative MC error dynamically as yields scale with mu vs pyhf's fixed nominal relative error; \
             per-sample staterror modifiers in the same channel are merged per bin)",
        );
        warn(
            &self.ignored_configs,
            "pyhf import: ignored 'sigmas'/'auxdata' on unconstrained modifier(s)",
            "(normfactor/shapefactor parameters are unconstrained in pyhf)",
        );
        warnings
    }
}

fn read_pyhf_histosys(name: &str, data: &Value, nb: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    let missing = |what: &str| format!("import_pyhf_json: histosys '{name}' missing '{what}'");
    if !data.is_object() {
        return Err(missing("data"));
    }
    let side = |key: &str| {
        let values = data.get(key).ok_or_else(|| missing(key))?;
        parse_f64_vec(values, format_args!("histosys[{name}].{key}"))
    };
    let (hi, lo) = (side("hi_data")?, side("lo_data")?);
    if hi.len() != nb || lo.len() != nb {
        return Err(format!(
            "import_pyhf_json: histosys '{name}' length mismatch (got {}/{}, expected {nb})",
            hi.len(),
            lo.len()
        ));
    }
    Ok((hi, lo))
}

/// Import an ATLAS/HEPData `pyhf` JSON workspace directly into a runnable [`Model`], returning
/// both the imported model and explicit approximation/diagnostic warnings (`PHYS-13`).
///
/// Supports `channels`, `samples`, `observations`, `measurements` (`poi`, `parameters` with
/// `inits`, `bounds`, `fixed`, `auxdata`, `sigmas`), and all standard `pyhf` modifiers:
/// - `normfactor` (POI signal scaling or free `rateParam`)
/// - `normsys` (Gaussian log-normal `lnN` nuisance)
/// - `histosys` (correlated bin-by-bin shape morphing `Template`)
/// - `staterror` (merged bin-level Barlow-Beeston-lite `autoMCStats`)
/// - `shapesys` (uncorrelated per-bin Poisson-constrained MC stat / `gmN`)
/// - `lumi` (luminosity `rateParam` with Gaussian constraint from `measurements` config)
/// - `shapefactor` (unconstrained per-bin multiplicative factors)
pub fn import_pyhf_json_with_warnings(json_str: &str) -> Result<(Model, Vec<String>), String> {
    let root: Value = serde_json::from_str(json_str)
        .map_err(|e| format!("import_pyhf_json: invalid JSON: {e}"))?;
    if !root.is_object() {
        return Err("import_pyhf_json: top-level JSON must be an object".into());
    }
    let channels = root["channels"]
        .as_array()
        .ok_or("import_pyhf_json: missing 'channels' array")?;
    if channels.is_empty() {
        return Err("import_pyhf_json: 'channels' array is empty".into());
    }
    let observations = root["observations"]
        .as_array()
        .ok_or("import_pyhf_json: missing 'observations' array")?;
    let mut observation_of: HashMap<&str, Vec<f64>> = HashMap::new();
    for observation in observations {
        let name = observation["name"]
            .as_str()
            .ok_or("import_pyhf_json: observation missing 'name'")?;
        let data = observation
            .get("data")
            .ok_or_else(|| format!("import_pyhf_json: observation '{name}' missing 'data'"))?;
        let data = parse_f64_vec(data, format_args!("observations[{name}].data"))?;
        observation_of.insert(name, data);
    }
    let (poi, configs) = read_pyhf_measurement(&root)?;

    // Pass 1: build bins, observations, cells, and discover all parameters
    let mut bins = Bins::default();
    let mut cells: Vec<(String, String)> = Vec::new();
    let mut cell_bin: Vec<usize> = Vec::new();
    let mut samples: Vec<PyhfSample<'_>> = Vec::new();
    let mut params = PyhfParams {
        names: ParamNames::default(),
        poi,
        lumi: HashSet::new(),
        unconstrained: HashSet::from([poi.to_string()]),
    };
    for channel in channels {
        let name = channel["name"]
            .as_str()
            .ok_or("import_pyhf_json: channel missing 'name'")?;
        let channel_samples = channel["samples"]
            .as_array()
            .ok_or_else(|| format!("import_pyhf_json: channel '{name}' missing 'samples'"))?;
        let n_obs = observation_of
            .get(name)
            .ok_or_else(|| format!("import_pyhf_json: missing observation for channel '{name}'"))?;
        if n_obs.is_empty() {
            return Err(format!("import_pyhf_json: channel '{name}' has 0 bins"));
        }
        let channel_bins = bins.add_channel(name, n_obs);
        for sample in channel_samples {
            let (process, sample) =
                PyhfSample::read(sample, name, &channel_bins, cells.len(), &mut params)?;
            for bin in channel_bins.clone() {
                cells.push((bins.names[bin].clone(), process.to_string()));
                cell_bin.push(bin);
            }
            samples.push(sample);
        }
    }
    let has_poi = |sample: &PyhfSample<'_>| {
        let mut modifiers = sample.modifiers.iter();
        modifiers.any(|&(kind, name, _)| kind == Hs3ModifierKind::NormFactor && name == poi)
    };
    if !samples.iter().any(has_poi) {
        return Err(format!(
            "import_pyhf_json: POI '{poi}' is not referenced as a 'normfactor' modifier on any sample in the workspace"
        ));
    }
    // Ensure the POI is not duplicated among the rateParams
    let mut names = params.names;
    names.rate_params.names.retain(|name| name != poi);
    names.others.push(poi);

    // Pass 2: build LnN columns, rate_param maps, templates, BB-lite staterror, and shapesys CellStats
    let mut model = ModelBuilder::new(bins, cells, cell_bin, names);
    for sample in &samples {
        let structure = &mut model.structure;
        structure.rate[sample.cells.clone()].copy_from_slice(&sample.data);
        structure.is_signal[sample.cells.clone()].fill(has_poi(sample));
    }
    let poi_index = model.overlay.names.len() - 1;
    model.overlay.poi = poi.to_string();
    model.overlay.pois = vec![poi_index];
    let mut importer = PyhfImporter {
        configs,
        poi,
        poi_index,
        model,
        shapesys_counts: HashMap::new(),
        asymmetric_normsys: NameList::default(),
        staterror_channels: NameList::default(),
        ignored_configs: NameList::default(),
    };
    importer.set_params(&params.lumi, &params.unconstrained);
    for sample in &samples {
        importer.add_sample(sample)?;
    }
    let warnings = importer.warnings();
    Ok((importer.model.finish(), warnings))
}

/// Import an ATLAS/HEPData `pyhf` JSON workspace directly into a runnable [`Model`].
///
/// Thin wrapper around [`import_pyhf_json_with_warnings`]; callers that want to surface
/// pyhf-to-Combine approximation warnings should call [`import_pyhf_json_with_warnings`] directly.
pub fn import_pyhf_json(json_str: &str) -> Result<Model, String> {
    import_pyhf_json_with_warnings(json_str).map(|(m, _)| m)
}
