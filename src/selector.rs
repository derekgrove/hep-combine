//! Combine `v11.1.0` Parameter Selector DSL & CLI Precedence Engine (`Combine.cc:473-805`, `utils.cc:748-890`).
//!
//! Supports selecting both regular model parameters (`Model::names`) and active merged Barlow-Beeston-lite
//! `autoMCStats` bin parameters (`Model::bb_names`: `prop_bin<channel>_bin<idx>`):
//!
//! - Literal names (`lumi`, `prop_binch1_bin0`)
//! - `rgx{pattern}` — full-string anchored regular expression (`std::regex_match` semantics: `^(?:pattern)$`)
//!   over active nuisances (for `--freezeParameters`/`--floatParameters`) or all parameters (for `--setParameters`/`--setParameterRanges`)
//! - `var{pattern}` — full-string anchored regular expression over all model variables (POIs, nuisances, `rateParam`, `extArg`, `prop_bin*`)
//! - `all` — all active nuisances (or all parameters in `AllParams` scope)
//! - `allConstrainedNuisances` — all constrained nuisances & `autoMCStats` bin parameters (excluding POIs and unconstrained `rateParam`/`extArg`/`flatParam`)
//! - Nuisance groups (`--freezeNuisanceGroups grp,^grp2,autoMCStats`) with complement `^group`
//! - Attribute selection (`--freezeWithAttributes group_theory,flatParam,forBarlowBeeston,...`)
//! - Exact Combine `v11.1.0` precedence order, including `v10.5.1+` PR `#1209` strict out-of-range errors on `--setParameters`.

use std::collections::HashSet;

use regex::Regex;

use crate::model::Model;
use crate::snapshot::Snapshot;

/// Reference to either a regular parameter in `Model::names` or an active merged Barlow-Beeston-lite
/// bin parameter in `Model::bb_names` (`Model::bb[bin] == true`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ParamRef {
    /// Index into `Model::names`.
    Param(usize),
    /// Bin index into `Model::bins` / `Model::bb_names` (only valid when `Model::bb[bin]` is true).
    BbBin(usize),
}

impl ParamRef {
    /// The parameter's name in `model`.
    pub fn name<'a>(&self, model: &'a Model) -> &'a str {
        match *self {
            ParamRef::Param(k) => &model.names[k],
            ParamRef::BbBin(b) => &model.bb_names[b],
        }
    }

    /// The parameter's current initial/held value in `model`.
    pub fn value(&self, model: &Model) -> f64 {
        match *self {
            ParamRef::Param(k) => model.initial[k],
            ParamRef::BbBin(b) => model.bb_frozen[b].unwrap_or(model.bb_initial[b]),
        }
    }

    /// The parameter's effective `(min, max)` bounds in `model`.
    pub fn bounds(&self, model: &Model) -> (f64, f64) {
        match *self {
            ParamRef::Param(k) => model.bounds[k],
            ParamRef::BbBin(b) => model.bb_effective_bounds(b),
        }
    }

    /// Whether this parameter is currently frozen/constant in `model`.
    pub fn is_frozen(&self, model: &Model) -> bool {
        match *self {
            ParamRef::Param(k) => model.constant.contains(&k),
            ParamRef::BbBin(b) => model.bb_frozen[b].is_some(),
        }
    }
}

/// Search universe for `rgx{...}` and `all` tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectorScope {
    /// Nuisance parameters only (matches Combine's `--freezeParameters` / `--floatParameters` `rgx{...}`).
    Nuisances,
    /// All model parameters including POIs, `rateParam`s, `extArg`s, and `prop_bin*`
    /// (matches Combine's `--setParameters` / `--setParameterRanges` `rgx{...}` and `var{...}`).
    AllParams,
}

/// The bins with an active merged `autoMCStats` parameter.
fn mc_stat_bins(model: &Model) -> impl Iterator<Item = ParamRef> + '_ {
    let bins = (0..model.bins.len()).filter(|&b| model.bb[b]);
    bins.map(ParamRef::BbBin)
}

/// Every parameter in `model`: all `Model::names` followed by all active merged `autoMCStats` `prop_bin*` bins.
pub fn all_params(model: &Model) -> Vec<ParamRef> {
    let params = (0..model.names.len()).map(ParamRef::Param);
    params.chain(mc_stat_bins(model)).collect()
}

/// Whether parameter `k` in `model.names` belongs to Combine's constrained/systematic nuisance set
/// (`mc->GetNuisanceParameters()`): `lnN`, `lnU`, `shape*`, `gmN`, `param`, per-process `cell_stats`,
/// excluding current POIs and parameters with `ignoreConstraint`.
/// Unconstrained `rateParam` / `extArg` / `flatParam` parameters are NOT included.
pub fn is_model_nuisance(model: &Model, k: usize) -> bool {
    if model.pois.contains(&k) || model.is_constraint_ignored(k) {
        return false;
    }
    model.is_constrained(k) || model.is_flat(k)
}

/// All systematic/constrained nuisances in `model` (including active merged BB-lite `prop_bin*` bins),
/// regardless of whether they are currently frozen.
pub fn all_nuisances(model: &Model) -> Vec<ParamRef> {
    let nuisances = (0..model.names.len()).filter(|&k| is_model_nuisance(model, k));
    let nuisances = nuisances.map(ParamRef::Param);
    nuisances.chain(mc_stat_bins(model)).collect()
}

/// All currently unfrozen systematic/constrained nuisances in `model`.
pub fn active_nuisances(model: &Model) -> Vec<ParamRef> {
    let mut nuisances = all_nuisances(model);
    nuisances.retain(|p| !p.is_frozen(model));
    nuisances
}

/// Standard Combine RooFit-style attributes plus any custom attributes on `p` (queried by `--freezeWithAttributes`).
pub fn param_attributes(model: &Model, p: ParamRef) -> Vec<String> {
    let name = p.name(model);
    let groups = model.groups.iter();
    let groups = groups.filter(|(_, members)| members.iter().any(|m| m == name));
    let mut attributes: Vec<String> = groups.map(|(group, _)| format!("group_{group}")).collect();
    let standard = match p {
        ParamRef::Param(k) => {
            let is_poi = model.pois.contains(&k);
            let has_constraint = !model.is_constraint_ignored(k);
            let is_gaussian = model.constraints.iter().any(|c| c.index == k);
            vec![
                ("POI", is_poi),
                ("group_POI", is_poi),
                ("flatParam", model.is_flat_param(k)),
                (
                    "optimizeBounds",
                    has_constraint && model.is_gaussian_nuisance(k),
                ),
                ("createGaussianConstraint", has_constraint && is_gaussian),
                (
                    "createPoissonConstraint",
                    has_constraint && model.poisson.contains(&k),
                ),
                ("Constant", p.is_frozen(model)),
            ]
        }
        ParamRef::BbBin(_) => vec![
            ("forBarlowBeeston", true),
            ("createGaussianConstraint", true),
            ("optimizeBounds", true),
            ("Constant", p.is_frozen(model)),
        ],
    };
    let standard = standard.into_iter().filter(|(_, applies)| *applies);
    attributes.extend(standard.map(|(attribute, _)| attribute.to_string()));
    if let ParamRef::Param(k) = p {
        for custom in model.param_attributes.get(k).into_iter().flatten() {
            if !attributes.contains(custom) {
                attributes.push(custom.clone());
            }
        }
    }
    attributes
}

/// Split `text` on `sep` only at brace depth 0, so regex quantifiers such as `rgx{jes_[0-9]{1,2}}` are preserved
/// intact and unclosed `{` braces fail cleanly instead of looping.
pub fn split_top_level(text: &str, sep: char) -> Result<Vec<&str>, String> {
    let mut parts = Vec::new();
    let mut depth: usize = 0;
    let mut start = 0;
    for (idx, ch) in text.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                if depth == 0 {
                    return Err(format!("unmatched '}}' in selector '{text}'"));
                }
                depth -= 1;
            }
            c if c == sep && depth == 0 => {
                parts.push(&text[start..idx]);
                start = idx + ch.len_utf8();
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err(format!("unclosed '{{' in selector '{text}'"));
    }
    parts.push(&text[start..]);
    Ok(parts)
}

/// Compile a Combine full-string ECMAScript-style regex (`std::regex_match` semantics: anchored `^(?:pattern)$`).
fn compile_full_regex(pattern: &str) -> Result<Regex, String> {
    Regex::new(&format!("^(?:{pattern})$")).map_err(|e| format!("invalid regex '{pattern}': {e}"))
}

/// Extract inner regex pattern if `token` is `prefix{...}` (e.g. `rgx{...}` or `var{...}`).
fn unwrap_braced<'a>(token: &'a str, prefix: &str) -> Result<Option<&'a str>, String> {
    let Some(rest) = token.strip_prefix(prefix) else {
        return Ok(None);
    };
    let Some(open) = rest.strip_prefix('{') else {
        return Ok(None);
    };
    let inner = open.strip_suffix('}');
    inner
        .map(Some)
        .ok_or_else(|| format!("unclosed '{prefix}{{...}}' selector in '{token}'"))
}

/// The parts of a list without the spaces around them; empty ones are left out.
fn tokens<'a>(parts: impl IntoIterator<Item = &'a str>) -> impl Iterator<Item = &'a str> {
    let parts = parts.into_iter().map(str::trim);
    parts.filter(|token| !token.is_empty())
}

/// Parameters in the order in which they were added, each once.
#[derive(Default)]
struct Picked {
    in_order: Vec<ParamRef>,
    seen: HashSet<ParamRef>,
}

impl Extend<ParamRef> for Picked {
    fn extend<T: IntoIterator<Item = ParamRef>>(&mut self, params: T) {
        for p in params {
            if self.seen.insert(p) {
                self.in_order.push(p);
            }
        }
    }
}

/// Look up a literal parameter name across `Model::names` and active `Model::bb_names`.
pub fn lookup_literal(model: &Model, name: &str) -> Option<ParamRef> {
    let param = model.index(name).map(ParamRef::Param);
    param.or_else(|| model.bb_index(name).map(ParamRef::BbBin))
}

/// Resolve a comma-separated Combine selector expression (`literal`, `rgx{...}`, `var{...}`, `all`,
/// `allConstrainedNuisances`) against `model`, returning deduplicated matched parameters in model order.
pub fn resolve_selector(
    model: &Model,
    expr: &str,
    scope: SelectorScope,
) -> Result<Vec<ParamRef>, String> {
    let nuis = all_nuisances(model);
    resolve_selector_against(model, expr, &nuis, scope, true)
}

/// Like [`resolve_selector`], using an explicit `nuisances` universe (e.g. the remaining active
/// `mc->GetNuisanceParameters()` during Combine precedence execution) and configurable `strict_literals`.
pub fn resolve_selector_against(
    model: &Model,
    expr: &str,
    nuisances: &[ParamRef],
    scope: SelectorScope,
    strict_literals: bool,
) -> Result<Vec<ParamRef>, String> {
    let all = all_params(model);
    let in_scope = match scope {
        SelectorScope::Nuisances => nuisances,
        SelectorScope::AllParams => &all,
    };
    let matching = |pattern: &str, among: &[ParamRef]| -> Result<Vec<ParamRef>, String> {
        let regex = compile_full_regex(pattern)?;
        let mut matching = among.to_vec();
        matching.retain(|p| regex.is_match(p.name(model)));
        Ok(matching)
    };
    let mut picked = Picked::default();
    for token in tokens(split_top_level(expr, ',')?) {
        if token == "all" {
            picked.extend(in_scope.iter().copied());
        } else if token == "allConstrainedNuisances" {
            picked.extend(nuisances.iter().copied());
        } else if let Some(pattern) = unwrap_braced(token, "rgx")? {
            picked.extend(matching(pattern, in_scope)?);
        } else if let Some(pattern) = unwrap_braced(token, "var")? {
            picked.extend(matching(pattern, &all)?);
        } else {
            let literal = lookup_literal(model, token);
            if literal.is_none() && strict_literals {
                return Err(format!("unknown parameter '{token}'"));
            }
            picked.extend(literal);
        }
    }
    Ok(picked.in_order)
}

/// Resolve the members of a single named nuisance group (without `^` complement prefix).
/// Supports datacard `group` entries plus Combine's built-in `autoMCStats` and `POI` groups.
fn group_members(model: &Model, group_name: &str) -> Result<Vec<ParamRef>, String> {
    match group_name {
        "autoMCStats" => {
            let of_cells = model.cell_stats.iter().map(|s| ParamRef::Param(s.param));
            Ok(mc_stat_bins(model).chain(of_cells).collect())
        }
        "POI" => Ok(model.pois.iter().copied().map(ParamRef::Param).collect()),
        _ => {
            let group = model.groups.iter().find(|(name, _)| name == group_name);
            let (_, members) =
                group.ok_or_else(|| format!("unknown nuisance group '{group_name}'"))?;
            let members = members.iter();
            Ok(members.filter_map(|m| lookup_literal(model, m)).collect())
        }
    }
}

/// Resolve a comma-separated `--freezeNuisanceGroups` expression (`grp`, `^grp` complement, `autoMCStats`, `POI`)
/// against `nuisances`.
///
/// Mirrors Combine's sequential semantics (`Combine.cc:700-738`): each `^grp` takes the complement of `grp` within
/// the remaining `nuisances` set (safely handling an empty nuisance set, fixing Combine `v11.1.0`'s null-pointer crash).
pub fn resolve_group(
    model: &Model,
    group_expr: &str,
    nuisances: &[ParamRef],
) -> Result<Vec<ParamRef>, String> {
    let mut remaining = nuisances.to_vec();
    let mut picked = Picked::default();
    for token in tokens(group_expr.split(',')) {
        let complement_of = token.strip_prefix('^');
        let mut selected = group_members(model, complement_of.unwrap_or(token))?;
        if complement_of.is_some() {
            let members: HashSet<ParamRef> = selected.into_iter().collect();
            selected = remaining.clone();
            selected.retain(|p| !members.contains(p));
        }
        picked.extend(selected);
        remaining.retain(|p| !picked.seen.contains(p));
    }
    Ok(picked.in_order)
}

/// Resolve a comma-separated `--freezeWithAttributes` expression against `nuisances`.
pub fn resolve_attributes(model: &Model, attr_expr: &str, nuisances: &[ParamRef]) -> Vec<ParamRef> {
    let mut picked = Picked::default();
    for wanted in tokens(attr_expr.split(',')) {
        let has_it = |p: &ParamRef| param_attributes(model, *p).iter().any(|a| a == wanted);
        picked.extend(nuisances.iter().copied().filter(has_it));
    }
    picked.in_order
}

/// Configuration capturing Combine `v11.1.0` parameter, range, snapshot, POI, and freeze/float CLI controls.
#[derive(Debug, Clone, Default)]
pub struct ParamConfig {
    /// Step 1: `--rMin` override for primary POI (`model.primary_poi()`).
    pub r_min: Option<f64>,
    /// Step 1: `--rMax` override for primary POI (`model.primary_poi()`).
    pub r_max: Option<f64>,
    /// Step 2: Optional snapshot loaded via `--snapshotName`.
    pub snapshot: Option<Snapshot>,
    /// Step 2: `--overrideSnapshotMass`: keep `mass` instead of snapshot's mass.
    pub override_snapshot_mass: bool,
    /// Mass hypothesis (`-m`), updated by snapshot unless `override_snapshot_mass` is true.
    pub mass: Option<f64>,
    /// Step 3: `--setParameterRanges` expressions (`name=lo,hi[:rgx{pat}=lo,hi...]`, supports `-inf,inf`).
    pub set_parameter_ranges: Vec<String>,
    /// Step 4: `--setParameters` expressions (`name=val[,rgx{pat}=val,mask_ch=1...]`).
    pub set_parameters: Vec<String>,
    /// Step 4: Combine `v10.5.1+` PR `#1209` default (`false`) returns `Err` on out-of-range `--setParameters`.
    /// Set `true` only to emulate legacy `v10.3.1` silent clamping.
    pub clamp_v10_3: bool,
    /// Step 5: `--redefineSignalPOIs` (comma-separated POI names; promotes and sets `ignoreConstraint`).
    pub redefine_signal_pois: Vec<String>,
    /// Step 6a: `--floatParameters` expressions (`all`, `rgx{...}`, `var{...}`, literal names).
    pub float_parameters: Vec<String>,
    /// Step 6b: `--freezeParameters` expressions (`allConstrainedNuisances`, `rgx{...}`, `var{...}`, literal names).
    pub freeze_parameters: Vec<String>,
    /// Step 6c: `--freezeNuisanceGroups` expressions (`grp`, `^grp`, `autoMCStats`).
    pub freeze_nuisance_groups: Vec<String>,
    /// Step 6d: `--freezeWithAttributes` expressions (`group_theory`, `flatParam`, `forBarlowBeeston`, ...).
    pub freeze_with_attributes: Vec<String>,
    /// Step 6e: `--floatAllNuisances`: float all remaining non-removed nuisances (cannot override Steps 6b-6d).
    pub float_all_nuisances: bool,
}

/// Summary of what [`apply_combine_v11_config`] applied to `model`.
#[derive(Debug, Clone, PartialEq)]
pub struct AppliedConfig {
    /// Effective mass after snapshot + `--overrideSnapshotMass`.
    pub mass: Option<f64>,
    /// Remaining active nuisances after freezes (equivalent to Combine's `mc->GetNuisanceParameters()`).
    pub active_nuisances: Vec<ParamRef>,
    /// Regular parameter indices (`Model::names`) that are frozen/constant after applying config.
    pub frozen_params: Vec<usize>,
    /// Active merged BB-lite bin indices (`Model::bins`) that are frozen after applying config.
    pub frozen_bb_bins: Vec<usize>,
    /// Channels explicitly masked via `mask_<ch>=1`.
    pub masked_channels: Vec<String>,
}

fn parse_bound_end(text: &str, context: &str) -> Result<f64, String> {
    let t = text.trim();
    match t.to_ascii_lowercase().as_str() {
        "-inf" | "-infinity" => Ok(f64::NEG_INFINITY),
        "inf" | "+inf" | "infinity" | "+infinity" => Ok(f64::INFINITY),
        _ => match t.parse::<f64>() {
            Ok(v) if v.is_finite() => Ok(v),
            _ => Err(format!("{context}: invalid bound '{text}'")),
        },
    }
}

fn parse_finite_val(text: &str, context: &str) -> Result<f64, String> {
    match text.trim().parse::<f64>() {
        Ok(v) if v.is_finite() => Ok(v),
        _ => Err(format!("{context}: invalid number '{text}'")),
    }
}

fn freeze(model: &mut Model, p: ParamRef) {
    match p {
        ParamRef::Param(k) => {
            if !model.constant.contains(&k) {
                model.constant.push(k);
            }
        }
        ParamRef::BbBin(b) => {
            model.bb_frozen[b] = Some(p.value(model));
        }
    }
}

fn float(model: &mut Model, p: ParamRef) {
    match p {
        ParamRef::Param(k) => model.constant.retain(|&c| c != k),
        ParamRef::BbBin(b) => model.bb_frozen[b] = None,
    }
}

/// Apply [`ParamConfig`] to `model` in Combine `v11.1.0`'s exact precedence order (`Combine.cc:473-805`):
///
/// 1. `--rMin` / `--rMax` applied to primary POI (+ midpoint reset if either is set and bounds are finite)
/// 2. `--snapshotName` reload (updating mass unless `--overrideSnapshotMass`)
/// 3. `--setParameterRanges` (with `rgx{...}` / `var{...}` and `-inf,inf`; leaves parameter values unchanged)
/// 4. `--setParameters` (with `rgx{...}` / `var{...}` and `mask_<ch>=1`; strictly returns `Err` on out-of-range
///    per Combine `v10.5.1+` PR `#1209`, unless `clamp_v10_3` is `true`)
/// 5. `--redefineSignalPOIs` (promotes POIs, sets `ignoreConstraint`, forces all POIs floating)
/// 6. `--floatParameters` -> `--freezeParameters` -> `--freezeNuisanceGroups` -> `--freezeWithAttributes`
///    -> `--floatAllNuisances` (freezing removes parameters from the active nuisance set so `--floatAllNuisances`
///    cannot undo an earlier freeze on the same CLI, matching `Combine.cc:626-805`).
pub fn apply_combine_v11_config(
    model: &mut Model,
    cfg: &ParamConfig,
) -> Result<AppliedConfig, String> {
    if cfg.r_min.is_some() || cfg.r_max.is_some() {
        set_poi_range(model, cfg.r_min, cfg.r_max)?;
    }

    let mut mass = cfg.mass;
    if let Some(snapshot) = &cfg.snapshot {
        let of_snapshot = snapshot.apply(model, cfg.override_snapshot_mass)?;
        if !cfg.override_snapshot_mass {
            mass = of_snapshot.or(mass);
        }
    }

    for expr in &cfg.set_parameter_ranges {
        set_ranges(model, expr)?;
    }
    let mut masked_channels = Vec::new();
    for expr in &cfg.set_parameters {
        set_values(model, expr, cfg.clamp_v10_3, &mut masked_channels)?;
    }

    redefine_pois(model, &cfg.redefine_signal_pois)?;
    // Always reset all current POIs to floating (post-fit snapshots may have them frozen)
    for k in model.pois.clone() {
        float(model, ParamRef::Param(k));
    }

    // Active nuisance set (`mc->GetNuisanceParameters()`): starts with all non-POI, non-ignored nuisances
    // (including ones frozen in a snapshot, so `--floatParameters all` or `--floatAllNuisances` can unfreeze them,
    // while the freezes remove them from the active set as in `Combine.cc:665-755`).
    let mut active = all_nuisances(model);
    let in_nuisances = |model: &Model, expr: &str, active: &[ParamRef]| {
        resolve_selector_against(model, expr, active, SelectorScope::Nuisances, true)
    };
    for expr in &cfg.float_parameters {
        for p in in_nuisances(model, expr, &active)? {
            float(model, p);
        }
    }
    let freeze_all = |model: &mut Model, active: &mut Vec<ParamRef>, params: Vec<ParamRef>| {
        for &p in &params {
            freeze(model, p);
        }
        let frozen: HashSet<ParamRef> = params.into_iter().collect();
        active.retain(|p| !frozen.contains(p));
    };
    for expr in &cfg.freeze_parameters {
        let params = in_nuisances(model, expr, &active)?;
        freeze_all(model, &mut active, params);
    }
    for expr in &cfg.freeze_nuisance_groups {
        let params = resolve_group(model, expr, &active)?;
        freeze_all(model, &mut active, params);
    }
    for expr in &cfg.freeze_with_attributes {
        let params = resolve_attributes(model, expr, &active);
        freeze_all(model, &mut active, params);
    }
    if cfg.float_all_nuisances {
        for &p in &active {
            float(model, p);
        }
    }

    let mut frozen_params = model.constant.clone();
    frozen_params.sort_unstable();
    frozen_params.dedup();
    let is_frozen_bin = |&b: &usize| model.bb[b] && model.bb_frozen[b].is_some();
    Ok(AppliedConfig {
        mass,
        active_nuisances: active,
        frozen_params,
        frozen_bb_bins: (0..model.bins.len()).filter(is_frozen_bin).collect(),
        masked_channels,
    })
}

/// `--rMin` / `--rMax`: the range of the primary POI, which then starts in the middle of it.
fn set_poi_range(model: &mut Model, min: Option<f64>, max: Option<f64>) -> Result<(), String> {
    let k = model.primary_poi();
    let (lo, hi) = model.bounds[k];
    let (lo, hi) = (min.unwrap_or(lo), max.unwrap_or(hi));
    if lo.is_nan() || hi.is_nan() || lo > hi {
        return Err(format!(
            "--rMin/--rMax: invalid range [{lo}, {hi}] for primary POI '{}'",
            model.names[k]
        ));
    }
    model.bounds[k] = (lo, hi);
    model.initial[k] = if lo.is_finite() && hi.is_finite() {
        0.5 * (lo + hi)
    } else {
        model.initial[k].clamp(lo, hi)
    };
    Ok(())
}

/// `--setParameterRanges`: `selector=lo,hi` separated by colons.
fn set_ranges(model: &mut Model, expr: &str) -> Result<(), String> {
    for part in tokens(split_top_level(expr, ':')?) {
        let expected = || format!("--setParameterRanges '{part}': expected selector=lo,hi");
        let (selector, range) = part.split_once('=').ok_or_else(expected)?;
        let (lo, hi) = range.split_once(',').ok_or_else(expected)?;
        let lo = parse_bound_end(lo, "--setParameterRanges")?;
        let hi = parse_bound_end(hi, "--setParameterRanges")?;
        if lo > hi {
            return Err(format!(
                "--setParameterRanges '{part}': lower bound {lo} exceeds upper bound {hi}"
            ));
        }
        for p in resolve_selector(model, selector.trim(), SelectorScope::AllParams)? {
            match p {
                ParamRef::Param(k) => model.bounds[k] = (lo, hi),
                ParamRef::BbBin(b) => model.bb_bounds[b] = Some((lo, hi)),
            }
        }
    }
    Ok(())
}

/// `--setParameters`: `selector=value` separated by commas. `mask_<channel>` masks a channel, unless a parameter has
/// that name.
fn set_values(
    model: &mut Model,
    expr: &str,
    clamp: bool,
    masked_channels: &mut Vec<String>,
) -> Result<(), String> {
    let mut set_mask = |model: &mut Model, channel: &str, mask: bool| {
        model.set_channel_masked(channel, mask);
        if !mask {
            masked_channels.retain(|c| c != channel);
        } else if !masked_channels.iter().any(|c| c == channel) {
            masked_channels.push(channel.to_string());
        }
    };
    for part in tokens(split_top_level(expr, ',')?) {
        let (selector, value) = part
            .split_once('=')
            .ok_or_else(|| format!("--setParameters '{part}': expected selector=value"))?;
        let selector = selector.trim();
        let value = parse_finite_val(value, "--setParameters")?;

        let channel = selector.strip_prefix("mask_");
        if let Some(channel) = channel.filter(|_| lookup_literal(model, selector).is_none()) {
            if !(model.channel_of.iter().chain(&model.bins)).any(|name| name == channel) {
                return Err(format!(
                    "--setParameters '{part}': unknown channel '{channel}' for channel mask"
                ));
            }
            set_mask(model, channel, value != 0.0);
            continue;
        }
        if let Some(pattern) = unwrap_braced(selector, "rgx")?.or(unwrap_braced(selector, "var")?) {
            let regex = compile_full_regex(pattern)?;
            let mut channels = model.channel_of.clone();
            channels.dedup();
            channels.retain(|channel| regex.is_match(&format!("mask_{channel}")));
            for channel in channels {
                set_mask(model, &channel, value != 0.0);
            }
        }

        for p in resolve_selector(model, selector, SelectorScope::AllParams)? {
            let (lo, hi) = p.bounds(model);
            if !clamp && (value < lo || value > hi) {
                return Err(format!(
                    "--setParameters: value {value} for parameter '{}' is outside its range [{lo}, {hi}]",
                    p.name(model)
                ));
            }
            let value = if clamp { value.clamp(lo, hi) } else { value };
            match p {
                ParamRef::Param(k) => model.initial[k] = value,
                ParamRef::BbBin(b) => {
                    model.bb_initial[b] = value;
                    model.bb_frozen[b] = model.bb_frozen[b].map(|_| value);
                }
            }
        }
    }
    Ok(())
}

/// `--redefineSignalPOIs`: comma-separated names.
fn redefine_pois(model: &mut Model, names: &[String]) -> Result<(), String> {
    let mut pois = Vec::new();
    for name in tokens(names.iter().flat_map(|list| list.split(','))) {
        let k = model
            .index(name)
            .ok_or_else(|| format!("--redefineSignalPOIs: unknown parameter '{name}'"))?;
        if !pois.contains(&k) {
            pois.push(k);
        }
    }
    if !pois.is_empty() {
        model.redefine_pois(pois)?;
    }
    Ok(())
}
