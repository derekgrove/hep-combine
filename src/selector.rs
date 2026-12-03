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

/// Every parameter in `model`: all `Model::names` followed by all active merged `autoMCStats` `prop_bin*` bins.
pub fn all_params(model: &Model) -> Vec<ParamRef> {
    let mut out: Vec<ParamRef> = (0..model.names.len()).map(ParamRef::Param).collect();
    for b in 0..model.bins.len() {
        if model.bb[b] {
            out.push(ParamRef::BbBin(b));
        }
    }
    out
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
    let mut out = Vec::new();
    for k in 0..model.names.len() {
        if is_model_nuisance(model, k) {
            out.push(ParamRef::Param(k));
        }
    }
    for b in 0..model.bins.len() {
        if model.bb[b] {
            out.push(ParamRef::BbBin(b));
        }
    }
    out
}

/// All currently unfrozen systematic/constrained nuisances in `model`.
pub fn active_nuisances(model: &Model) -> Vec<ParamRef> {
    all_nuisances(model)
        .into_iter()
        .filter(|p| !p.is_frozen(model))
        .collect()
}

/// Standard Combine RooFit-style attributes plus any custom attributes on `p` (queried by `--freezeWithAttributes`).
pub fn param_attributes(model: &Model, p: ParamRef) -> Vec<String> {
    let mut attrs = Vec::new();
    let name = p.name(model);
    for (group, members) in &model.groups {
        if members.iter().any(|m| m == name) {
            attrs.push(format!("group_{group}"));
        }
    }
    match p {
        ParamRef::Param(k) => {
            if model.pois.contains(&k) {
                attrs.push("POI".into());
                attrs.push("group_POI".into());
            }
            if model.is_flat_param(k) {
                attrs.push("flatParam".into());
            }
            if model.is_gaussian_nuisance(k) && !model.is_constraint_ignored(k) {
                attrs.push("optimizeBounds".into());
            }
            if !model.is_constraint_ignored(k) && model.constraints.iter().any(|c| c.index == k) {
                attrs.push("createGaussianConstraint".into());
            }
            if !model.is_constraint_ignored(k) && model.poisson.contains(&k) {
                attrs.push("createPoissonConstraint".into());
            }
            if model.constant.contains(&k) {
                attrs.push("Constant".into());
            }
            if let Some(custom) = model.param_attributes.get(k) {
                for a in custom {
                    if !attrs.contains(a) {
                        attrs.push(a.clone());
                    }
                }
            }
        }
        ParamRef::BbBin(b) => {
            attrs.push("forBarlowBeeston".into());
            attrs.push("createGaussianConstraint".into());
            attrs.push("optimizeBounds".into());
            if model.bb_frozen[b].is_some() {
                attrs.push("Constant".into());
            }
        }
    }
    attrs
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
    Regex::new(&format!("^(?:{pattern})$"))
        .map_err(|e| format!("invalid regex '{pattern}': {e}"))
}

/// Extract inner regex pattern if `token` is `prefix{...}` (e.g. `rgx{...}` or `var{...}`).
fn unwrap_braced<'a>(token: &'a str, prefix: &str) -> Result<Option<&'a str>, String> {
    let Some(rest) = token.strip_prefix(prefix) else {
        return Ok(None);
    };
    if !rest.starts_with('{') {
        return Ok(None);
    }
    let Some(inner) = rest.strip_prefix('{').and_then(|s| s.strip_suffix('}')) else {
        return Err(format!("unclosed '{prefix}{{...}}' selector in '{token}'"));
    };
    Ok(Some(inner))
}

fn push_unique(out: &mut Vec<ParamRef>, seen: &mut HashSet<ParamRef>, p: ParamRef) {
    if seen.insert(p) {
        out.push(p);
    }
}

/// Look up a literal parameter name across `Model::names` and active `Model::bb_names`.
pub fn lookup_literal(model: &Model, name: &str) -> Option<ParamRef> {
    if let Some(k) = model.names.iter().position(|n| n == name) {
        return Some(ParamRef::Param(k));
    }
    model.bb_index(name).map(ParamRef::BbBin)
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
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for raw in split_top_level(expr, ',')? {
        let token = raw.trim();
        if token.is_empty() {
            continue;
        }
        if token == "all" {
            let pool: &[ParamRef] = match scope {
                SelectorScope::Nuisances => nuisances,
                SelectorScope::AllParams => &all,
            };
            for &p in pool {
                push_unique(&mut out, &mut seen, p);
            }
            continue;
        }
        if token == "allConstrainedNuisances" {
            for &p in nuisances {
                push_unique(&mut out, &mut seen, p);
            }
            continue;
        }
        if let Some(pat) = unwrap_braced(token, "rgx")? {
            let re = compile_full_regex(pat)?;
            let pool: &[ParamRef] = match scope {
                SelectorScope::Nuisances => nuisances,
                SelectorScope::AllParams => &all,
            };
            for &p in pool {
                if re.is_match(p.name(model)) {
                    push_unique(&mut out, &mut seen, p);
                }
            }
            continue;
        }
        if let Some(pat) = unwrap_braced(token, "var")? {
            let re = compile_full_regex(pat)?;
            for &p in &all {
                if re.is_match(p.name(model)) {
                    push_unique(&mut out, &mut seen, p);
                }
            }
            continue;
        }
        if let Some(p) = lookup_literal(model, token) {
            push_unique(&mut out, &mut seen, p);
        } else if strict_literals {
            return Err(format!("unknown parameter '{token}'"));
        }
    }
    Ok(out)
}

/// Resolve the members of a single named nuisance group (without `^` complement prefix).
/// Supports datacard `group` entries plus Combine's built-in `autoMCStats` and `POI` groups.
fn group_members(model: &Model, group_name: &str) -> Result<Vec<ParamRef>, String> {
    if group_name == "autoMCStats" {
        let mut out = Vec::new();
        for b in 0..model.bins.len() {
            if model.bb[b] {
                out.push(ParamRef::BbBin(b));
            }
        }
        for s in &model.cell_stats {
            out.push(ParamRef::Param(s.param));
        }
        return Ok(out);
    }
    if group_name == "POI" {
        return Ok(model.pois.iter().copied().map(ParamRef::Param).collect());
    }
    let Some((_, members)) = model.groups.iter().find(|(g, _)| g == group_name) else {
        return Err(format!("unknown nuisance group '{group_name}'"));
    };
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for m in members {
        if let Some(p) = lookup_literal(model, m) {
            push_unique(&mut out, &mut seen, p);
        }
    }
    Ok(out)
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
    let mut remaining: Vec<ParamRef> = nuisances.to_vec();
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for raw in group_expr.split(',') {
        let token = raw.trim();
        if token.is_empty() {
            continue;
        }
        let (complement, name) = match token.strip_prefix('^') {
            Some(rest) => (true, rest),
            None => (false, token),
        };
        let members = group_members(model, name)?;
        let member_set: HashSet<ParamRef> = members.iter().copied().collect();
        let selected: Vec<ParamRef> = if complement {
            remaining
                .iter()
                .copied()
                .filter(|p| !member_set.contains(p))
                .collect()
        } else {
            members
        };
        for p in &selected {
            push_unique(&mut out, &mut seen, *p);
        }
        let selected_set: HashSet<ParamRef> = selected.into_iter().collect();
        remaining.retain(|p| !selected_set.contains(p));
    }
    Ok(out)
}

/// Resolve a comma-separated `--freezeWithAttributes` expression against `nuisances`.
pub fn resolve_attributes(
    model: &Model,
    attr_expr: &str,
    nuisances: &[ParamRef],
) -> Vec<ParamRef> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for raw in attr_expr.split(',') {
        let attr = raw.trim();
        if attr.is_empty() {
            continue;
        }
        for &p in nuisances {
            if param_attributes(model, p).iter().any(|a| a == attr) {
                push_unique(&mut out, &mut seen, p);
            }
        }
    }
    out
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

fn unique_channels(model: &Model) -> Vec<String> {
    let mut out = Vec::new();
    for ch in &model.channel_of {
        if !out.contains(ch) {
            out.push(ch.clone());
        }
    }
    out
}

fn freeze_ref(model: &mut Model, p: ParamRef) {
    match p {
        ParamRef::Param(k) => {
            if !model.constant.contains(&k) {
                model.constant.push(k);
            }
        }
        ParamRef::BbBin(b) => {
            let val = model.bb_frozen[b].unwrap_or(model.bb_initial[b]);
            model.bb_frozen[b] = Some(val);
        }
    }
}

fn float_ref(model: &mut Model, p: ParamRef) {
    match p {
        ParamRef::Param(k) => {
            model.constant.retain(|&c| c != k);
        }
        ParamRef::BbBin(b) => {
            model.bb_frozen[b] = None;
        }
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
    let mut effective_mass = cfg.mass;
    let mut masked_channels = Vec::new();

    // Step 1: --rMin / --rMax (+ midpoint reset)
    if cfg.r_min.is_some() || cfg.r_max.is_some() {
        let r_idx = model.primary_poi();
        let lo = cfg.r_min.unwrap_or(model.bounds[r_idx].0);
        let hi = cfg.r_max.unwrap_or(model.bounds[r_idx].1);
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Err(format!(
                "--rMin/--rMax: invalid range [{lo}, {hi}] for primary POI '{}'",
                model.names[r_idx]
            ));
        }
        model.bounds[r_idx] = (lo, hi);
        if lo.is_finite() && hi.is_finite() {
            model.initial[r_idx] = 0.5 * (lo + hi);
        } else if lo.is_finite() && model.initial[r_idx] < lo {
            model.initial[r_idx] = lo;
        } else if hi.is_finite() && model.initial[r_idx] > hi {
            model.initial[r_idx] = hi;
        }
    }

    // Step 2: --snapshotName reload
    if let Some(snap) = &cfg.snapshot {
        let snap_mass = snap.apply(model, cfg.override_snapshot_mass)?;
        if !cfg.override_snapshot_mass && snap_mass.is_some() {
            effective_mass = snap_mass;
        }
    }

    // Step 3: --setParameterRanges (colon-separated `selector=lo,hi`, supports rgx{...}, var{...}, -inf,inf)
    for expr in &cfg.set_parameter_ranges {
        for part in split_top_level(expr, ':')? {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let (sel, rhs) = part.split_once('=').ok_or_else(|| {
                format!("--setParameterRanges '{part}': expected selector=lo,hi")
            })?;
            let (lo_s, hi_s) = rhs.split_once(',').ok_or_else(|| {
                format!("--setParameterRanges '{part}': expected selector=lo,hi")
            })?;
            let lo = parse_bound_end(lo_s, "--setParameterRanges")?;
            let hi = parse_bound_end(hi_s, "--setParameterRanges")?;
            if lo > hi {
                return Err(format!(
                    "--setParameterRanges '{part}': lower bound {lo} exceeds upper bound {hi}"
                ));
            }
            let matched = resolve_selector(model, sel.trim(), SelectorScope::AllParams)?;
            for p in matched {
                match p {
                    ParamRef::Param(k) => model.bounds[k] = (lo, hi),
                    ParamRef::BbBin(b) => model.bb_bounds[b] = Some((lo, hi)),
                }
            }
        }
    }

    // Step 4: --setParameters (comma-separated `selector=val`, supports rgx{...}, var{...}, mask_<ch>)
    let channels = unique_channels(model);
    for expr in &cfg.set_parameters {
        for part in split_top_level(expr, ',')? {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let (sel, val_s) = part.split_once('=').ok_or_else(|| {
                format!("--setParameters '{part}': expected selector=value")
            })?;
            let sel = sel.trim();
            let val = parse_finite_val(val_s, "--setParameters")?;

            // Channel mask literal `mask_<ch>=1` (when no literal model parameter shares the name)
            if let Some(ch) = sel.strip_prefix("mask_") {
                if lookup_literal(model, sel).is_none() {
                    let exists = model.channel_of.iter().any(|c| c == ch)
                        || model.bins.iter().any(|b| b == ch);
                    if !exists {
                        return Err(format!(
                            "--setParameters '{part}': unknown channel '{ch}' for channel mask"
                        ));
                    }
                    let mask = val != 0.0;
                    model.set_channel_masked(ch, mask);
                    if mask && !masked_channels.iter().any(|c| c == ch) {
                        masked_channels.push(ch.to_string());
                    } else if !mask {
                        masked_channels.retain(|c| c != ch);
                    }
                    continue;
                }
            }

            // Regex channel mask support: `rgx{mask_...}=1` / `var{mask_...}=1`
            let regex_inner = unwrap_braced(sel, "rgx")?.or(unwrap_braced(sel, "var")?);
            if let Some(pat) = regex_inner {
                let re = compile_full_regex(pat)?;
                for ch in &channels {
                    let mask_name = format!("mask_{ch}");
                    if re.is_match(&mask_name) {
                        let mask = val != 0.0;
                        model.set_channel_masked(ch, mask);
                        if mask && !masked_channels.iter().any(|c| c == ch) {
                            masked_channels.push(ch.clone());
                        } else if !mask {
                            masked_channels.retain(|c| c != ch);
                        }
                    }
                }
            }

            let matched = resolve_selector(model, sel, SelectorScope::AllParams)?;
            for p in matched {
                let (lo, hi) = p.bounds(model);
                let assigned = if val < lo || val > hi {
                    if cfg.clamp_v10_3 {
                        val.clamp(lo, hi)
                    } else {
                        return Err(format!(
                            "--setParameters: value {val} for parameter '{}' is outside its range [{lo}, {hi}]",
                            p.name(model)
                        ));
                    }
                } else {
                    val
                };
                match p {
                    ParamRef::Param(k) => model.initial[k] = assigned,
                    ParamRef::BbBin(b) => {
                        model.bb_initial[b] = assigned;
                        if model.bb_frozen[b].is_some() {
                            model.bb_frozen[b] = Some(assigned);
                        }
                    }
                }
            }
        }
    }

    // Step 5: --redefineSignalPOIs + force all POIs floating (`Combine.cc:602-625`)
    if !cfg.redefine_signal_pois.is_empty() {
        let mut new_pois = Vec::new();
        for item in &cfg.redefine_signal_pois {
            for raw in item.split(',') {
                let name = raw.trim();
                if name.is_empty() {
                    continue;
                }
                let Some(idx) = model.names.iter().position(|n| n == name) else {
                    return Err(format!("--redefineSignalPOIs: unknown parameter '{name}'"));
                };
                if !new_pois.contains(&idx) {
                    new_pois.push(idx);
                }
            }
        }
        if !new_pois.is_empty() {
            model.redefine_pois(new_pois)?;
        }
    }
    // Always reset all current POIs to floating (post-fit snapshots may have them frozen)
    let current_pois = model.pois.clone();
    for p in current_pois {
        model.constant.retain(|&c| c != p);
    }

    // Active nuisance set (`mc->GetNuisanceParameters()`): starts with all non-POI, non-ignored nuisances
    // (including ones frozen in a snapshot, so `--floatParameters all` or `--floatAllNuisances` can unfreeze them,
    // while freezes in Steps 6b-6d remove them from `active_nuis` as in `Combine.cc:665-755`).
    let mut active_nuis = all_nuisances(model);

    // Step 6a: --floatParameters
    for expr in &cfg.float_parameters {
        let to_float = resolve_selector_against(
            model,
            expr,
            &active_nuis,
            SelectorScope::Nuisances,
            true,
        )?;
        for p in to_float {
            float_ref(model, p);
        }
    }

    // Step 6b: --freezeParameters (sets constant AND removes from active_nuis)
    for expr in &cfg.freeze_parameters {
        let to_freeze = resolve_selector_against(
            model,
            expr,
            &active_nuis,
            SelectorScope::Nuisances,
            true,
        )?;
        for p in &to_freeze {
            freeze_ref(model, *p);
        }
        let frozen_set: HashSet<ParamRef> = to_freeze.into_iter().collect();
        active_nuis.retain(|p| !frozen_set.contains(p));
    }

    // Step 6c: --freezeNuisanceGroups (sets constant AND removes from active_nuis)
    for expr in &cfg.freeze_nuisance_groups {
        let to_freeze = resolve_group(model, expr, &active_nuis)?;
        for p in &to_freeze {
            freeze_ref(model, *p);
        }
        let frozen_set: HashSet<ParamRef> = to_freeze.into_iter().collect();
        active_nuis.retain(|p| !frozen_set.contains(p));
    }

    // Step 6d: --freezeWithAttributes (sets constant AND removes from active_nuis)
    for expr in &cfg.freeze_with_attributes {
        let to_freeze = resolve_attributes(model, expr, &active_nuis);
        for p in &to_freeze {
            freeze_ref(model, *p);
        }
        let frozen_set: HashSet<ParamRef> = to_freeze.into_iter().collect();
        active_nuis.retain(|p| !frozen_set.contains(p));
    }

    // Step 6e: --floatAllNuisances (floats only remaining active_nuis; cannot override earlier freezes)
    if cfg.float_all_nuisances {
        for &p in &active_nuis {
            float_ref(model, p);
        }
    }

    let mut frozen_params = model.constant.clone();
    frozen_params.sort_unstable();
    frozen_params.dedup();
    let frozen_bb_bins: Vec<usize> = (0..model.bins.len())
        .filter(|&b| model.bb[b] && model.bb_frozen[b].is_some())
        .collect();

    Ok(AppliedConfig {
        mass: effective_mass,
        active_nuisances: active_nuis,
        frozen_params,
        frozen_bb_bins,
        masked_channels,
    })
}
