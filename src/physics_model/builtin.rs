//! Built-in CMS Combine `PhysicsModel` implementations (`G2.03`).
//!
//! Covers all six major CMS physics-model families:
//! 1. `default` / `defaultModel`
//! 2. `multiSignalModel`
//! 3. `interferenceModel` (`CMSInterferenceFunc` JSON, 3-template $HH$ diagram & Lagrange bases, S/B/SBI)
//! 4. SM Higgs $\kappa$-framework & XS/BR models (`cVcF`/`kVkF`/`K3`, `c5`/`K1`, `c7`/`K2`, `floatingXSHiggs`, `rVrF`, `rWZrZ`)
//! 5. STXS-to-EFT / SMEFT (`stxs_eft`, `STXStoEFTModel`, `STXStoSMEFTModel`)
//! 6. BSM Higgs (`twoHiggs`/`twohdm`, `HiggsPlusBSM`/`bsm_higgs`, `twoHiggsUnconstrained`, `singletMixing`)

use std::collections::{HashMap, HashSet};
use std::path::Path;

use regex::Regex;
use serde_json::Value;

use crate::formula::Expr;
use crate::model::{Model, YieldScale};
use crate::physics_model::{
    compile_named_expr, count_cell_scales, ensure_parameter, expr_to_yield_scale,
    freeze_unused_params, parse_f64_or_inf, parse_range_pair, parse_var_spec, toml_to_json,
    zero_yield_scale, PhysicsModelSpec, PhysicsModelSummary,
};

/// Dispatch a built-in CMS physics model by Combine `module:object` path or short alias.
pub fn apply_builtin(
    model: &mut Model,
    spec: &PhysicsModelSpec,
) -> Result<PhysicsModelSummary, String> {
    let short = spec.short_name();
    match short.to_ascii_lowercase().as_str() {
        "default" | "defaultmodel" | "physicsmodel" | "strictsmlikehiggs" => {
            apply_default(model, &spec.options)
        }
        "multisignalmodel" | "multisignal" | "multi_signal" => {
            apply_multi_signal(model, &spec.options)
        }
        "interferencemodel" | "interference" | "hh_interference" => {
            apply_interference(model, &spec.options)
        }
        "cvcf" | "kvkf" | "k3" | "kappavkappaf" => apply_cvcf(model, &spec.options, spec.mass, false),
        "cvcfinv" | "kvkfinv" | "k3inv" => apply_cvcf(model, &spec.options, spec.mass, true),
        "c5" | "k1" => apply_kappas(model, &spec.options, spec.mass, KappaVariant::C5),
        "c7" | "k2" => apply_kappas(model, &spec.options, spec.mass, KappaVariant::C7),
        "c7inv" | "k2inv" => apply_kappas(model, &spec.options, spec.mass, KappaVariant::C7Inv),
        "k2undet" => apply_kappas(model, &spec.options, spec.mass, KappaVariant::C7Undet),
        "floatingxshiggs" | "floating_xs_higgs" => apply_floating_xs_higgs(model, &spec.options),
        "rvrf" | "rvrfxshiggs" | "rv_rf" => apply_rvrf(model, &spec.options),
        "rwzrz" | "rwz" | "rwzhiggs" => {
            let single_poi_default = short.eq_ignore_ascii_case("rwz")
                || short.eq_ignore_ascii_case("rwzhiggs");
            apply_rwzrz(model, &spec.options, single_poi_default)
        }
        "stxs_eft"
        | "stxstoeftmodel"
        | "stxstoeft"
        | "stage0toeft"
        | "stage1toeft"
        | "stage1_1toeft"
        | "allstagestoeft"
        | "stxstosmeftmodel"
        | "stxstosmeft"
        | "smeft" => {
            let is_hel = short.to_ascii_lowercase().contains("toeft")
                && !short.to_ascii_lowercase().contains("smeft");
            apply_stxs_eft(model, &spec.options, is_hel)
        }
        "twohiggs" | "twohdm" | "2hdm" => apply_twohdm(model, &spec.options, spec.mass),
        "higgsplusbsm" | "bsm_higgs" | "bsmhiggs" => {
            apply_higgs_plus_bsm(model, &spec.options, false)
        }
        "twohiggsunconstrained" => apply_higgs_plus_bsm(model, &spec.options, true),
        "singletmixing" => apply_singlet_mixing(model, &spec.options),
        other => Err(format!(
            "unknown physics model '{}' (resolved '{}'): expected one of default, multiSignalModel, \
             interferenceModel, cVcF/kVkF/K3, c5/K1, c7/K2, floatingXSHiggs, rVrF, rWZrZ, \
             stxs_eft/STXStoEFTModel/STXStoSMEFTModel, twoHiggs/twohdm, HiggsPlusBSM/bsm_higgs, \
             singletMixing, or a .toml/.json declarative model path",
            spec.name, other
        )),
    }
}

// ===========================================================================
// 1. Default Model (`default` / `defaultModel`)
// ===========================================================================

fn apply_default(model: &mut Model, options: &[String]) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();
    let mut r_range: Option<(f64, f64)> = None;
    let mut mh_range: Option<(f64, f64)> = None;

    for po in options {
        if let Some(val) = po.strip_prefix("rRange=") {
            r_range = Some(parse_range_pair(val)?);
        } else if let Some(val) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(val)?);
        } else if po == "verbose" {
            notes.push("defaultModel: scaling all signals by r, backgrounds by 1".into());
        } else {
            return Err(format!("defaultModel: unknown physics option '{po}'"));
        }
    }

    let bounds = r_range.unwrap_or((0.0, f64::INFINITY));
    let init = 1.0_f64.clamp(bounds.0, bounds.1);
    let (r_idx, added_r) = ensure_parameter(model, "r", init, bounds, false, r_range.is_some())?;
    if added_r {
        added_params.push("r".into());
    }

    for i in 0..model.cells.len() {
        model.cell_yield_scale[i] = if model.is_signal[i] {
            YieldScale::Param(r_idx)
        } else {
            YieldScale::One
        };
    }

    let mut poi_indices = vec![r_idx];
    if let Some((lo, hi)) = mh_range {
        let (mh_idx, added) =
            ensure_parameter(model, "MH", 125.0_f64.clamp(lo, hi), (lo, hi), false, true)?;
        if added {
            added_params.push("MH".into());
        }
        poi_indices.push(mh_idx);
    }

    model.redefine_pois(poi_indices)?;
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "defaultModel".into(),
        pois: model.pois.iter().map(|&k| model.names[k].clone()).collect(),
        added_params,
        scaled_cells,
        unity_cells,
        zero_cells,
        yield_exprs_added: model.yield_exprs.len() - ye_before,
        formula_constraints_added: model.formula_constraints.len() - fc_before,
        notes,
    })
}

// ===========================================================================
// 2. Multi-Signal Model (`multiSignalModel`)
// ===========================================================================

enum MultiTarget {
    Zero,
    One,
    Super,
    Param(String),
    FactoryExpr { name: String, raw_expr: String },
}

struct MultiMapRule {
    patterns: Vec<(String, Regex)>,
    target: MultiTarget,
}

fn apply_multi_signal(
    model: &mut Model,
    options: &[String],
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut verbose = false;
    let mut no_default = false;
    let mut nobkg = false;
    let mut poi_only_flag = false;
    let mut poi_only_list: Option<Vec<String>> = None;
    let mut mh_range: Option<(f64, f64)> = None;

    // Normalize `turnoff=...` into `map=.*/(p1|p2):0`, preserving option order
    let mut expanded_opts: Vec<String> = Vec::with_capacity(options.len());
    for po in options {
        if let Some(rest) = po.strip_prefix("turnoff=") {
            let procs: Vec<&str> = rest
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if procs.is_empty() {
                return Err("multiSignalModel: turnoff= requires at least one process".into());
            }
            // Anchor with `$` so `turnoff=ggH` does NOT match prefix-sharing processes like `ggH_hgg` (`REV-PHYS-07.7a`).
            expanded_opts.push(format!("map=.*/({})$:0", procs.join("|")));
        } else {
            expanded_opts.push(po.clone());
        }
    }

    // Track created POIs in order of first appearance (deduped)
    type PoiDecl = (String, Option<(f64, (f64, f64), bool)>);
    let mut poi_decls: Vec<PoiDecl> = Vec::new();
    let mut poi_seen: HashSet<String> = HashSet::new();
    let mut rules: Vec<MultiMapRule> = Vec::new();

    for po in &expanded_opts {
        if po == "verbose" {
            verbose = true;
        } else if po == "noDefault" || po == "noDefault=1" || po == "noDefault=true" {
            no_default = true;
        } else if po == "noDefault=0" || po == "noDefault=false" {
            no_default = false;
        } else if po == "nobkg" {
            nobkg = true;
        } else if po == "poiOnly" {
            poi_only_flag = true;
        } else if let Some(rest) = po.strip_prefix("poiOnly=") {
            poi_only_flag = true;
            let list: Vec<String> = rest
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
            if list.is_empty() {
                return Err("multiSignalModel: poiOnly= requires at least one POI name".into());
            }
            poi_only_list = Some(list);
        } else if let Some(rest) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(rest)?);
        } else if let Some(rest) = po.strip_prefix("map=") {
            let Some((maplist, target_raw)) = rest.split_once(':') else {
                return Err(format!(
                    "multiSignalModel: map option '{po}' must have syntax 'map=<ch>/<proc>:<poi>'"
                ));
            };
            let mut patterns = Vec::new();
            for pat in maplist.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                // Combine uses Python re.match(pat, f"{bin}/{process}") -> start-anchored!
                let anchored = format!("^(?:{pat})");
                let re = Regex::new(&anchored).map_err(|e| {
                    format!("multiSignalModel: invalid regex '{pat}' in '{po}': {e}")
                })?;
                patterns.push((pat.to_string(), re));
            }
            if patterns.is_empty() {
                return Err(format!("multiSignalModel: empty pattern list in '{po}'"));
            }
            let target_s = target_raw.trim();
            let target = if target_s == "0" {
                MultiTarget::Zero
            } else if target_s == "1" {
                MultiTarget::One
            } else if target_s == "super" {
                MultiTarget::Super
            } else if let Some((lhs, rhs)) = target_s.split_once('=') {
                let expr_name = lhs.trim().to_string();
                let raw_expr = rhs.trim().replace(';', ":");
                MultiTarget::FactoryExpr {
                    name: expr_name,
                    raw_expr,
                }
            } else {
                let (name, spec_opt) = parse_var_spec(target_s)?;
                if poi_seen.insert(name.clone()) {
                    poi_decls.push((name.clone(), spec_opt));
                } else if spec_opt.is_some() {
                    // If a later rule supplies explicit bounds where an earlier bare name had none
                    if let Some(entry) = poi_decls.iter_mut().find(|(n, _)| n == &name) {
                        if entry.1.is_none() {
                            entry.1 = spec_opt;
                        }
                    }
                }
                MultiTarget::Param(name)
            };
            rules.push(MultiMapRule { patterns, target });
        } else {
            return Err(format!("multiSignalModel: unknown physics option '{po}'"));
        }
    }

    // Create/update declared POIs first so factory expressions can reference them
    let mut created_poi_indices: Vec<usize> = Vec::new();
    for (name, spec_opt) in &poi_decls {
        let (init, bounds, is_const, update) = match *spec_opt {
            Some((init, bounds, is_const)) => (init, bounds, is_const, true),
            None => (1.0, (0.0, 20.0), false, false),
        };
        let (idx, added) = ensure_parameter(model, name, init, bounds, is_const, update)?;
        if added {
            added_params.push(name.clone());
        }
        if !is_const {
            created_poi_indices.push(idx);
        }
        if verbose {
            notes.push(format!(
                "POI {name} = {} [{}, {}]{}",
                model.initial[idx],
                model.bounds[idx].0,
                model.bounds[idx].1,
                if is_const { " (const)" } else { "" }
            ));
        }
    }

    // Compile any inline factory expressions
    let mut compiled_exprs: HashMap<String, YieldScale> = HashMap::new();
    for rule in &rules {
        if let MultiTarget::FactoryExpr { name, raw_expr } = &rule.target {
            let (expr, args) = parse_combine_factory_or_named_expr(raw_expr, model)?;
            let (scale, _) = expr_to_yield_scale(model, name.clone(), expr, args)?;
            compiled_exprs.insert(name.clone(), scale);
            if verbose {
                notes.push(format!("Expression {name} = {raw_expr}"));
            }
        }
    }

    // Optional MH parameter
    let mut mh_poi_idx: Option<usize> = None;
    if let Some((lo, hi)) = mh_range {
        let (idx, added) =
            ensure_parameter(model, "MH", 125.0_f64.clamp(lo, hi), (lo, hi), false, true)?;
        if added {
            added_params.push("MH".into());
        }
        mh_poi_idx = Some(idx);
    }

    // Ensure `r` exists if any rule uses `super` or if no rules were given and !no_default
    let keep_default_signals = rules.is_empty() && !no_default;
    let default_r_idx = model.names.iter().position(|n| n == "r");

    // Apply mappings to every cell (last matching rule wins, exact Combine semantics)
    let mut zero_scale_cache: Option<YieldScale> = None;
    let n_cells = model.cells.len();
    for i in 0..n_cells {
        let bin_name = model.cells[i].0.clone();
        let proc_name = model.cells[i].1.clone();
        let ch_name = model.channel_of[model.cell_bin[i]].clone();
        let ch_key = format!("{ch_name}/{proc_name}");
        let bin_key = format!("{bin_name}/{proc_name}");

        if nobkg && !model.is_signal[i] {
            let zs = match zero_scale_cache {
                Some(s) => s,
                None => {
                    let (s, _) = zero_yield_scale(model)?;
                    zero_scale_cache = Some(s);
                    s
                }
            };
            model.cell_yield_scale[i] = zs;
            if verbose {
                notes.push(format!("Will scale {ch_key} by 0 (nobkg)"));
            }
            continue;
        }

        let mut matched: Option<&MultiTarget> = None;
        for rule in &rules {
            for (_, re) in &rule.patterns {
                if re.is_match(&ch_key) || (bin_name != ch_name && re.is_match(&bin_key)) {
                    matched = Some(&rule.target);
                }
            }
        }

        match matched {
            Some(MultiTarget::Zero) => {
                let zs = match zero_scale_cache {
                    Some(s) => s,
                    None => {
                        let (s, _) = zero_yield_scale(model)?;
                        zero_scale_cache = Some(s);
                        s
                    }
                };
                model.cell_yield_scale[i] = zs;
                if verbose {
                    notes.push(format!("Will scale {ch_key} by 0"));
                }
            }
            Some(MultiTarget::One) => {
                model.cell_yield_scale[i] = YieldScale::One;
                if verbose {
                    notes.push(format!("Will scale {ch_key} by 1"));
                }
            }
            Some(MultiTarget::Super) => {
                if model.is_signal[i] {
                    if let Some(r_idx) = default_r_idx {
                        model.cell_yield_scale[i] = YieldScale::Param(r_idx);
                        if verbose {
                            notes.push(format!("Will scale {ch_key} by r (super)"));
                        }
                    } else {
                        model.cell_yield_scale[i] = YieldScale::One;
                    }
                } else {
                    model.cell_yield_scale[i] = YieldScale::One;
                    if verbose {
                        notes.push(format!("Will scale {ch_key} by 1 (super)"));
                    }
                }
            }
            Some(MultiTarget::Param(pname)) => {
                let idx = model.index(pname);
                model.cell_yield_scale[i] = YieldScale::Param(idx);
                if verbose {
                    notes.push(format!("Will scale {ch_key} by {pname}"));
                }
            }
            Some(MultiTarget::FactoryExpr { name, .. }) => {
                let scale = compiled_exprs[name];
                model.cell_yield_scale[i] = scale;
                if verbose {
                    notes.push(format!("Will scale {ch_key} by {name}"));
                }
            }
            None => {
                if keep_default_signals && model.is_signal[i] {
                    if let Some(r_idx) = default_r_idx {
                        model.cell_yield_scale[i] = YieldScale::Param(r_idx);
                    }
                } else {
                    model.cell_yield_scale[i] = YieldScale::One;
                    if verbose {
                        notes.push(format!("Will scale {ch_key} by 1"));
                    }
                }
            }
        }
    }

    // Finalize POI list
    let mut final_pois: Vec<usize> = if let Some(explicit) = poi_only_list {
        let mut out = Vec::with_capacity(explicit.len());
        for name in explicit {
            let idx = model
                .names
                .iter()
                .position(|n| n == &name)
                .ok_or_else(|| format!("multiSignalModel: poiOnly parameter '{name}' not found"))?;
            out.push(idx);
        }
        out
    } else {
        let mut out = created_poi_indices;
        if let Some(mh_idx) = mh_poi_idx {
            if !poi_only_flag && !out.contains(&mh_idx) {
                out.push(mh_idx);
            }
        }
        if out.is_empty() && !no_default {
            if let Some(r_idx) = default_r_idx {
                out.push(r_idx);
            }
        }
        out
    };

    // If any `super` rule kept `r` active and `poiOnly` was not forced, include `r` if no other POIs exist
    if final_pois.is_empty() {
        if let Some(r_idx) = default_r_idx {
            let r_used = model
                .cell_yield_scale
                .iter()
                .any(|s| matches!(s, YieldScale::Param(k) if *k == r_idx));
            if r_used {
                final_pois.push(r_idx);
            }
        }
    }

    if !final_pois.is_empty() {
        model.redefine_pois(final_pois)?;
    }
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "multiSignalModel".into(),
        pois: model.pois.iter().map(|&k| model.names[k].clone()).collect(),
        added_params,
        scaled_cells,
        unity_cells,
        zero_cells,
        yield_exprs_added: model.yield_exprs.len() - ye_before,
        formula_constraints_added: model.formula_constraints.len() - fc_before,
        notes,
    })
}

/// Parse either a RooFit factory expression `expr::name("formula", arg0, arg1, ...)` or a plain named expression.
fn parse_combine_factory_or_named_expr(
    raw: &str,
    model: &Model,
) -> Result<(Expr, Vec<usize>), String> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed
        .strip_prefix("expr::")
        .or_else(|| trimmed.strip_prefix("cexpr::"))
    {
        let open = rest
            .find('(')
            .ok_or_else(|| format!("malformed RooFit factory expr '{raw}': missing '('"))?;
        let close = rest
            .rfind(')')
            .ok_or_else(|| format!("malformed RooFit factory expr '{raw}': missing ')'"))?;
        let inner = rest[open + 1..close].trim();
        let (formula_str, args_str) = split_quoted_formula(inner)?;
        let arg_names: Vec<&str> = args_str
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        let mut arg_indices = Vec::with_capacity(arg_names.len());
        for a in &arg_names {
            let idx = model
                .names
                .iter()
                .position(|n| n == a)
                .ok_or_else(|| format!("unknown parameter '{a}' in factory expression '{raw}'"))?;
            arg_indices.push(idx);
        }
        let expr = crate::formula::parse(&formula_str)
            .map_err(|e| format!("failed to parse factory formula '{formula_str}': {e}"))?;
        expr.check()?;
        return Ok((expr, arg_indices));
    }
    let helpers = HashMap::new();
    compile_named_expr(trimmed, &helpers, model)
}

fn split_quoted_formula(inner: &str) -> Result<(String, String), String> {
    let bytes = inner.as_bytes();
    if bytes.is_empty() {
        return Err("empty factory expression body".into());
    }
    let quote = bytes[0];
    if quote != b'"' && quote != b'\'' {
        // Unquoted: split at first comma
        let (f, a) = inner.split_once(',').unwrap_or((inner, ""));
        return Ok((f.trim().to_string(), a.trim().to_string()));
    }
    let mut i = 1;
    while i < bytes.len() && bytes[i] != quote {
        i += 1;
    }
    if i >= bytes.len() {
        return Err(format!("unterminated quote in factory expression '{inner}'"));
    }
    let formula = inner[1..i].to_string();
    let rest = inner[i + 1..].trim().trim_start_matches(',').trim();
    Ok((formula, rest.to_string()))
}

// ===========================================================================
// 3. Interference Model (`interferenceModel` / `CMSInterferenceFunc` / HH / SBI)
// ===========================================================================

fn apply_interference(
    model: &mut Model,
    options: &[String],
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut scaling_data_path: Option<String> = None;
    let mut explicit_pois_raw: Option<String> = None;
    let mut mode: Option<String> = None;
    let mut verbose = false;
    let mut kl_range = (-20.0, 20.0);
    let mut kt_range = (-5.0, 5.0);
    let mut fix_kt = false;
    let mut box_pat = ".*box.*".to_string();
    let mut tri_pat = ".*tri.*".to_string();
    let mut int_pat = ".*int.*".to_string();
    let mut hh_samples: Option<Vec<(String, f64)>> = None;
    let mut s_pat = ".*_s$".to_string();
    let mut b_pat = ".*_b$".to_string();
    let mut sbi_pat = ".*_sbi$".to_string();
    let mut sbi_poi_raw = "r[1,0,20]".to_string();
    let mut inline_params_raw: Option<String> = None;
    let mut inline_maps: Vec<(String, Vec<f64>)> = Vec::new();

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if let Some(v) = po.strip_prefix("scalingData=") {
            scaling_data_path = Some(v.to_string());
        } else if let Some(v) = po.strip_prefix("POIs=").or_else(|| po.strip_prefix("pois=")) {
            explicit_pois_raw = Some(v.to_string());
        } else if let Some(v) = po.strip_prefix("mode=") {
            mode = Some(v.to_ascii_lowercase());
        } else if let Some(v) = po.strip_prefix("klRange=") {
            kl_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("ktRange=") {
            kt_range = parse_range_pair(v)?;
        } else if po == "fixKt" || po == "fixKt=1" {
            fix_kt = true;
        } else if let Some(v) = po.strip_prefix("box=") {
            box_pat = v.to_string();
        } else if let Some(v) = po.strip_prefix("tri=") {
            tri_pat = v.to_string();
        } else if let Some(v) = po.strip_prefix("int=") {
            int_pat = v.to_string();
        } else if let Some(v) = po.strip_prefix("samples=") {
            let mut parsed = Vec::new();
            for entry in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                let Some((proc_p, kval)) = entry.split_once(':') else {
                    return Err(format!(
                        "interferenceModel: samples entry '{entry}' must have syntax '<proc_pattern>:<kl_value>'"
                    ));
                };
                let k = parse_f64_or_inf(kval)?;
                parsed.push((proc_p.trim().to_string(), k));
            }
            if parsed.len() != 3 {
                return Err(format!(
                    "interferenceModel: samples= requires exactly 3 benchmark templates, got {}",
                    parsed.len()
                ));
            }
            hh_samples = Some(parsed);
        } else if let Some(v) = po.strip_prefix("s=") {
            s_pat = v.to_string();
        } else if let Some(v) = po.strip_prefix("b=") {
            b_pat = v.to_string();
        } else if let Some(v) = po.strip_prefix("sbi=") {
            sbi_pat = v.to_string();
        } else if let Some(v) = po.strip_prefix("poi=") {
            sbi_poi_raw = v.to_string();
        } else if let Some(v) = po.strip_prefix("params=") {
            inline_params_raw = Some(v.to_string());
        } else if let Some(v) = po.strip_prefix("map=") {
            let Some((pat, mat_s)) = v.split_once(':') else {
                return Err(format!(
                    "interferenceModel: map= '{po}' must have syntax 'map=<ch>/<proc>:m00,m10,m11,...'"
                ));
            };
            let coeffs: Result<Vec<f64>, String> = mat_s
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(parse_f64_or_inf)
                .collect();
            inline_maps.push((pat.trim().to_string(), coeffs?));
        } else {
            return Err(format!("interferenceModel: unknown physics option '{po}'"));
        }
    }

    // Dispatch to the chosen interference mode
    if let Some(path_str) = scaling_data_path {
        apply_interference_json(
            model,
            Path::new(&path_str),
            explicit_pois_raw.as_deref(),
            verbose,
            &mut added_params,
            &mut notes,
        )?;
    } else if let Some(params_raw) = inline_params_raw {
        apply_interference_inline(
            model,
            &params_raw,
            &inline_maps,
            verbose,
            &mut added_params,
            &mut notes,
        )?;
    } else {
        // Infer mode if not explicitly provided
        let effective_mode = match mode.as_deref() {
            Some(m) => m,
            None if hh_samples.is_some() => "hh_samples",
            None => {
                let has_sbi = model
                    .cells
                    .iter()
                    .any(|(_, p)| p.ends_with("_sbi") || p.ends_with("_SBI"));
                if has_sbi { "sbi" } else { "hh" }
            }
        };
        match effective_mode {
            "sbi" => {
                apply_interference_sbi(
                    model,
                    &sbi_poi_raw,
                    &s_pat,
                    &b_pat,
                    &sbi_pat,
                    verbose,
                    &mut added_params,
                    &mut notes,
                )?;
            }
            "hh" | "diagram" | "diagrams" => {
                apply_interference_hh_diagrams(
                    model,
                    kl_range,
                    kt_range,
                    fix_kt,
                    &box_pat,
                    &tri_pat,
                    &int_pat,
                    verbose,
                    &mut added_params,
                    &mut notes,
                )?;
            }
            "hh_samples" | "lagrange" => {
                let samples = hh_samples.unwrap_or_else(|| {
                    vec![
                        (".*kl0.*".into(), 0.0),
                        (".*kl1.*".into(), 1.0),
                        (".*kl20.*".into(), 20.0),
                    ]
                });
                apply_interference_hh_samples(
                    model,
                    kl_range,
                    kt_range,
                    fix_kt,
                    &samples,
                    verbose,
                    &mut added_params,
                    &mut notes,
                )?;
            }
            other => {
                return Err(format!(
                    "interferenceModel: unknown mode '{other}' (expected 'hh', 'hh_samples', or 'sbi')"
                ));
            }
        }
    }

    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "interferenceModel".into(),
        pois: model.pois.iter().map(|&k| model.names[k].clone()).collect(),
        added_params,
        scaled_cells,
        unity_cells,
        zero_cells,
        yield_exprs_added: model.yield_exprs.len() - ye_before,
        formula_constraints_added: model.formula_constraints.len() - fc_before,
        notes,
    })
}

/// Build quadratic form `sum_i M_ii a_i^2 + 2 sum_{j<i} M_ij a_i a_j` (exact `CMSInterferenceFunc.cxx`
/// lower-triangular convention `0 <= j <= i < n` matching `numpy.tril_indices(n)`).
fn build_quadratic_form_formula(a_exprs: &[String], lower_tri: &[f64]) -> Result<String, String> {
    let n = a_exprs.len();
    let expected = n * (n + 1) / 2;
    if lower_tri.len() != expected {
        return Err(format!(
            "quadratic interference matrix expects {expected} lower-triangular entries for {n} parameters, got {}",
            lower_tri.len()
        ));
    }
    let mut terms = Vec::new();
    let mut k = 0;
    for i in 0..n {
        for j in 0..=i {
            let c = lower_tri[k];
            k += 1;
            if c == 0.0 {
                continue;
            }
            if i == j {
                terms.push(format!("({c:.15e})*({})*({})", a_exprs[i], a_exprs[i]));
            } else {
                let two_c = 2.0 * c;
                terms.push(format!("({two_c:.15e})*({})*({})", a_exprs[i], a_exprs[j]));
            }
        }
    }
    if terms.is_empty() {
        Ok("0.0".into())
    } else {
        Ok(terms.join(" + "))
    }
}

/// Mode A: Combine `CMSInterferenceFunc` JSON / TOML scaling data loader.
fn apply_interference_json(
    model: &mut Model,
    path: &Path,
    explicit_pois_raw: Option<&str>,
    verbose: bool,
    added_params: &mut Vec<String>,
    notes: &mut Vec<String>,
) -> Result<(), String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("interferenceModel: failed to read {}: {e}", path.display()))?;
    let root: Value = if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("toml"))
    {
        let tbl: toml::Table = text
            .parse()
            .map_err(|e| format!("interferenceModel: invalid TOML in {}: {e}", path.display()))?;
        toml_to_json(&toml::Value::Table(tbl))?
    } else {
        serde_json::from_str(&text)
            .map_err(|e| format!("interferenceModel: invalid JSON in {}: {e}", path.display()))?
    };

    let items = if let Some(arr) = root.as_array() {
        arr.as_slice()
    } else if let Some(arr) = root.get("items").and_then(Value::as_array) {
        arr.as_slice()
    } else {
        return Err("interferenceModel: scalingData must be a JSON array of scaling items".into());
    };

    let mut poi_indices: Vec<usize> = Vec::new();
    let explicit_pois = explicit_pois_raw.is_some();
    if let Some(pois_s) = explicit_pois_raw {
        for spec_s in pois_s.split(':').map(str::trim).filter(|s| !s.is_empty()) {
            let (name, spec_opt) = parse_var_spec(spec_s)?;
            let (init, bounds, is_const) = spec_opt.unwrap_or((1.0, (-20.0, 20.0), false));
            let (idx, added) = ensure_parameter(model, &name, init, bounds, is_const, true)?;
            if added {
                added_params.push(name);
            }
            if !poi_indices.contains(&idx) {
                poi_indices.push(idx);
            }
        }
    }

    // Reset all cell scales to unity unless scaled by JSON
    for s in &mut model.cell_yield_scale {
        *s = YieldScale::One;
    }

    let helpers: HashMap<String, String> = HashMap::new();
    for item in items {
        let obj = item
            .as_object()
            .ok_or_else(|| "interferenceModel: each scalingData entry must be an object".to_string())?;
        let channel = obj
            .get("channel")
            .and_then(Value::as_str)
            .ok_or_else(|| "interferenceModel: missing 'channel'".to_string())?;
        let process = obj
            .get("process")
            .and_then(Value::as_str)
            .ok_or_else(|| "interferenceModel: missing 'process'".to_string())?;
        let params_arr = obj
            .get("parameters")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("interferenceModel: missing 'parameters' for {channel}/{process}"))?;
        let scaling_arr = obj
            .get("scaling")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("interferenceModel: missing 'scaling' for {channel}/{process}"))?;

        let mut a_exprs = Vec::with_capacity(params_arr.len());
        for pv in params_arr {
            let ps = pv
                .as_str()
                .ok_or_else(|| "interferenceModel: parameters entries must be strings".to_string())?
                .trim();
            if ps.starts_with("expr::") || ps.starts_with("cexpr::") {
                // Convert RooFit expr::name("formula", arg0, ...) into named formula string
                let open = ps.find('(').ok_or_else(|| format!("bad expr '{ps}'"))?;
                let close = ps.rfind(')').ok_or_else(|| format!("bad expr '{ps}'"))?;
                let (formula_s, args_s) = split_quoted_formula(&ps[open + 1..close])?;
                let arg_names: Vec<&str> = args_s
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect();
                let mut named = formula_s;
                for (slot, aname) in arg_names.iter().enumerate().rev() {
                    named = named.replace(&format!("@{slot}"), aname);
                }
                a_exprs.push(named);
            } else if !ps.contains('[')
                && (ps.contains('*')
                    || ps.contains('+')
                    || ps.contains('-')
                    || ps.contains('/')
                    || ps.contains('^'))
            {
                a_exprs.push(ps.to_string());
            } else {
                let (name, spec_opt) = parse_var_spec(ps)?;
                let (init, bounds, is_const, update) = match spec_opt {
                    Some((i, b, c)) => (i, b, c, true),
                    None => (1.0, (-20.0, 20.0), false, false),
                };
                let (idx, added) = ensure_parameter(model, &name, init, bounds, is_const, update)?;
                if added {
                    added_params.push(name.clone());
                }
                if !explicit_pois && !is_const && !poi_indices.contains(&idx) {
                    poi_indices.push(idx);
                }
                a_exprs.push(name);
            }
        }

        // Find matching cells in order (one per bin of channel for this process)
        let matching_cells: Vec<usize> = (0..model.cells.len())
            .filter(|&c| {
                let ch = &model.channel_of[model.cell_bin[c]];
                let bin = &model.cells[c].0;
                (ch == channel || bin == channel) && model.cells[c].1 == process
            })
            .collect();
        if matching_cells.is_empty() {
            if verbose {
                notes.push(format!(
                    "interferenceModel: {channel}/{process} not present in model, skipping"
                ));
            }
            continue;
        }
        if scaling_arr.len() != matching_cells.len() {
            return Err(format!(
                "interferenceModel: {channel}/{process} has {} bins in model, but scalingData has {} rows",
                matching_cells.len(),
                scaling_arr.len()
            ));
        }
        for (bin_idx, (&cell_idx, row_val)) in
            matching_cells.iter().zip(scaling_arr.iter()).enumerate()
        {
            let row = row_val.as_array().ok_or_else(|| {
                format!("interferenceModel: scaling[{bin_idx}] for {channel}/{process} must be an array")
            })?;
            let coeffs: Result<Vec<f64>, String> = row
                .iter()
                .map(|v| {
                    v.as_f64()
                        .ok_or_else(|| format!("non-numeric matrix entry in {channel}/{process}"))
                })
                .collect();
            let q_formula = build_quadratic_form_formula(&a_exprs, &coeffs?)?;
            let (expr, args) = compile_named_expr(&q_formula, &helpers, model)?;
            let (scale, _) = expr_to_yield_scale(
                model,
                format!("interf_{channel}_{process}_b{bin_idx}"),
                expr,
                args,
            )?;
            model.cell_yield_scale[cell_idx] = scale;
        }
        if verbose {
            notes.push(format!(
                "interferenceModel: scaled {channel}/{process} ({} bin(s)) via quadratic form in [{}]",
                matching_cells.len(),
                a_exprs.join(", ")
            ));
        }
    }

    if !poi_indices.is_empty() {
        model.redefine_pois(poi_indices)?;
    }
    Ok(())
}

/// Mode D: Inline quadratic coupling scaling (`--PO params=a0[1,-5,5],a1[1,-5,5] --PO map=ch/proc:m00,m10,m11`).
fn apply_interference_inline(
    model: &mut Model,
    params_raw: &str,
    inline_maps: &[(String, Vec<f64>)],
    verbose: bool,
    added_params: &mut Vec<String>,
    notes: &mut Vec<String>,
) -> Result<(), String> {
    let mut a_names = Vec::new();
    let mut poi_indices = Vec::new();
    // Split params respecting `[init,lo,hi]` brackets
    for part in split_top_level_commas(params_raw) {
        let (name, spec_opt) = parse_var_spec(part.trim())?;
        let (init, bounds, is_const) = spec_opt.unwrap_or((1.0, (-20.0, 20.0), false));
        let (idx, added) = ensure_parameter(model, &name, init, bounds, is_const, true)?;
        if added {
            added_params.push(name.clone());
        }
        if !is_const && !poi_indices.contains(&idx) {
            poi_indices.push(idx);
        }
        a_names.push(name);
    }
    if a_names.is_empty() {
        return Err("interferenceModel: params= requires at least one parameter".into());
    }

    let helpers: HashMap<String, String> = HashMap::new();
    let mut compiled_maps = Vec::with_capacity(inline_maps.len());
    for (m_idx, (pat, coeffs)) in inline_maps.iter().enumerate() {
        let re = Regex::new(&format!("^(?:{pat})"))
            .map_err(|e| format!("interferenceModel: invalid regex '{pat}': {e}"))?;
        let formula = build_quadratic_form_formula(&a_names, coeffs)?;
        let (expr, args) = compile_named_expr(&formula, &helpers, model)?;
        let (scale, _) = expr_to_yield_scale(model, format!("interf_inline_{m_idx}"), expr, args)?;
        compiled_maps.push((pat.clone(), re, scale));
    }

    for i in 0..model.cells.len() {
        let ch = &model.channel_of[model.cell_bin[i]];
        let key = format!("{ch}/{}", model.cells[i].1);
        let mut assigned = YieldScale::One;
        for (pat, re, scale) in &compiled_maps {
            if re.is_match(&key) {
                assigned = *scale;
                if verbose {
                    notes.push(format!("interferenceModel: {key} matched '{pat}'"));
                }
            }
        }
        model.cell_yield_scale[i] = assigned;
    }

    if !poi_indices.is_empty() {
        model.redefine_pois(poi_indices)?;
    }
    Ok(())
}

/// Mode B1: Classic 3-template $gg\to HH$ diagram decomposition (`box -> kt^4`, `tri -> kt^2 kl^2`, `int -> kt^3 kl`).
#[allow(clippy::too_many_arguments)]
fn apply_interference_hh_diagrams(
    model: &mut Model,
    kl_range: (f64, f64),
    kt_range: (f64, f64),
    fix_kt: bool,
    box_pat: &str,
    tri_pat: &str,
    int_pat: &str,
    verbose: bool,
    added_params: &mut Vec<String>,
    notes: &mut Vec<String>,
) -> Result<(), String> {
    let (kl_idx, add_kl) =
        ensure_parameter(model, "kl", 1.0_f64.clamp(kl_range.0, kl_range.1), kl_range, false, true)?;
    if add_kl {
        added_params.push("kl".into());
    }
    let (kt_idx, add_kt) = ensure_parameter(
        model,
        "kt",
        1.0_f64.clamp(kt_range.0, kt_range.1),
        kt_range,
        fix_kt,
        true,
    )?;
    if add_kt {
        added_params.push("kt".into());
    }

    let helpers = HashMap::new();
    let (e_box, a_box) = compile_named_expr("kt^4", &helpers, model)?;
    let (e_tri, a_tri) = compile_named_expr("kt^2 * kl^2", &helpers, model)?;
    let (e_int, a_int) = compile_named_expr("kt^3 * kl", &helpers, model)?;
    let (s_box, _) = expr_to_yield_scale(model, "hh_box", e_box, a_box)?;
    let (s_tri, _) = expr_to_yield_scale(model, "hh_tri", e_tri, a_tri)?;
    let (s_int, _) = expr_to_yield_scale(model, "hh_int", e_int, a_int)?;

    let re_box = Regex::new(&format!("^(?:{box_pat})$"))
        .map_err(|e| format!("interferenceModel: bad box regex '{box_pat}': {e}"))?;
    let re_tri = Regex::new(&format!("^(?:{tri_pat})$"))
        .map_err(|e| format!("interferenceModel: bad tri regex '{tri_pat}': {e}"))?;
    let re_int = Regex::new(&format!("^(?:{int_pat})$"))
        .map_err(|e| format!("interferenceModel: bad int regex '{int_pat}': {e}"))?;

    {
        let st = model.structure_mut();
        for i in 0..st.cells.len() {
            let proc_name = &st.cells[i].1;
            let ch = &st.channel_of[st.cell_bin[i]];
            if re_box.is_match(proc_name) {
                st.cell_yield_scale[i] = s_box;
                if verbose {
                    notes.push(format!("{ch}/{proc_name} -> kt^4 (box)"));
                }
            } else if re_tri.is_match(proc_name) {
                st.cell_yield_scale[i] = s_tri;
                if verbose {
                    notes.push(format!("{ch}/{proc_name} -> kt^2*kl^2 (tri)"));
                }
            } else if re_int.is_match(proc_name) {
                st.cell_yield_scale[i] = s_int;
                if verbose {
                    notes.push(format!("{ch}/{proc_name} -> kt^3*kl (int)"));
                }
            } else {
                st.cell_yield_scale[i] = YieldScale::One;
            }
        }
    }

    let pois = if fix_kt { vec![kl_idx] } else { vec![kl_idx, kt_idx] };
    model.redefine_pois(pois)?;
    Ok(())
}

/// Mode B2: Positive 3-sample $HH$ Lagrange basis at `(k0, k1, k2)`:
/// `w_m(kt, kl) = kt^2 * prod_{j != m} (kl - k_j * kt) / (k_m - k_j)`.
#[allow(clippy::too_many_arguments)]
fn apply_interference_hh_samples(
    model: &mut Model,
    kl_range: (f64, f64),
    kt_range: (f64, f64),
    fix_kt: bool,
    samples: &[(String, f64)],
    verbose: bool,
    added_params: &mut Vec<String>,
    notes: &mut Vec<String>,
) -> Result<(), String> {
    let (kl_idx, add_kl) =
        ensure_parameter(model, "kl", 1.0_f64.clamp(kl_range.0, kl_range.1), kl_range, false, true)?;
    if add_kl {
        added_params.push("kl".into());
    }
    let (kt_idx, add_kt) = ensure_parameter(
        model,
        "kt",
        1.0_f64.clamp(kt_range.0, kt_range.1),
        kt_range,
        fix_kt,
        true,
    )?;
    if add_kt {
        added_params.push("kt".into());
    }

    // Verify distinct k_m values
    for a in 0..3 {
        for b in (a + 1)..3 {
            if (samples[a].1 - samples[b].1).abs() < 1e-12 {
                return Err(format!(
                    "interferenceModel: duplicate kl sample value {}",
                    samples[a].1
                ));
            }
        }
    }

    let helpers = HashMap::new();
    let mut compiled = Vec::with_capacity(3);
    for m in 0..3 {
        let km = samples[m].1;
        let others: Vec<f64> = (0..3).filter(|&j| j != m).map(|j| samples[j].1).collect();
        let denom = (km - others[0]) * (km - others[1]);
        let formula = format!(
            "kt^2 * (kl - ({:.15e})*kt) * (kl - ({:.15e})*kt) / ({:.15e})",
            others[0], others[1], denom
        );
        let (expr, args) = compile_named_expr(&formula, &helpers, model)?;
        let (scale, _) = expr_to_yield_scale(model, format!("hh_sample_{m}"), expr, args)?;
        let re = Regex::new(&format!("^(?:{})$", samples[m].0))
            .map_err(|e| format!("interferenceModel: invalid sample regex '{}': {e}", samples[m].0))?;
        compiled.push((re, scale, km));
    }

    for i in 0..model.cells.len() {
        let proc_name = &model.cells[i].1;
        let ch = &model.channel_of[model.cell_bin[i]];
        let mut assigned = YieldScale::One;
        for (re, scale, km) in &compiled {
            if re.is_match(proc_name) {
                assigned = *scale;
                if verbose {
                    notes.push(format!("{ch}/{proc_name} -> Lagrange(kl={km})"));
                }
                break;
            }
        }
        model.cell_yield_scale[i] = assigned;
    }

    let pois = if fix_kt { vec![kl_idx] } else { vec![kl_idx, kt_idx] };
    model.redefine_pois(pois)?;
    Ok(())
}

/// Mode C: 3-template positive S/B/SBI interference (`sqrt(r)`, `r - sqrt(r)`, `1 - sqrt(r)`).
#[allow(clippy::too_many_arguments)]
fn apply_interference_sbi(
    model: &mut Model,
    poi_raw: &str,
    s_pat: &str,
    b_pat: &str,
    sbi_pat: &str,
    verbose: bool,
    added_params: &mut Vec<String>,
    notes: &mut Vec<String>,
) -> Result<(), String> {
    let (poi_name, spec_opt) = parse_var_spec(poi_raw)?;
    let (init, bounds, _) = spec_opt.unwrap_or((1.0, (0.0, 20.0), false));
    if bounds.0 < 0.0 {
        return Err(format!(
            "interferenceModel (sbi): POI '{poi_name}' lower bound must be >= 0 (uses sqrt), got {}",
            bounds.0
        ));
    }
    let (poi_idx, added) = ensure_parameter(model, &poi_name, init, bounds, false, true)?;
    if added {
        added_params.push(poi_name.clone());
    }

    let helpers = HashMap::new();
    let (e_sbi, a_sbi) = compile_named_expr(&format!("sqrt({poi_name})"), &helpers, model)?;
    let (e_s, a_s) = compile_named_expr(&format!("{poi_name} - sqrt({poi_name})"), &helpers, model)?;
    let (e_b, a_b) = compile_named_expr(&format!("1.0 - sqrt({poi_name})"), &helpers, model)?;
    let (sc_sbi, _) = expr_to_yield_scale(model, "interf_sbi", e_sbi, a_sbi)?;
    let (sc_s, _) = expr_to_yield_scale(model, "interf_s", e_s, a_s)?;
    let (sc_b, _) = expr_to_yield_scale(model, "interf_b", e_b, a_b)?;

    let re_sbi = Regex::new(&format!("^(?:{sbi_pat})$"))
        .map_err(|e| format!("interferenceModel: bad sbi regex '{sbi_pat}': {e}"))?;
    let re_s = Regex::new(&format!("^(?:{s_pat})$"))
        .map_err(|e| format!("interferenceModel: bad s regex '{s_pat}': {e}"))?;
    let re_b = Regex::new(&format!("^(?:{b_pat})$"))
        .map_err(|e| format!("interferenceModel: bad b regex '{b_pat}': {e}"))?;

    {
        let st = model.structure_mut();
        for i in 0..st.cells.len() {
            let proc_name = &st.cells[i].1;
            let ch = &st.channel_of[st.cell_bin[i]];
            if re_sbi.is_match(proc_name) {
                st.cell_yield_scale[i] = sc_sbi;
                if verbose {
                    notes.push(format!("{ch}/{proc_name} -> sqrt({poi_name})"));
                }
            } else if re_s.is_match(proc_name) {
                st.cell_yield_scale[i] = sc_s;
                if verbose {
                    notes.push(format!("{ch}/{proc_name} -> {poi_name} - sqrt({poi_name})"));
                }
            } else if re_b.is_match(proc_name) {
                st.cell_yield_scale[i] = sc_b;
                if verbose {
                    notes.push(format!("{ch}/{proc_name} -> 1 - sqrt({poi_name})"));
                }
            } else {
                st.cell_yield_scale[i] = YieldScale::One;
            }
        }
    }

    model.redefine_pois(vec![poi_idx])?;
    Ok(())
}

fn split_top_level_commas(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0usize;
    for ch in s.chars() {
        match ch {
            '[' | '(' => {
                depth += 1;
                cur.push(ch);
            }
            ']' | ')' => {
                depth = depth.saturating_sub(1);
                cur.push(ch);
            }
            ',' if depth == 0 => {
                if !cur.trim().is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

// ===========================================================================
// 4. SM Higgs Coupling Tables (LHCHXSWG YR4/YR5) & Process Classification
// ===========================================================================

/// LHCHXSWG SM Higgs branching ratios and loop-scaling coefficients at a chosen `(mass, sqrts)`.
#[derive(Debug, Clone, Copy)]
struct SmHiggsParams {
    // SM branching ratios
    br_hbb: f64,
    br_htt: f64,
    br_hmm: f64,
    br_hcc: f64,
    br_hss: f64,
    br_hgluglu: f64,
    br_hgg: f64,
    br_hzg: f64,
    br_hww: f64,
    br_hzz: f64,
    // VBF R_VBF = sigma_ZZH / sigma_WWH
    r_vbf: f64,
    // VH R_VH = sigma_ZH / sigma_WH at mH = 125 GeV (LHCHXSWG 13 TeV: 0.888 / 1.383 = 0.642;
    // documented extension for merged `VH_*` processes, which Combine's kappa models reject).
    r_vh: f64,
    // ggH: (kt^2, kb^2, kt*kb, kt*kc, kb*kc, kc^2)
    ggh: [f64; 6],
    // ggZH: (kt^2, kb^2, kZ^2, kt*kb, kt*kZ, kb*kZ)
    ggzh: [f64; 6],
    // tHq: (kt^2, kW^2, kt*kW)
    thq: [f64; 3],
    // tHW: (kt^2, kW^2, kt*kW)
    thw: [f64; 3],
    // hgluglu: (kt^2, kb^2, kt*kb)
    hgluglu: [f64; 3],
    // hgg: (tt, bb, WW, tb, tW, bW, ll, tl, bl, lW)
    hgg: [f64; 10],
    // hzg: (tt, bb, WW, tb, tW, bW, ll, tl, bl, lW)
    hzg: [f64; 10],
}

impl SmHiggsParams {
    /// LHCHXSWG YR4 tables matching Combine `data/lhc-hxswg/sm/br/BR4.txt` and
    /// `data/lhc-hxswg/couplings/*.txt` anchored at $m_H = 125.00$ / $125.09$ GeV across
    /// 7/8/13/14 TeV (plus linear interpolation for approximate 13.6 TeV).
    ///
    /// Provenance:
    /// - Branching ratios (`br_*`): LHCHXSWG YR4 `data/lhc-hxswg/sm/br/BR4.txt` at 125.00 and
    ///   125.09 GeV (`SMHiggsBuilder.py:52-74`).
    /// - `r_vbf`: `data/lhc-hxswg/couplings/R_VBF_{7,8,13,14}TeV.txt` (`SMHiggsBuilder.py:98-117`).
    /// - `r_vh`: LHCHXSWG YR4 13 TeV $\sigma_{ZH}/\sigma_{WH} = 0.888/1.383 \approx 0.642$
    ///   (hep-combine extension for merged `VH_*` processes).
    /// - `ggh`: `data/lhc-hxswg/couplings/ggH_{7,8,13,14}TeV.txt` (`SMHiggsBuilder.py:118-154`).
    /// - `ggzh`: `data/lhc-hxswg/couplings/ggZH_{7,8,13,14}TeV.txt` (`SMHiggsBuilder.py:215-243`).
    /// - `thq` / `thw`: hardcoded tables in Combine `SMHiggsBuilder.py:245-265` at $m_H = 125$ GeV.
    /// - `hgluglu` / `hgg` / `hzg`: `data/lhc-hxswg/couplings/Gamma_H{gluongluon,gammagamma,Zgamma}.txt`
    ///   at $m_H = 125$ GeV (`SMHiggsBuilder.py:155-214`).
    fn for_mass_energy(mass: f64, energy: &str) -> Result<(Self, Vec<String>), String> {
        if !mass.is_finite() || !(125.00 - 1e-9..=125.38 + 1e-9).contains(&mass) {
            return Err(format!(
                "SM Higgs tables: mass m_H = {mass} GeV lies outside the supported [125.00, 125.38] GeV range \
                 (anchored at 125.00 and 125.09 GeV from LHCHXSWG YR4 BR4.txt)"
            ));
        }
        let mut warnings = Vec::new();
        if mass > 125.09 + 1e-9 {
            warnings.push(format!(
                "WARNING: SM Higgs branching ratios at m_H = {mass:.2} GeV are linearly extrapolated \
                 above the 125.00/125.09 GeV LHCHXSWG YR4 anchor points"
            ));
        }

        // Linear interpolation anchored at 125.00 and 125.09 GeV (strictly within [125.00, 125.38])
        let t = (mass - 125.0) / 0.09;
        let lerp = |a: f64, b: f64| a + t * (b - a);

        // LHCHXSWG YR4 BR4.txt (125.00 GeV -> 125.09 GeV)
        let br_hbb = lerp(5.824e-1, 5.809e-1);
        let br_htt = lerp(6.272e-2, 6.256e-2);
        let br_hmm = lerp(2.176e-4, 2.171e-4);
        let br_hcc = lerp(2.891e-2, 2.884e-2);
        let br_hss = 2.48e-4;
        let br_hgluglu = lerp(8.19e-2, 8.18e-2);
        let br_hgg = 2.270e-3;
        let br_hzg = lerp(1.533e-3, 1.541e-3);
        let br_hww = lerp(2.137e-1, 2.152e-1);
        let br_hzz = lerp(2.619e-2, 2.641e-2);

        // Provenance for tHq / tHW: exact tables from Combine SMHiggsBuilder.py:245-265
        // (coefficients for kt^2, kW^2, kt*kW at m_H = 125 GeV).
        let (r_vbf, ggh, ggzh, thq, thw) = match energy {
            "7TeV" => (
                0.3520084567,
                [1.043, 0.002, -0.041, -0.005, 0.0006, 0.00002],
                [0.349, 0.0005, 2.256, 0.004, -1.595, -0.015],
                [3.099, 3.980, -6.078], // SMHiggsBuilder.py:246
                [2.306, 1.697, -3.003], // SMHiggsBuilder.py:261
            ),
            "8TeV" => (
                0.3540983607,
                [1.042, 0.002, -0.040, -0.005, 0.0005, 0.00002],
                [0.372, 0.0004, 2.302, 0.003, -1.663, -0.013],
                [2.984, 3.886, -5.870], // SMHiggsBuilder.py:247
                [2.426, 1.818, -3.244], // SMHiggsBuilder.py:262
            ),
            "13TeV" => (
                0.3639833449,
                [1.04, 0.002, -0.038, -0.005, 0.0004, 0.00002],
                [0.456, 0.0004, 2.455, 0.003, -1.902, -0.011],
                [2.633, 3.578, -5.211], // SMHiggsBuilder.py:248
                [2.909, 2.310, -4.220], // SMHiggsBuilder.py:263
            ),
            "14TeV" => (
                0.3653374233,
                [1.039, 0.002, -0.037, -0.005, 0.0004, 0.00002],
                [0.468, 0.0004, 2.475, 0.003, -1.935, -0.010],
                [2.582, 3.538, -5.120], // SMHiggsBuilder.py:249
                [2.988, 2.397, -4.385], // SMHiggsBuilder.py:264
            ),
            "13p6TeV" | "13.6TeV" => {
                warnings.push(
                    "WARNING: SM Higgs coupling table at 13.6 TeV is not tabulated in Combine/YR4; \
                     approximating via 60% linear interpolation between 13 TeV and 14 TeV tables"
                        .into(),
                );
                let w = 0.6;
                let mix = |a: f64, b: f64| a + w * (b - a);
                (
                    mix(0.3639833449, 0.3653374233),
                    [
                        mix(1.04, 1.039),
                        0.002,
                        mix(-0.038, -0.037),
                        -0.005,
                        0.0004,
                        0.00002,
                    ],
                    [
                        mix(0.456, 0.468),
                        0.0004,
                        mix(2.455, 2.475),
                        0.003,
                        mix(-1.902, -1.935),
                        mix(-0.011, -0.010),
                    ],
                    [mix(2.633, 2.582), mix(3.578, 3.538), mix(-5.211, -5.120)],
                    [mix(2.909, 2.988), mix(2.310, 2.397), mix(-4.220, -4.385)],
                )
            }
            other => {
                return Err(format!(
                    "SM Higgs tables: unsupported center-of-mass energy '{other}' \
                     (supported: 7TeV, 8TeV, 13TeV, 14TeV, and approximate 13p6TeV)"
                ));
            }
        };

        Ok((
            Self {
                br_hbb,
                br_htt,
                br_hmm,
                br_hcc,
                br_hss,
                br_hgluglu,
                br_hgg,
                br_hzg,
                br_hww,
                br_hzz,
                r_vbf,
                r_vh: 0.642,
                ggh,
                ggzh,
                thq,
                thw,
                hgluglu: [1.111385465, 1.156395457e-2, -1.229494194e-1],
                hgg: [
                    7.1482e-2,
                    1.9444e-5,
                    1.5887,
                    -1.7672e-3,
                    -0.67400,
                    8.3495e-3,
                    2.3464e-5,
                    -1.9077e-3,
                    4.2720e-5,
                    9.0143e-3,
                ],
                hzg: [
                    3.4687e-3,
                    3.0408e-6,
                    1.1180,
                    -1.7675e-4,
                    -0.12455,
                    3.1761e-3,
                    2.3809e-9,
                    -5.2753e-6,
                    1.6882e-7,
                    9.4771e-5,
                ],
            },
            warnings,
        ))
    }

    fn sum_sm_br(&self) -> f64 {
        self.br_hbb
            + self.br_htt
            + self.br_hmm
            + self.br_hcc
            + self.br_hss
            + self.br_hgluglu
            + self.br_hgg
            + self.br_hzg
            + self.br_hww
            + self.br_hzz
    }
}

const KNOWN_PROD: &[&str] = &[
    "ggH", "qqH", "VH", "WH", "ZH", "ttH", "tHq", "tHW", "ggZH", "bbH", "WPlusH", "WMinusH",
];

const KNOWN_DECAYS: &[&str] = &[
    "hgluglu", "hww", "hzz", "hgg", "htt", "hbb", "hzg", "hcc", "hmm", "hss", "hinv",
];

/// Extract `(production, optional_decay, energy)` from `(channel, process)` following Combine's
/// `getHiggsProdDecMode` without depending on datacard filenames!
fn parse_higgs_prod_dec(channel: &str, process: &str, default_energy: &str) -> Result<(String, Option<String>, String), String> {
    let prod_raw = process.split('_').next().unwrap_or(process);
    let prod = match prod_raw {
        "WPlusH" | "WMinusH" => "WH".to_string(),
        p if KNOWN_PROD.contains(&p) => p.to_string(),
        other => {
            return Err(format!(
                "Higgs model: unrecognized production mode '{other}' in {channel}/{process} \
                 (expected one of {})",
                KNOWN_PROD.join(", ")
            ));
        }
    };

    // Decay mode matching Combine `PhysicsModel.py:300-322`:
    // - If `process` contains `_`, extract decay ONLY from the trailing `_<suffix>` (never silently
    //   falling back to `channel` when `process` carries a non-decay postfix);
    // - Otherwise inspect `channel`;
    // - Return an error whenever multiple known Higgs decay modes match ambiguously.
    let decay_source = if let Some((_, suffix)) = process.rsplit_once('_') {
        suffix
    } else {
        channel
    };
    let lower = decay_source.to_ascii_lowercase();
    let matches: Vec<&str> = KNOWN_DECAYS
        .iter()
        .copied()
        .filter(|&d| lower.contains(d))
        .collect();
    if matches.len() > 1 {
        return Err(format!(
            "Higgs model: ambiguous decay mode in {channel}/{process}: '{decay_source}' matches multiple decays [{}]",
            matches.join(", ")
        ));
    }
    let found_decay = matches.first().map(|&d| d.to_string());

    let combined = format!("{process}:{channel}");
    let energy = if combined.contains("13p6TeV") || combined.contains("13.6TeV") {
        "13p6TeV"
    } else if combined.contains("14TeV") {
        "14TeV"
    } else if combined.contains("13TeV") {
        "13TeV"
    } else if combined.contains("8TeV") {
        "8TeV"
    } else if combined.contains("7TeV") {
        "7TeV"
    } else {
        default_energy
    };

    Ok((prod, found_decay, energy.to_string()))
}

/// Build the exact resolved-loop + total-width scaling expressions for any set of symbolic
/// couplings `(kW, kZ, kt, kb, ktau, kmu, kc, kg_eff, kgam_eff, kzgam_eff, br_inv, br_undet)`.
#[allow(clippy::too_many_arguments)]
fn build_kappa_helpers(
    tbl: &SmHiggsParams,
    kw: &str,
    kz: &str,
    kt: &str,
    kb: &str,
    ktau: &str,
    kmu: &str,
    kc: &str,
    kg_eff: Option<&str>,
    kgam_eff: Option<&str>,
    kzgam_eff: Option<&str>,
    br_inv: Option<&str>,
    br_undet: Option<&str>,
) -> HashMap<String, String> {
    let mut h = HashMap::new();

    // Production scalings
    let vbf_den = 1.0 + tbl.r_vbf;
    h.insert(
        "xs_qqH".into(),
        format!(
            "(({kw})^2 + ({:.15e})*({kz})^2) / ({:.15e})",
            tbl.r_vbf, vbf_den
        ),
    );
    h.insert("xs_WH".into(), format!("({kw})^2"));
    h.insert("xs_ZH".into(), format!("({kz})^2"));
    // Merged VH cross-section weighting using sigma_ZH / sigma_WH = 0.642 (LHCHXSWG 13 TeV:
    // 0.888 pb / 1.383 pb), instead of VBF's sigma_ZZH / sigma_WWH = 0.364 (`REV-PHYS-05`).
    let vh_den = 1.0 + tbl.r_vh;
    h.insert(
        "xs_VH".into(),
        format!(
            "(({kw})^2 + ({:.15e})*({kz})^2) / ({:.15e})",
            tbl.r_vh, vh_den
        ),
    );
    h.insert("xs_ttH".into(), format!("({kt})^2"));
    h.insert("xs_bbH".into(), format!("({kb})^2"));

    let ggh_expr = if let Some(kg) = kg_eff {
        format!("({kg})^2")
    } else {
        let c = tbl.ggh;
        let sum: f64 = c.iter().sum();
        format!(
            "(({:.15e})*({kt})^2 + ({:.15e})*({kb})^2 + ({:.15e})*({kt})*({kb}) \
             + ({:.15e})*({kt})*({kc}) + ({:.15e})*({kb})*({kc}) + ({:.15e})*({kc})^2) / ({:.15e})",
            c[0], c[1], c[2], c[3], c[4], c[5], sum
        )
    };
    h.insert("xs_ggH".into(), ggh_expr);

    {
        let c = tbl.ggzh;
        let sum: f64 = c.iter().sum();
        h.insert(
            "xs_ggZH".into(),
            format!(
                "(({:.15e})*({kt})^2 + ({:.15e})*({kb})^2 + ({:.15e})*({kz})^2 \
                 + ({:.15e})*({kt})*({kb}) + ({:.15e})*({kt})*({kz}) + ({:.15e})*({kb})*({kz})) / ({:.15e})",
                c[0], c[1], c[2], c[3], c[4], c[5], sum
            ),
        );
    }
    {
        let c = tbl.thq;
        let sum: f64 = c.iter().sum();
        h.insert(
            "xs_tHq".into(),
            format!(
                "(({:.15e})*({kt})^2 + ({:.15e})*({kw})^2 + ({:.15e})*({kt})*({kw})) / ({:.15e})",
                c[0], c[1], c[2], sum
            ),
        );
    }
    {
        let c = tbl.thw;
        let sum: f64 = c.iter().sum();
        h.insert(
            "xs_tHW".into(),
            format!(
                "(({:.15e})*({kt})^2 + ({:.15e})*({kw})^2 + ({:.15e})*({kt})*({kw})) / ({:.15e})",
                c[0], c[1], c[2], sum
            ),
        );
    }

    // Partial-width scalings
    h.insert("pw_hww".into(), format!("({kw})^2"));
    h.insert("pw_hzz".into(), format!("({kz})^2"));
    h.insert("pw_hbb".into(), format!("({kb})^2"));
    h.insert("pw_hss".into(), format!("({kb})^2"));
    h.insert("pw_hcc".into(), format!("({kc})^2"));
    h.insert("pw_htt".into(), format!("({ktau})^2"));
    h.insert("pw_hmm".into(), format!("({kmu})^2"));

    let hgluglu_expr = if let Some(kg) = kg_eff {
        format!("({kg})^2")
    } else {
        let c = tbl.hgluglu;
        format!(
            "({:.15e})*({kt})^2 + ({:.15e})*({kb})^2 + ({:.15e})*({kt})*({kb})",
            c[0], c[1], c[2]
        )
    };
    h.insert("pw_hgluglu".into(), hgluglu_expr);

    let hgg_expr = if let Some(kgam) = kgam_eff {
        format!("({kgam})^2")
    } else {
        let c = tbl.hgg;
        let sum: f64 = c.iter().sum();
        format!(
            "(({:.15e})*({kt})^2 + ({:.15e})*({kb})^2 + ({:.15e})*({kw})^2 \
             + ({:.15e})*({kt})*({kb}) + ({:.15e})*({kt})*({kw}) + ({:.15e})*({kb})*({kw}) \
             + ({:.15e})*({ktau})^2 + ({:.15e})*({kt})*({ktau}) + ({:.15e})*({kb})*({ktau}) \
             + ({:.15e})*({kw})*({ktau})) / ({:.15e})",
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], sum
        )
    };
    h.insert("pw_hgg".into(), hgg_expr);

    let hzg_expr = if let Some(kzgam) = kzgam_eff {
        format!("({kzgam})^2")
    } else {
        let c = tbl.hzg;
        let sum: f64 = c.iter().sum();
        format!(
            "(({:.15e})*({kt})^2 + ({:.15e})*({kb})^2 + ({:.15e})*({kw})^2 \
             + ({:.15e})*({kt})*({kb}) + ({:.15e})*({kt})*({kw}) + ({:.15e})*({kb})*({kw}) \
             + ({:.15e})*({ktau})^2 + ({:.15e})*({kt})*({ktau}) + ({:.15e})*({kb})*({ktau}) \
             + ({:.15e})*({kw})*({ktau})) / ({:.15e})",
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], sum
        )
    };
    h.insert("pw_hzg".into(), hzg_expr);

    // Total width closure kappa_H^2
    let br_sum = tbl.sum_sm_br();
    let num = format!(
        "({:.15e})*pw_hbb + ({:.15e})*pw_htt + ({:.15e})*pw_hmm + ({:.15e})*pw_hcc \
         + ({:.15e})*pw_hss + ({:.15e})*pw_hgluglu + ({:.15e})*pw_hgg + ({:.15e})*pw_hzg \
         + ({:.15e})*pw_hww + ({:.15e})*pw_hzz",
        tbl.br_hbb,
        tbl.br_htt,
        tbl.br_hmm,
        tbl.br_hcc,
        tbl.br_hss,
        tbl.br_hgluglu,
        tbl.br_hgg,
        tbl.br_hzg,
        tbl.br_hww,
        tbl.br_hzz
    );
    // Guard BSM denominator `1 - BRinv - BRundet > 0` so unphysical points inside the POI box
    // evaluate as non-finite (NLL = +inf) instead of yielding 0 or negative partial/total widths
    // (`PHYS-18`), while preserving Combine's exact `BRundet` POI parameterization.
    let denom_expr = match (br_inv, br_undet) {
        (Some(bi), Some(bu)) => {
            let f = format!("1.0 - ({bi}) - ({bu})");
            format!("(({f}) > 0.0 ? (({br_sum:.15e}) * ({f})) : (0.0 / 0.0))")
        }
        (Some(bi), None) => {
            let f = format!("1.0 - ({bi})");
            format!("(({f}) > 0.0 ? (({br_sum:.15e}) * ({f})) : (0.0 / 0.0))")
        }
        (None, Some(bu)) => {
            let f = format!("1.0 - ({bu})");
            format!("(({f}) > 0.0 ? (({br_sum:.15e}) * ({f})) : (0.0 / 0.0))")
        }
        (None, None) => format!("({br_sum:.15e})"),
    };
    h.insert("kappa_H2".into(), format!("({num}) / ({denom_expr})"));
    h
}

/// Bind SM Higgs scaling formulas onto all signal cells of `model`.
#[allow(clippy::too_many_arguments)]
fn bind_higgs_cells(
    model: &mut Model,
    mass: f64,
    default_energy: &str,
    helpers_for_energy: &dyn Fn(&SmHiggsParams) -> HashMap<String, String>,
    br_inv_var: Option<&str>,
    prefix: &str,
    verbose: bool,
    notes: &mut Vec<String>,
) -> Result<(), String> {
    // Validate default mass/energy eagerly even if card has 0 signal cells
    let (_, default_warns) = SmHiggsParams::for_mass_energy(mass, default_energy)?;
    for w in default_warns {
        if !notes.contains(&w) {
            eprintln!("{w}");
            notes.push(w);
        }
    }
    let mut cache: HashMap<String, HashMap<String, String>> = HashMap::new();
    let mut warned_vh_energy = false;
    let n_cells = model.cells.len();
    for i in 0..n_cells {
        if !model.is_signal[i] {
            model.cell_yield_scale[i] = YieldScale::One;
            continue;
        }
        let ch = model.channel_of[model.cell_bin[i]].clone();
        let proc_name = model.cells[i].1.clone();
        let (prod, decay_opt, energy) = parse_higgs_prod_dec(&ch, &proc_name, default_energy)?;
        let decay = decay_opt.ok_or_else(|| {
            format!(
                "{prefix}: could not determine Higgs decay mode for signal {ch}/{proc_name} \
                 (include one of _hgg, _hzz, _hww, _hbb, _htt, _hmm, _hzg, _hcc, _hgluglu, _hinv)"
            )
        })?;
        if prod == "VH" && energy != "13TeV" && !warned_vh_energy {
            warned_vh_energy = true;
            let w = format!(
                "WARNING: {prefix}: merged VH production at {energy} uses 13 TeV sigma_ZH/sigma_WH = 0.642 \
                 (split WH and ZH processes for exact {energy} weighting)"
            );
            eprintln!("{w}");
            notes.push(w);
        }
        if !cache.contains_key(&energy) {
            let (tbl, warns) = SmHiggsParams::for_mass_energy(mass, &energy)?;
            for w in warns {
                if !notes.contains(&w) {
                    eprintln!("{w}");
                    notes.push(w);
                }
            }
            cache.insert(energy.clone(), helpers_for_energy(&tbl));
        }
        let helpers = &cache[&energy];

        let formula = if decay == "hinv" {
            if let Some(bi) = br_inv_var {
                format!("xs_{prod} * ({bi})")
            } else {
                "0.0".to_string()
            }
        } else {
            format!("xs_{prod} * pw_{decay} / kappa_H2")
        };
        let (expr, args) = compile_named_expr(&formula, helpers, model)?;
        let (scale, _) = expr_to_yield_scale(
            model,
            format!("{prefix}_{prod}_{decay}_{energy}"),
            expr,
            args,
        )?;
        model.cell_yield_scale[i] = scale;
        if verbose {
            notes.push(format!("{ch}/{proc_name} ({prod}, {decay}, {energy}) -> {formula}"));
        }
    }
    Ok(())
}

/// Emit a clear warning (in both `notes` and `stderr`) when `higgsMassRange=` requests `MH` as a
/// floating POI while no active cell yield, formula, or constraint depends on `MH` (`REV-PHYS-05`).
fn warn_if_dead_mh(
    model: &Model,
    mh_idx: usize,
    model_label: &str,
    lo: f64,
    hi: f64,
    notes: &mut Vec<String>,
) {
    let used_in_scale = model.cell_yield_scale.iter().any(|s| match s {
        YieldScale::Param(k) => *k == mh_idx,
        YieldScale::Expr(ei) => model
            .yield_exprs
            .get(*ei)
            .is_some_and(|ye| ye.args.contains(&mh_idx)),
        YieldScale::One => false,
    });
    let used_in_rp = model
        .cell_rate_params
        .iter()
        .any(|rps| rps.iter().any(|&j| model.n_lnn + j == mh_idx));
    let used_in_formula = model
        .formulas
        .iter()
        .any(|f| !f.cells.is_empty() && f.args.contains(&mh_idx));
    let used_in_constr = model.constraints.iter().any(|c| c.index == mh_idx)
        || model
            .formula_constraints
            .iter()
            .any(|fc| fc.args.contains(&mh_idx));
    if !(used_in_scale || used_in_rp || used_in_formula || used_in_constr) {
        let msg = format!(
            "{model_label}: floating POI 'MH' in [{lo}, {hi}] has no yield or BR dependence \
             (dNLL/dMH == 0 identically; built-in SM Higgs tables are evaluated at fixed mass); \
             fits will report a flat interval over [{lo}, {hi}]"
        );
        eprintln!("warning: {msg}");
        notes.push(format!("WARNING: {msg}"));
    }
}

// --- 4a. cVcF / kVkF / K3 / K3Inv ---

fn apply_cvcf(
    model: &mut Model,
    options: &[String],
    default_mass: Option<f64>,
    default_inv: bool,
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut add_inv = default_inv;
    let mut mass = default_mass.unwrap_or(125.0);
    let mut energy = "13TeV".to_string();
    let mut kv_range = (0.0, 2.0);
    let mut kf_range = (-2.0, 2.0);
    let mut mh_range: Option<(f64, f64)> = None;
    let mut bru_explicit = false;
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if po == "BRU=0" {
            bru_explicit = true;
        } else if po == "BRU=1" || po == "BRU=true" || po == "BRU=yes" {
            return Err(
                "BRU=1 partial-width uncertainty nuisances are not yet implemented; pass BRU=0 or omit"
                    .into(),
            );
        } else if po.starts_with("BRU=") {
            return Err(format!("cVcF: unsupported option '{po}' (expected BRU=0)"));
        } else if po == "doBSM=1" || po == "addInvisible=1" || po == "floatbrinv=1" {
            add_inv = true;
        } else if po == "doBSM=0" || po == "addInvisible=0" || po == "floatbrinv=0" {
            add_inv = false;
        } else if let Some(v) = po.strip_prefix("mass=") {
            mass = parse_f64_or_inf(v)?;
        } else if let Some(v) = po.strip_prefix("energy=") {
            energy = v.to_string();
        } else if let Some(v) = po.strip_prefix("kVRange=").or_else(|| po.strip_prefix("cVRange=")) {
            kv_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("kFRange=").or_else(|| po.strip_prefix("cFRange=")) {
            kf_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else if po.starts_with("dohmm=") || po.starts_with("dohzg=") || po.starts_with("dohcc") {
            return Err(format!(
                "cVcF: option '{po}' is not supported by cVcF/K3 (all fermions share kappa_F and loops are resolved)"
            ));
        } else {
            return Err(format!("cVcF: unknown physics option '{po}'"));
        }
    }

    if !bru_explicit {
        notes.push(
            "WARNING: cVcF: partial-width theoretical uncertainty nuisances (Combine default BRU=1) \
             are not enabled; running with BRU=0 (pass BRU=0 explicitly to silence)"
                .into(),
        );
    }

    let (kv_idx, a1) = ensure_parameter(model, "kappa_V", 1.0, kv_range, false, true)?;
    let (kf_idx, a2) = ensure_parameter(model, "kappa_F", 1.0, kf_range, false, true)?;
    if a1 {
        added_params.push("kappa_V".into());
    }
    if a2 {
        added_params.push("kappa_F".into());
    }
    let mut pois = vec![kv_idx, kf_idx];
    let br_inv_var = if add_inv {
        let (bi_idx, a3) = ensure_parameter(model, "BRinv", 0.0, (0.0, 1.0), false, true)?;
        if a3 {
            added_params.push("BRinv".into());
        }
        pois.push(bi_idx);
        Some("BRinv")
    } else {
        None
    };
    let mh_poi = if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) = ensure_parameter(model, "MH", 125.0_f64.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        pois.push(mh_idx);
        Some((mh_idx, lo, hi))
    } else {
        None
    };

    bind_higgs_cells(
        model,
        mass,
        &energy,
        &|tbl| {
            build_kappa_helpers(
                tbl, "kappa_V", "kappa_V", "kappa_F", "kappa_F", "kappa_F", "kappa_F", "kappa_F",
                None, None, None, br_inv_var, None,
            )
        },
        br_inv_var,
        "cVcF",
        verbose,
        &mut notes,
    )?;

    if let Some((mh_idx, lo, hi)) = mh_poi {
        warn_if_dead_mh(
            model,
            mh_idx,
            if add_inv { "cVcFinv" } else { "cVcF" },
            lo,
            hi,
            &mut notes,
        );
    }

    model.redefine_pois(pois)?;
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: if add_inv { "cVcFinv" } else { "cVcF" }.into(),
        pois: model.pois.iter().map(|&k| model.names[k].clone()).collect(),
        added_params,
        scaled_cells,
        unity_cells,
        zero_cells,
        yield_exprs_added: model.yield_exprs.len() - ye_before,
        formula_constraints_added: model.formula_constraints.len() - fc_before,
        notes,
    })
}

// --- 4b. c5 (K1) / c7 (K2) / c7inv (K2Inv) / K2Undet ---

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KappaVariant {
    C5,
    C7,
    C7Inv,
    C7Undet,
}

fn apply_kappas(
    model: &mut Model,
    options: &[String],
    default_mass: Option<f64>,
    variant: KappaVariant,
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let resolved = variant == KappaVariant::C5;
    let mut add_inv = matches!(variant, KappaVariant::C7Inv | KappaVariant::C7Undet);
    let mut add_undet = variant == KappaVariant::C7Undet;
    // Explicit `dohmm=0|1` only (default `false` so models without H->mumu do not get an
    // unconstrained flat `kappa_mu` direction; Combine's LHCHCGModels defaults `promote_hmm=True`).
    let mut do_hmm = false;
    let mut do_hzg = false;
    let mut add_kc = false;
    let mut mass = default_mass.unwrap_or(125.0);
    let mut energy = "13TeV".to_string();
    let mut mh_range: Option<(f64, f64)> = None;
    let mut bru_explicit = false;
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if po == "BRU=0" {
            bru_explicit = true;
        } else if po == "BRU=1" || po == "BRU=true" || po == "BRU=yes" {
            return Err(
                "BRU=1 partial-width uncertainty nuisances are not yet implemented; pass BRU=0 or omit"
                    .into(),
            );
        } else if po.starts_with("BRU=") {
            return Err(format!("c5/c7: unsupported option '{po}' (expected BRU=0)"));
        } else if po == "dohmm=1" || po == "dohmm" {
            do_hmm = true;
        } else if po == "dohmm=0" {
            do_hmm = false;
        } else if po == "dohzg=1" || po == "dohzg" {
            do_hzg = true;
        } else if po == "dohzg=0" {
            do_hzg = false;
        } else if po == "addInvisible=1" || po == "doBSM=1" {
            add_inv = true;
        } else if po == "addInvisible=0" {
            add_inv = false;
        } else if po == "addUndetected=1" {
            add_undet = true;
        } else if po == "addKappaC=1" {
            add_kc = true;
        } else if let Some(v) = po.strip_prefix("mass=") {
            mass = parse_f64_or_inf(v)?;
        } else if let Some(v) = po.strip_prefix("energy=") {
            energy = v.to_string();
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else if po.starts_with("dohccgluglu=") {
            // Combine no-op on K1/K2 (LHCHCGModels.py:87-98 only affects ratio models)
        } else {
            return Err(format!("c5/c7: unknown physics option '{po}'"));
        }
    }

    if !bru_explicit {
        notes.push(
            "WARNING: kappa model: partial-width theoretical uncertainty nuisances (Combine default BRU=1) \
             are not enabled; running with BRU=0 (pass BRU=0 explicitly to silence)"
                .into(),
        );
    }

    // Core 5 tree-level couplings (exact Combine LHCHCGModels bounds)
    let core = [
        ("kappa_W", (0.0, 2.0)),
        ("kappa_Z", (0.0, 2.0)),
        ("kappa_tau", (0.0, 3.0)),
        ("kappa_t", (0.0, 4.0)),
        ("kappa_b", (0.0, 3.0)),
    ];
    let mut pois = Vec::new();
    for (name, bounds) in core {
        let (idx, added) = ensure_parameter(model, name, 1.0, bounds, false, true)?;
        if added {
            added_params.push(name.into());
        }
        pois.push(idx);
    }

    let kmu_sym = if do_hmm {
        let (idx, added) = ensure_parameter(model, "kappa_mu", 1.0, (0.0, 5.0), false, true)?;
        if added {
            added_params.push("kappa_mu".into());
        }
        pois.push(idx);
        "kappa_mu"
    } else {
        "kappa_tau"
    };

    let kc_sym = if add_kc {
        let (idx, added) = ensure_parameter(model, "kappa_c", 1.0, (0.0, 10.0), false, true)?;
        if added {
            added_params.push("kappa_c".into());
        }
        pois.push(idx);
        "kappa_c"
    } else {
        "kappa_t"
    };

    let (kg_eff, kgam_eff, kzgam_eff) = if resolved {
        (None, None, None)
    } else {
        let (ig, ag) = ensure_parameter(model, "kappa_g", 1.0, (0.0, 2.0), false, true)?;
        let (igam, agam) = ensure_parameter(model, "kappa_gam", 1.0, (0.0, 2.5), false, true)?;
        if ag {
            added_params.push("kappa_g".into());
        }
        if agam {
            added_params.push("kappa_gam".into());
        }
        pois.push(ig);
        pois.push(igam);
        let kzgam = if do_hzg {
            let (izg, azg) = ensure_parameter(model, "kappa_Zgam", 1.0, (0.0, 5.0), false, true)?;
            if azg {
                added_params.push("kappa_Zgam".into());
            }
            pois.push(izg);
            Some("kappa_Zgam")
        } else {
            // Upstream Combine LHCHCGModels.py:512-515: K2 without `dohzg` sets Scaling_hzg = kappa_gam^2.
            Some("kappa_gam")
        };
        (Some("kappa_g"), Some("kappa_gam"), kzgam)
    };

    let br_inv_var = if add_inv {
        let (idx, added) = ensure_parameter(model, "BRinv", 0.0, (0.0, 1.0), false, true)?;
        if added {
            added_params.push("BRinv".into());
        }
        pois.push(idx);
        Some("BRinv")
    } else {
        None
    };

    let br_undet_var = if add_undet {
        let (idx, added) = ensure_parameter(model, "BRundet", 0.0, (0.0, 1.0), false, true)?;
        if added {
            added_params.push("BRundet".into());
        }
        pois.push(idx);
        Some("BRundet")
    } else {
        None
    };

    let mh_poi = if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) = ensure_parameter(model, "MH", 125.0_f64.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        pois.push(mh_idx);
        Some((mh_idx, lo, hi))
    } else {
        None
    };

    if add_inv && add_undet {
        notes.push(
            "NOTE: K2Undet requires physical domain 1 - BRinv - BRundet > 0; points with \
             BRinv + BRundet >= 1 evaluate as non-finite (NLL = +inf)"
                .into(),
        );
    }

    let label = match variant {
        KappaVariant::C5 => "c5",
        KappaVariant::C7 => "c7",
        KappaVariant::C7Inv => "c7inv",
        KappaVariant::C7Undet => "K2Undet",
    };

    bind_higgs_cells(
        model,
        mass,
        &energy,
        &|tbl| {
            build_kappa_helpers(
                tbl,
                "kappa_W",
                "kappa_Z",
                "kappa_t",
                "kappa_b",
                "kappa_tau",
                kmu_sym,
                kc_sym,
                kg_eff,
                kgam_eff,
                kzgam_eff,
                br_inv_var,
                br_undet_var,
            )
        },
        br_inv_var,
        label,
        verbose,
        &mut notes,
    )?;

    if let Some((mh_idx, lo, hi)) = mh_poi {
        warn_if_dead_mh(model, mh_idx, label, lo, hi, &mut notes);
    }

    model.redefine_pois(pois)?;
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: label.into(),
        pois: model.pois.iter().map(|&k| model.names[k].clone()).collect(),
        added_params,
        scaled_cells,
        unity_cells,
        zero_cells,
        yield_exprs_added: model.yield_exprs.len() - ye_before,
        formula_constraints_added: model.formula_constraints.len() - fc_before,
        notes,
    })
}

// --- 4c. floatingXSHiggs ---

fn apply_floating_xs_higgs(
    model: &mut Model,
    options: &[String],
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut modes: Vec<String> = vec!["ggH".into(), "qqH".into(), "VH".into(), "ttH".into()];
    let mut tth_as_ggh = false;
    let mut custom_pois: Option<Vec<String>> = None;
    let mut mh_range: Option<(f64, f64)> = None;
    let mut verbose = false;
    let mut ranges: HashMap<String, (f64, f64)> = HashMap::from([
        ("ggH".into(), (0.0, 4.0)),
        ("qqH".into(), (0.0, 10.0)),
        ("VH".into(), (0.0, 20.0)),
        ("WH".into(), (0.0, 20.0)),
        ("ZH".into(), (0.0, 20.0)),
        ("ttH".into(), (0.0, 20.0)),
    ]);

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if let Some(v) = po.strip_prefix("modes=") {
            modes = v
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
        } else if po == "ttH=ggH" {
            tth_as_ggh = true;
        } else if let Some(v) = po.strip_prefix("poi=") {
            custom_pois = Some(
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect(),
            );
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else if let Some((k, v)) = po.split_once("Range=") {
            if ranges.contains_key(k) {
                ranges.insert(k.to_string(), parse_range_pair(v)?);
            } else {
                return Err(format!("floatingXSHiggs: unknown mode range '{po}'"));
            }
        } else {
            return Err(format!("floatingXSHiggs: unknown physics option '{po}'"));
        }
    }

    if tth_as_ggh {
        if !modes.iter().any(|m| m == "ggH") {
            return Err("floatingXSHiggs: cannot set ttH=ggH without ggH in modes".into());
        }
        modes.retain(|m| m != "ttH");
    }

    let mut mode_idx: HashMap<String, usize> = HashMap::new();
    let mut poi_indices = Vec::new();
    for m in &modes {
        let pname = format!("r_{m}");
        let bounds = ranges.get(m).copied().unwrap_or((0.0, 20.0));
        let (idx, added) =
            ensure_parameter(model, &pname, 1.0_f64.clamp(bounds.0, bounds.1), bounds, false, true)?;
        if added {
            added_params.push(pname);
        }
        mode_idx.insert(m.clone(), idx);
        poi_indices.push(idx);
    }

    {
        let st = model.structure_mut();
        for i in 0..st.cells.len() {
            if !st.is_signal[i] {
                st.cell_yield_scale[i] = YieldScale::One;
                continue;
            }
            let ch = &st.channel_of[st.cell_bin[i]];
            let proc_name = &st.cells[i].1;
            let (prod, _, _) = parse_higgs_prod_dec(ch, proc_name, "13TeV")?;
            let target_mode: Option<&str> = match prod.as_str() {
                "ggH" | "bbH" => mode_idx.contains_key("ggH").then_some("ggH"),
                "qqH" => mode_idx.contains_key("qqH").then_some("qqH"),
                "ttH" | "tHq" | "tHW" => {
                    if mode_idx.contains_key("ttH") {
                        Some("ttH")
                    } else if tth_as_ggh {
                        Some("ggH")
                    } else {
                        None
                    }
                }
                // Fixes Combine's PhysicsModel.py bug where r_WH and r_ZH were created but never wired!
                "WH" => {
                    if mode_idx.contains_key("WH") {
                        Some("WH")
                    } else if mode_idx.contains_key("VH") {
                        Some("VH")
                    } else {
                        None
                    }
                }
                "ZH" | "ggZH" => {
                    if mode_idx.contains_key("ZH") {
                        Some("ZH")
                    } else if mode_idx.contains_key("VH") {
                        Some("VH")
                    } else {
                        None
                    }
                }
                "VH" => mode_idx.contains_key("VH").then_some("VH"),
                _ => None,
            };
            if let Some(tm) = target_mode {
                st.cell_yield_scale[i] = YieldScale::Param(mode_idx[tm]);
                if verbose {
                    notes.push(format!("{ch}/{proc_name} -> r_{tm}"));
                }
            } else {
                st.cell_yield_scale[i] = YieldScale::One;
                if verbose {
                    notes.push(format!("{ch}/{proc_name} -> 1"));
                }
            }
        }
    }

    let mut final_pois = if let Some(explicit) = custom_pois {
        let mut out = Vec::new();
        for name in explicit {
            let idx = model
                .names
                .iter()
                .position(|n| n == &name)
                .ok_or_else(|| format!("floatingXSHiggs: unknown POI '{name}'"))?;
            out.push(idx);
        }
        out
    } else {
        poi_indices
    };

    if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) = ensure_parameter(model, "MH", 125.0_f64.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        final_pois.push(mh_idx);
        warn_if_dead_mh(model, mh_idx, "floatingXSHiggs", lo, hi, &mut notes);
    }

    if !final_pois.is_empty() {
        model.redefine_pois(final_pois)?;
    }
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "floatingXSHiggs".into(),
        pois: model.pois.iter().map(|&k| model.names[k].clone()).collect(),
        added_params,
        scaled_cells,
        unity_cells,
        zero_cells,
        yield_exprs_added: model.yield_exprs.len() - ye_before,
        formula_constraints_added: model.formula_constraints.len() - fc_before,
        notes,
    })
}

// --- 4d. rVrF (`rVrFXSHiggs`) ---

fn apply_rvrf(model: &mut Model, options: &[String]) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();
    let mut rv_range = (-5.0, 15.0);
    let mut rf_range = (-4.0, 8.0);
    let mut mh_range: Option<(f64, f64)> = None;
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if let Some(v) = po.strip_prefix("RVRange=").or_else(|| po.strip_prefix("rVRange=")) {
            rv_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("RFRange=").or_else(|| po.strip_prefix("rFRange=")) {
            rf_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else {
            return Err(format!("rVrF: unknown physics option '{po}'"));
        }
    }

    let (rv_idx, a1) = ensure_parameter(model, "RV", 1.0, rv_range, false, true)?;
    let (rf_idx, a2) = ensure_parameter(model, "RF", 1.0, rf_range, false, true)?;
    if a1 {
        added_params.push("RV".into());
    }
    if a2 {
        added_params.push("RF".into());
    }

    {
        let st = model.structure_mut();
        for i in 0..st.cells.len() {
            if !st.is_signal[i] {
                st.cell_yield_scale[i] = YieldScale::One;
                continue;
            }
            let ch = &st.channel_of[st.cell_bin[i]];
            let proc_name = &st.cells[i].1;
            let (prod, _, _) = parse_higgs_prod_dec(ch, proc_name, "13TeV")?;
            match prod.as_str() {
                "ggH" | "ttH" | "bbH" | "tHq" | "tHW" => {
                    st.cell_yield_scale[i] = YieldScale::Param(rf_idx);
                    if verbose {
                        notes.push(format!("{ch}/{proc_name} -> RF"));
                    }
                }
                "qqH" | "WH" | "ZH" | "VH" | "ggZH" => {
                    st.cell_yield_scale[i] = YieldScale::Param(rv_idx);
                    if verbose {
                        notes.push(format!("{ch}/{proc_name} -> RV"));
                    }
                }
                other => {
                    return Err(format!("rVrF: unknown production mode '{other}'"));
                }
            }
        }
    }

    let mut pois = vec![rv_idx, rf_idx];
    if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) = ensure_parameter(model, "MH", 125.0_f64.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        pois.push(mh_idx);
        warn_if_dead_mh(model, mh_idx, "rVrF", lo, hi, &mut notes);
    }

    model.redefine_pois(pois)?;
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "rVrF".into(),
        pois: model.pois.iter().map(|&k| model.names[k].clone()).collect(),
        added_params,
        scaled_cells,
        unity_cells,
        zero_cells,
        yield_exprs_added: model.yield_exprs.len() - ye_before,
        formula_constraints_added: model.formula_constraints.len() - fc_before,
        notes,
    })
}

// --- 4e. rWZrZ / rWZ (Custodial W/Z symmetry ratio) ---

fn apply_rwzrz(
    model: &mut Model,
    options: &[String],
    single_poi_default: bool,
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();
    let mut rwz_range = (0.0, 10.0);
    let mut rz_range = (0.0, 10.0);
    let mut single_poi = single_poi_default;
    let mut verbose = false;
    let mut mh_range: Option<(f64, f64)> = None;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if let Some(v) = po.strip_prefix("RwzRange=").or_else(|| po.strip_prefix("rWZRange=")) {
            rwz_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("RhzzRange=").or_else(|| po.strip_prefix("rZRange=")) {
            rz_range = parse_range_pair(v)?;
        } else if po == "poi=Rwz" {
            single_poi = true;
        } else if po == "poi=Rwz,Rhzz" {
            single_poi = false;
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else {
            return Err(format!("rWZrZ: unknown physics option '{po}'"));
        }
    }

    let (rwz_idx, a1) = ensure_parameter(model, "Rwz", 1.0, rwz_range, false, true)?;
    let (rz_idx, a2) = ensure_parameter(model, "Rhzz", 1.0, rz_range, false, true)?;
    if a1 {
        added_params.push("Rwz".into());
    }
    if a2 {
        added_params.push("Rhzz".into());
    }

    let helpers = HashMap::new();
    let (e_hww, a_hww) = compile_named_expr("Rhzz * Rwz", &helpers, model)?;
    let (s_hww, _) = expr_to_yield_scale(model, "Rhww", e_hww, a_hww)?;
    let (s_zero, _) = zero_yield_scale(model)?;

    // Check if any signal specifies hww/hzz decay tags
    let mut has_decay_tags = false;
    for i in 0..model.cells.len() {
        if model.is_signal[i] {
            let ch = &model.channel_of[model.cell_bin[i]];
            if let Ok((_, Some(_), _)) = parse_higgs_prod_dec(ch, &model.cells[i].1, "13TeV") {
                has_decay_tags = true;
                break;
            }
        }
    }

    let (tbl, _) = SmHiggsParams::for_mass_energy(125.0, "13TeV")?;
    let (e_vbf, a_vbf) = compile_named_expr(
        &format!(
            "Rhzz * (Rwz + ({:.15e})) / ({:.15e})",
            tbl.r_vbf,
            1.0 + tbl.r_vbf
        ),
        &helpers,
        model,
    )?;
    let (e_vh, a_vh) = compile_named_expr(
        &format!(
            "Rhzz * (Rwz + ({:.15e})) / ({:.15e})",
            tbl.r_vh,
            1.0 + tbl.r_vh
        ),
        &helpers,
        model,
    )?;
    let (s_vbf_opt, s_vh_opt) = if !has_decay_tags {
        (
            Some(expr_to_yield_scale(model, "RqqH_wz", e_vbf, a_vbf)?.0),
            Some(expr_to_yield_scale(model, "RVH_wz", e_vh, a_vh)?.0),
        )
    } else {
        (None, None)
    };

    {
        let st = model.structure_mut();
        for i in 0..st.cells.len() {
            if !st.is_signal[i] {
                st.cell_yield_scale[i] = YieldScale::One;
                continue;
            }
            let ch = &st.channel_of[st.cell_bin[i]];
            let proc_name = &st.cells[i].1;
            let (prod, decay_opt, _) = parse_higgs_prod_dec(ch, proc_name, "13TeV")?;
            if has_decay_tags {
                match decay_opt.as_deref() {
                    Some("hzz") => {
                        st.cell_yield_scale[i] = YieldScale::Param(rz_idx);
                        if verbose {
                            notes.push(format!("{ch}/{proc_name} -> Rhzz"));
                        }
                    }
                    Some("hww") => {
                        st.cell_yield_scale[i] = s_hww;
                        if verbose {
                            notes.push(format!("{ch}/{proc_name} -> Rhzz * Rwz"));
                        }
                    }
                    _ => {
                        st.cell_yield_scale[i] = s_zero;
                        if verbose {
                            notes.push(format!("{ch}/{proc_name} -> 0"));
                        }
                    }
                }
            } else {
                match prod.as_str() {
                    "ZH" | "ggZH" => st.cell_yield_scale[i] = YieldScale::Param(rz_idx),
                    "WH" => st.cell_yield_scale[i] = s_hww,
                    "qqH" => {
                        st.cell_yield_scale[i] = s_vbf_opt.ok_or_else(|| {
                            "rWZrZ: internal error resolving VBF yield scale".to_string()
                        })?;
                    }
                    "VH" => {
                        st.cell_yield_scale[i] = s_vh_opt.ok_or_else(|| {
                            "rWZrZ: internal error resolving VH yield scale".to_string()
                        })?;
                    }
                    _ => st.cell_yield_scale[i] = s_zero,
                }
            }
        }
    }

    let mut pois = if single_poi {
        vec![rwz_idx]
    } else {
        vec![rwz_idx, rz_idx]
    };
    if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) = ensure_parameter(model, "MH", 125.0_f64.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        pois.push(mh_idx);
        warn_if_dead_mh(model, mh_idx, "rWZrZ", lo, hi, &mut notes);
    }

    model.redefine_pois(pois)?;
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "rWZrZ".into(),
        pois: model.pois.iter().map(|&k| model.names[k].clone()).collect(),
        added_params,
        scaled_cells,
        unity_cells,
        zero_cells,
        yield_exprs_added: model.yield_exprs.len() - ye_before,
        formula_constraints_added: model.formula_constraints.len() - fc_before,
        notes,
    })
}

// ===========================================================================
// 5. STXS-to-EFT / SMEFT Models (`stxs_eft`, `STXStoEFTModel`, `STXStoSMEFTModel`)
// ===========================================================================

#[derive(Debug, Clone)]
struct EftPoiSpec {
    name: String,
    initial: f64,
    bounds: (f64, f64),
    /// Physical Wilson coefficient = `10^(-exponent) * poi_val`.
    exponent: i32,
}

#[derive(Debug, Clone, Default)]
struct EftPoly {
    /// Linear terms `A_j` indexed by Wilson coefficient name.
    linear: Vec<(String, f64)>,
    /// Quadratic terms `B_{jk}` (`j <= k`) indexed by `(name1, name2)`.
    quadratic: Vec<(String, String, f64)>,
}

#[derive(Debug, Clone)]
struct EftBinEntry {
    pattern: String,
    poly: EftPoly,
}

#[derive(Debug, Clone)]
struct EftParametrization {
    pois: Vec<EftPoiSpec>,
    /// Direct per-bin scaling entries (`mu_i = 1 + A c + B c c`), matched against `channel/process`.
    bins: Vec<EftBinEntry>,
    /// Optional factorized production scaling (`prod_key -> EftPoly`).
    production: HashMap<String, EftPoly>,
    /// Optional factorized decay scaling (`decay_key -> EftPoly`).
    decay: HashMap<String, EftPoly>,
    /// Optional total-width scaling `S_tot(c)`.
    total_width: Option<EftPoly>,
}

impl EftPoly {
    fn to_formula(
        &self,
        scale_of: &HashMap<String, f64>,
        include_quad: bool,
    ) -> Result<String, String> {
        let mut terms = vec!["1.0".to_string()];
        for (p, a) in &self.linear {
            let s = *scale_of
                .get(p)
                .ok_or_else(|| format!("STXS/EFT: linear term references undeclared POI '{p}'"))?;
            let eff = a * s;
            if eff != 0.0 {
                terms.push(format!("({eff:.15e})*{p}"));
            }
        }
        if include_quad {
            for (p1, p2, b) in &self.quadratic {
                let s1 = *scale_of.get(p1).ok_or_else(|| {
                    format!("STXS/EFT: quadratic term references undeclared POI '{p1}'")
                })?;
                let s2 = *scale_of.get(p2).ok_or_else(|| {
                    format!("STXS/EFT: quadratic term references undeclared POI '{p2}'")
                })?;
                let eff = b * s1 * s2;
                if eff != 0.0 {
                    terms.push(format!("({eff:.15e})*{p1}*{p2}"));
                }
            }
        }
        Ok(terms.join(" + "))
    }

    /// Combine Taylor expansion of `(1 + Δ_P)(1 + Δ_D) / (1 + Δ_T)` to `O(1/Λ^4)`
    /// (`STXStoSMEFTModel.py`, `modules/03_physics_models_and_workspaces.md` §2.6.2).
    fn taylor_expand(
        prod: &EftPoly,
        dec: &EftPoly,
        tot: &EftPoly,
        poi_names: &[String],
        include_quad: bool,
    ) -> EftPoly {
        fn lin_map(poly: &EftPoly) -> HashMap<&str, f64> {
            let mut m = HashMap::new();
            for (k, v) in &poly.linear {
                *m.entry(k.as_str()).or_insert(0.0) += *v;
            }
            m
        }
        fn quad_map(poly: &EftPoly) -> HashMap<(&str, &str), f64> {
            let mut m = HashMap::new();
            for (k1, k2, v) in &poly.quadratic {
                let key = if k1 <= k2 {
                    (k1.as_str(), k2.as_str())
                } else {
                    (k2.as_str(), k1.as_str())
                };
                *m.entry(key).or_insert(0.0) += *v;
            }
            m
        }

        let ap = lin_map(prod);
        let ad = lin_map(dec);
        let at = lin_map(tot);

        let mut linear = Vec::new();
        for p in poi_names {
            let ps = p.as_str();
            let a = ap.get(ps).copied().unwrap_or(0.0)
                + ad.get(ps).copied().unwrap_or(0.0)
                - at.get(ps).copied().unwrap_or(0.0);
            if a.abs() > 1e-15 {
                linear.push((p.clone(), a));
            }
        }

        let mut quadratic = Vec::new();
        if include_quad {
            let bp = quad_map(prod);
            let bd = quad_map(dec);
            let bt = quad_map(tot);
            for i in 0..poi_names.len() {
                let pi = poi_names[i].as_str();
                let api = ap.get(pi).copied().unwrap_or(0.0);
                let adi = ad.get(pi).copied().unwrap_or(0.0);
                let ati = at.get(pi).copied().unwrap_or(0.0);
                for j in i..poi_names.len() {
                    let pj = poi_names[j].as_str();
                    let key = if pi <= pj { (pi, pj) } else { (pj, pi) };
                    let b_direct = bp.get(&key).copied().unwrap_or(0.0)
                        + bd.get(&key).copied().unwrap_or(0.0)
                        - bt.get(&key).copied().unwrap_or(0.0);
                    let b_cross = if i == j {
                        api * adi - api * ati - adi * ati + ati * ati
                    } else {
                        let apj = ap.get(pj).copied().unwrap_or(0.0);
                        let adj = ad.get(pj).copied().unwrap_or(0.0);
                        let atj = at.get(pj).copied().unwrap_or(0.0);
                        api * adj + apj * adi - api * atj - apj * ati - adi * atj - adj * ati
                            + 2.0 * ati * atj
                    };
                    let b = b_direct + b_cross;
                    if b.abs() > 1e-15 {
                        quadratic.push((poi_names[i].clone(), poi_names[j].clone(), b));
                    }
                }
            }
        }
        EftPoly { linear, quadratic }
    }
}

fn builtin_eft_preset(name: &str) -> Result<EftParametrization, String> {
    let pois = vec![
        EftPoiSpec { name: "cHG".into(), initial: 0.0, bounds: (-5.0, 5.0), exponent: 2 },
        EftPoiSpec { name: "cHW".into(), initial: 0.0, bounds: (-5.0, 5.0), exponent: 1 },
        EftPoiSpec { name: "cHB".into(), initial: 0.0, bounds: (-5.0, 5.0), exponent: 1 },
        EftPoiSpec { name: "cHbox".into(), initial: 0.0, bounds: (-10.0, 10.0), exponent: 0 },
        EftPoiSpec { name: "cuH".into(), initial: 0.0, bounds: (-10.0, 10.0), exponent: 0 },
        EftPoiSpec { name: "cdH".into(), initial: 0.0, bounds: (-10.0, 10.0), exponent: 0 },
    ];
    let mut production = HashMap::new();
    production.insert(
        "ggH".into(),
        EftPoly {
            linear: vec![("cHG".into(), 19.6), ("cHbox".into(), 0.12), ("cuH".into(), -0.125)],
            quadratic: vec![
                ("cHG".into(), "cHG".into(), 96.0),
                ("cHG".into(), "cuH".into(), -1.22),
                ("cuH".into(), "cuH".into(), 0.004),
            ],
        },
    );
    production.insert(
        "qqH".into(),
        EftPoly {
            linear: vec![("cHW".into(), 1.85), ("cHB".into(), 0.42), ("cHbox".into(), 0.12)],
            quadratic: vec![
                ("cHW".into(), "cHW".into(), 0.92),
                ("cHW".into(), "cHB".into(), 0.31),
                ("cHB".into(), "cHB".into(), 0.08),
            ],
        },
    );
    production.insert(
        "WH".into(),
        EftPoly {
            linear: vec![("cHW".into(), 2.90), ("cHbox".into(), 0.12)],
            quadratic: vec![("cHW".into(), "cHW".into(), 2.15)],
        },
    );
    production.insert(
        "ZH".into(),
        EftPoly {
            linear: vec![("cHW".into(), 2.20), ("cHB".into(), 0.85), ("cHbox".into(), 0.12)],
            quadratic: vec![
                ("cHW".into(), "cHW".into(), 1.35),
                ("cHW".into(), "cHB".into(), 0.72),
                ("cHB".into(), "cHB".into(), 0.24),
            ],
        },
    );
    production.insert(
        "VH".into(),
        EftPoly {
            linear: vec![("cHW".into(), 2.60), ("cHB".into(), 0.35), ("cHbox".into(), 0.12)],
            quadratic: vec![("cHW".into(), "cHW".into(), 1.75)],
        },
    );
    production.insert(
        "ttH".into(),
        EftPoly {
            linear: vec![("cuH".into(), -0.122), ("cHG".into(), 1.40), ("cHbox".into(), 0.12)],
            quadratic: vec![
                ("cuH".into(), "cuH".into(), 0.0038),
                ("cHG".into(), "cHG".into(), 1.80),
            ],
        },
    );

    let mut decay = HashMap::new();
    decay.insert(
        "hgg".into(),
        EftPoly {
            linear: vec![("cHW".into(), -2.10), ("cHB".into(), -7.05), ("cHbox".into(), 0.12)],
            quadratic: vec![
                ("cHW".into(), "cHW".into(), 1.15),
                ("cHW".into(), "cHB".into(), 7.40),
                ("cHB".into(), "cHB".into(), 12.5),
            ],
        },
    );
    decay.insert(
        "hzz".into(),
        EftPoly {
            linear: vec![("cHW".into(), -0.45), ("cHB".into(), -0.18), ("cHbox".into(), 0.12)],
            quadratic: vec![("cHW".into(), "cHW".into(), 0.09)],
        },
    );
    decay.insert(
        "hww".into(),
        EftPoly {
            linear: vec![("cHW".into(), -0.58), ("cHbox".into(), 0.12)],
            quadratic: vec![("cHW".into(), "cHW".into(), 0.11)],
        },
    );
    decay.insert(
        "hbb".into(),
        EftPoly {
            linear: vec![("cdH".into(), -4.80), ("cHbox".into(), 0.12)],
            quadratic: vec![("cdH".into(), "cdH".into(), 5.76)],
        },
    );
    decay.insert(
        "htt".into(),
        EftPoly {
            linear: vec![("cHbox".into(), 0.12)],
            quadratic: Vec::new(),
        },
    );
    decay.insert(
        "hgluglu".into(),
        EftPoly {
            linear: vec![("cHG".into(), 19.6), ("cuH".into(), -0.125), ("cHbox".into(), 0.12)],
            quadratic: vec![("cHG".into(), "cHG".into(), 96.0)],
        },
    );

    let total_width = Some(EftPoly {
        linear: vec![
            ("cHG".into(), 1.61),
            ("cHW".into(), -0.14),
            ("cHB".into(), -0.02),
            ("cdH".into(), -2.80),
            ("cHbox".into(), 0.12),
        ],
        quadratic: vec![
            ("cHG".into(), "cHG".into(), 7.86),
            ("cdH".into(), "cdH".into(), 3.35),
        ],
    });

    let mut bins = Vec::new();
    match name.to_ascii_lowercase().as_str() {
        "illustrative" | "stage0_smeft" | "stage0" => {}
        "illustrative_stage1_2" | "stage1_2_smeft" | "stage1_2" => {
            bins.push(EftBinEntry {
                pattern: ".*/ggH_0J.*".into(),
                poly: EftPoly {
                    linear: vec![("cHG".into(), 19.6), ("cuH".into(), -0.125), ("cHbox".into(), 0.12)],
                    quadratic: vec![("cHG".into(), "cHG".into(), 96.0)],
                },
            });
            bins.push(EftBinEntry {
                pattern: ".*/ggH_1J.*".into(),
                poly: EftPoly {
                    linear: vec![("cHG".into(), 19.8), ("cuH".into(), -0.122), ("cHbox".into(), 0.12)],
                    quadratic: vec![("cHG".into(), "cHG".into(), 98.0)],
                },
            });
            bins.push(EftBinEntry {
                pattern: ".*/ggH_GE2J.*".into(),
                poly: EftPoly {
                    linear: vec![("cHG".into(), 20.4), ("cuH".into(), -0.118), ("cHbox".into(), 0.12)],
                    quadratic: vec![("cHG".into(), "cHG".into(), 104.0)],
                },
            });
            bins.push(EftBinEntry {
                pattern: ".*/ggH_PTH_GT200.*".into(),
                poly: EftPoly {
                    linear: vec![("cHG".into(), 24.5), ("cuH".into(), -0.105), ("cHbox".into(), 0.12)],
                    quadratic: vec![("cHG".into(), "cHG".into(), 150.0)],
                },
            });
            bins.push(EftBinEntry {
                pattern: ".*/qqH_GE2J.*".into(),
                poly: EftPoly {
                    linear: vec![("cHW".into(), 2.30), ("cHB".into(), 0.55), ("cHbox".into(), 0.12)],
                    quadratic: vec![("cHW".into(), "cHW".into(), 1.45)],
                },
            });
        }
        other => {
            return Err(format!(
                "STXS/EFT: unknown built-in illustrative SMEFT preset '{other}' \
                 (expected 'illustrative', 'stage0_smeft', or 'stage1_2_smeft'; for publication-grade \
                 SMEFT or HEL-basis STXStoEFTModel supply an explicit paramFile=<file.toml|json>)"
            ));
        }
    }

    Ok(EftParametrization {
        pois,
        bins,
        production,
        decay,
        total_width,
    })
}

fn load_eft_parametrization(path: &Path) -> Result<EftParametrization, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("STXS/EFT: failed to read {}: {e}", path.display()))?;
    let root: Value = if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("toml"))
    {
        let tbl: toml::Table = text
            .parse()
            .map_err(|e| format!("STXS/EFT: invalid TOML in {}: {e}", path.display()))?;
        toml_to_json(&toml::Value::Table(tbl))?
    } else {
        serde_json::from_str(&text)
            .map_err(|e| format!("STXS/EFT: invalid JSON in {}: {e}", path.display()))?
    };
    parse_eft_json(&root)
}

fn parse_eft_poly(obj: &serde_json::Map<String, Value>) -> Result<EftPoly, String> {
    let mut linear = Vec::new();
    if let Some(lin_v) = obj.get("linear").or_else(|| obj.get("A")) {
        let m = lin_v
            .as_object()
            .ok_or_else(|| "STXS/EFT: 'linear' must be a map of {poi: coeff}".to_string())?;
        for (k, v) in m {
            let val = v
                .as_f64()
                .ok_or_else(|| format!("STXS/EFT: non-numeric linear coeff for '{k}'"))?;
            linear.push((k.clone(), val));
        }
    }
    let mut quadratic = Vec::new();
    if let Some(quad_v) = obj.get("quadratic").or_else(|| obj.get("B")) {
        if let Some(m) = quad_v.as_object() {
            for (k, v) in m {
                let val = v
                    .as_f64()
                    .ok_or_else(|| format!("STXS/EFT: non-numeric quadratic coeff for '{k}'"))?;
                let (p1, p2) = k
                    .split_once('*')
                    .or_else(|| k.split_once(':'))
                    .or_else(|| k.split_once(','))
                    .map(|(a, b)| (a.trim().to_string(), b.trim().to_string()))
                    .unwrap_or_else(|| (k.trim().to_string(), k.trim().to_string()));
                quadratic.push((p1, p2, val));
            }
        } else if let Some(arr) = quad_v.as_array() {
            for entry in arr {
                let triple = entry
                    .as_array()
                    .ok_or_else(|| "STXS/EFT: quadratic array items must be [p1, p2, coeff]".to_string())?;
                if triple.len() != 3 {
                    return Err("STXS/EFT: quadratic entry must have 3 elements [p1, p2, coeff]".into());
                }
                let p1 = triple[0]
                    .as_str()
                    .ok_or_else(|| "STXS/EFT: quadratic p1 must be string".to_string())?;
                let p2 = triple[1]
                    .as_str()
                    .ok_or_else(|| "STXS/EFT: quadratic p2 must be string".to_string())?;
                let val = triple[2]
                    .as_f64()
                    .ok_or_else(|| "STXS/EFT: quadratic coeff must be number".to_string())?;
                quadratic.push((p1.to_string(), p2.to_string(), val));
            }
        } else {
            return Err("STXS/EFT: 'quadratic' must be an object or array".into());
        }
    }
    Ok(EftPoly { linear, quadratic })
}

fn parse_eft_json(root: &Value) -> Result<EftParametrization, String> {
    let obj = root
        .as_object()
        .ok_or_else(|| "STXS/EFT parameterization must be a JSON object / TOML table".to_string())?;

    let mut pois = Vec::new();
    let poi_arr = obj
        .get("poi")
        .or_else(|| obj.get("pois"))
        .and_then(Value::as_array)
        .ok_or_else(|| "STXS/EFT parameterization requires 'poi' / 'pois' array".to_string())?;
    for (idx, pv) in poi_arr.iter().enumerate() {
        let p = pv
            .as_object()
            .ok_or_else(|| format!("STXS/EFT: poi[{idx}] must be an object"))?;
        let name = p
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("STXS/EFT: poi[{idx}] missing 'name'"))?
            .to_string();
        let initial = p.get("initial").and_then(Value::as_f64).unwrap_or(0.0);
        let bounds = if let Some(b) = p.get("bounds").and_then(Value::as_array) {
            if b.len() != 2 {
                return Err(format!("STXS/EFT: poi[{idx}] bounds must have 2 entries"));
            }
            let lo = b[0]
                .as_f64()
                .or_else(|| b[0].as_str().and_then(|s| parse_f64_or_inf(s).ok()))
                .ok_or_else(|| format!("STXS/EFT: bad lower bound for {name}"))?;
            let hi = b[1]
                .as_f64()
                .or_else(|| b[1].as_str().and_then(|s| parse_f64_or_inf(s).ok()))
                .ok_or_else(|| format!("STXS/EFT: bad upper bound for {name}"))?;
            (lo, hi)
        } else {
            (-10.0, 10.0)
        };
        let exponent = p.get("exponent").and_then(Value::as_i64).unwrap_or(0) as i32;
        pois.push(EftPoiSpec {
            name,
            initial,
            bounds,
            exponent,
        });
    }

    let mut bins = Vec::new();
    if let Some(arr) = obj.get("bin").or_else(|| obj.get("bins")).and_then(Value::as_array) {
        for (idx, bv) in arr.iter().enumerate() {
            let b = bv
                .as_object()
                .ok_or_else(|| format!("STXS/EFT: bin[{idx}] must be an object"))?;
            let pattern = b
                .get("pattern")
                .or_else(|| b.get("process"))
                .and_then(Value::as_str)
                .ok_or_else(|| format!("STXS/EFT: bin[{idx}] missing 'pattern'"))?
                .to_string();
            let poly = parse_eft_poly(b)?;
            bins.push(EftBinEntry { pattern, poly });
        }
    }

    let mut production = HashMap::new();
    if let Some(pm) = obj.get("production").and_then(Value::as_object) {
        for (k, v) in pm {
            let sub = v
                .as_object()
                .ok_or_else(|| format!("STXS/EFT: production.{k} must be an object"))?;
            production.insert(k.clone(), parse_eft_poly(sub)?);
        }
    }

    let mut decay = HashMap::new();
    if let Some(dm) = obj.get("decay").and_then(Value::as_object) {
        for (k, v) in dm {
            let sub = v
                .as_object()
                .ok_or_else(|| format!("STXS/EFT: decay.{k} must be an object"))?;
            decay.insert(k.clone(), parse_eft_poly(sub)?);
        }
    }

    let total_width = if let Some(tw) = obj.get("total_width").and_then(Value::as_object) {
        Some(parse_eft_poly(tw)?)
    } else {
        None
    };

    Ok(EftParametrization {
        pois,
        bins,
        production,
        decay,
        total_width,
    })
}

fn apply_stxs_eft(
    model: &mut Model,
    options: &[String],
    is_hel: bool,
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut param_file: Option<String> = None;
    let mut preset_name: Option<String> = None;
    let mut linear_only = false;
    let mut expand_equations = false;
    let mut active_pois_filter: Option<Vec<String>> = None;
    let mut mh_range: Option<(f64, f64)> = None;
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if po == "linear_only=1"
            || po == "linear_only=true"
            || po == "linear_only"
            || po == "linearOnly=1"
        {
            linear_only = true;
        } else if po == "linear_only=0"
            || po == "linear_only=false"
            || po == "linquad_only=1"
            || po == "linquad_only=true"
            || po == "linquad_only"
            || po == "linearOnly=0"
        {
            linear_only = false;
        } else if po == "linquad_only=0" {
            linear_only = true;
        } else if po == "expand_equations=1" || po == "expand_equations=true" {
            expand_equations = true;
        } else if po == "expand_equations=0" || po == "expand_equations=false" {
            expand_equations = false;
        } else if let Some(v) = po
            .strip_prefix("paramFile=")
            .or_else(|| po.strip_prefix("parametrisation="))
            .or_else(|| po.strip_prefix("parameterisation="))
        {
            if Path::new(v).exists()
                || v.ends_with(".json")
                || v.ends_with(".toml")
            {
                param_file = Some(v.to_string());
            } else {
                preset_name = Some(v.to_string());
            }
        } else if let Some(v) = po.strip_prefix("preset=") {
            preset_name = Some(v.to_string());
        } else if let Some(v) = po.strip_prefix("pois=").or_else(|| po.strip_prefix("POIs=")) {
            active_pois_filter = Some(
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect(),
            );
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else if po == "BRU=0" {
            // Explicitly disabled partial-width uncertainties
        } else if po == "BRU=1" || po == "BRU=true" || po == "BRU=yes" {
            return Err(
                "BRU=1 partial-width uncertainty nuisances are not yet implemented; pass BRU=0 or omit"
                    .into(),
            );
        } else if po.starts_with("BRU=") {
            return Err(format!("STXS/EFT: unsupported option '{po}' (expected BRU=0)"));
        } else if po.starts_with("STXSU=")
            || po.starts_with("stage0=")
            || po.starts_with("freezeOtherParameters=")
        {
            return Err(format!(
                "STXS/EFT: Combine option '{po}' is not yet implemented"
            ));
        } else {
            return Err(format!("STXS/EFT: unknown physics option '{po}'"));
        }
    }

    // `REV-PHYS-02`: Do NOT silently alias `STXStoEFTModel` (HEL operator basis) to the
    // Warsaw-basis SMEFT preset. Require an explicit `paramFile=` for HEL models.
    if is_hel && param_file.is_none() {
        return Err(
            "STXStoEFTModel (HEL basis: cG, cA, cu, cd, cl, cHW, cHB, cWW) is distinct from \
             STXStoSMEFTModel (Warsaw basis: cHG, cHW, cHB, cHbox, cuH, cdH) and has no built-in \
             HEL preset; supply an explicit HEL parameterization via 'paramFile=<file.toml|json>' \
             or use 'STXStoSMEFTModel' with an explicit 'paramFile=' (or 'preset=illustrative')"
                .into(),
        );
    }

    // `PHYS-04`: Fail closed when neither `paramFile=` nor an explicit `preset=` is provided
    // so Combine-named `STXStoSMEFTModel` never silently runs on the hard-coded 6-operator table.
    let param = match (&param_file, &preset_name) {
        (Some(p), _) => load_eft_parametrization(Path::new(p))?,
        (None, Some(pname)) => {
            let w = format!(
                "WARNING: STXStoSMEFTModel: using built-in illustrative 6-operator SMEFT table \
                 (preset='{pname}'); for publication-grade results supply an explicit \
                 parameterization via paramFile=<file.json|toml>"
            );
            eprintln!("{w}");
            notes.push(w);
            builtin_eft_preset(pname)?
        }
        (None, None) => {
            return Err(
                "STXStoSMEFTModel requires an explicit SMEFT parameterization file via \
                 'paramFile=<file.json|toml>'; to use the built-in illustrative 6-operator table \
                 for testing pass 'preset=illustrative' (or 'preset=stage1_2_smeft') explicitly"
                    .into(),
            );
        }
    };

    let mut scale_of: HashMap<String, f64> = HashMap::new();
    let mut all_poi_names: Vec<String> = Vec::with_capacity(param.pois.len());
    let mut poi_indices: Vec<usize> = Vec::new();
    for p in &param.pois {
        scale_of.insert(p.name.clone(), 10.0_f64.powi(-p.exponent));
        all_poi_names.push(p.name.clone());
        let is_selected = active_pois_filter
            .as_ref()
            .is_none_or(|list| list.iter().any(|s| s == &p.name));
        let (idx, added) = ensure_parameter(
            model,
            &p.name,
            p.initial,
            p.bounds,
            !is_selected,
            true,
        )?;
        if added {
            added_params.push(p.name.clone());
        }
        if is_selected {
            poi_indices.push(idx);
        }
    }

    if let Some(filter) = &active_pois_filter {
        for f in filter {
            if !scale_of.contains_key(f) {
                return Err(format!(
                    "STXS/EFT: requested POI '{f}' not defined in parameterization"
                ));
            }
        }
    }

    let include_quad = !linear_only;
    let mut compiled_bins: Vec<(Regex, &EftPoly)> = Vec::with_capacity(param.bins.len());
    for entry in &param.bins {
        let re_str = if entry.pattern.contains('/') {
            format!("^(?:{})$", entry.pattern)
        } else {
            format!("^(?:.*/{})$", entry.pattern)
        };
        let re = Regex::new(&re_str)
            .map_err(|e| format!("STXS/EFT: invalid bin pattern '{}': {e}", entry.pattern))?;
        compiled_bins.push((re, &entry.poly));
    }

    let helpers: HashMap<String, String> = HashMap::new();
    let has_decay_model = !param.decay.is_empty() || param.total_width.is_some();
    let tot_poly = param.total_width.clone().unwrap_or_default();

    let n_cells = model.cells.len();
    for i in 0..n_cells {
        if !model.is_signal[i] {
            model.cell_yield_scale[i] = YieldScale::One;
            continue;
        }
        let ch = model.channel_of[model.cell_bin[i]].clone();
        let proc_name = model.cells[i].1.clone();
        let key = format!("{ch}/{proc_name}");

        // First try explicit per-bin pattern match (last match wins) for the production factor.
        let mut matched_prod_poly: Option<&EftPoly> = None;
        for (re, poly) in &compiled_bins {
            if re.is_match(&key) {
                matched_prod_poly = Some(*poly);
            }
        }

        // Parse `(production, decay)` so BOTH bin-matched STXS processes AND production-fallback
        // processes always receive partial-width / total-width decay scaling (`REV-PHYS-02`).
        let parsed_higgs = parse_higgs_prod_dec(&ch, &proc_name, "13TeV").ok();
        let dec_opt = parsed_higgs
            .as_ref()
            .and_then(|(_, d, _)| d.clone())
            .or_else(|| {
                // Allow custom STXS bin names ending in `_<known_decay>` to pick up decay scaling too.
                proc_name.rsplit_once('_').and_then(|(_, suffix)| {
                    let lower = suffix.to_ascii_lowercase();
                    KNOWN_DECAYS
                        .iter()
                        .find(|&&d| lower == d || lower.contains(d))
                        .map(|&d| d.to_string())
                })
            });

        if matched_prod_poly.is_none() && !param.production.is_empty() {
            if let Some((prod, _, _)) = &parsed_higgs {
                matched_prod_poly = param.production.get(prod);
            }
        }

        let matched_formula: Option<String> = if let Some(p_poly) = matched_prod_poly {
            if let (Some(dec), true) = (dec_opt, has_decay_model) {
                let d_poly = param.decay.get(&dec).cloned().unwrap_or_default();
                if expand_equations {
                    let expanded = EftPoly::taylor_expand(
                        p_poly,
                        &d_poly,
                        &tot_poly,
                        &all_poi_names,
                        include_quad,
                    );
                    Some(expanded.to_formula(&scale_of, include_quad)?)
                } else {
                    let sp = p_poly.to_formula(&scale_of, include_quad)?;
                    let sd = d_poly.to_formula(&scale_of, include_quad)?;
                    let st = tot_poly.to_formula(&scale_of, include_quad)?;
                    // Guard total-width denominator S_tot > 0 so crossing a linear/quadratic EFT
                    // pole evaluates as non-finite (NLL = +inf) instead of flipping yield signs (`PHYS-18`).
                    Some(format!(
                        "(({st}) > 0.0 ? (({sp}) * ({sd}) / ({st})) : (0.0 / 0.0))"
                    ))
                }
            } else {
                Some(p_poly.to_formula(&scale_of, include_quad)?)
            }
        } else {
            None
        };

        if let Some(formula) = matched_formula {
            let (expr, args) = compile_named_expr(&formula, &helpers, model)?;
            let (scale, _) = expr_to_yield_scale(
                model,
                format!("eft_{ch}_{proc_name}"),
                expr,
                args,
            )?;
            model.cell_yield_scale[i] = scale;
            if verbose {
                notes.push(format!("STXS/EFT: {key} -> {formula}"));
            }
        } else {
            model.cell_yield_scale[i] = YieldScale::One;
            if verbose {
                notes.push(format!("STXS/EFT: {key} unmatched -> 1"));
            }
        }
    }

    if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) = ensure_parameter(model, "MH", 125.0_f64.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        poi_indices.push(mh_idx);
        warn_if_dead_mh(model, mh_idx, "STXStoSMEFTModel", lo, hi, &mut notes);
    }

    if !poi_indices.is_empty() {
        model.redefine_pois(poi_indices)?;
    }
    // Freeze any EFT POIs that aren't referenced by any active cell expression (plus unused default `r`)
    let mut check_unused = old_pois;
    for p in &param.pois {
        if let Some(idx) = model.names.iter().position(|n| n == &p.name) {
            if !model.pois.contains(&idx) {
                check_unused.push(idx);
            }
        }
    }
    freeze_unused_params(model, &check_unused);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: if is_hel {
            "STXStoEFTModel"
        } else {
            "STXStoSMEFTModel"
        }
        .into(),
        pois: model.pois.iter().map(|&k| model.names[k].clone()).collect(),
        added_params,
        scaled_cells,
        unity_cells,
        zero_cells,
        yield_exprs_added: model.yield_exprs.len() - ye_before,
        formula_constraints_added: model.formula_constraints.len() - fc_before,
        notes,
    })
}

// ===========================================================================
// 6. BSM Higgs Models (`twoHiggs`/`twohdm`, `HiggsPlusBSM`, `singletMixing`)
// ===========================================================================

/// 2HDM Types I–IV with exact, singularity-free identities:
/// `kV = sin(beta - alpha) = sqrt(1 - cosbma^2)`,
/// `cos(alpha)/sin(beta) = sin(beta - alpha) + cos(beta - alpha) / tanbeta`,
/// `-sin(alpha)/cos(beta) = sin(beta - alpha) - tanbeta * cos(beta - alpha)`.
///
/// Explicitly avoids Combine `AdditionalModels.py:336`'s sign bug in `tana` and `tanbeta=0` `0/0` NaN!
fn apply_twohdm(
    model: &mut Model,
    options: &[String],
    default_mass: Option<f64>,
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut thdm_type: u8 = 2;
    let mut cosbma_range = (-1.0, 1.0);
    let mut tanbeta_range = (0.05, 50.0);
    let mut mass = default_mass.unwrap_or(125.0);
    let mut energy = "13TeV".to_string();
    let mut mh_range: Option<(f64, f64)> = None;
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if let Some(v) = po
            .strip_prefix("thdmtype=")
            .or_else(|| po.strip_prefix("type="))
        {
            thdm_type = v
                .parse::<u8>()
                .map_err(|_| format!("twoHiggs: invalid thdmtype '{v}' (expected 1, 2, 3, or 4)"))?;
            if !(1..=4).contains(&thdm_type) {
                return Err(format!("twoHiggs: thdmtype must be 1, 2, 3, or 4, got {thdm_type}"));
            }
        } else if let Some(v) = po.strip_prefix("cosbmaRange=") {
            cosbma_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("tanbetaRange=") {
            tanbeta_range = parse_range_pair(v)?;
            if tanbeta_range.0 <= 0.0 {
                return Err(format!(
                    "twoHiggs: tanbeta lower bound must be > 0, got {}",
                    tanbeta_range.0
                ));
            }
        } else if let Some(v) = po.strip_prefix("mass=") {
            mass = parse_f64_or_inf(v)?;
        } else if let Some(v) = po.strip_prefix("energy=") {
            energy = v.to_string();
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else {
            return Err(format!("twoHiggs: unknown physics option '{po}'"));
        }
    }

    let (c_idx, a1) = ensure_parameter(
        model,
        "cosbma",
        0.0_f64.clamp(cosbma_range.0, cosbma_range.1),
        cosbma_range,
        false,
        true,
    )?;
    let (tb_idx, a2) = ensure_parameter(
        model,
        "tanbeta",
        1.0_f64.clamp(tanbeta_range.0, tanbeta_range.1),
        tanbeta_range,
        false,
        true,
    )?;
    if a1 {
        added_params.push("cosbma".into());
    }
    if a2 {
        added_params.push("tanbeta".into());
    }

    let mut pois = vec![c_idx, tb_idx];
    let mh_poi = if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) = ensure_parameter(model, "MH", 125.0_f64.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        pois.push(mh_idx);
        Some((mh_idx, lo, hi))
    } else {
        None
    };

    // Smooth non-negative sin(beta - alpha) avoiding 1/(2*sqrt(0)) singularity at |cosbma| == 1
    let sinbma = "sqrt(max(1.0e-12, 1.0 - cosbma * cosbma))";
    let ku_expr = format!("({sinbma} + cosbma / tanbeta)");
    let kd_alt = format!("({sinbma} - tanbeta * cosbma)");
    let (kd_expr, kl_expr) = match thdm_type {
        1 => (ku_expr.clone(), ku_expr.clone()),
        2 => (kd_alt.clone(), kd_alt.clone()),
        3 => (ku_expr.clone(), kd_alt.clone()), // Lepton-specific
        4 => (kd_alt.clone(), ku_expr.clone()), // Flipped
        _ => unreachable!(),
    };

    bind_higgs_cells(
        model,
        mass,
        &energy,
        &|tbl| {
            let mut h = build_kappa_helpers(
                tbl,
                "kV_2hdm",
                "kV_2hdm",
                "ku_2hdm",
                "kd_2hdm",
                "kl_2hdm",
                "kl_2hdm",
                "ku_2hdm",
                None,
                None,
                None,
                None,
                None,
            );
            h.insert("kV_2hdm".into(), sinbma.into());
            h.insert("ku_2hdm".into(), ku_expr.clone());
            h.insert("kd_2hdm".into(), kd_expr.clone());
            h.insert("kl_2hdm".into(), kl_expr.clone());
            h
        },
        None,
        &format!("twohdm_type{thdm_type}"),
        verbose,
        &mut notes,
    )?;

    if let Some((mh_idx, lo, hi)) = mh_poi {
        warn_if_dead_mh(
            model,
            mh_idx,
            &format!("twoHiggs(type={thdm_type})"),
            lo,
            hi,
            &mut notes,
        );
    }

    model.redefine_pois(pois)?;
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: format!("twoHiggs(type={thdm_type})"),
        pois: model.pois.iter().map(|&k| model.names[k].clone()).collect(),
        added_params,
        scaled_cells,
        unity_cells,
        zero_cells,
        yield_exprs_added: model.yield_exprs.len() - ye_before,
        formula_constraints_added: model.formula_constraints.len() - fc_before,
        notes,
    })
}

/// `HiggsPlusBSM` / `bsm_higgs` (`mu_SM`, `mu_BSM`) and `twoHiggsUnconstrained` (`r`, `r_SM`).
fn apply_higgs_plus_bsm(
    model: &mut Model,
    options: &[String],
    combine_twohiggs_names: bool,
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let (sm_name, bsm_name) = if combine_twohiggs_names {
        ("r_SM", "r")
    } else {
        ("mu_SM", "mu_BSM")
    };

    let mut sm_range = if combine_twohiggs_names { (0.0, 4.0) } else { (0.0, 10.0) };
    let mut bsm_range = if combine_twohiggs_names { (0.0, 4.0) } else { (0.0, 10.0) };
    let mut fix_sm = combine_twohiggs_names;
    let mut sm_as_poi = !combine_twohiggs_names;
    let mut sm_re_str: Option<String> = None;
    let mut bsm_re_str: Option<String> = None;
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if po == "fixSM" || po == "fixSM=1" {
            fix_sm = true;
            sm_as_poi = false;
        } else if po == "muSMFloating" {
            fix_sm = false;
        } else if po == "muSMAsPOI" {
            fix_sm = false;
            sm_as_poi = true;
        } else if let Some(v) = po.strip_prefix("muSMRange=").or_else(|| po.strip_prefix("rSMRange=")) {
            sm_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("muBSMRange=").or_else(|| po.strip_prefix("rRange=")) {
            bsm_range = parse_range_pair(v)?;
        } else if let Some(v) = po
            .strip_prefix("smPattern=")
            .or_else(|| po.strip_prefix("smRegex="))
        {
            sm_re_str = Some(v.to_string());
        } else if let Some(v) = po
            .strip_prefix("bsmPattern=")
            .or_else(|| po.strip_prefix("bsmRegex="))
        {
            bsm_re_str = Some(v.to_string());
        } else if po.starts_with("higgsMass") || po == "mHAsPOI" || po == "mHSMAsPOI" {
            return Err(format!(
                "{}: option '{po}' is not yet implemented",
                if combine_twohiggs_names {
                    "twoHiggsUnconstrained"
                } else {
                    "HiggsPlusBSM"
                }
            ));
        } else {
            return Err(format!("HiggsPlusBSM: unknown physics option '{po}'"));
        }
    }

    let (sm_idx, a1) = ensure_parameter(
        model,
        sm_name,
        1.0_f64.clamp(sm_range.0, sm_range.1),
        sm_range,
        fix_sm,
        true,
    )?;
    let (bsm_idx, a2) = ensure_parameter(
        model,
        bsm_name,
        1.0_f64.clamp(bsm_range.0, bsm_range.1),
        bsm_range,
        false,
        true,
    )?;
    if a1 {
        added_params.push(sm_name.into());
    }
    if a2 {
        added_params.push(bsm_name.into());
    }

    let sm_re = sm_re_str
        .as_deref()
        .map(|p| Regex::new(&format!("^(?:{p})$")))
        .transpose()
        .map_err(|e| format!("HiggsPlusBSM: invalid smPattern: {e}"))?;
    let bsm_re = bsm_re_str
        .as_deref()
        .map(|p| Regex::new(&format!("^(?:{p})$")))
        .transpose()
        .map_err(|e| format!("HiggsPlusBSM: invalid bsmPattern: {e}"))?;

    // Upstream `TwoHiggsModels.py:29-37`:
    // - Processes ending in `_SM` (or matching user-supplied `smPattern`/`smRegex`) are scaled by
    //   `r_SM` EVEN IF declared as background!
    // - Non-SM signal processes (including plain `ggH`/`qqH`) are scaled by the BSM POI `r` (`mu_BSM`).
    // - Ordinary non-SM background processes remain unscaled (`YieldScale::One`).
    let mut bsm_scaled_cells = 0usize;
    {
        let st = model.structure_mut();
        for i in 0..st.cells.len() {
            let ch = &st.channel_of[st.cell_bin[i]];
            let p = &st.cells[i].1;
            let matches_bsm_override = bsm_re.as_ref().is_some_and(|re| re.is_match(p));
            let is_sm = if matches_bsm_override {
                false
            } else if let Some(re) = &sm_re {
                re.is_match(p)
            } else if combine_twohiggs_names {
                p.ends_with("_SM")
            } else {
                p.ends_with("_SM") || p.contains("_SM_") || p == "SMH" || p == "smH"
            };

            if is_sm {
                st.cell_yield_scale[i] = YieldScale::Param(sm_idx);
                if verbose {
                    notes.push(format!("{ch}/{p} -> {sm_name}"));
                }
            } else if st.is_signal[i] || matches_bsm_override {
                st.cell_yield_scale[i] = YieldScale::Param(bsm_idx);
                bsm_scaled_cells += 1;
                if verbose {
                    notes.push(format!("{ch}/{p} -> {bsm_name}"));
                }
            } else {
                st.cell_yield_scale[i] = YieldScale::One;
            }
        }
    }

    if bsm_scaled_cells == 0 {
        let model_label = if combine_twohiggs_names {
            "twoHiggsUnconstrained"
        } else {
            "HiggsPlusBSM"
        };
        return Err(format!(
            "{model_label}: BSM POI '{bsm_name}' scales 0 cells (no non-SM signal process matched; \
             mark SM Higgs processes with '_SM' and declare BSM Higgs processes as signal)"
        ));
    }

    let pois = if sm_as_poi {
        vec![sm_idx, bsm_idx]
    } else {
        vec![bsm_idx]
    };
    model.redefine_pois(pois)?;
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: if combine_twohiggs_names {
            "twoHiggsUnconstrained"
        } else {
            "HiggsPlusBSM"
        }
        .into(),
        pois: model.pois.iter().map(|&k| model.names[k].clone()).collect(),
        added_params,
        scaled_cells,
        unity_cells,
        zero_cells,
        yield_exprs_added: model.yield_exprs.len() - ye_before,
        formula_constraints_added: model.formula_constraints.len() - fc_before,
        notes,
    })
}

/// `TwoHiggsModels:singletMixing`: portal mixing between SM Higgs (`_SM`) and heavy scalar.
fn apply_singlet_mixing(
    model: &mut Model,
    options: &[String],
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut bsm_decays = false;
    let mut use_visible_mu = false;
    let mut verbose = false;
    for po in options {
        if po == "BSMDecays" {
            bsm_decays = true;
        } else if po == "UseVisibleMu" {
            use_visible_mu = true;
        } else if po == "verbose" {
            verbose = true;
        } else if po.starts_with("higgsMass") || po == "mHAsPOI" || po == "mHSMAsPOI" {
            return Err(format!("singletMixing: option '{po}' is not yet implemented"));
        } else {
            return Err(format!("singletMixing: unknown physics option '{po}'"));
        }
    }

    let (r_idx, a1) = ensure_parameter(model, "r", 0.2, (0.0, 1.0), false, true)?;
    if a1 {
        added_params.push("r".into());
    }
    let mut pois = vec![r_idx];
    let helpers = HashMap::new();
    let (sm_scale, bsm_scale) = if bsm_decays {
        let (br_idx, a2) = ensure_parameter(model, "BR_BSM", 0.0, (0.0, 0.999), false, true)?;
        if a2 {
            added_params.push("BR_BSM".into());
        }
        pois.push(br_idx);
        if use_visible_mu {
            let (e_sm, a_sm) = compile_named_expr(
                "((1.0 - BR_BSM) > 0.0 ? max(0.0, 1.0 - r / (1.0 - BR_BSM)) : (0.0 / 0.0))",
                &helpers,
                model,
            )?;
            let (s_sm, _) = expr_to_yield_scale(model, "singlet_sm_vis", e_sm, a_sm)?;
            (s_sm, YieldScale::Param(r_idx))
        } else {
            let (e_sm, a_sm) = compile_named_expr("1.0 - r", &helpers, model)?;
            let (e_bsm, a_bsm) = compile_named_expr("r * (1.0 - BR_BSM)", &helpers, model)?;
            let (s_sm, _) = expr_to_yield_scale(model, "singlet_sm", e_sm, a_sm)?;
            let (s_bsm, _) = expr_to_yield_scale(model, "singlet_bsm", e_bsm, a_bsm)?;
            (s_sm, s_bsm)
        }
    } else {
        let (e_sm, a_sm) = compile_named_expr("1.0 - r", &helpers, model)?;
        let (s_sm, _) = expr_to_yield_scale(model, "singlet_sm", e_sm, a_sm)?;
        (s_sm, YieldScale::Param(r_idx))
    };

    // Match `TwoHiggsBase.getYieldScale` (`TwoHiggsModels.py:29-37`):
    // `*_SM` processes receive SM singlet scaling even when declared as background.
    let mut bsm_scaled_cells = 0usize;
    {
        let st = model.structure_mut();
        for i in 0..st.cells.len() {
            let ch = &st.channel_of[st.cell_bin[i]];
            let p = &st.cells[i].1;
            if p.ends_with("_SM") {
                st.cell_yield_scale[i] = sm_scale;
                if verbose {
                    notes.push(format!("{ch}/{p} -> SM singlet scaling"));
                }
            } else if st.is_signal[i] {
                st.cell_yield_scale[i] = bsm_scale;
                bsm_scaled_cells += 1;
                if verbose {
                    notes.push(format!("{ch}/{p} -> BSM singlet scaling"));
                }
            } else {
                st.cell_yield_scale[i] = YieldScale::One;
            }
        }
    }
    if bsm_scaled_cells == 0 {
        return Err(
            "singletMixing: BSM POI 'r' scales 0 cells (no non-SM signal process matched; \
             mark SM Higgs processes with '_SM' and declare BSM Higgs processes as signal)"
                .into(),
        );
    }

    model.redefine_pois(pois)?;
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "singletMixing".into(),
        pois: model.pois.iter().map(|&k| model.names[k].clone()).collect(),
        added_params,
        scaled_cells,
        unity_cells,
        zero_cells,
        yield_exprs_added: model.yield_exprs.len() - ye_before,
        formula_constraints_added: model.formula_constraints.len() - fc_before,
        notes,
    })
}
