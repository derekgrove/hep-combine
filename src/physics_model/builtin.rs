//! Built-in CMS Combine `PhysicsModel` implementations (`G2.03`, Wave 4 Parity Expansion).
//!
//! Covers all major CMS Combine physics-model families:
//! 1. `default` / `defaultModel` / `strictSMLikeHiggs`
//! 2. `multiSignalModel`
//! 3. `interferenceModel` (`CMSInterferenceFunc` JSON, 3-template $HH$ diagram & Lagrange bases, S/B/SBI)
//! 4. SM Higgs $\kappa$-framework, $\lambda$-ratios & XS/BR models with YR4 `[120, 130]` GeV cubic Hermite
//!    splines (`PHYS-08`) and YR4 `BRU` partial-width nuisances (`PHYS-05`):
//!    `cVcF`/`kVkF`/`K3`/`K3Inv`, `c5`/`K1`, `c7`/`K2`/`K2Inv`/`K2Undet`, `L1`/`lambda7`,
//!    `floatingHiggsMass`, `floatingXSHiggs`, `floatingBRHiggs`, `floatingXSBRHiggs`,
//!    `doubleRatioHiggs`/`doublesRatioHiggs`, `ratioBRSMHiggs`, `rVFBRHiggs`, `thetaVFBRHiggs`,
//!    `rVrF`/`rVrFXSHiggs`, `rWZrZ`/`rWZ`
//! 5. STXS signal-strength (`STXSModels:stage0`, `stage0ZZ`, `STXSModels:stage1_2`) & STXS-to-EFT/SMEFT
//!    (`stxs_eft`, `STXStoEFTModel`, `STXStoSMEFTModel`)
//! 6. Higgs width, trilinear self-coupling & di-Higgs (`HiggsWidth:higgswidth`,
//!    `FloatingHiggsWidth:floatingHiggsWidth`, `TrilinearCouplingModels:trilinearHiggskVkF`, `HHModel`)
//! 7. BSM Higgs (`twoHiggs`/`twohdm`, `HiggsPlusBSM`/`bsm_higgs`, `twoHiggsUnconstrained`, `singletMixing`)

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use nalgebra::DMatrix;
use regex::Regex;
use serde_json::Value;

use crate::formula::{CmpOp, Expr};
use crate::model::{Model, YieldScale};
use crate::physics_model::{
    compile_named_expr, compile_named_expr_with_ast, count_cell_scales,
    ensure_constrained_nuisance, ensure_parameter, expr_to_yield_scale, freeze_unused_params,
    parse_f64_or_inf, parse_range_pair, parse_var_spec, toml_to_json, zero_yield_scale,
    PhysicsModelSpec, PhysicsModelSummary,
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
        "l1" | "lambda7" | "lambdas" => apply_lambdas_l1(model, &spec.options, spec.mass),
        "floatinghiggsmass" | "floating_higgs_mass" => {
            apply_floating_higgs_mass(model, &spec.options, spec.mass)
        }
        "floatingxshiggs" | "floating_xs_higgs" => apply_floating_xs_higgs(model, &spec.options),
        "floatingbrhiggs" | "floating_br_higgs" => apply_floating_br_higgs(model, &spec.options),
        "floatingxsbrhiggs" | "floating_xsbr_higgs" => {
            apply_floating_xsbr_higgs(model, &spec.options)
        }
        "doubleratiohiggs" | "doublesratiohiggs" | "double_ratio_higgs" => {
            apply_double_ratio_higgs(model, &spec.options)
        }
        "ratiobrsmhiggs" | "ratio_br_sm_higgs" => apply_ratio_br_sm_higgs(model, &spec.options),
        "rvfbrhiggs" | "rvf_br_higgs" => apply_rvf_br_higgs(model, &spec.options),
        "thetavfbrhiggs" | "theta_vf_br_higgs" => apply_theta_vf_br_higgs(model, &spec.options),
        "rvrf" | "rvrfxshiggs" | "rv_rf" => apply_rvrf(model, &spec.options),
        "rwzrz" | "rwz" | "rwzhiggs" => {
            let single_poi_default = short.eq_ignore_ascii_case("rwz")
                || short.eq_ignore_ascii_case("rwzhiggs");
            apply_rwzrz(model, &spec.options, single_poi_default)
        }
        "stage0" | "stxs_stage0" | "stagezero" => {
            apply_stxs_stage0(model, &spec.options, Some("WW"))
        }
        "stage0zz" | "stxs_stage0zz" => apply_stxs_stage0(model, &spec.options, Some("ZZ")),
        "stage0perproc"
        | "stage0_per_proc"
        | "stage0signalstrengths"
        | "stage0_signal_strengths"
        | "stxs_stage0_mu" => apply_stxs_stage0(model, &spec.options, None),
        "stage1_2" | "stage12" | "stxs_stage1_2" | "stage1_2_fine" => {
            let fine = short.eq_ignore_ascii_case("stage1_2_fine");
            apply_stxs_stage1_2(model, &spec.options, fine)
        }
        "higgswidth" | "higgs_width" => apply_higgs_width(model, &spec.options),
        "floatinghiggswidth" | "floating_higgs_width" => {
            apply_floating_higgs_width(model, &spec.options, spec.mass)
        }
        "trilinearhiggskvkf" | "trilinearhiggskappavkappaf" | "trilinear_kvkf" => {
            apply_trilinear_kvkf(model, &spec.options, spec.mass)
        }
        "hhmodel" | "hhmodelpinv" | "hh_model" | "hh" | "model_default" => {
            apply_hh_model(model, &spec.options)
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
             interferenceModel, cVcF/kVkF/K3, c5/K1, c7/K2, L1, floatingHiggsMass, floatingXSHiggs, \
             floatingBRHiggs, floatingXSBRHiggs, doubleRatioHiggs/doublesRatioHiggs, ratioBRSMHiggs, \
             rVFBRHiggs, thetaVFBRHiggs, rVrF, rWZrZ, STXSModels:stage0, STXSModels:stage1_2, \
             HiggsWidth:higgswidth, FloatingHiggsWidth:floatingHiggsWidth, \
             TrilinearCouplingModels:trilinearHiggskVkF, HHModel, \
             stxs_eft/STXStoEFTModel/STXStoSMEFTModel, twoHiggs/twohdm, HiggsPlusBSM/bsm_higgs, \
             twoHiggsUnconstrained, singletMixing, or a .toml/.json declarative model path",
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
        let scale = if model.is_signal[i] {
            YieldScale::Param(r_idx)
        } else {
            YieldScale::One
        };
        model.structure_mut().cell_yield_scale[i] = scale;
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
            model.structure_mut().cell_yield_scale[i] = zs;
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
                model.structure_mut().cell_yield_scale[i] = zs;
                if verbose {
                    notes.push(format!("Will scale {ch_key} by 0"));
                }
            }
            Some(MultiTarget::One) => {
                model.structure_mut().cell_yield_scale[i] = YieldScale::One;
                if verbose {
                    notes.push(format!("Will scale {ch_key} by 1"));
                }
            }
            Some(MultiTarget::Super) => {
                if model.is_signal[i] {
                    if let Some(r_idx) = default_r_idx {
                        model.structure_mut().cell_yield_scale[i] = YieldScale::Param(r_idx);
                        if verbose {
                            notes.push(format!("Will scale {ch_key} by r (super)"));
                        }
                    } else {
                        model.structure_mut().cell_yield_scale[i] = YieldScale::One;
                    }
                } else {
                    model.structure_mut().cell_yield_scale[i] = YieldScale::One;
                    if verbose {
                        notes.push(format!("Will scale {ch_key} by 1 (super)"));
                    }
                }
            }
            Some(MultiTarget::Param(pname)) => {
                let idx = model
                    .index(pname)
                    .ok_or_else(|| format!("multiSignalModel: unknown parameter '{pname}'"))?;
                model.structure_mut().cell_yield_scale[i] = YieldScale::Param(idx);
                if verbose {
                    notes.push(format!("Will scale {ch_key} by {pname}"));
                }
            }
            Some(MultiTarget::FactoryExpr { name, .. }) => {
                let scale = compiled_exprs[name];
                model.structure_mut().cell_yield_scale[i] = scale;
                if verbose {
                    notes.push(format!("Will scale {ch_key} by {name}"));
                }
            }
            None => {
                if keep_default_signals && model.is_signal[i] {
                    if let Some(r_idx) = default_r_idx {
                        model.structure_mut().cell_yield_scale[i] = YieldScale::Param(r_idx);
                    }
                } else {
                    model.structure_mut().cell_yield_scale[i] = YieldScale::One;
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
            let idx =
                model.names.iter().position(|n| n == &name).ok_or_else(|| {
                    format!("multiSignalModel: poiOnly parameter '{name}' not found")
                })?;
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
            let idx =
                model.names.iter().position(|n| n == a).ok_or_else(|| {
                    format!("unknown parameter '{a}' in factory expression '{raw}'")
                })?;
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
        return Err(format!(
            "unterminated quote in factory expression '{inner}'"
        ));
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
        } else if let Some(v) = po
            .strip_prefix("POIs=")
            .or_else(|| po.strip_prefix("pois="))
        {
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
                if has_sbi {
                    "sbi"
                } else {
                    "hh"
                }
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
    for s in &mut model.structure_mut().cell_yield_scale {
        *s = YieldScale::One;
    }

    let helpers: HashMap<String, String> = HashMap::new();
    for item in items {
        let obj = item.as_object().ok_or_else(|| {
            "interferenceModel: each scalingData entry must be an object".to_string()
        })?;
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
            .ok_or_else(|| {
                format!("interferenceModel: missing 'parameters' for {channel}/{process}")
            })?;
        let scaling_arr = obj
            .get("scaling")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                format!("interferenceModel: missing 'scaling' for {channel}/{process}")
            })?;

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
            model.structure_mut().cell_yield_scale[cell_idx] = scale;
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
        model.structure_mut().cell_yield_scale[i] = assigned;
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
    let (kl_idx, add_kl) = ensure_parameter(
        model,
        "kl",
        1.0_f64.clamp(kl_range.0, kl_range.1),
        kl_range,
        false,
        true,
    )?;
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

    let pois = if fix_kt {
        vec![kl_idx]
    } else {
        vec![kl_idx, kt_idx]
    };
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
    let (kl_idx, add_kl) = ensure_parameter(
        model,
        "kl",
        1.0_f64.clamp(kl_range.0, kl_range.1),
        kl_range,
        false,
        true,
    )?;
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
        let re = Regex::new(&format!("^(?:{})$", samples[m].0)).map_err(|e| {
            format!(
                "interferenceModel: invalid sample regex '{}': {e}",
                samples[m].0
            )
        })?;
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
        model.structure_mut().cell_yield_scale[i] = assigned;
    }

    let pois = if fix_kt {
        vec![kl_idx]
    } else {
        vec![kl_idx, kt_idx]
    };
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
    let (e_s, a_s) =
        compile_named_expr(&format!("{poi_name} - sqrt({poi_name})"), &helpers, model)?;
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
// 4. SM Higgs Coupling Tables (LHCHXSWG YR4), Cubic Hermite Splines & BRU
// ===========================================================================

/// Shape-preserving Fritsch–Carlson / Fritsch–Butland (PCHIP) monotone cubic Hermite spline.
///
/// Guarantees:
/// - Exact knot interpolation `S(x_i) = y_i` to floating-point precision
/// - Strict $C^1$ continuity of value and first derivative `dS/dx` across every interior knot
/// - Shape-preserving monotonicity on every sub-interval (no cubic-spline overshoot/ringing across
///   non-uniform knot spacings such as the 0.5 GeV -> 0.1 GeV -> 0.09 GeV transitions in YR4 tables)
/// - Exact lazy balanced-BST conversion to [`Expr`] via [`MonotoneCubicSpline::to_expr`] so
///   floating-`MH` fits evaluate in $O(\log N)$ comparisons with exact reverse-mode `d/dMH`!
#[derive(Debug, Clone, PartialEq)]
pub struct MonotoneCubicSpline {
    xs: Vec<f64>,
    ys: Vec<f64>,
    ms: Vec<f64>,
}

impl MonotoneCubicSpline {
    /// Construct a Fritsch–Carlson monotone cubic Hermite spline from strictly increasing knots `xs`
    /// and finite values `ys` (`len >= 2`).
    pub fn new(xs: &[f64], ys: &[f64]) -> Result<Self, String> {
        let n = xs.len();
        if n != ys.len() || n < 2 {
            return Err(format!(
                "MonotoneCubicSpline: need matching slices with len >= 2, got xs={}, ys={}",
                xs.len(),
                ys.len()
            ));
        }
        for i in 0..n {
            if !xs[i].is_finite() || !ys[i].is_finite() {
                return Err(format!(
                    "MonotoneCubicSpline: non-finite knot ({}, {}) at index {i}",
                    xs[i], ys[i]
                ));
            }
            if i > 0 && xs[i] <= xs[i - 1] {
                return Err(format!(
                    "MonotoneCubicSpline: knots must be strictly increasing ({} <= {} at index {i})",
                    xs[i],
                    xs[i - 1]
                ));
            }
        }

        let mut h = Vec::with_capacity(n - 1);
        let mut d = Vec::with_capacity(n - 1);
        for i in 0..(n - 1) {
            let hi = xs[i + 1] - xs[i];
            h.push(hi);
            d.push((ys[i + 1] - ys[i]) / hi);
        }

        let mut ms = vec![0.0; n];
        if n == 2 {
            ms[0] = d[0];
            ms[1] = d[0];
        } else {
            // Non-uniform Fritsch–Butland / PCHIP weighted harmonic mean at interior knots
            for k in 1..(n - 1) {
                if d[k - 1] * d[k] <= 0.0 {
                    ms[k] = 0.0;
                } else {
                    let w1 = 2.0 * h[k] + h[k - 1];
                    let w2 = h[k] + 2.0 * h[k - 1];
                    ms[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k]);
                }
            }
            // One-sided shape-preserving 3-point endpoint slopes
            let mut m0 = ((2.0 * h[0] + h[1]) * d[0] - h[0] * d[1]) / (h[0] + h[1]);
            if m0 * d[0] <= 0.0 {
                m0 = 0.0;
            } else if d[0] * d[1] <= 0.0 && m0.abs() > 3.0 * d[0].abs() {
                m0 = 3.0 * d[0];
            }
            ms[0] = m0;

            let last = n - 2;
            let mut mn = ((2.0 * h[last] + h[last - 1]) * d[last] - h[last] * d[last - 1])
                / (h[last] + h[last - 1]);
            if mn * d[last] <= 0.0 {
                mn = 0.0;
            } else if d[last] * d[last - 1] <= 0.0 && mn.abs() > 3.0 * d[last].abs() {
                mn = 3.0 * d[last];
            }
            ms[n - 1] = mn;

            // Fritsch–Carlson monotonicity circle check (alpha^2 + beta^2 <= 9)
            for k in 0..(n - 1) {
                if d[k] == 0.0 {
                    ms[k] = 0.0;
                    ms[k + 1] = 0.0;
                } else {
                    let alpha = ms[k] / d[k];
                    let beta = ms[k + 1] / d[k];
                    let r2 = alpha * alpha + beta * beta;
                    if r2 > 9.0 {
                        let tau = 3.0 / r2.sqrt();
                        ms[k] = tau * alpha * d[k];
                        ms[k + 1] = tau * beta * d[k];
                    }
                }
            }
        }

        Ok(Self {
            xs: xs.to_vec(),
            ys: ys.to_vec(),
            ms,
        })
    }

    /// Return the tabulated knot range `[x_min, x_max]`.
    pub fn domain(&self) -> (f64, f64) {
        (self.xs[0], self.xs[self.xs.len() - 1])
    }

    /// Evaluate `S(x)` with $C^1$ linear continuation outside `[x_min, x_max]`.
    pub fn eval(&self, x: f64) -> f64 {
        self.eval_and_deriv(x).0
    }

    /// Evaluate `(S(x), dS/dx)` with exact analytic derivative.
    pub fn eval_and_deriv(&self, x: f64) -> (f64, f64) {
        let n = self.xs.len();
        if !x.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        if x <= self.xs[0] {
            let dx = x - self.xs[0];
            return (self.ys[0] + self.ms[0] * dx, self.ms[0]);
        }
        if x >= self.xs[n - 1] {
            let dx = x - self.xs[n - 1];
            return (self.ys[n - 1] + self.ms[n - 1] * dx, self.ms[n - 1]);
        }
        // Binary search interval i with xs[i] <= x <= xs[i + 1]
        let mut lo = 0usize;
        let mut hi = n - 2;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if x < self.xs[mid + 1] {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let (c0, c1, c2, c3) = self.interval_coeffs(lo);
        let u = x - self.xs[lo];
        let val = ((c3 * u + c2) * u + c1) * u + c0;
        let der = (3.0 * c3 * u + 2.0 * c2) * u + c1;
        (val, der)
    }

    fn interval_coeffs(&self, i: usize) -> (f64, f64, f64, f64) {
        let h = self.xs[i + 1] - self.xs[i];
        let d = (self.ys[i + 1] - self.ys[i]) / h;
        let c0 = self.ys[i];
        let c1 = self.ms[i];
        let c2 = (3.0 * d - 2.0 * self.ms[i] - self.ms[i + 1]) / h;
        let c3 = (self.ms[i] + self.ms[i + 1] - 2.0 * d) / (h * h);
        (c0, c1, c2, c3)
    }

    /// Build a balanced binary-search [`Expr`] tree evaluating `S(@arg_idx)` with exact lazy
    /// reverse-mode analytic derivative `dS/dx`.
    pub fn to_expr(&self, arg_idx: usize) -> Expr {
        let n = self.xs.len();
        let inner = self.build_bst_expr(arg_idx, 0, n - 2);
        // Smooth C^1 linear continuation outside [x_0, x_{n-1}]
        let left_branch = Self::linear_expr(arg_idx, self.xs[0], self.ys[0], self.ms[0]);
        let right_branch =
            Self::linear_expr(arg_idx, self.xs[n - 1], self.ys[n - 1], self.ms[n - 1]);
        let with_right = Expr::Ternary(
            Box::new(Expr::Compare(
                CmpOp::Gt,
                Box::new(Expr::Arg(arg_idx)),
                Box::new(Expr::Number(self.xs[n - 1])),
            )),
            Box::new(right_branch),
            Box::new(inner),
        );
        Expr::Ternary(
            Box::new(Expr::Compare(
                CmpOp::Lt,
                Box::new(Expr::Arg(arg_idx)),
                Box::new(Expr::Number(self.xs[0])),
            )),
            Box::new(left_branch),
            Box::new(with_right),
        )
    }

    fn linear_expr(arg_idx: usize, x0: f64, y0: f64, m0: f64) -> Expr {
        if m0 == 0.0 {
            return Expr::Number(y0);
        }
        let u = Expr::Binary(
            '-',
            Box::new(Expr::Arg(arg_idx)),
            Box::new(Expr::Number(x0)),
        );
        Expr::Binary(
            '+',
            Box::new(Expr::Number(y0)),
            Box::new(Expr::Binary('*', Box::new(Expr::Number(m0)), Box::new(u))),
        )
    }

    fn cubic_expr(&self, arg_idx: usize, i: usize) -> Expr {
        let (c0, c1, c2, c3) = self.interval_coeffs(i);
        let u = || {
            Expr::Binary(
                '-',
                Box::new(Expr::Arg(arg_idx)),
                Box::new(Expr::Number(self.xs[i])),
            )
        };
        // Horner form: ((c3 * u + c2) * u + c1) * u + c0
        let t1 = Expr::Binary(
            '+',
            Box::new(Expr::Binary('*', Box::new(Expr::Number(c3)), Box::new(u()))),
            Box::new(Expr::Number(c2)),
        );
        let t2 = Expr::Binary(
            '+',
            Box::new(Expr::Binary('*', Box::new(t1), Box::new(u()))),
            Box::new(Expr::Number(c1)),
        );
        Expr::Binary(
            '+',
            Box::new(Expr::Binary('*', Box::new(t2), Box::new(u()))),
            Box::new(Expr::Number(c0)),
        )
    }

    fn build_bst_expr(&self, arg_idx: usize, lo: usize, hi: usize) -> Expr {
        if lo == hi {
            return self.cubic_expr(arg_idx, lo);
        }
        let mid = (lo + hi) / 2;
        let split_x = self.xs[mid + 1];
        let left = self.build_bst_expr(arg_idx, lo, mid);
        let right = self.build_bst_expr(arg_idx, mid + 1, hi);
        Expr::Ternary(
            Box::new(Expr::Compare(
                CmpOp::Lt,
                Box::new(Expr::Arg(arg_idx)),
                Box::new(Expr::Number(split_x)),
            )),
            Box::new(left),
            Box::new(right),
        )
    }
}

// ---------------------------------------------------------------------------
// Verbatim LHCHXSWG YR4 (CERN-2017-002-M) SM Higgs Tables over [120, 130] GeV
// Provenance: CMS Combine v10.3.1 (`cms-analysis/HiggsAnalysis-CombinedLimit@v10.3.1`)
//   - `data/lhc-hxswg/sm/br/BR4.txt` (37 knots: 0.5 GeV outside [124,126], 0.1 GeV inside
//     [124,126] with exact 125.09 GeV anchor replacing 125.10 GeV to avoid 0.01 GeV rounding jitter)
//   - `data/lhc-hxswg/sm/xs/{7TeV,8TeV,13TeV,14TeV}/{E}-{ggH,vbfH,WH,ZH,ggZH,ttH,bbH,tHq,tHW}.txt`
//   - `data/lhc-hxswg/couplings/R_VBF_{7,8,13,14}TeV.txt`
//   - `data/lhc-hxswg/couplings/Gamma_H{gluongluon,gammagamma,Zgamma}.txt`
//   - `data/lhc-hxswg/sm/br/WidthUncertainties_125GeV_YR4.txt`
// ---------------------------------------------------------------------------

const YR4_MASS_MIN: f64 = 120.0;
const YR4_MASS_MAX: f64 = 130.0;

const YR4_MASS_KNOTS: [f64; 37] = [
    120.00, 120.50, 121.00, 121.50, 122.00, 122.50, 123.00, 123.50, 124.00, 124.10, 124.20, 124.30,
    124.40, 124.50, 124.60, 124.70, 124.80, 124.90, 125.00, 125.09, 125.20, 125.30, 125.40, 125.50,
    125.60, 125.70, 125.80, 125.90, 126.00, 126.50, 127.00, 127.50, 128.00, 128.50, 129.00, 129.50,
    130.00,
];

const YR4_THW_MASS_KNOTS: [f64; 3] = [120.0, 125.0, 130.0];
const YR4_LOOP_MASS_KNOTS: [f64; 7] = [123.0, 124.0, 125.0, 126.0, 127.0, 128.0, 129.0];

// Branching ratios & total width from `BR4.txt` (YR4 CERN-2017-002-M)
const YR4_BR_HBB: [f64; 37] = [
    6.536e-1, 6.472e-1, 6.406e-1, 6.338e-1, 6.269e-1, 6.198e-1, 6.126e-1, 6.052e-1, 5.978e-1,
    5.962e-1, 5.947e-1, 5.932e-1, 5.916e-1, 5.901e-1, 5.886e-1, 5.870e-1, 5.855e-1, 5.839e-1,
    5.824e-1, 5.809e-1, 5.792e-1, 5.776e-1, 5.760e-1, 5.744e-1, 5.728e-1, 5.713e-1, 5.696e-1,
    5.681e-1, 5.664e-1, 5.583e-1, 5.501e-1, 5.417e-1, 5.332e-1, 5.246e-1, 5.160e-1, 5.073e-1,
    4.985e-1,
];
const YR4_BR_HTT: [f64; 37] = [
    6.981e-2, 6.918e-2, 6.854e-2, 6.787e-2, 6.718e-2, 6.648e-2, 6.576e-2, 6.502e-2, 6.427e-2,
    6.411e-2, 6.396e-2, 6.381e-2, 6.366e-2, 6.349e-2, 6.335e-2, 6.318e-2, 6.303e-2, 6.286e-2,
    6.272e-2, 6.256e-2, 6.240e-2, 6.223e-2, 6.208e-2, 6.192e-2, 6.175e-2, 6.159e-2, 6.143e-2,
    6.126e-2, 6.109e-2, 6.027e-2, 5.943e-2, 5.857e-2, 5.770e-2, 5.681e-2, 5.592e-2, 5.502e-2,
    5.411e-2,
];
const YR4_BR_HMM: [f64; 37] = [
    2.423e-4, 2.401e-4, 2.378e-4, 2.355e-4, 2.331e-4, 2.307e-4, 2.282e-4, 2.256e-4, 2.230e-4,
    2.224e-4, 2.219e-4, 2.214e-4, 2.208e-4, 2.203e-4, 2.198e-4, 2.192e-4, 2.187e-4, 2.181e-4,
    2.176e-4, 2.171e-4, 2.165e-4, 2.159e-4, 2.153e-4, 2.148e-4, 2.142e-4, 2.137e-4, 2.131e-4,
    2.125e-4, 2.119e-4, 2.092e-4, 2.061e-4, 2.032e-4, 2.002e-4, 1.971e-4, 1.940e-4, 1.909e-4,
    1.877e-4,
];
const YR4_BR_HCC: [f64; 37] = [
    3.244e-2, 3.212e-2, 3.180e-2, 3.147e-2, 3.112e-2, 3.077e-2, 3.041e-2, 3.005e-2, 2.968e-2,
    2.960e-2, 2.953e-2, 2.945e-2, 2.937e-2, 2.930e-2, 2.922e-2, 2.914e-2, 2.907e-2, 2.899e-2,
    2.891e-2, 2.884e-2, 2.876e-2, 2.868e-2, 2.860e-2, 2.852e-2, 2.844e-2, 2.836e-2, 2.828e-2,
    2.820e-2, 2.812e-2, 2.772e-2, 2.731e-2, 2.690e-2, 2.648e-2, 2.606e-2, 2.563e-2, 2.520e-2,
    2.476e-2,
];
const YR4_BR_HSS: [f64; 37] = [
    2.79e-4, 2.76e-4, 2.73e-4, 2.70e-4, 2.67e-4, 2.64e-4, 2.61e-4, 2.58e-4, 2.55e-4, 2.54e-4,
    2.54e-4, 2.53e-4, 2.52e-4, 2.52e-4, 2.51e-4, 2.50e-4, 2.50e-4, 2.49e-4, 2.48e-4, 2.48e-4,
    2.47e-4, 2.46e-4, 2.46e-4, 2.45e-4, 2.44e-4, 2.44e-4, 2.43e-4, 2.42e-4, 2.42e-4, 2.39e-4,
    2.35e-4, 2.32e-4, 2.28e-4, 2.24e-4, 2.20e-4, 2.17e-4, 2.13e-4,
];
const YR4_BR_HGLUGLU: [f64; 37] = [
    8.41e-2, 8.40e-2, 8.39e-2, 8.39e-2, 8.36e-2, 8.34e-2, 8.31e-2, 8.29e-2, 8.26e-2, 8.25e-2,
    8.24e-2, 8.24e-2, 8.23e-2, 8.22e-2, 8.22e-2, 8.21e-2, 8.20e-2, 8.19e-2, 8.19e-2, 8.18e-2,
    8.17e-2, 8.16e-2, 8.15e-2, 8.15e-2, 8.14e-2, 8.13e-2, 8.12e-2, 8.11e-2, 8.10e-2, 8.06e-2,
    8.01e-2, 7.96e-2, 7.90e-2, 7.84e-2, 7.77e-2, 7.71e-2, 7.64e-2,
];
const YR4_BR_HGG: [f64; 37] = [
    2.218e-3, 2.226e-3, 2.235e-3, 2.242e-3, 2.248e-3, 2.253e-3, 2.258e-3, 2.262e-3, 2.266e-3,
    2.266e-3, 2.266e-3, 2.268e-3, 2.268e-3, 2.267e-3, 2.269e-3, 2.268e-3, 2.269e-3, 2.270e-3,
    2.270e-3, 2.270e-3, 2.270e-3, 2.270e-3, 2.270e-3, 2.271e-3, 2.271e-3, 2.271e-3, 2.271e-3,
    2.270e-3, 2.270e-3, 2.269e-3, 2.267e-3, 2.265e-3, 2.261e-3, 2.257e-3, 2.251e-3, 2.245e-3,
    2.238e-3,
];
const YR4_BR_HZG: [f64; 37] = [
    1.100e-3, 1.143e-3, 1.186e-3, 1.229e-3, 1.272e-3, 1.316e-3, 1.359e-3, 1.402e-3, 1.447e-3,
    1.454e-3, 1.464e-3, 1.472e-3, 1.481e-3, 1.490e-3, 1.498e-3, 1.507e-3, 1.516e-3, 1.524e-3,
    1.533e-3, 1.541e-3, 1.550e-3, 1.558e-3, 1.567e-3, 1.576e-3, 1.584e-3, 1.593e-3, 1.601e-3,
    1.610e-3, 1.618e-3, 1.660e-3, 1.702e-3, 1.744e-3, 1.785e-3, 1.825e-3, 1.864e-3, 1.903e-3,
    1.941e-3,
];
const YR4_BR_HWW: [f64; 37] = [
    1.405e-1, 1.470e-1, 1.537e-1, 1.606e-1, 1.677e-1, 1.750e-1, 1.824e-1, 1.900e-1, 1.977e-1,
    1.993e-1, 2.008e-1, 2.024e-1, 2.040e-1, 2.056e-1, 2.072e-1, 2.089e-1, 2.104e-1, 2.121e-1,
    2.137e-1, 2.152e-1, 2.170e-1, 2.186e-1, 2.203e-1, 2.219e-1, 2.236e-1, 2.253e-1, 2.270e-1,
    2.286e-1, 2.303e-1, 2.388e-1, 2.475e-1, 2.563e-1, 2.652e-1, 2.743e-1, 2.835e-1, 2.927e-1,
    3.021e-1,
];
const YR4_BR_HZZ: [f64; 37] = [
    1.572e-2, 1.662e-2, 1.755e-2, 1.851e-2, 1.951e-2, 2.055e-2, 2.161e-2, 2.270e-2, 2.383e-2,
    2.406e-2, 2.429e-2, 2.452e-2, 2.476e-2, 2.499e-2, 2.523e-2, 2.547e-2, 2.571e-2, 2.595e-2,
    2.619e-2, 2.641e-2, 2.667e-2, 2.692e-2, 2.716e-2, 2.741e-2, 2.766e-2, 2.790e-2, 2.816e-2,
    2.840e-2, 2.866e-2, 2.993e-2, 3.124e-2, 3.257e-2, 3.392e-2, 3.530e-2, 3.670e-2, 3.811e-2,
    3.955e-2,
];
const YR4_GAMMA_TOT_GEV: [f64; 37] = [
    3.53e-3, 3.58e-3, 3.62e-3, 3.62e-3, 3.72e-3, 3.78e-3, 3.84e-3, 3.90e-3, 3.96e-3, 3.97e-3,
    3.98e-3, 4.00e-3, 4.01e-3, 4.02e-3, 4.03e-3, 4.05e-3, 4.06e-3, 4.07e-3, 4.09e-3, 4.10e-3,
    4.11e-3, 4.13e-3, 4.14e-3, 4.16e-3, 4.17e-3, 4.19e-3, 4.20e-3, 4.21e-3, 4.23e-3, 4.31e-3,
    4.38e-3, 4.47e-3, 4.55e-3, 4.64e-3, 4.73e-3, 4.83e-3, 4.92e-3,
];

// SM Higgs production cross sections [pb] at 7 TeV (`data/lhc-hxswg/sm/xs/7TeV/*.txt`)
const YR4_XS_7TEV_GGH: [f64; 37] = [
    1.831e1, 1.816e1, 1.800e1, 1.785e1, 1.771e1, 1.756e1, 1.741e1, 1.727e1, 1.713e1, 1.710e1,
    1.707e1, 1.704e1, 1.702e1, 1.699e1, 1.696e1, 1.693e1, 1.690e1, 1.688e1, 1.685e1, 1.682e1,
    1.679e1, 1.677e1, 1.674e1, 1.671e1, 1.668e1, 1.666e1, 1.663e1, 1.660e1, 1.658e1, 1.644e1,
    1.631e1, 1.618e1, 1.605e1, 1.592e1, 1.580e1, 1.567e1, 1.555e1,
];
const YR4_XS_7TEV_QQH: [f64; 37] = [
    1.302e0, 1.296e0, 1.289e0, 1.283e0, 1.277e0, 1.271e0, 1.265e0, 1.259e0, 1.253e0, 1.252e0,
    1.251e0, 1.250e0, 1.249e0, 1.247e0, 1.246e0, 1.245e0, 1.244e0, 1.243e0, 1.241e0, 1.240e0,
    1.239e0, 1.238e0, 1.237e0, 1.236e0, 1.235e0, 1.233e0, 1.232e0, 1.231e0, 1.230e0, 1.224e0,
    1.218e0, 1.213e0, 1.207e0, 1.201e0, 1.196e0, 1.190e0, 1.185e0,
];
const YR4_XS_7TEV_WH: [f64; 37] = [
    6.625e-1, 6.532e-1, 6.439e-1, 6.349e-1, 6.264e-1, 6.180e-1, 6.097e-1, 6.012e-1, 5.931e-1,
    5.915e-1, 5.899e-1, 5.883e-1, 5.867e-1, 5.853e-1, 5.838e-1, 5.820e-1, 5.804e-1, 5.788e-1,
    5.771e-1, 5.756e-1, 5.740e-1, 5.725e-1, 5.708e-1, 5.694e-1, 5.679e-1, 5.665e-1, 5.650e-1,
    5.633e-1, 5.618e-1, 5.542e-1, 5.469e-1, 5.395e-1, 5.323e-1, 5.253e-1, 5.182e-1, 5.116e-1,
    5.046e-1,
];
const YR4_XS_7TEV_ZH: [f64; 37] = [
    3.851e-1, 3.803e-1, 3.755e-1, 3.705e-1, 3.657e-1, 3.612e-1, 3.563e-1, 3.518e-1, 3.478e-1,
    3.470e-1, 3.461e-1, 3.452e-1, 3.444e-1, 3.434e-1, 3.426e-1, 3.417e-1, 3.408e-1, 3.401e-1,
    3.392e-1, 3.384e-1, 3.375e-1, 3.366e-1, 3.357e-1, 3.348e-1, 3.339e-1, 3.333e-1, 3.325e-1,
    3.315e-1, 3.307e-1, 3.265e-1, 3.225e-1, 3.185e-1, 3.146e-1, 3.109e-1, 3.071e-1, 3.033e-1,
    2.996e-1,
];
const YR4_XS_7TEV_GGZH: [f64; 37] = [
    2.961e-2, 2.938e-2, 2.931e-2, 2.909e-2, 2.896e-2, 2.876e-2, 2.851e-2, 2.841e-2, 2.839e-2,
    2.822e-2, 2.822e-2, 2.817e-2, 2.817e-2, 2.814e-2, 2.814e-2, 2.809e-2, 2.792e-2, 2.792e-2,
    2.789e-2, 2.792e-2, 2.789e-2, 2.787e-2, 2.784e-2, 2.782e-2, 2.782e-2, 2.782e-2, 2.779e-2,
    2.762e-2, 2.760e-2, 2.752e-2, 2.730e-2, 2.722e-2, 2.697e-2, 2.690e-2, 2.665e-2, 2.645e-2,
    2.635e-2,
];
const YR4_XS_7TEV_TTH: [f64; 37] = [
    1.005e-1, 9.936e-2, 9.800e-2, 9.679e-2, 9.572e-2, 9.455e-2, 9.335e-2, 9.216e-2, 9.107e-2,
    9.084e-2, 9.060e-2, 9.042e-2, 9.018e-2, 9.007e-2, 8.972e-2, 8.957e-2, 8.930e-2, 8.912e-2,
    8.878e-2, 8.864e-2, 8.841e-2, 8.825e-2, 8.794e-2, 8.783e-2, 8.761e-2, 8.742e-2, 8.714e-2,
    8.703e-2, 8.674e-2, 8.571e-2, 8.477e-2, 8.369e-2, 8.262e-2, 8.167e-2, 8.073e-2, 7.973e-2,
    7.882e-2,
];
const YR4_XS_7TEV_BBH: [f64; 37] = [
    1.782e-1, 1.762e-1, 1.735e-1, 1.710e-1, 1.688e-1, 1.663e-1, 1.634e-1, 1.619e-1, 1.597e-1,
    1.591e-1, 1.586e-1, 1.583e-1, 1.579e-1, 1.573e-1, 1.572e-1, 1.564e-1, 1.557e-1, 1.555e-1,
    1.552e-1, 1.545e-1, 1.543e-1, 1.538e-1, 1.532e-1, 1.527e-1, 1.524e-1, 1.521e-1, 1.514e-1,
    1.510e-1, 1.508e-1, 1.486e-1, 1.467e-1, 1.446e-1, 1.425e-1, 1.406e-1, 1.389e-1, 1.370e-1,
    1.351e-1,
];
const YR4_XS_7TEV_THQ: [f64; 37] = [
    1.392e-2, 1.383e-2, 1.374e-2, 1.367e-2, 1.359e-2, 1.352e-2, 1.344e-2, 1.337e-2, 1.331e-2,
    1.330e-2, 1.329e-2, 1.327e-2, 1.325e-2, 1.322e-2, 1.322e-2, 1.320e-2, 1.318e-2, 1.316e-2,
    1.319e-2, 1.316e-2, 1.315e-2, 1.314e-2, 1.309e-2, 1.311e-2, 1.310e-2, 1.308e-2, 1.306e-2,
    1.304e-2, 1.304e-2, 1.297e-2, 1.288e-2, 1.286e-2, 1.278e-2, 1.272e-2, 1.264e-2, 1.259e-2,
    1.251e-2,
];
const YR4_XS_7TEV_THW: [f64; 3] = [2.230e-3, 2.230e-3, 2.230e-3];

// SM Higgs production cross sections [pb] at 8 TeV (`data/lhc-hxswg/sm/xs/8TeV/*.txt`)
const YR4_XS_8TEV_GGH: [f64; 37] = [
    2.322e1, 2.303e1, 2.285e1, 2.266e1, 2.248e1, 2.230e1, 2.212e1, 2.194e1, 2.177e1, 2.173e1,
    2.170e1, 2.166e1, 2.163e1, 2.159e1, 2.156e1, 2.153e1, 2.149e1, 2.146e1, 2.142e1, 2.139e1,
    2.136e1, 2.132e1, 2.129e1, 2.126e1, 2.122e1, 2.119e1, 2.116e1, 2.112e1, 2.109e1, 2.092e1,
    2.076e1, 2.060e1, 2.044e1, 2.028e1, 2.013e1, 1.998e1, 1.982e1,
];
const YR4_XS_8TEV_QQH: [f64; 37] = [
    1.676e0, 1.668e0, 1.661e0, 1.653e0, 1.645e0, 1.638e0, 1.631e0, 1.623e0, 1.616e0, 1.614e0,
    1.613e0, 1.611e0, 1.610e0, 1.609e0, 1.607e0, 1.606e0, 1.604e0, 1.603e0, 1.601e0, 1.600e0,
    1.598e0, 1.597e0, 1.596e0, 1.594e0, 1.593e0, 1.591e0, 1.590e0, 1.588e0, 1.587e0, 1.580e0,
    1.573e0, 1.566e0, 1.559e0, 1.552e0, 1.545e0, 1.538e0, 1.531e0,
];
const YR4_XS_8TEV_WH: [f64; 37] = [
    8.054e-1, 7.943e-1, 7.832e-1, 7.724e-1, 7.620e-1, 7.518e-1, 7.414e-1, 7.314e-1, 7.218e-1,
    7.198e-1, 7.180e-1, 7.163e-1, 7.146e-1, 7.124e-1, 7.104e-1, 7.082e-1, 7.065e-1, 7.046e-1,
    7.026e-1, 7.009e-1, 6.989e-1, 6.969e-1, 6.950e-1, 6.930e-1, 6.912e-1, 6.895e-1, 6.875e-1,
    6.859e-1, 6.840e-1, 6.749e-1, 6.660e-1, 6.572e-1, 6.488e-1, 6.402e-1, 6.319e-1, 6.236e-1,
    6.154e-1,
];
const YR4_XS_8TEV_ZH: [f64; 37] = [
    4.767e-1, 4.705e-1, 4.648e-1, 4.591e-1, 4.534e-1, 4.479e-1, 4.421e-1, 4.366e-1, 4.314e-1,
    4.303e-1, 4.292e-1, 4.282e-1, 4.273e-1, 4.261e-1, 4.250e-1, 4.238e-1, 4.228e-1, 4.217e-1,
    4.208e-1, 4.199e-1, 4.187e-1, 4.176e-1, 4.166e-1, 4.157e-1, 4.148e-1, 4.136e-1, 4.128e-1,
    4.119e-1, 4.107e-1, 4.056e-1, 4.008e-1, 3.961e-1, 3.914e-1, 3.863e-1, 3.818e-1, 3.773e-1,
    3.726e-1,
];
const YR4_XS_8TEV_GGZH: [f64; 37] = [
    4.175e-2, 4.148e-2, 4.123e-2, 4.096e-2, 4.086e-2, 4.059e-2, 4.031e-2, 4.004e-2, 3.994e-2,
    3.977e-2, 3.974e-2, 3.974e-2, 3.969e-2, 3.967e-2, 3.964e-2, 3.947e-2, 3.944e-2, 3.942e-2,
    3.942e-2, 3.942e-2, 3.937e-2, 3.934e-2, 3.917e-2, 3.914e-2, 3.914e-2, 3.912e-2, 3.909e-2,
    3.909e-2, 3.905e-2, 3.877e-2, 3.852e-2, 3.828e-2, 3.818e-2, 3.788e-2, 3.765e-2, 3.738e-2,
    3.708e-2,
];
const YR4_XS_8TEV_TTH: [f64; 37] = [
    1.501e-1, 1.485e-1, 1.465e-1, 1.447e-1, 1.431e-1, 1.413e-1, 1.395e-1, 1.379e-1, 1.363e-1,
    1.361e-1, 1.355e-1, 1.352e-1, 1.349e-1, 1.346e-1, 1.343e-1, 1.339e-1, 1.336e-1, 1.334e-1,
    1.330e-1, 1.326e-1, 1.324e-1, 1.321e-1, 1.316e-1, 1.314e-1, 1.310e-1, 1.306e-1, 1.305e-1,
    1.302e-1, 1.299e-1, 1.282e-1, 1.266e-1, 1.253e-1, 1.237e-1, 1.224e-1, 1.208e-1, 1.194e-1,
    1.181e-1,
];
const YR4_XS_8TEV_BBH: [f64; 37] = [
    2.315e-1, 2.289e-1, 2.250e-1, 2.224e-1, 2.190e-1, 2.161e-1, 2.132e-1, 2.104e-1, 2.071e-1,
    2.069e-1, 2.062e-1, 2.056e-1, 2.052e-1, 2.045e-1, 2.043e-1, 2.036e-1, 2.028e-1, 2.024e-1,
    2.021e-1, 2.015e-1, 2.008e-1, 2.005e-1, 1.998e-1, 1.993e-1, 1.993e-1, 1.988e-1, 1.982e-1,
    1.974e-1, 1.968e-1, 1.936e-1, 1.914e-1, 1.882e-1, 1.864e-1, 1.833e-1, 1.811e-1, 1.786e-1,
    1.763e-1,
];
const YR4_XS_8TEV_THQ: [f64; 37] = [
    2.093e-2, 2.082e-2, 2.069e-2, 2.059e-2, 2.050e-2, 2.038e-2, 2.028e-2, 2.017e-2, 2.011e-2,
    2.006e-2, 2.004e-2, 2.001e-2, 1.999e-2, 2.001e-2, 1.997e-2, 1.997e-2, 1.993e-2, 1.992e-2,
    1.990e-2, 1.987e-2, 1.987e-2, 1.985e-2, 1.982e-2, 1.982e-2, 1.977e-2, 1.975e-2, 1.976e-2,
    1.973e-2, 1.971e-2, 1.962e-2, 1.953e-2, 1.944e-2, 1.935e-2, 1.926e-2, 1.917e-2, 1.908e-2,
    1.897e-2,
];
const YR4_XS_8TEV_THW: [f64; 3] = [3.510e-3, 3.510e-3, 3.510e-3];

// SM Higgs production cross sections [pb] at 13 TeV (`data/lhc-hxswg/sm/xs/13TeV/*.txt`)
const YR4_XS_13TEV_GGH: [f64; 37] = [
    5.222e1, 5.184e1, 5.146e1, 5.108e1, 5.071e1, 5.035e1, 4.998e1, 4.963e1, 4.927e1, 4.920e1,
    4.913e1, 4.906e1, 4.899e1, 4.892e1, 4.885e1, 4.878e1, 4.871e1, 4.864e1, 4.858e1, 4.852e1,
    4.844e1, 4.837e1, 4.830e1, 4.823e1, 4.816e1, 4.810e1, 4.803e1, 4.796e1, 4.789e1, 4.756e1,
    4.723e1, 4.690e1, 4.658e1, 4.625e1, 4.594e1, 4.562e1, 4.531e1,
];
const YR4_XS_13TEV_QQH: [f64; 37] = [
    3.935e0, 3.919e0, 3.904e0, 3.888e0, 3.873e0, 3.858e0, 3.842e0, 3.827e0, 3.812e0, 3.809e0,
    3.806e0, 3.803e0, 3.800e0, 3.797e0, 3.794e0, 3.791e0, 3.788e0, 3.785e0, 3.782e0, 3.779e0,
    3.776e0, 3.773e0, 3.770e0, 3.767e0, 3.764e0, 3.761e0, 3.758e0, 3.755e0, 3.752e0, 3.738e0,
    3.723e0, 3.708e0, 3.694e0, 3.680e0, 3.665e0, 3.651e0, 3.637e0,
];
const YR4_XS_13TEV_WH: [f64; 37] = [
    1.565e0, 1.545e0, 1.525e0, 1.505e0, 1.485e0, 1.466e0, 1.446e0, 1.427e0, 1.408e0, 1.404e0,
    1.401e0, 1.398e0, 1.394e0, 1.390e0, 1.387e0, 1.383e0, 1.380e0, 1.376e0, 1.373e0, 1.369e0,
    1.365e0, 1.362e0, 1.358e0, 1.355e0, 1.351e0, 1.347e0, 1.344e0, 1.341e0, 1.337e0, 1.320e0,
    1.304e0, 1.287e0, 1.271e0, 1.255e0, 1.239e0, 1.224e0, 1.209e0,
];
const YR4_XS_13TEV_ZH: [f64; 37] = [
    9.939e-1, 9.829e-1, 9.705e-1, 9.591e-1, 9.485e-1, 9.371e-1, 9.266e-1, 9.157e-1, 9.051e-1,
    9.037e-1, 9.008e-1, 8.988e-1, 8.964e-1, 8.943e-1, 8.923e-1, 8.902e-1, 8.884e-1, 8.858e-1,
    8.839e-1, 8.824e-1, 8.800e-1, 8.783e-1, 8.767e-1, 8.744e-1, 8.728e-1, 8.703e-1, 8.690e-1,
    8.668e-1, 8.649e-1, 8.549e-1, 8.446e-1, 8.350e-1, 8.255e-1, 8.161e-1, 8.073e-1, 7.980e-1,
    7.899e-1,
];
const YR4_XS_13TEV_GGZH: [f64; 37] = [
    1.299e-1, 1.292e-1, 1.281e-1, 1.269e-1, 1.271e-1, 1.265e-1, 1.254e-1, 1.250e-1, 1.242e-1,
    1.242e-1, 1.241e-1, 1.239e-1, 1.236e-1, 1.235e-1, 1.233e-1, 1.235e-1, 1.230e-1, 1.227e-1,
    1.227e-1, 1.227e-1, 1.223e-1, 1.224e-1, 1.223e-1, 1.221e-1, 1.224e-1, 1.218e-1, 1.219e-1,
    1.218e-1, 1.218e-1, 1.211e-1, 1.203e-1, 1.197e-1, 1.190e-1, 1.180e-1, 1.177e-1, 1.171e-1,
    1.164e-1,
];
const YR4_XS_13TEV_TTH: [f64; 37] = [
    5.697e-1, 5.625e-1, 5.568e-1, 5.502e-1, 5.438e-1, 5.375e-1, 5.315e-1, 5.259e-1, 5.193e-1,
    5.179e-1, 5.167e-1, 5.161e-1, 5.143e-1, 5.132e-1, 5.122e-1, 5.115e-1, 5.100e-1, 5.086e-1,
    5.071e-1, 5.065e-1, 5.052e-1, 5.043e-1, 5.033e-1, 5.023e-1, 5.007e-1, 4.993e-1, 4.982e-1,
    4.971e-1, 4.964e-1, 4.909e-1, 4.851e-1, 4.799e-1, 4.742e-1, 4.689e-1, 4.639e-1, 4.586e-1,
    4.539e-1,
];
const YR4_XS_13TEV_BBH: [f64; 37] = [
    5.534e-1, 5.471e-1, 5.414e-1, 5.343e-1, 5.268e-1, 5.200e-1, 5.124e-1, 5.066e-1, 4.999e-1,
    4.985e-1, 4.976e-1, 4.955e-1, 4.950e-1, 4.930e-1, 4.918e-1, 4.919e-1, 4.899e-1, 4.891e-1,
    4.880e-1, 4.863e-1, 4.850e-1, 4.833e-1, 4.822e-1, 4.809e-1, 4.792e-1, 4.789e-1, 4.768e-1,
    4.757e-1, 4.760e-1, 4.695e-1, 4.635e-1, 4.580e-1, 4.513e-1, 4.463e-1, 4.416e-1, 4.358e-1,
    4.304e-1,
];
const YR4_XS_13TEV_THQ: [f64; 37] = [
    8.047e-2, 8.023e-2, 7.994e-2, 7.955e-2, 7.919e-2, 7.882e-2, 7.851e-2, 7.819e-2, 7.792e-2,
    7.764e-2, 7.769e-2, 7.773e-2, 7.768e-2, 7.750e-2, 7.742e-2, 7.738e-2, 7.738e-2, 7.736e-2,
    7.713e-2, 7.714e-2, 7.719e-2, 7.716e-2, 7.700e-2, 7.693e-2, 7.694e-2, 7.686e-2, 7.674e-2,
    7.654e-2, 7.658e-2, 7.633e-2, 7.607e-2, 7.579e-2, 7.550e-2, 7.515e-2, 7.491e-2, 7.469e-2,
    7.447e-2,
];
const YR4_XS_13TEV_THW: [f64; 3] = [1.517e-2, 1.517e-2, 1.517e-2];

// SM Higgs production cross sections [pb] at 14 TeV (`data/lhc-hxswg/sm/xs/14TeV/*.txt`)
const YR4_XS_14TEV_GGH: [f64; 37] = [
    5.871e1, 5.829e1, 5.787e1, 5.745e1, 5.704e1, 5.664e1, 5.624e1, 5.584e1, 5.545e1, 5.537e1,
    5.529e1, 5.521e1, 5.514e1, 5.506e1, 5.498e1, 5.490e1, 5.483e1, 5.475e1, 5.467e1, 5.461e1,
    5.452e1, 5.445e1, 5.437e1, 5.429e1, 5.422e1, 5.414e1, 5.407e1, 5.399e1, 5.392e1, 5.355e1,
    5.318e1, 5.282e1, 5.246e1, 5.210e1, 5.175e1, 5.140e1, 5.105e1,
];
const YR4_XS_14TEV_QQH: [f64; 37] = [
    4.448e0, 4.431e0, 4.414e0, 4.396e0, 4.379e0, 4.362e0, 4.345e0, 4.328e0, 4.311e0, 4.308e0,
    4.305e0, 4.301e0, 4.298e0, 4.295e0, 4.291e0, 4.288e0, 4.285e0, 4.281e0, 4.278e0, 4.275e0,
    4.272e0, 4.268e0, 4.265e0, 4.262e0, 4.258e0, 4.255e0, 4.252e0, 4.249e0, 4.245e0, 4.229e0,
    4.213e0, 4.196e0, 4.180e0, 4.164e0, 4.148e0, 4.133e0, 4.117e0,
];
const YR4_XS_14TEV_WH: [f64; 37] = [
    1.724e0, 1.702e0, 1.680e0, 1.657e0, 1.636e0, 1.615e0, 1.595e0, 1.572e0, 1.553e0, 1.549e0,
    1.545e0, 1.542e0, 1.537e0, 1.534e0, 1.530e0, 1.526e0, 1.521e0, 1.517e0, 1.513e0, 1.510e0,
    1.506e0, 1.502e0, 1.498e0, 1.494e0, 1.490e0, 1.487e0, 1.483e0, 1.479e0, 1.476e0, 1.456e0,
    1.437e0, 1.420e0, 1.401e0, 1.384e0, 1.367e0, 1.350e0, 1.333e0,
];
const YR4_XS_14TEV_ZH: [f64; 37] = [
    1.106e0, 1.094e0, 1.081e0, 1.069e0, 1.057e0, 1.045e0, 1.032e0, 1.020e0, 1.009e0, 1.006e0,
    1.004e0, 1.002e0, 9.989e-1, 9.974e-1, 9.945e-1, 9.928e-1, 9.900e-1, 9.876e-1, 9.861e-1,
    9.836e-1, 9.815e-1, 9.794e-1, 9.770e-1, 9.745e-1, 9.727e-1, 9.701e-1, 9.676e-1, 9.656e-1,
    9.626e-1, 9.526e-1, 9.422e-1, 9.317e-1, 9.207e-1, 9.114e-1, 9.019e-1, 8.913e-1, 8.805e-1,
];
const YR4_XS_14TEV_GGZH: [f64; 37] = [
    1.523e-1, 1.517e-1, 1.505e-1, 1.502e-1, 1.491e-1, 1.481e-1, 1.473e-1, 1.464e-1, 1.461e-1,
    1.457e-1, 1.455e-1, 1.458e-1, 1.452e-1, 1.452e-1, 1.449e-1, 1.449e-1, 1.444e-1, 1.444e-1,
    1.443e-1, 1.443e-1, 1.443e-1, 1.440e-1, 1.437e-1, 1.435e-1, 1.434e-1, 1.434e-1, 1.431e-1,
    1.429e-1, 1.428e-1, 1.419e-1, 1.413e-1, 1.404e-1, 1.395e-1, 1.390e-1, 1.381e-1, 1.375e-1,
    1.363e-1,
];
const YR4_XS_14TEV_TTH: [f64; 37] = [
    6.888e-1, 6.812e-1, 6.722e-1, 6.656e-1, 6.584e-1, 6.508e-1, 6.426e-1, 6.353e-1, 6.279e-1,
    6.268e-1, 6.258e-1, 6.250e-1, 6.230e-1, 6.217e-1, 6.193e-1, 6.186e-1, 6.169e-1, 6.152e-1,
    6.137e-1, 6.128e-1, 6.121e-1, 6.100e-1, 6.089e-1, 6.075e-1, 6.056e-1, 6.044e-1, 6.035e-1,
    6.022e-1, 6.009e-1, 5.938e-1, 5.874e-1, 5.807e-1, 5.748e-1, 5.673e-1, 5.613e-1, 5.551e-1,
    5.486e-1,
];
const YR4_XS_14TEV_BBH: [f64; 37] = [
    6.288e-1, 6.204e-1, 6.105e-1, 6.032e-1, 5.961e-1, 5.884e-1, 5.801e-1, 5.745e-1, 5.672e-1,
    5.656e-1, 5.642e-1, 5.621e-1, 5.608e-1, 5.596e-1, 5.577e-1, 5.563e-1, 5.551e-1, 5.545e-1,
    5.529e-1, 5.522e-1, 5.501e-1, 5.481e-1, 5.474e-1, 5.453e-1, 5.448e-1, 5.422e-1, 5.415e-1,
    5.398e-1, 5.384e-1, 5.342e-1, 5.260e-1, 5.200e-1, 5.124e-1, 5.062e-1, 5.002e-1, 4.943e-1,
    4.878e-1,
];
const YR4_XS_14TEV_THQ: [f64; 37] = [
    9.720e-2, 9.682e-2, 9.647e-2, 9.585e-2, 9.569e-2, 9.518e-2, 9.484e-2, 9.428e-2, 9.414e-2,
    9.411e-2, 9.391e-2, 9.383e-2, 9.383e-2, 9.365e-2, 9.362e-2, 9.364e-2, 9.355e-2, 9.346e-2,
    9.335e-2, 9.336e-2, 9.321e-2, 9.317e-2, 9.310e-2, 9.298e-2, 9.294e-2, 9.294e-2, 9.282e-2,
    9.278e-2, 9.269e-2, 9.227e-2, 9.199e-2, 9.154e-2, 9.136e-2, 9.096e-2, 9.065e-2, 9.044e-2,
    9.007e-2,
];
const YR4_XS_14TEV_THW: [f64; 3] = [1.856e-2, 1.856e-2, 1.856e-2];

// VBF ZZH/WWH ratio `R_VBF` at [120, 125, 130] GeV (`data/lhc-hxswg/couplings/R_VBF_*TeV.txt`)
const YR4_RVBF_7TEV: [f64; 3] = [0.3514602216, 0.3520084567, 0.3525498891];
const YR4_RVBF_8TEV: [f64; 3] = [0.3536776213, 0.3540983607, 0.3542024014];
const YR4_RVBF_13TEV: [f64; 3] = [0.3635454848, 0.3639833449, 0.3642599278];
const YR4_RVBF_14TEV: [f64; 3] = [0.3649764151, 0.3653374233, 0.3655502392];

// Loop partial-width coupling ratios at [123..129] GeV (`data/lhc-hxswg/couplings/Gamma_H*.txt`)
const YR4_HGLUGLU_COEFFS: [[f64; 7]; 3] = [
    [
        1.113237058,
        1.112305225,
        1.111385465,
        1.110471156,
        1.109564189,
        1.108663766,
        1.107775663,
    ],
    [
        1.21736221e-2,
        1.186383935e-2,
        1.156395457e-2,
        1.12736478e-2,
        1.099182783e-2,
        1.071899652e-2,
        1.045447756e-2,
    ],
    [
        -1.254106798e-1,
        -1.241690646e-1,
        -1.229494194e-1,
        -1.217448033e-1,
        -1.205560165e-1,
        -1.193827622e-1,
        -1.182301408e-1,
    ],
];
const YR4_HGG_COEFFS: [[f64; 7]; 10] = [
    [
        7.2602e-2, 7.2048e-2, 7.1482e-2, 7.0904e-2, 7.0312e-2, 6.9708e-2, 6.9090e-2,
    ],
    [
        2.0885e-5, 2.0152e-5, 1.9444e-5, 1.8760e-5, 1.8099e-5, 1.7460e-5, 1.6842e-5,
    ],
    [1.5934, 1.5911, 1.5887, 1.5863, 1.5838, 1.5812, 1.5785],
    [
        -1.8391e-3, -1.8029e-3, -1.7672e-3, -1.7319e-3, -1.6970e-3, -1.6625e-3, -1.6283e-3,
    ],
    [
        -0.68026, -0.67717, -0.67400, -0.67074, -0.66741, -0.66399, -0.66048,
    ],
    [
        8.6351e-3, 8.4914e-3, 8.3495e-3, 8.2093e-3, 8.0708e-3, 7.9339e-3, 7.7984e-3,
    ],
    [
        2.5148e-5, 2.4292e-5, 2.3464e-5, 2.2663e-5, 2.1888e-5, 2.1138e-5, 2.0411e-5,
    ],
    [
        -1.9851e-3, -1.9461e-3, -1.9077e-3, -1.8696e-3, -1.8321e-3, -1.7949e-3, -1.7581e-3,
    ],
    [
        4.5838e-5, 4.4253e-5, 4.2720e-5, 4.1239e-5, 3.9806e-5, 3.8421e-5, 3.7079e-5,
    ],
    [
        9.3221e-3, 9.1672e-3, 9.0143e-3, 8.8634e-3, 8.7144e-3, 8.5671e-3, 8.4215e-3,
    ],
];
const YR4_HZG_COEFFS: [[f64; 7]; 10] = [
    [
        3.5351e-3, 3.5022e-3, 3.4687e-3, 3.4346e-3, 3.3999e-3, 3.3646e-3, 3.3287e-3,
    ],
    [
        3.1992e-6, 3.1193e-6, 3.0408e-6, 2.9638e-6, 2.8880e-6, 2.8136e-6, 2.7405e-6,
    ],
    [1.1191, 1.1185, 1.1180, 1.1174, 1.1168, 1.1162, 1.1156],
    [
        -1.8283e-4, -1.7978e-4, -1.7675e-4, -1.7373e-4, -1.7071e-4, -1.6771e-4, -1.6471e-4,
    ],
    [
        -0.12580, -0.12518, -0.12455, -0.12390, -0.12324, -0.12257, -0.12188,
    ],
    [
        3.2560e-3, 3.2160e-3, 3.1761e-3, 3.1364e-3, 3.0968e-3, 3.0574e-3, 3.0180e-3,
    ],
    [
        2.5076e-9, 2.4436e-9, 2.3809e-9, 2.3193e-9, 2.2589e-9, 2.1995e-9, 2.1412e-9,
    ],
    [
        -5.4629e-6, -5.3689e-6, -5.2753e-6, -5.1822e-6, -5.0895e-6, -4.9972e-6, -4.9053e-6,
    ],
    [
        1.7769e-7, 1.7321e-7, 1.6882e-7, 1.6450e-7, 1.6027e-7, 1.5610e-7, 1.5201e-7,
    ],
    [
        9.7264e-5, 9.6014e-5, 9.4771e-5, 9.3535e-5, 9.2304e-5, 9.1079e-5, 8.9859e-5,
    ],
];

const YR4_SM_BR_ORDER: &[(&str, &[f64; 37])] = &[
    ("hbb", &YR4_BR_HBB),
    ("htt", &YR4_BR_HTT),
    ("hmm", &YR4_BR_HMM),
    ("hcc", &YR4_BR_HCC),
    ("hss", &YR4_BR_HSS),
    ("hgluglu", &YR4_BR_HGLUGLU),
    ("hgg", &YR4_BR_HGG),
    ("hzg", &YR4_BR_HZG),
    ("hww", &YR4_BR_HWW),
    ("hzz", &YR4_BR_HZZ),
];

fn validate_yr4_mass(mass: f64) -> Result<(), String> {
    if !mass.is_finite() || !(YR4_MASS_MIN - 1e-9..=YR4_MASS_MAX + 1e-9).contains(&mass) {
        return Err(format!(
            "SM Higgs tables: mass m_H = {mass} GeV lies outside the supported \
             [{YR4_MASS_MIN:.2}, {YR4_MASS_MAX:.2}] GeV LHCHXSWG YR4 range"
        ));
    }
    Ok(())
}

fn raw_br_spline(decay: &str) -> Result<MonotoneCubicSpline, String> {
    let key = decay.to_ascii_lowercase();
    for &(name, vals) in YR4_SM_BR_ORDER {
        if name == key {
            return MonotoneCubicSpline::new(&YR4_MASS_KNOTS, vals);
        }
    }
    Err(format!(
        "SM Higgs BR table: unknown decay '{decay}' \
         (supported: hbb, htt, hmm, hcc, hss, hgluglu, hgg, hzg, hww, hzz)"
    ))
}

/// Evaluate the normalized LHCHXSWG YR4 SM Higgs branching ratio `BR(decay; MH)` and its exact
/// smooth derivative `dBR/dMH` [GeV⁻¹] across `[120.0, 130.0]` GeV.
///
/// Raw Fritsch–Carlson cubic Hermite splines from Combine `BR4.txt` are normalized by their sum
/// `S(MH) = sum_d b_d(MH)` so that `sum_d BR_d(MH) == 1.0` and `sum_d dBR_d/dMH == 0.0` identically
/// across `[120.0, 130.0]` GeV (matching Combine `LHCHCGModels.py:538,553` `c7_SMBRs` closure).
pub fn sm_higgs_br_and_deriv(decay: &str, mass: f64) -> Result<(f64, f64), String> {
    validate_yr4_mass(mass)?;
    let key = decay.to_ascii_lowercase();
    let mut target: Option<(f64, f64)> = None;
    let mut sum_v = 0.0;
    let mut sum_d = 0.0;
    for &(name, vals) in YR4_SM_BR_ORDER {
        let sp = MonotoneCubicSpline::new(&YR4_MASS_KNOTS, vals)?;
        let (v, dv) = sp.eval_and_deriv(mass);
        sum_v += v;
        sum_d += dv;
        if name == key {
            target = Some((v, dv));
        }
    }
    let (v, dv) = target.ok_or_else(|| {
        format!(
            "SM Higgs BR table: unknown decay '{decay}' \
             (supported: hbb, htt, hmm, hcc, hss, hgluglu, hgg, hzg, hww, hzz)"
        )
    })?;
    Ok((v / sum_v, (dv * sum_v - v * sum_d) / (sum_v * sum_v)))
}

/// Evaluate the normalized LHCHXSWG YR4 SM Higgs branching ratio `BR(decay; MH)` over `[120, 130]` GeV.
pub fn sm_higgs_br(decay: &str, mass: f64) -> Result<f64, String> {
    Ok(sm_higgs_br_and_deriv(decay, mass)?.0)
}

/// Build an exact differentiable [`Expr`] for normalized `BR(decay; MH)` referencing `Expr::Arg(mh_arg_idx)`.
pub fn sm_higgs_br_expr(decay: &str, mh_arg_idx: usize) -> Result<Expr, String> {
    let target_sp = raw_br_spline(decay)?;
    let mut sum_expr: Option<Expr> = None;
    for &(_, vals) in YR4_SM_BR_ORDER {
        let sp = MonotoneCubicSpline::new(&YR4_MASS_KNOTS, vals)?;
        let e = sp.to_expr(mh_arg_idx);
        sum_expr = Some(match sum_expr {
            None => e,
            Some(acc) => Expr::Binary('+', Box::new(acc), Box::new(e)),
        });
    }
    let denom = sum_expr.ok_or_else(|| "internal error: empty BR table".to_string())?;
    Ok(Expr::Binary(
        '/',
        Box::new(target_sp.to_expr(mh_arg_idx)),
        Box::new(denom),
    ))
}

/// Evaluate the LHCHXSWG YR4 SM Higgs total decay width `(Gamma_tot [GeV], dGamma_tot/dMH)` across `[120, 130]` GeV.
pub fn sm_higgs_total_width(mass: f64) -> Result<(f64, f64), String> {
    validate_yr4_mass(mass)?;
    let sp = MonotoneCubicSpline::new(&YR4_MASS_KNOTS, &YR4_GAMMA_TOT_GEV)?;
    Ok(sp.eval_and_deriv(mass))
}

fn xs_table_for_energy<'a>(
    prod_canonical: &str,
    energy: &str,
) -> Result<(&'a [f64], &'a [f64]), String> {
    match (energy, prod_canonical) {
        ("7TeV", "ggH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_7TEV_GGH)),
        ("7TeV", "qqH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_7TEV_QQH)),
        ("7TeV", "WH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_7TEV_WH)),
        ("7TeV", "ZH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_7TEV_ZH)),
        ("7TeV", "ggZH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_7TEV_GGZH)),
        ("7TeV", "ttH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_7TEV_TTH)),
        ("7TeV", "bbH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_7TEV_BBH)),
        ("7TeV", "tHq") => Ok((&YR4_MASS_KNOTS, &YR4_XS_7TEV_THQ)),
        ("7TeV", "tHW") => Ok((&YR4_THW_MASS_KNOTS, &YR4_XS_7TEV_THW)),

        ("8TeV", "ggH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_8TEV_GGH)),
        ("8TeV", "qqH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_8TEV_QQH)),
        ("8TeV", "WH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_8TEV_WH)),
        ("8TeV", "ZH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_8TEV_ZH)),
        ("8TeV", "ggZH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_8TEV_GGZH)),
        ("8TeV", "ttH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_8TEV_TTH)),
        ("8TeV", "bbH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_8TEV_BBH)),
        ("8TeV", "tHq") => Ok((&YR4_MASS_KNOTS, &YR4_XS_8TEV_THQ)),
        ("8TeV", "tHW") => Ok((&YR4_THW_MASS_KNOTS, &YR4_XS_8TEV_THW)),

        ("13TeV", "ggH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_13TEV_GGH)),
        ("13TeV", "qqH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_13TEV_QQH)),
        ("13TeV", "WH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_13TEV_WH)),
        ("13TeV", "ZH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_13TEV_ZH)),
        ("13TeV", "ggZH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_13TEV_GGZH)),
        ("13TeV", "ttH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_13TEV_TTH)),
        ("13TeV", "bbH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_13TEV_BBH)),
        ("13TeV", "tHq") => Ok((&YR4_MASS_KNOTS, &YR4_XS_13TEV_THQ)),
        ("13TeV", "tHW") => Ok((&YR4_THW_MASS_KNOTS, &YR4_XS_13TEV_THW)),

        ("14TeV", "ggH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_14TEV_GGH)),
        ("14TeV", "qqH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_14TEV_QQH)),
        ("14TeV", "WH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_14TEV_WH)),
        ("14TeV", "ZH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_14TEV_ZH)),
        ("14TeV", "ggZH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_14TEV_GGZH)),
        ("14TeV", "ttH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_14TEV_TTH)),
        ("14TeV", "bbH") => Ok((&YR4_MASS_KNOTS, &YR4_XS_14TEV_BBH)),
        ("14TeV", "tHq") => Ok((&YR4_MASS_KNOTS, &YR4_XS_14TEV_THQ)),
        ("14TeV", "tHW") => Ok((&YR4_THW_MASS_KNOTS, &YR4_XS_14TEV_THW)),

        _ => Err(format!(
            "SM Higgs XS table: unsupported (production='{prod_canonical}', energy='{energy}')"
        )),
    }
}

fn canonical_xs_prod(production: &str) -> Result<&'static str, String> {
    match production {
        "ggH" | "ggF" => Ok("ggH"),
        "qqH" | "VBF" | "vbfH" => Ok("qqH"),
        "WH" | "WPlusH" | "WMinusH" => Ok("WH"),
        "ZH" | "qqZH" => Ok("ZH"),
        "VH" => Ok("VH"),
        "ggZH" => Ok("ggZH"),
        "ttH" => Ok("ttH"),
        "bbH" => Ok("bbH"),
        "tHq" => Ok("tHq"),
        "tHW" => Ok("tHW"),
        other => Err(format!(
            "SM Higgs XS table: unknown production mode '{other}' \
             (supported: ggH, qqH/VBF, WH, ZH, VH, ggZH, ttH, bbH, tHq, tHW)"
        )),
    }
}

/// Evaluate the LHCHXSWG YR4 SM Higgs production cross section `(XS [pb], dXS/dMH [pb/GeV])`
/// across `[120.0, 130.0]` GeV for `7TeV`, `8TeV`, `13TeV`, `14TeV` (and approximate `13p6TeV`).
pub fn sm_higgs_xs_and_deriv(
    production: &str,
    energy: &str,
    mass: f64,
) -> Result<(f64, f64), String> {
    validate_yr4_mass(mass)?;
    let prod = canonical_xs_prod(production)?;
    if prod == "VH" {
        let (w, dw) = sm_higgs_xs_and_deriv("WH", energy, mass)?;
        let (z, dz) = sm_higgs_xs_and_deriv("ZH", energy, mass)?;
        return Ok((w + z, dw + dz));
    }
    if energy == "13p6TeV" || energy == "13.6TeV" {
        let (v13, d13) = sm_higgs_xs_and_deriv(prod, "13TeV", mass)?;
        let (v14, d14) = sm_higgs_xs_and_deriv(prod, "14TeV", mass)?;
        let w = 0.6;
        return Ok((v13 + w * (v14 - v13), d13 + w * (d14 - d13)));
    }
    let (xs, ys) = xs_table_for_energy(prod, energy)?;
    let sp = MonotoneCubicSpline::new(xs, ys)?;
    Ok(sp.eval_and_deriv(mass))
}

/// Evaluate the LHCHXSWG YR4 SM Higgs production cross section `XS(production, energy; MH)` (pb).
pub fn sm_higgs_xs(production: &str, energy: &str, mass: f64) -> Result<f64, String> {
    Ok(sm_higgs_xs_and_deriv(production, energy, mass)?.0)
}

/// Build an exact differentiable [`Expr`] for `XS(production, energy; MH)` (pb) referencing `Expr::Arg(mh_arg_idx)`.
pub fn sm_higgs_xs_expr(production: &str, energy: &str, mh_arg_idx: usize) -> Result<Expr, String> {
    let prod = canonical_xs_prod(production)?;
    if prod == "VH" {
        let w = sm_higgs_xs_expr("WH", energy, mh_arg_idx)?;
        let z = sm_higgs_xs_expr("ZH", energy, mh_arg_idx)?;
        return Ok(Expr::Binary('+', Box::new(w), Box::new(z)));
    }
    if energy == "13p6TeV" || energy == "13.6TeV" {
        let e13 = sm_higgs_xs_expr(prod, "13TeV", mh_arg_idx)?;
        let e14 = sm_higgs_xs_expr(prod, "14TeV", mh_arg_idx)?;
        return Ok(Expr::Binary(
            '+',
            Box::new(Expr::Binary(
                '*',
                Box::new(Expr::Number(0.4)),
                Box::new(e13),
            )),
            Box::new(Expr::Binary(
                '*',
                Box::new(Expr::Number(0.6)),
                Box::new(e14),
            )),
        ));
    }
    let (xs, ys) = xs_table_for_energy(prod, energy)?;
    let sp = MonotoneCubicSpline::new(xs, ys)?;
    Ok(sp.to_expr(mh_arg_idx))
}

// ---------------------------------------------------------------------------
// YR4 Partial-Width Theoretical & Parametric BR Uncertainty Nuisances (`PHYS-05`)
// Provenance: CMS Combine `SMHiggsBuilder.py:277-320` and
// `data/lhc-hxswg/sm/br/WidthUncertainties_125GeV_YR4.txt` (YR4 CERN-2017-002-M).
// ---------------------------------------------------------------------------

/// YR4 partial-width theory uncertainty (`THU`) groups matching Combine `SMHiggsBuilder.py:278-285`.
pub const YR4_BRU_THU_GROUPS: &[(&str, &[&str])] = &[
    ("HiggsDecayWidthTHU_hvv", &["hww", "hzz"]),
    ("HiggsDecayWidthTHU_hqq", &["hbb", "hcc", "hss"]),
    ("HiggsDecayWidthTHU_hll", &["htt", "hmm"]),
    ("HiggsDecayWidthTHU_hgg", &["hgg"]),
    ("HiggsDecayWidthTHU_hzg", &["hzg"]),
    ("HiggsDecayWidthTHU_hgluglu", &["hgluglu"]),
];

/// YR4 parametric partial-width uncertainty nuisance names matching Combine `SMHiggsBuilder.py:294-295`.
pub const YR4_BRU_PARAM_NAMES: &[&str] = &["param_alphaS", "param_mB", "param_mC", "param_mt"];

/// Parse a `BRU=` or `doBRU=` physics option (`true/1/yes` or `false/0/no`).
fn parse_bru_option(po: &str) -> Option<Result<bool, String>> {
    let val = po
        .strip_prefix("BRU=")
        .or_else(|| po.strip_prefix("doBRU="))?;
    match val {
        "1" | "true" | "True" | "yes" | "Yes" => Some(Ok(true)),
        "0" | "false" | "False" | "no" | "No" => Some(Ok(false)),
        _ => Some(Err(format!(
            "unsupported BRU option '{po}' (expected BRU=0|1|true|false|yes|no)"
        ))),
    }
}

/// Detect whether the input datacard already declares any YR4 BRU nuisance parameter.
fn model_has_bru_nuisances(model: &Model) -> bool {
    model.names.iter().any(|n| {
        n.starts_with("HiggsDecayWidthTHU_")
            || matches!(
                n.as_str(),
                "param_alphaS"
                    | "param_mB"
                    | "param_mC"
                    | "param_mt"
                    | "HiggsDecayWidth_alphaS"
                    | "HiggsDecayWidth_mb"
                    | "HiggsDecayWidth_mc"
                    | "HiggsDecayWidth_mt"
            )
    })
}

/// Register the 10 LHCHXSWG YR4 partial-width uncertainty nuisances (6 THU + 4 parametric) with
/// unit-Gaussian `N(0, 1)` constraints in `[-7, 7]` (reusing any pre-existing card nuisance without
/// duplicating its constraint), and return the exact log-normal scaling formula
/// `HiggsDecayWidth_UncertaintyScaling_<d> = exp(sum_k w_{d,k} * theta_k)` for every SM decay `d`.
///
/// Exact fractional shifts from Combine `data/lhc-hxswg/sm/br/WidthUncertainties_125GeV_YR4.txt`:
/// - `hbb`:     alphaS = -1.4%, mB = +1.7%, THU_hqq = +0.5%
/// - `htt`:     THU_hll = +0.5%
/// - `hmm`:     THU_hll = +0.5%
/// - `hcc`:     alphaS = -1.9%, mC = +5.3%, THU_hqq = +0.5%
/// - `hgluglu`: alphaS = +3.0%, mt = -0.1%, THU_hgluglu = +3.2%
/// - `hgg`:     THU_hgg = +1.0%
/// - `hzg`:     THU_hzg = +5.0%
/// - `hww`:     THU_hvv = +0.5%
/// - `hzz`:     THU_hvv = +0.5%
/// - `hss`:     1.0 (unlisted in `WidthUncertainties_125GeV_YR4.txt`, matching `SMHiggsBuilder.py:300`)
fn setup_yr4_bru_nuisances(
    model: &mut Model,
    added_params: &mut Vec<String>,
) -> Result<HashMap<&'static str, String>, String> {
    let resolve_param = |model: &mut Model,
                         added_params: &mut Vec<String>,
                         canonical: &str,
                         alias: &str|
     -> Result<String, String> {
        let chosen = if model.names.iter().any(|n| n == canonical) {
            canonical
        } else if model.names.iter().any(|n| n == alias) {
            alias
        } else {
            canonical
        };
        let (_idx, added) = ensure_constrained_nuisance(model, chosen, 0.0, (-7.0, 7.0), 0.0, 1.0)?;
        if added {
            added_params.push(chosen.to_string());
        }
        Ok(chosen.to_string())
    };

    let p_as = resolve_param(
        model,
        added_params,
        "param_alphaS",
        "HiggsDecayWidth_alphaS",
    )?;
    let p_mb = resolve_param(model, added_params, "param_mB", "HiggsDecayWidth_mb")?;
    let p_mc = resolve_param(model, added_params, "param_mC", "HiggsDecayWidth_mc")?;
    let p_mt = resolve_param(model, added_params, "param_mt", "HiggsDecayWidth_mt")?;

    for &(thu_name, _) in YR4_BRU_THU_GROUPS {
        let (_idx, added) =
            ensure_constrained_nuisance(model, thu_name, 0.0, (-7.0, 7.0), 0.0, 1.0)?;
        if added {
            added_params.push(thu_name.to_string());
        }
    }

    let mut u = HashMap::new();
    u.insert(
        "hbb",
        format!("exp((-0.014)*{p_as} + (0.017)*{p_mb} + (0.005)*HiggsDecayWidthTHU_hqq)"),
    );
    u.insert("htt", "exp((0.005)*HiggsDecayWidthTHU_hll)".to_string());
    u.insert("hmm", "exp((0.005)*HiggsDecayWidthTHU_hll)".to_string());
    u.insert(
        "hcc",
        format!("exp((-0.019)*{p_as} + (0.053)*{p_mc} + (0.005)*HiggsDecayWidthTHU_hqq)"),
    );
    u.insert(
        "hgluglu",
        format!("exp((0.030)*{p_as} + (-0.001)*{p_mt} + (0.032)*HiggsDecayWidthTHU_hgluglu)"),
    );
    u.insert("hgg", "exp((0.010)*HiggsDecayWidthTHU_hgg)".to_string());
    u.insert("hzg", "exp((0.050)*HiggsDecayWidthTHU_hzg)".to_string());
    u.insert("hww", "exp((0.005)*HiggsDecayWidthTHU_hvv)".to_string());
    u.insert("hzz", "exp((0.005)*HiggsDecayWidthTHU_hvv)".to_string());
    u.insert("hss", "1.0".to_string());
    Ok(u)
}

/// Build AST helpers mapping `sm_br_<decay>` to raw YR4 Fritsch–Carlson cubic Hermite splines in `MH`.
fn build_mh_br_ast_helpers(mh_param_idx: usize) -> Result<HashMap<String, (Expr, usize)>, String> {
    let mut ast = HashMap::with_capacity(YR4_SM_BR_ORDER.len());
    for &(name, vals) in YR4_SM_BR_ORDER {
        let sp = MonotoneCubicSpline::new(&YR4_MASS_KNOTS, vals)?;
        ast.insert(format!("sm_br_{name}"), (sp.to_expr(0), mh_param_idx));
    }
    Ok(ast)
}

/// LHCHXSWG SM Higgs branching ratios and loop-scaling coefficients at a chosen `(mass, sqrts)`.
#[derive(Debug, Clone, Copy)]
struct SmHiggsParams {
    // SM branching ratios (raw YR4 spline values; normalized by sum_sm_br in kappa_H2)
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
    /// `data/lhc-hxswg/couplings/*.txt` across $m_H \in [120.00, 130.00]$ GeV and
    /// 7/8/13/14 TeV (plus linear interpolation for approximate 13.6 TeV) via Fritsch–Carlson
    /// monotone cubic Hermite splines (`PHYS-08`).
    ///
    /// Exact knot interpolation at `125.00` and `125.09` GeV guarantees bit-for-bit agreement with
    /// YR4 `BR4.txt` and all existing 125.00 / 125.09 GeV tests.
    fn for_mass_energy(mass: f64, energy: &str) -> Result<(Self, Vec<String>), String> {
        validate_yr4_mass(mass)?;
        let mut warnings = Vec::new();

        let eval_br = |vals: &[f64; 37]| -> Result<f64, String> {
            Ok(MonotoneCubicSpline::new(&YR4_MASS_KNOTS, vals)?.eval(mass))
        };
        let br_hbb = eval_br(&YR4_BR_HBB)?;
        let br_htt = eval_br(&YR4_BR_HTT)?;
        let br_hmm = eval_br(&YR4_BR_HMM)?;
        let br_hcc = eval_br(&YR4_BR_HCC)?;
        let br_hss = eval_br(&YR4_BR_HSS)?;
        let br_hgluglu = eval_br(&YR4_BR_HGLUGLU)?;
        let br_hgg = eval_br(&YR4_BR_HGG)?;
        let br_hzg = eval_br(&YR4_BR_HZG)?;
        let br_hww = eval_br(&YR4_BR_HWW)?;
        let br_hzz = eval_br(&YR4_BR_HZZ)?;

        let eval_rvbf = |vals: &[f64; 3]| -> Result<f64, String> {
            Ok(MonotoneCubicSpline::new(&YR4_THW_MASS_KNOTS, vals)?.eval(mass))
        };

        // Provenance for tHq / tHW: exact tables from Combine SMHiggsBuilder.py:245-265
        // (coefficients for kt^2, kW^2, kt*kW at m_H = 125 GeV).
        let (r_vbf, ggh, ggzh, thq, thw) = match energy {
            "7TeV" => (
                eval_rvbf(&YR4_RVBF_7TEV)?,
                [1.043, 0.002, -0.041, -0.005, 0.0006, 0.00002],
                [0.349, 0.0005, 2.256, 0.004, -1.595, -0.015],
                [3.099, 3.980, -6.078], // SMHiggsBuilder.py:246
                [2.306, 1.697, -3.003], // SMHiggsBuilder.py:261
            ),
            "8TeV" => (
                eval_rvbf(&YR4_RVBF_8TEV)?,
                [1.042, 0.002, -0.040, -0.005, 0.0005, 0.00002],
                [0.372, 0.0004, 2.302, 0.003, -1.663, -0.013],
                [2.984, 3.886, -5.870], // SMHiggsBuilder.py:247
                [2.426, 1.818, -3.244], // SMHiggsBuilder.py:262
            ),
            "13TeV" => (
                eval_rvbf(&YR4_RVBF_13TEV)?,
                [1.04, 0.002, -0.038, -0.005, 0.0004, 0.00002],
                [0.456, 0.0004, 2.455, 0.003, -1.902, -0.011],
                [2.633, 3.578, -5.211], // SMHiggsBuilder.py:248
                [2.909, 2.310, -4.220], // SMHiggsBuilder.py:263
            ),
            "14TeV" => (
                eval_rvbf(&YR4_RVBF_14TEV)?,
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
                let rv13 = eval_rvbf(&YR4_RVBF_13TEV)?;
                let rv14 = eval_rvbf(&YR4_RVBF_14TEV)?;
                (
                    mix(rv13, rv14),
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

        let mut hgluglu = [0.0; 3];
        for (slot, row) in hgluglu.iter_mut().zip(YR4_HGLUGLU_COEFFS.iter()) {
            *slot = MonotoneCubicSpline::new(&YR4_LOOP_MASS_KNOTS, row)?.eval(mass);
        }
        let mut hgg = [0.0; 10];
        for (slot, row) in hgg.iter_mut().zip(YR4_HGG_COEFFS.iter()) {
            *slot = MonotoneCubicSpline::new(&YR4_LOOP_MASS_KNOTS, row)?.eval(mass);
        }
        let mut hzg = [0.0; 10];
        for (slot, row) in hzg.iter_mut().zip(YR4_HZG_COEFFS.iter()) {
            *slot = MonotoneCubicSpline::new(&YR4_LOOP_MASS_KNOTS, row)?.eval(mass);
        }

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
                hgluglu,
                hgg,
                hzg,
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
fn parse_higgs_prod_dec(
    channel: &str,
    process: &str,
    default_energy: &str,
) -> Result<(String, Option<String>, String), String> {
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
/// couplings `(kW, kZ, kt, kb, ktau, kmu, kc, kg_eff, kgam_eff, kzgam_eff, br_inv, br_undet)`,
/// optional YR4 `BRU` partial-width uncertainty factors (`PHYS-05`), and optional floating-`MH`
/// symbolic `sm_br_*` spline placeholders (`PHYS-08`).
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
    bru: Option<&HashMap<&'static str, String>>,
    floating_mh: bool,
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
        let sum: f64 = c.iter().sum();
        format!(
            "(({:.15e})*({kt})^2 + ({:.15e})*({kb})^2 + ({:.15e})*({kt})*({kb})) / ({:.15e})",
            c[0], c[1], c[2], sum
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

    // YR4 partial-width uncertainty scalings (`PHYS-05`): `U_d = exp(sum w_{d,k} theta_k)` or `1.0`
    for &(dec, _) in YR4_SM_BR_ORDER {
        let u_expr = bru
            .and_then(|m| m.get(dec))
            .cloned()
            .unwrap_or_else(|| "1.0".to_string());
        h.insert(format!("bru_{dec}"), u_expr);
    }

    // Total width closure kappa_H^2
    let (br_sum_sym, num) = if floating_mh {
        (
            "(sm_br_hbb + sm_br_htt + sm_br_hmm + sm_br_hcc + sm_br_hss \
              + sm_br_hgluglu + sm_br_hgg + sm_br_hzg + sm_br_hww + sm_br_hzz)"
                .to_string(),
            "sm_br_hbb*pw_hbb*bru_hbb + sm_br_htt*pw_htt*bru_htt + sm_br_hmm*pw_hmm*bru_hmm \
             + sm_br_hcc*pw_hcc*bru_hcc + sm_br_hss*pw_hss*bru_hss \
             + sm_br_hgluglu*pw_hgluglu*bru_hgluglu + sm_br_hgg*pw_hgg*bru_hgg \
             + sm_br_hzg*pw_hzg*bru_hzg + sm_br_hww*pw_hww*bru_hww + sm_br_hzz*pw_hzz*bru_hzz"
                .to_string(),
        )
    } else {
        let br_sum = tbl.sum_sm_br();
        let num = format!(
            "({:.15e})*pw_hbb*bru_hbb + ({:.15e})*pw_htt*bru_htt + ({:.15e})*pw_hmm*bru_hmm \
             + ({:.15e})*pw_hcc*bru_hcc + ({:.15e})*pw_hss*bru_hss \
             + ({:.15e})*pw_hgluglu*bru_hgluglu + ({:.15e})*pw_hgg*bru_hgg \
             + ({:.15e})*pw_hzg*bru_hzg + ({:.15e})*pw_hww*bru_hww + ({:.15e})*pw_hzz*bru_hzz",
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
        (format!("({br_sum:.15e})"), num)
    };
    // Guard BSM denominator `1 - BRinv - BRundet > 0` so unphysical points inside the POI box
    // evaluate as non-finite (NLL = +inf) instead of yielding 0 or negative partial/total widths
    // (`PHYS-18`), while preserving Combine's exact `BRundet` POI parameterization.
    let denom_expr = match (br_inv, br_undet) {
        (Some(bi), Some(bu)) => {
            let f = format!("1.0 - ({bi}) - ({bu})");
            format!("(({f}) > 0.0 ? ({br_sum_sym} * ({f})) : (0.0 / 0.0))")
        }
        (Some(bi), None) => {
            let f = format!("1.0 - ({bi})");
            format!("(({f}) > 0.0 ? ({br_sum_sym} * ({f})) : (0.0 / 0.0))")
        }
        (None, Some(bu)) => {
            let f = format!("1.0 - ({bu})");
            format!("(({f}) > 0.0 ? ({br_sum_sym} * ({f})) : (0.0 / 0.0))")
        }
        (None, None) => br_sum_sym,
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
    ast_helpers: &HashMap<String, (Expr, usize)>,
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
            model.structure_mut().cell_yield_scale[i] = YieldScale::One;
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
            format!("xs_{prod} * pw_{decay} * bru_{decay} / kappa_H2")
        };
        let (expr, args) = compile_named_expr_with_ast(&formula, helpers, ast_helpers, model)?;
        let (scale, _) = expr_to_yield_scale(
            model,
            format!("{prefix}_{prod}_{decay}_{energy}"),
            expr,
            args,
        )?;
        model.structure_mut().cell_yield_scale[i] = scale;
        if verbose {
            notes.push(format!(
                "{ch}/{proc_name} ({prod}, {decay}, {energy}) -> {formula}"
            ));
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
    let mut bru_opt: Option<bool> = None;
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if let Some(res) = parse_bru_option(po) {
            bru_opt = Some(res.map_err(|e| format!("cVcF: {e}"))?);
        } else if po == "doBSM=1" || po == "addInvisible=1" || po == "floatbrinv=1" {
            add_inv = true;
        } else if po == "doBSM=0" || po == "addInvisible=0" || po == "floatbrinv=0" {
            add_inv = false;
        } else if let Some(v) = po.strip_prefix("mass=") {
            mass = parse_f64_or_inf(v)?;
        } else if let Some(v) = po.strip_prefix("energy=") {
            energy = v.to_string();
        } else if let Some(v) = po
            .strip_prefix("kVRange=")
            .or_else(|| po.strip_prefix("cVRange="))
        {
            kv_range = parse_range_pair(v)?;
        } else if let Some(v) = po
            .strip_prefix("kFRange=")
            .or_else(|| po.strip_prefix("cFRange="))
        {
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

    let do_bru = match bru_opt {
        Some(v) => v,
        None => {
            if model_has_bru_nuisances(model) {
                true
            } else {
                notes.push(
                    "WARNING: cVcF: partial-width theoretical uncertainty nuisances (Combine default BRU=1) \
                     are not enabled because the card declares no BRU nuisances; running with BRU=0 \
                     (pass BRU=1 to create/enable YR4 BRU nuisances or BRU=0 to silence)"
                        .into(),
                );
                false
            }
        }
    };

    let bru_map = if do_bru {
        Some(setup_yr4_bru_nuisances(model, &mut added_params)?)
    } else {
        None
    };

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
        let (mh_idx, am) =
            ensure_parameter(model, "MH", mass.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        pois.push(mh_idx);
        Some((mh_idx, lo, hi))
    } else {
        None
    };

    let ast_helpers = if let Some((mh_idx, _, _)) = mh_poi {
        build_mh_br_ast_helpers(mh_idx)?
    } else {
        HashMap::new()
    };
    let floating_mh = mh_poi.is_some();

    bind_higgs_cells(
        model,
        mass,
        &energy,
        &|tbl| {
            build_kappa_helpers(
                tbl,
                "kappa_V",
                "kappa_V",
                "kappa_F",
                "kappa_F",
                "kappa_F",
                "kappa_F",
                "kappa_F",
                None,
                None,
                None,
                br_inv_var,
                None,
                bru_map.as_ref(),
                floating_mh,
            )
        },
        &ast_helpers,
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
    // Match Combine's `LHCHCGModels.py:51` (`self.promote_hmm = True`) when the card contains
    // an H->mumu signal process (auto-detected via exact decay parsing, matching `L1`), while
    // avoiding an unconstrained flat `kappa_mu` direction on cards with no H->mumu signal.
    let mut do_hmm_opt: Option<bool> = None;
    let mut do_hzg = false;
    let mut add_kc = false;
    let mut mass = default_mass.unwrap_or(125.0);
    let mut energy = "13TeV".to_string();
    let mut mh_range: Option<(f64, f64)> = None;
    let mut bru_opt: Option<bool> = None;
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if let Some(res) = parse_bru_option(po) {
            bru_opt = Some(res.map_err(|e| format!("c5/c7: {e}"))?);
        } else if po == "dohmm" {
            do_hmm_opt = Some(true);
        } else if let Some(v) = po.strip_prefix("dohmm=") {
            do_hmm_opt = Some(parse_bool_val(po, v).map_err(|e| format!("c5/c7: {e}"))?);
        } else if po == "dohzg" {
            do_hzg = true;
        } else if let Some(v) = po.strip_prefix("dohzg=") {
            do_hzg = parse_bool_val(po, v).map_err(|e| format!("c5/c7: {e}"))?;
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

    let do_bru = match bru_opt {
        Some(v) => v,
        None => {
            if model_has_bru_nuisances(model) {
                true
            } else {
                notes.push(
                    "WARNING: kappa model: partial-width theoretical uncertainty nuisances (Combine default BRU=1) \
                     are not enabled because the card declares no BRU nuisances; running with BRU=0 \
                     (pass BRU=1 to create/enable YR4 BRU nuisances or BRU=0 to silence)"
                        .into(),
                );
                false
            }
        }
    };

    let bru_map = if do_bru {
        Some(setup_yr4_bru_nuisances(model, &mut added_params)?)
    } else {
        None
    };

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

    let has_hmm_signal = detect_signal_decays(model)?.iter().any(|d| d == "hmm");
    let do_hmm = do_hmm_opt.unwrap_or(has_hmm_signal);

    let kmu_sym = if do_hmm {
        let (_idx, added) = ensure_parameter(model, "kappa_mu", 1.0, (0.0, 5.0), false, true)?;
        if added {
            added_params.push("kappa_mu".into());
        }
        // Match Combine's `LHCHCGModels.py:455,467-481`: `kappa_mu` floats in [0, 5] as a
        // nuisance parameter and is not forced into the POI set.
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
        let (mh_idx, am) =
            ensure_parameter(model, "MH", 125.0_f64.clamp(lo, hi), (lo, hi), false, true)?;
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

    let ast_helpers = if let Some((mh_idx, _, _)) = mh_poi {
        build_mh_br_ast_helpers(mh_idx)?
    } else {
        HashMap::new()
    };
    let floating_mh = mh_poi.is_some();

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
                bru_map.as_ref(),
                floating_mh,
            )
        },
        &ast_helpers,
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
        let (idx, added) = ensure_parameter(
            model,
            &pname,
            1.0_f64.clamp(bounds.0, bounds.1),
            bounds,
            false,
            true,
        )?;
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
        let (mh_idx, am) =
            ensure_parameter(model, "MH", 125.0_f64.clamp(lo, hi), (lo, hi), false, true)?;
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
        } else if let Some(v) = po
            .strip_prefix("RVRange=")
            .or_else(|| po.strip_prefix("rVRange="))
        {
            rv_range = parse_range_pair(v)?;
        } else if let Some(v) = po
            .strip_prefix("RFRange=")
            .or_else(|| po.strip_prefix("rFRange="))
        {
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
        let (mh_idx, am) =
            ensure_parameter(model, "MH", 125.0_f64.clamp(lo, hi), (lo, hi), false, true)?;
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
        } else if let Some(v) = po
            .strip_prefix("RwzRange=")
            .or_else(|| po.strip_prefix("rWZRange="))
        {
            rwz_range = parse_range_pair(v)?;
        } else if let Some(v) = po
            .strip_prefix("RhzzRange=")
            .or_else(|| po.strip_prefix("rZRange="))
        {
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
        let (mh_idx, am) =
            ensure_parameter(model, "MH", 125.0_f64.clamp(lo, hi), (lo, hi), false, true)?;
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
            let a = ap.get(ps).copied().unwrap_or(0.0) + ad.get(ps).copied().unwrap_or(0.0)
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
        EftPoiSpec {
            name: "cHG".into(),
            initial: 0.0,
            bounds: (-5.0, 5.0),
            exponent: 2,
        },
        EftPoiSpec {
            name: "cHW".into(),
            initial: 0.0,
            bounds: (-5.0, 5.0),
            exponent: 1,
        },
        EftPoiSpec {
            name: "cHB".into(),
            initial: 0.0,
            bounds: (-5.0, 5.0),
            exponent: 1,
        },
        EftPoiSpec {
            name: "cHbox".into(),
            initial: 0.0,
            bounds: (-10.0, 10.0),
            exponent: 0,
        },
        EftPoiSpec {
            name: "cuH".into(),
            initial: 0.0,
            bounds: (-10.0, 10.0),
            exponent: 0,
        },
        EftPoiSpec {
            name: "cdH".into(),
            initial: 0.0,
            bounds: (-10.0, 10.0),
            exponent: 0,
        },
    ];
    let mut production = HashMap::new();
    production.insert(
        "ggH".into(),
        EftPoly {
            linear: vec![
                ("cHG".into(), 19.6),
                ("cHbox".into(), 0.12),
                ("cuH".into(), -0.125),
            ],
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
            linear: vec![
                ("cHW".into(), 1.85),
                ("cHB".into(), 0.42),
                ("cHbox".into(), 0.12),
            ],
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
            linear: vec![
                ("cHW".into(), 2.20),
                ("cHB".into(), 0.85),
                ("cHbox".into(), 0.12),
            ],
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
            linear: vec![
                ("cHW".into(), 2.60),
                ("cHB".into(), 0.35),
                ("cHbox".into(), 0.12),
            ],
            quadratic: vec![("cHW".into(), "cHW".into(), 1.75)],
        },
    );
    production.insert(
        "ttH".into(),
        EftPoly {
            linear: vec![
                ("cuH".into(), -0.122),
                ("cHG".into(), 1.40),
                ("cHbox".into(), 0.12),
            ],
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
            linear: vec![
                ("cHW".into(), -2.10),
                ("cHB".into(), -7.05),
                ("cHbox".into(), 0.12),
            ],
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
            linear: vec![
                ("cHW".into(), -0.45),
                ("cHB".into(), -0.18),
                ("cHbox".into(), 0.12),
            ],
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
            linear: vec![
                ("cHG".into(), 19.6),
                ("cuH".into(), -0.125),
                ("cHbox".into(), 0.12),
            ],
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
                    linear: vec![
                        ("cHG".into(), 19.6),
                        ("cuH".into(), -0.125),
                        ("cHbox".into(), 0.12),
                    ],
                    quadratic: vec![("cHG".into(), "cHG".into(), 96.0)],
                },
            });
            bins.push(EftBinEntry {
                pattern: ".*/ggH_1J.*".into(),
                poly: EftPoly {
                    linear: vec![
                        ("cHG".into(), 19.8),
                        ("cuH".into(), -0.122),
                        ("cHbox".into(), 0.12),
                    ],
                    quadratic: vec![("cHG".into(), "cHG".into(), 98.0)],
                },
            });
            bins.push(EftBinEntry {
                pattern: ".*/ggH_GE2J.*".into(),
                poly: EftPoly {
                    linear: vec![
                        ("cHG".into(), 20.4),
                        ("cuH".into(), -0.118),
                        ("cHbox".into(), 0.12),
                    ],
                    quadratic: vec![("cHG".into(), "cHG".into(), 104.0)],
                },
            });
            bins.push(EftBinEntry {
                pattern: ".*/ggH_PTH_GT200.*".into(),
                poly: EftPoly {
                    linear: vec![
                        ("cHG".into(), 24.5),
                        ("cuH".into(), -0.105),
                        ("cHbox".into(), 0.12),
                    ],
                    quadratic: vec![("cHG".into(), "cHG".into(), 150.0)],
                },
            });
            bins.push(EftBinEntry {
                pattern: ".*/qqH_GE2J.*".into(),
                poly: EftPoly {
                    linear: vec![
                        ("cHW".into(), 2.30),
                        ("cHB".into(), 0.55),
                        ("cHbox".into(), 0.12),
                    ],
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
                let triple = entry.as_array().ok_or_else(|| {
                    "STXS/EFT: quadratic array items must be [p1, p2, coeff]".to_string()
                })?;
                if triple.len() != 3 {
                    return Err(
                        "STXS/EFT: quadratic entry must have 3 elements [p1, p2, coeff]".into(),
                    );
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
    let obj = root.as_object().ok_or_else(|| {
        "STXS/EFT parameterization must be a JSON object / TOML table".to_string()
    })?;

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
    if let Some(arr) = obj
        .get("bin")
        .or_else(|| obj.get("bins"))
        .and_then(Value::as_array)
    {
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
    let mut do_bru = false;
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
            if Path::new(v).exists() || v.ends_with(".json") || v.ends_with(".toml") {
                param_file = Some(v.to_string());
            } else {
                preset_name = Some(v.to_string());
            }
        } else if let Some(v) = po.strip_prefix("preset=") {
            preset_name = Some(v.to_string());
        } else if let Some(v) = po
            .strip_prefix("pois=")
            .or_else(|| po.strip_prefix("POIs="))
        {
            active_pois_filter = Some(
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect(),
            );
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else if let Some(res) = parse_bru_option(po) {
            do_bru = res.map_err(|e| format!("STXS/EFT: {e}"))?;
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
        let (idx, added) =
            ensure_parameter(model, &p.name, p.initial, p.bounds, !is_selected, true)?;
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

    let mut helpers: HashMap<String, String> = HashMap::new();
    let bru_map = if do_bru {
        let u = setup_yr4_bru_nuisances(model, &mut added_params)?;
        let (tbl, _) = SmHiggsParams::for_mass_energy(125.09, "13TeV")?;
        let br_sum = tbl.sum_sm_br();
        for &(dec, _) in YR4_SM_BR_ORDER {
            let expr_s = u.get(dec).cloned().unwrap_or_else(|| "1.0".to_string());
            helpers.insert(format!("bru_{dec}"), expr_s);
        }
        let g_bru = format!(
            "(({:.15e})*bru_hbb + ({:.15e})*bru_htt + ({:.15e})*bru_hmm + ({:.15e})*bru_hcc \
              + ({:.15e})*bru_hss + ({:.15e})*bru_hgluglu + ({:.15e})*bru_hgg \
              + ({:.15e})*bru_hzg + ({:.15e})*bru_hww + ({:.15e})*bru_hzz) / ({:.15e})",
            tbl.br_hbb,
            tbl.br_htt,
            tbl.br_hmm,
            tbl.br_hcc,
            tbl.br_hss,
            tbl.br_hgluglu,
            tbl.br_hgg,
            tbl.br_hzg,
            tbl.br_hww,
            tbl.br_hzz,
            br_sum
        );
        helpers.insert("bru_Gtot".into(), g_bru);
        Some(u)
    } else {
        None
    };
    let has_decay_model = !param.decay.is_empty() || param.total_width.is_some();
    let tot_poly = param.total_width.clone().unwrap_or_default();

    let n_cells = model.cells.len();
    for i in 0..n_cells {
        if !model.is_signal[i] {
            model.structure_mut().cell_yield_scale[i] = YieldScale::One;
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
                let base_f = if expand_equations {
                    let expanded = EftPoly::taylor_expand(
                        p_poly,
                        &d_poly,
                        &tot_poly,
                        &all_poi_names,
                        include_quad,
                    );
                    expanded.to_formula(&scale_of, include_quad)?
                } else {
                    let sp = p_poly.to_formula(&scale_of, include_quad)?;
                    let sd = d_poly.to_formula(&scale_of, include_quad)?;
                    let st = tot_poly.to_formula(&scale_of, include_quad)?;
                    // Guard total-width denominator S_tot > 0 so crossing a linear/quadratic EFT
                    // pole evaluates as non-finite (NLL = +inf) instead of flipping yield signs (`PHYS-18`).
                    format!("(({st}) > 0.0 ? (({sp}) * ({sd}) / ({st})) : (0.0 / 0.0))")
                };
                if bru_map.is_some() && YR4_SM_BR_ORDER.iter().any(|&(d, _)| d == dec) {
                    Some(format!("({base_f}) * (bru_{dec} / bru_Gtot)"))
                } else {
                    Some(base_f)
                }
            } else {
                Some(p_poly.to_formula(&scale_of, include_quad)?)
            }
        } else {
            None
        };

        if let Some(formula) = matched_formula {
            let (expr, args) = compile_named_expr(&formula, &helpers, model)?;
            let (scale, _) =
                expr_to_yield_scale(model, format!("eft_{ch}_{proc_name}"), expr, args)?;
            model.structure_mut().cell_yield_scale[i] = scale;
            if verbose {
                notes.push(format!("STXS/EFT: {key} -> {formula}"));
            }
        } else {
            model.structure_mut().cell_yield_scale[i] = YieldScale::One;
            if verbose {
                notes.push(format!("STXS/EFT: {key} unmatched -> 1"));
            }
        }
    }

    if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) =
            ensure_parameter(model, "MH", 125.0_f64.clamp(lo, hi), (lo, hi), false, true)?;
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
            thdm_type = v.parse::<u8>().map_err(|_| {
                format!("twoHiggs: invalid thdmtype '{v}' (expected 1, 2, 3, or 4)")
            })?;
            if !(1..=4).contains(&thdm_type) {
                return Err(format!(
                    "twoHiggs: thdmtype must be 1, 2, 3, or 4, got {thdm_type}"
                ));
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
        let (mh_idx, am) =
            ensure_parameter(model, "MH", 125.0_f64.clamp(lo, hi), (lo, hi), false, true)?;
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

    let ast_helpers = if let Some((mh_idx, _, _)) = mh_poi {
        build_mh_br_ast_helpers(mh_idx)?
    } else {
        HashMap::new()
    };
    let floating_mh = mh_poi.is_some();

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
                None,
                floating_mh,
            );
            h.insert("kV_2hdm".into(), sinbma.into());
            h.insert("ku_2hdm".into(), ku_expr.clone());
            h.insert("kd_2hdm".into(), kd_expr.clone());
            h.insert("kl_2hdm".into(), kl_expr.clone());
            h
        },
        &ast_helpers,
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

    let mut sm_range = if combine_twohiggs_names {
        (0.0, 4.0)
    } else {
        (0.0, 10.0)
    };
    let mut bsm_range = if combine_twohiggs_names {
        (0.0, 4.0)
    } else {
        (0.0, 10.0)
    };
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
        } else if let Some(v) = po
            .strip_prefix("muSMRange=")
            .or_else(|| po.strip_prefix("rSMRange="))
        {
            sm_range = parse_range_pair(v)?;
        } else if let Some(v) = po
            .strip_prefix("muBSMRange=")
            .or_else(|| po.strip_prefix("rRange="))
        {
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
            return Err(format!(
                "singletMixing: option '{po}' is not yet implemented"
            ));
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

// ===========================================================================
// 8. Wave 4 Combine Parity Models (`PHYS-27`, `PHYS-05`, `PHYS-08`)
// ===========================================================================

/// Helper: check whether a canonical Higgs production mode is fermion-associated (`F`) or
/// vector-boson-associated (`V`), matching Combine `PhysicsModel.py`.
fn is_fermion_prod(prod: &str) -> Result<bool, String> {
    match prod {
        "ggH" | "ttH" | "bbH" | "tHq" | "tHW" => Ok(true),
        "qqH" | "WH" | "WPlusH" | "WMinusH" | "ZH" | "VH" | "ggZH" => Ok(false),
        other => Err(format!("unknown Higgs production mode '{other}'")),
    }
}

/// Helper: collect distinct canonical decay modes present among signal cells in canonical order.
fn detect_signal_decays(model: &Model) -> Result<Vec<String>, String> {
    let mut found: Vec<String> = Vec::new();
    for i in 0..model.cells.len() {
        if !model.is_signal[i] {
            continue;
        }
        let ch = &model.channel_of[model.cell_bin[i]];
        let proc_name = &model.cells[i].1;
        let (_, decay_opt, _) = parse_higgs_prod_dec(ch, proc_name, "13TeV")?;
        if let Some(d) = decay_opt {
            if !found.contains(&d) {
                found.push(d);
            }
        }
    }
    // Order canonically (SM_HIGG_DECAYS first, then remaining KNOWN_DECAYS)
    let canonical = [
        "hbb", "htt", "hgg", "hww", "hzz", "hmm", "hzg", "hcc", "hgluglu", "hss", "hinv",
    ];
    let mut ordered = Vec::with_capacity(found.len());
    for &c in &canonical {
        if found.iter().any(|d| d == c) {
            ordered.push(c.to_string());
        }
    }
    for d in found {
        if !ordered.contains(&d) {
            ordered.push(d);
        }
    }
    Ok(ordered)
}

/// Helper: parse boolean option flag (`1/true/yes` vs `0/false/no`).
fn parse_bool_val(po: &str, val: &str) -> Result<bool, String> {
    match val {
        "1" | "true" | "True" | "yes" | "Yes" => Ok(true),
        "0" | "false" | "False" | "no" | "No" => Ok(false),
        _ => Err(format!(
            "invalid boolean option '{po}' (expected 0|1|true|false|yes|no)"
        )),
    }
}

// --- 8a. `LHCHCGModels:L1` (`lambda7` / `Lambdas`) ---

fn apply_lambdas_l1(
    model: &mut Model,
    options: &[String],
    default_mass: Option<f64>,
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut mass = default_mass.unwrap_or(125.09);
    let mut energy = "13TeV".to_string();
    let mut mh_range: Option<(f64, f64)> = None;
    let mut bru_opt: Option<bool> = None;
    let mut do_hmm_opt: Option<bool> = None;
    let mut do_hzg = false;
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if let Some(res) = parse_bru_option(po) {
            bru_opt = Some(res.map_err(|e| format!("L1: {e}"))?);
        } else if po == "dohmm" {
            do_hmm_opt = Some(true);
        } else if let Some(v) = po.strip_prefix("dohmm=") {
            do_hmm_opt = Some(parse_bool_val(po, v).map_err(|e| format!("L1: {e}"))?);
        } else if po == "dohzg" {
            do_hzg = true;
        } else if let Some(v) = po.strip_prefix("dohzg=") {
            do_hzg = parse_bool_val(po, v).map_err(|e| format!("L1: {e}"))?;
        } else if let Some(v) = po.strip_prefix("mass=") {
            mass = parse_f64_or_inf(v)?;
        } else if let Some(v) = po.strip_prefix("energy=") {
            energy = v.to_string();
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else {
            return Err(format!("L1: unknown physics option '{po}'"));
        }
    }

    let do_bru = match bru_opt {
        Some(v) => v,
        None => {
            if model_has_bru_nuisances(model) {
                true
            } else {
                notes.push(
                    "WARNING: L1: partial-width theoretical uncertainty nuisances (Combine default BRU=1) \
                     are not enabled because the card declares no BRU nuisances; running with BRU=0 \
                     (pass BRU=1 to create/enable YR4 BRU nuisances or BRU=0 to silence)"
                        .into(),
                );
                false
            }
        }
    };
    let bru_map = if do_bru {
        Some(setup_yr4_bru_nuisances(model, &mut added_params)?)
    } else {
        None
    };

    let has_hmm_signal = detect_signal_decays(model)?.iter().any(|d| d == "hmm");
    let do_hmm = do_hmm_opt.unwrap_or(has_hmm_signal);

    // Exact Combine `LHCHCGModels.py:626-633` variable bounds
    let core = [
        ("lambda_WZ", (0.0, 2.0)),
        ("lambda_Zg", (0.0, 4.0)),
        ("lambda_bZ", (0.0, 4.0)),
        ("lambda_gamZ", (0.0, 2.0)),
        ("lambda_tauZ", (0.0, 4.0)),
    ];
    let mut pois = Vec::new();
    for (name, bounds) in core {
        let (idx, added) = ensure_parameter(model, name, 1.0, bounds, false, true)?;
        if added {
            added_params.push(name.into());
        }
        pois.push(idx);
    }
    if do_hmm {
        let (idx, added) = ensure_parameter(model, "lambda_muZ", 1.0, (0.0, 4.0), false, true)?;
        if added {
            added_params.push("lambda_muZ".into());
        }
        pois.push(idx);
    }
    for (name, bounds) in [("lambda_tg", (0.0, 4.0)), ("kappa_gZ", (0.0, 3.0))] {
        let (idx, added) = ensure_parameter(model, name, 1.0, bounds, false, true)?;
        if added {
            added_params.push(name.into());
        }
        pois.push(idx);
    }
    let mh_poi = if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) =
            ensure_parameter(model, "MH", mass.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        pois.push(mh_idx);
        Some((mh_idx, lo, hi))
    } else {
        None
    };

    // Validate default (mass, energy) eagerly
    let (_, default_warns) = SmHiggsParams::for_mass_energy(mass, &energy)?;
    for w in default_warns {
        if !notes.contains(&w) {
            notes.push(w);
        }
    }

    let build_l1_helpers = |tbl: &SmHiggsParams| -> HashMap<String, String> {
        let mut h = HashMap::new();
        h.insert("lambda_tZ".into(), "(lambda_tg / lambda_Zg)".into());
        h.insert("lambda_gZ".into(), "(1.0 / lambda_Zg)".into());

        // Production scaling factors relative to kappa_gZ^2 (`LHCHCGModels.py:665-679`)
        let vbf_den = 1.0 + tbl.r_vbf;
        h.insert(
            "pw_xs_qqH".into(),
            format!(
                "((lambda_WZ^2 + ({:.15e})) / ({:.15e})) * lambda_Zg^2",
                tbl.r_vbf, vbf_den
            ),
        );
        let vh_den = 1.0 + tbl.r_vh;
        h.insert(
            "pw_xs_VH".into(),
            format!(
                "((lambda_WZ^2 + ({:.15e})) / ({:.15e})) * lambda_Zg^2",
                tbl.r_vh, vh_den
            ),
        );
        h.insert("pw_xs_WH".into(), "(lambda_Zg^2 * lambda_WZ^2)".into());
        h.insert("pw_xs_ZH".into(), "(lambda_Zg^2)".into());
        h.insert("pw_xs_ttH".into(), "(lambda_tg^2)".into());
        h.insert("pw_xs_bbH".into(), "(lambda_Zg^2 * lambda_bZ^2)".into());
        h.insert("pw_xs_ggH".into(), "1.0".into());

        let c_thq = tbl.thq;
        let sum_thq: f64 = c_thq.iter().sum();
        h.insert(
            "pw_xs_tHq".into(),
            format!(
                "(({:.15e})*(lambda_tZ)^2 + ({:.15e})*(lambda_WZ)^2 + ({:.15e})*(lambda_tZ)*(lambda_WZ)) / ({:.15e}) * lambda_Zg^2",
                c_thq[0], c_thq[1], c_thq[2], sum_thq
            ),
        );
        let c_thw = tbl.thw;
        let sum_thw: f64 = c_thw.iter().sum();
        h.insert(
            "pw_xs_tHW".into(),
            format!(
                "(({:.15e})*(lambda_tZ)^2 + ({:.15e})*(lambda_WZ)^2 + ({:.15e})*(lambda_tZ)*(lambda_WZ)) / ({:.15e}) * lambda_Zg^2",
                c_thw[0], c_thw[1], c_thw[2], sum_thw
            ),
        );
        let c_ggzh = tbl.ggzh;
        let sum_ggzh: f64 = c_ggzh.iter().sum();
        h.insert(
            "pw_xs_ggZH".into(),
            format!(
                "(({:.15e})*(lambda_tZ)^2 + ({:.15e})*(lambda_bZ)^2 + ({:.15e}) \
                  + ({:.15e})*(lambda_tZ)*(lambda_bZ) + ({:.15e})*(lambda_tZ) + ({:.15e})*(lambda_bZ)) / ({:.15e}) * lambda_Zg^2",
                c_ggzh[0], c_ggzh[1], c_ggzh[2], c_ggzh[3], c_ggzh[4], c_ggzh[5], sum_ggzh
            ),
        );

        // Decay scaling factors dscale^2 (`LHCHCGModels.py:680-694`)
        h.insert("dec2_hzz".into(), "1.0".into());
        h.insert("dec2_hww".into(), "(lambda_WZ^2)".into());
        h.insert("dec2_hgg".into(), "(lambda_gamZ^2)".into());
        h.insert("dec2_hbb".into(), "(lambda_bZ^2)".into());
        h.insert("dec2_hss".into(), "(lambda_bZ^2)".into());
        h.insert("dec2_htt".into(), "(lambda_tauZ^2)".into());
        h.insert(
            "dec2_hmm".into(),
            if do_hmm {
                "(lambda_muZ^2)".into()
            } else {
                "(lambda_tauZ^2)".into()
            },
        );
        h.insert("dec2_hcc".into(), "(lambda_tZ^2)".into());
        h.insert("dec2_hgluglu".into(), "(lambda_gZ^2)".into());
        if do_hzg {
            let c = tbl.hzg;
            let sum: f64 = c.iter().sum();
            h.insert(
                "dec2_hzg".into(),
                format!(
                    "(({:.15e})*(lambda_tZ)^2 + ({:.15e})*(lambda_bZ)^2 + ({:.15e})*(lambda_WZ)^2 \
                      + ({:.15e})*(lambda_tZ)*(lambda_bZ) + ({:.15e})*(lambda_tZ)*(lambda_WZ) + ({:.15e})*(lambda_bZ)*(lambda_WZ) \
                      + ({:.15e})*(lambda_tauZ)^2 + ({:.15e})*(lambda_tZ)*(lambda_tauZ) + ({:.15e})*(lambda_bZ)*(lambda_tauZ) \
                      + ({:.15e})*(lambda_WZ)*(lambda_tauZ)) / ({:.15e})",
                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], sum
                ),
            );
        } else {
            h.insert("dec2_hzg".into(), "(lambda_gamZ^2)".into());
        }

        for &(dec, _) in YR4_SM_BR_ORDER {
            let u_expr = bru_map
                .as_ref()
                .and_then(|m| m.get(dec))
                .cloned()
                .unwrap_or_else(|| "1.0".to_string());
            h.insert(format!("bru_{dec}"), u_expr);
        }
        h
    };

    let mut cache: HashMap<String, HashMap<String, String>> = HashMap::new();
    let n_cells = model.cells.len();
    for i in 0..n_cells {
        if !model.is_signal[i] {
            model.structure_mut().cell_yield_scale[i] = YieldScale::One;
            continue;
        }
        let ch = model.channel_of[model.cell_bin[i]].clone();
        let proc_name = model.cells[i].1.clone();
        let (prod, decay_opt, cell_energy) = parse_higgs_prod_dec(&ch, &proc_name, &energy)?;
        let decay = decay_opt.ok_or_else(|| {
            format!("L1: could not determine Higgs decay mode for signal {ch}/{proc_name}")
        })?;
        if !cache.contains_key(&cell_energy) {
            let (tbl, warns) = SmHiggsParams::for_mass_energy(mass, &cell_energy)?;
            for w in warns {
                if !notes.contains(&w) {
                    notes.push(w);
                }
            }
            cache.insert(cell_energy.clone(), build_l1_helpers(&tbl));
        }
        let helpers = &cache[&cell_energy];
        let formula = if decay == "hinv" {
            "0.0".to_string()
        } else if do_bru {
            if decay == "hzz" {
                format!("kappa_gZ^2 * pw_xs_{prod} * dec2_hzz * bru_hzz")
            } else {
                format!("kappa_gZ^2 * pw_xs_{prod} * dec2_{decay} * (bru_{decay} / bru_hzz)")
            }
        } else {
            format!("kappa_gZ^2 * pw_xs_{prod} * dec2_{decay}")
        };
        let (expr, args) = compile_named_expr(&formula, helpers, model)?;
        let (scale, _) = expr_to_yield_scale(
            model,
            format!("L1_{prod}_{decay}_{cell_energy}"),
            expr,
            args,
        )?;
        model.structure_mut().cell_yield_scale[i] = scale;
        if verbose {
            notes.push(format!(
                "{ch}/{proc_name} ({prod}, {decay}, {cell_energy}) -> {formula}"
            ));
        }
    }

    if let Some((mh_idx, lo, hi)) = mh_poi {
        warn_if_dead_mh(model, mh_idx, "L1", lo, hi, &mut notes);
    }

    model.redefine_pois(pois)?;
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "L1".into(),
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

// --- 8b. `PhysicsModel:floatingHiggsMass` ---

fn apply_floating_higgs_mass(
    model: &mut Model,
    options: &[String],
    default_mass: Option<f64>,
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut mh_range_opt: Option<(f64, f64)> = None;
    let mut r_mode = "poi".to_string();
    let mut r_range = (0.0, 10.0);
    let mut scale_xs = false;
    let mut scale_br = false;
    let mut ref_mass = default_mass.unwrap_or(125.09);
    let mut energy = "13TeV".to_string();
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range_opt = Some(parse_range_pair(v)?);
        } else if let Some(v) = po.strip_prefix("signalStrengthMode=") {
            r_mode = v.trim().to_string();
        } else if let Some(v) = po.strip_prefix("rRange=") {
            r_range = parse_range_pair(v)?;
        } else if po == "scaleXSBR" || po == "massScaling" || po == "doXSBR" {
            scale_xs = true;
            scale_br = true;
        } else if let Some(v) = po
            .strip_prefix("scaleXSBR=")
            .or_else(|| po.strip_prefix("massScaling="))
            .or_else(|| po.strip_prefix("doXSBR="))
        {
            let flag = parse_bool_val(po, v)?;
            scale_xs = flag;
            scale_br = flag;
        } else if let Some(v) = po.strip_prefix("scaleXS=") {
            scale_xs = parse_bool_val(po, v)?;
        } else if let Some(v) = po.strip_prefix("scaleBR=") {
            scale_br = parse_bool_val(po, v)?;
        } else if let Some(v) = po.strip_prefix("mass=") {
            ref_mass = parse_f64_or_inf(v)?;
        } else if let Some(v) = po.strip_prefix("energy=") {
            energy = v.to_string();
        } else {
            return Err(format!("floatingHiggsMass: unknown physics option '{po}'"));
        }
    }

    let do_mass_scaling = scale_xs || scale_br;
    let mh_range = mh_range_opt.unwrap_or(if do_mass_scaling {
        (120.0, 130.0)
    } else {
        (115.0, 135.0)
    });

    if do_mass_scaling {
        validate_yr4_mass(ref_mass)?;
        validate_yr4_mass(mh_range.0)?;
        validate_yr4_mass(mh_range.1)?;
    }

    let mut pois = Vec::new();
    let r_idx = if let Some(fixed_str) = r_mode.strip_prefix("fixed,") {
        let val = parse_f64_or_inf(fixed_str)?;
        let (idx, added) = ensure_parameter(model, "r", val, (val, val), true, true)?;
        if added {
            added_params.push("r".into());
        }
        idx
    } else if r_mode == "poi" {
        let init = 1.0_f64.clamp(r_range.0, r_range.1);
        let (idx, added) = ensure_parameter(model, "r", init, r_range, false, true)?;
        if added {
            added_params.push("r".into());
        }
        pois.push(idx);
        idx
    } else if r_mode == "nuisance" {
        let init = 1.0_f64.clamp(r_range.0, r_range.1);
        let (idx, added) = ensure_parameter(model, "r", init, r_range, false, true)?;
        if added {
            added_params.push("r".into());
        }
        idx
    } else {
        return Err(format!(
            "floatingHiggsMass: signalStrengthMode must be 'poi', 'nuisance', or 'fixed,<val>', got '{r_mode}'"
        ));
    };

    let mh_init = ref_mass.clamp(mh_range.0, mh_range.1);
    let (mh_idx, added_mh) = ensure_parameter(model, "MH", mh_init, mh_range, false, true)?;
    if added_mh {
        added_params.push("MH".into());
    }
    pois.push(mh_idx);

    if do_mass_scaling {
        let helpers = HashMap::new();
        let n_cells = model.cells.len();
        for i in 0..n_cells {
            if !model.is_signal[i] {
                model.structure_mut().cell_yield_scale[i] = YieldScale::One;
                continue;
            }
            let ch = model.channel_of[model.cell_bin[i]].clone();
            let proc_name = model.cells[i].1.clone();
            let (prod, decay_opt, cell_energy) = parse_higgs_prod_dec(&ch, &proc_name, &energy)?;
            let mut ast_helpers: HashMap<String, (Expr, usize)> = HashMap::new();
            let mut factors = vec!["r".to_string()];

            if scale_xs {
                let xs_ref = sm_higgs_xs(&prod, &cell_energy, ref_mass)?;
                let xs_e = sm_higgs_xs_expr(&prod, &cell_energy, 0)?;
                ast_helpers.insert("sm_xs_mh".into(), (xs_e, mh_idx));
                factors.push(format!("(sm_xs_mh / ({xs_ref:.15e}))"));
            }
            if scale_br {
                let decay = decay_opt.ok_or_else(|| {
                    format!(
                        "floatingHiggsMass (scaleBR): could not determine Higgs decay mode for {ch}/{proc_name}"
                    )
                })?;
                if decay != "hinv" {
                    let br_ref = sm_higgs_br(&decay, ref_mass)?;
                    let br_e = sm_higgs_br_expr(&decay, 0)?;
                    ast_helpers.insert("sm_br_mh".into(), (br_e, mh_idx));
                    factors.push(format!("(sm_br_mh / ({br_ref:.15e}))"));
                }
            }
            let formula = factors.join(" * ");
            let (expr, args) =
                compile_named_expr_with_ast(&formula, &helpers, &ast_helpers, model)?;
            let (scale, _) =
                expr_to_yield_scale(model, format!("fhm_{prod}_{cell_energy}_{i}"), expr, args)?;
            model.structure_mut().cell_yield_scale[i] = scale;
            if verbose {
                notes.push(format!(
                    "{ch}/{proc_name} ({prod}, {cell_energy}) -> {formula} (ref MH={ref_mass})"
                ));
            }
        }
    } else {
        for i in 0..model.cells.len() {
            let scale = if model.is_signal[i] {
                YieldScale::Param(r_idx)
            } else {
                YieldScale::One
            };
            model.structure_mut().cell_yield_scale[i] = scale;
        }
        warn_if_dead_mh(
            model,
            mh_idx,
            "floatingHiggsMass",
            mh_range.0,
            mh_range.1,
            &mut notes,
        );
    }

    model.redefine_pois(pois)?;
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "floatingHiggsMass".into(),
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

// --- 8c. `PhysicsModel:floatingBRHiggs` ---

fn apply_floating_br_higgs(
    model: &mut Model,
    options: &[String],
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut explicit_modes: Option<Vec<String>> = None;
    let mut all_modes = false;
    let mut modemap: HashMap<String, String> = HashMap::new();
    let mut default_range = (0.0, 10.0);
    let mut per_mode_range: HashMap<String, (f64, f64)> = HashMap::new();
    let mut mh_range: Option<(f64, f64)> = None;
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if let Some(v) = po.strip_prefix("modes=") {
            let list: Vec<String> = v
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| s.to_ascii_lowercase())
                .collect();
            if list.is_empty() {
                return Err("floatingBRHiggs: modes= requires at least one decay mode".into());
            }
            explicit_modes = Some(list);
        } else if po == "allModes=1" || po == "allModes=true" || po == "allModes" {
            all_modes = true;
        } else if let Some(v) = po.strip_prefix("map=") {
            let Some((mfrom, mto)) = v.split_once(':') else {
                return Err(format!(
                    "floatingBRHiggs: map option '{po}' must have syntax 'map=<from>:<to|0|1>'"
                ));
            };
            modemap.insert(mfrom.trim().to_ascii_lowercase(), mto.trim().to_string());
        } else if let Some(v) = po.strip_prefix("rRange=") {
            default_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else if let Some((k, v)) = po.split_once("Range=") {
            let dec = k.to_ascii_lowercase();
            if KNOWN_DECAYS.contains(&dec.as_str()) {
                per_mode_range.insert(dec, parse_range_pair(v)?);
            } else {
                return Err(format!("floatingBRHiggs: unknown decay range '{po}'"));
            }
        } else {
            return Err(format!("floatingBRHiggs: unknown physics option '{po}'"));
        }
    }

    let modes: Vec<String> = if let Some(m) = explicit_modes {
        m
    } else if all_modes {
        vec![
            "hbb".into(),
            "htt".into(),
            "hgg".into(),
            "hww".into(),
            "hzz".into(),
        ]
    } else {
        let mut present: Vec<String> = detect_signal_decays(model)?
            .into_iter()
            .filter(|d| !modemap.contains_key(d))
            .collect();
        // Include any remap targets that are decay names (not "0"/"1")
        for target in modemap.values() {
            let t = target.to_ascii_lowercase();
            if t != "0" && t != "1" && !present.contains(&t) {
                present.push(t);
            }
        }
        if present.is_empty() {
            vec![
                "hbb".into(),
                "htt".into(),
                "hgg".into(),
                "hww".into(),
                "hzz".into(),
            ]
        } else {
            present
        }
    };

    let mut mode_idx: HashMap<String, usize> = HashMap::new();
    let mut pois = Vec::new();
    for m in &modes {
        let pname = format!("r_{m}");
        let bounds = per_mode_range.get(m).copied().unwrap_or(default_range);
        let init = 1.0_f64.clamp(bounds.0, bounds.1);
        let (idx, added) = ensure_parameter(model, &pname, init, bounds, false, true)?;
        if added {
            added_params.push(pname);
        }
        mode_idx.insert(m.clone(), idx);
        pois.push(idx);
    }

    let n_cells = model.cells.len();
    for i in 0..n_cells {
        if !model.is_signal[i] {
            model.structure_mut().cell_yield_scale[i] = YieldScale::One;
            continue;
        }
        let ch = model.channel_of[model.cell_bin[i]].clone();
        let proc_name = model.cells[i].1.clone();
        let (_, decay_opt, _) = parse_higgs_prod_dec(&ch, &proc_name, "13TeV")?;
        let decay = decay_opt.ok_or_else(|| {
            format!("floatingBRHiggs: could not determine Higgs decay mode for {ch}/{proc_name}")
        })?;
        let scale = if let Some(&idx) = mode_idx.get(&decay) {
            if verbose {
                notes.push(format!("{ch}/{proc_name} ({decay}) -> r_{decay}"));
            }
            YieldScale::Param(idx)
        } else if let Some(mapped) = modemap.get(&decay) {
            if mapped == "0" {
                if verbose {
                    notes.push(format!("{ch}/{proc_name} ({decay}) -> 0"));
                }
                zero_yield_scale(model)?.0
            } else if mapped == "1" {
                if verbose {
                    notes.push(format!("{ch}/{proc_name} ({decay}) -> 1"));
                }
                YieldScale::One
            } else {
                let target = mapped.to_ascii_lowercase();
                let &idx = mode_idx.get(&target).ok_or_else(|| {
                    format!(
                        "floatingBRHiggs: map target '{mapped}' for decay '{decay}' is not in modes"
                    )
                })?;
                if verbose {
                    notes.push(format!("{ch}/{proc_name} ({decay}) -> r_{target}"));
                }
                YieldScale::Param(idx)
            }
        } else {
            return Err(format!(
                "floatingBRHiggs: decay mode '{decay}' in {ch}/{proc_name} is not in modes [{}]",
                modes.join(", ")
            ));
        };
        model.structure_mut().cell_yield_scale[i] = scale;
    }

    if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) =
            ensure_parameter(model, "MH", 125.09_f64.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        pois.push(mh_idx);
        warn_if_dead_mh(model, mh_idx, "floatingBRHiggs", lo, hi, &mut notes);
    }

    model.redefine_pois(pois)?;
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "floatingBRHiggs".into(),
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

// --- 8d. `PhysicsModel:floatingXSBRHiggs` ---

fn apply_floating_xsbr_higgs(
    model: &mut Model,
    options: &[String],
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut r_range = (0.0, 10.0);
    let mut split_vh = false;
    let mut mh_range: Option<(f64, f64)> = None;
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if let Some(v) = po.strip_prefix("rRange=") {
            r_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("splitVH=") {
            split_vh = parse_bool_val(po, v)?;
        } else if po == "splitVH" {
            split_vh = true;
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else {
            return Err(format!("floatingXSBRHiggs: unknown physics option '{po}'"));
        }
    }

    let mut pois: Vec<usize> = Vec::new();
    let mut poi_map: HashMap<String, usize> = HashMap::new();
    let mh_poi = if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) =
            ensure_parameter(model, "MH", 125.09_f64.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        Some((mh_idx, lo, hi))
    } else {
        None
    };

    let n_cells = model.cells.len();
    for i in 0..n_cells {
        if !model.is_signal[i] {
            model.structure_mut().cell_yield_scale[i] = YieldScale::One;
            continue;
        }
        let ch = model.channel_of[model.cell_bin[i]].clone();
        let proc_name = model.cells[i].1.clone();
        let (prod, decay_opt, _) = parse_higgs_prod_dec(&ch, &proc_name, "13TeV")?;
        let decay = decay_opt.ok_or_else(|| {
            format!("floatingXSBRHiggs: could not determine Higgs decay mode for {ch}/{proc_name}")
        })?;
        // Combine `PhysicsModel.py:818`: merge VH/WH/WPlusH/WMinusH/ZH/ggZH -> VH unless `splitVH=1`
        let eff_prod = if !split_vh && matches!(prod.as_str(), "VH" | "WH" | "ZH" | "ggZH") {
            "VH"
        } else {
            prod.as_str()
        };
        let pname = format!("r_{eff_prod}_{decay}");
        let idx = if let Some(&existing) = poi_map.get(&pname) {
            existing
        } else {
            let init = 1.0_f64.clamp(r_range.0, r_range.1);
            let (idx, added) = ensure_parameter(model, &pname, init, r_range, false, true)?;
            if added {
                added_params.push(pname.clone());
            }
            poi_map.insert(pname.clone(), idx);
            pois.push(idx);
            idx
        };
        model.structure_mut().cell_yield_scale[i] = YieldScale::Param(idx);
        if verbose {
            notes.push(format!("{ch}/{proc_name} -> {pname}"));
        }
    }

    if let Some((mh_idx, lo, hi)) = mh_poi {
        pois.push(mh_idx);
        warn_if_dead_mh(model, mh_idx, "floatingXSBRHiggs", lo, hi, &mut notes);
    }

    if !pois.is_empty() {
        model.redefine_pois(pois)?;
    }
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "floatingXSBRHiggs".into(),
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

// --- 8e. `PhysicsModel:doubleRatioHiggs` / `doublesRatioHiggs` ---

fn apply_double_ratio_higgs(
    model: &mut Model,
    options: &[String],
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut modes_opt: Option<Vec<String>> = None;
    let mut rho_range = (0.0, 4.0);
    let mut rvf_range = (0.0, 4.0);
    let mut rf_range = (0.0, 4.0);
    let mut mh_range: Option<(f64, f64)> = None;
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if let Some(v) = po.strip_prefix("modes=") {
            modes_opt = Some(
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_ascii_lowercase())
                    .collect(),
            );
        } else if let Some(v) = po.strip_prefix("rhoRange=") {
            rho_range = parse_range_pair(v)?;
        } else if let Some(v) = po
            .strip_prefix("RvfRange=")
            .or_else(|| po.strip_prefix("rvfRange="))
        {
            rvf_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("rfRange=") {
            rf_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else {
            return Err(format!("doubleRatioHiggs: unknown physics option '{po}'"));
        }
    }

    let modes = match modes_opt {
        Some(m) => m,
        None => {
            let detected = detect_signal_decays(model)?;
            if detected.len() == 2 {
                detected
            } else {
                return Err("doubleRatioHiggs: must provide --PO modes=decay1,decay2 \
                     (could not auto-detect exactly 2 signal decay modes)"
                    .into());
            }
        }
    };
    if modes.len() != 2 || modes[0] == modes[1] {
        return Err(format!(
            "doubleRatioHiggs: --PO modes=decay1,decay2 requires 2 distinct decay modes, got [{}]",
            modes.join(", ")
        ));
    }
    let (d0, d1) = (modes[0].clone(), modes[1].clone());

    let (rho_idx, a1) = ensure_parameter(
        model,
        "rho",
        1.0_f64.clamp(rho_range.0, rho_range.1),
        rho_range,
        false,
        true,
    )?;
    let (rvf_idx, a2) = ensure_parameter(
        model,
        "Rvf",
        1.0_f64.clamp(rvf_range.0, rvf_range.1),
        rvf_range,
        false,
        true,
    )?;
    let rf_name = format!("rf_{d0}");
    let (rf_idx, a3) = ensure_parameter(
        model,
        &rf_name,
        1.0_f64.clamp(rf_range.0, rf_range.1),
        rf_range,
        false,
        true,
    )?;
    if a1 {
        added_params.push("rho".into());
    }
    if a2 {
        added_params.push("Rvf".into());
    }
    if a3 {
        added_params.push(rf_name.clone());
    }

    let helpers = HashMap::new();
    let (e_rf1, a_rf1) = compile_named_expr(&format!("rho * {rf_name}"), &helpers, model)?;
    let (e_rv0, a_rv0) = compile_named_expr(&format!("Rvf * {rf_name}"), &helpers, model)?;
    let (e_rv1, a_rv1) = compile_named_expr(&format!("Rvf * rho * {rf_name}"), &helpers, model)?;
    let (s_rf1, _) = expr_to_yield_scale(model, format!("rf_{d1}"), e_rf1, a_rf1)?;
    let (s_rv0, _) = expr_to_yield_scale(model, format!("rv_{d0}"), e_rv0, a_rv0)?;
    let (s_rv1, _) = expr_to_yield_scale(model, format!("rv_{d1}"), e_rv1, a_rv1)?;

    let n_cells = model.cells.len();
    for i in 0..n_cells {
        if !model.is_signal[i] {
            model.structure_mut().cell_yield_scale[i] = YieldScale::One;
            continue;
        }
        let ch = model.channel_of[model.cell_bin[i]].clone();
        let proc_name = model.cells[i].1.clone();
        let (prod, decay_opt, _) = parse_higgs_prod_dec(&ch, &proc_name, "13TeV")?;
        let decay = decay_opt.ok_or_else(|| {
            format!("doubleRatioHiggs: could not determine Higgs decay mode for {ch}/{proc_name}")
        })?;
        let is_f = is_fermion_prod(&prod)?;
        let scale = if decay == d0 {
            if is_f {
                YieldScale::Param(rf_idx)
            } else {
                s_rv0
            }
        } else if decay == d1 {
            if is_f {
                s_rf1
            } else {
                s_rv1
            }
        } else {
            let w = format!(
                "WARNING: doubleRatioHiggs: extra decay '{decay}' in {ch}/{proc_name} kept at SM BR"
            );
            if !notes.contains(&w) {
                notes.push(w);
            }
            if is_f {
                YieldScale::One
            } else {
                YieldScale::Param(rvf_idx)
            }
        };
        model.structure_mut().cell_yield_scale[i] = scale;
        if verbose {
            notes.push(format!("{ch}/{proc_name} ({prod}, {decay}) -> scaled"));
        }
    }

    let mut pois = vec![rho_idx, rvf_idx, rf_idx];
    if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) =
            ensure_parameter(model, "MH", 125.09_f64.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        pois.push(mh_idx);
        warn_if_dead_mh(model, mh_idx, "doubleRatioHiggs", lo, hi, &mut notes);
    }

    model.redefine_pois(pois)?;
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "doubleRatioHiggs".into(),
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

// --- 8f. `PhysicsModel:ratioBRSMHiggs` ---

fn apply_ratio_br_sm_higgs(
    model: &mut Model,
    options: &[String],
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut denominator = "hww".to_string();
    let mut explicit_modes: Option<Vec<String>> = None;
    let mut mh_range: Option<(f64, f64)> = None;
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if let Some(v) = po.strip_prefix("denominator=") {
            denominator = v.trim().to_ascii_lowercase();
        } else if let Some(v) = po.strip_prefix("modes=") {
            explicit_modes = Some(
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_ascii_lowercase())
                    .collect(),
            );
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else {
            return Err(format!("ratioBRSMHiggs: unknown physics option '{po}'"));
        }
    }

    let modes: Vec<String> = if let Some(m) = explicit_modes {
        m
    } else {
        let mut detected = detect_signal_decays(model)?;
        if detected.is_empty() {
            detected = vec![
                "hbb".into(),
                "htt".into(),
                "hgg".into(),
                "hww".into(),
                "hzz".into(),
            ];
        } else if !detected.contains(&denominator) {
            detected.push(denominator.clone());
        }
        detected
    };
    let numerators: Vec<String> = modes
        .iter()
        .filter(|d| d.as_str() != denominator.as_str())
        .cloned()
        .collect();
    if numerators.is_empty() {
        return Err(format!(
            "ratioBRSMHiggs: no numerator decay modes remain after removing denominator '{denominator}'"
        ));
    }

    // Floating nuisances (`PhysicsModel.py:917-918`)
    let (rvf_idx, a1) = ensure_parameter(model, "r_VF", 1.0, (-5.0, 5.0), false, true)?;
    let rf_den_name = format!("r_F_{denominator}");
    let (rf_den_idx, a2) = ensure_parameter(model, &rf_den_name, 1.0, (0.0, 5.0), false, true)?;
    if a1 {
        added_params.push("r_VF".into());
    }
    if a2 {
        added_params.push(rf_den_name.clone());
    }

    let helpers = HashMap::new();
    let (e_v_den, a_v_den) = compile_named_expr(&format!("r_VF * {rf_den_name}"), &helpers, model)?;
    let (s_v_den, _) = expr_to_yield_scale(model, format!("r_V_{denominator}"), e_v_den, a_v_den)?;

    let mut pois = Vec::new();
    let mut scale_f: HashMap<String, YieldScale> = HashMap::new();
    let mut scale_v: HashMap<String, YieldScale> = HashMap::new();
    scale_f.insert(denominator.clone(), YieldScale::Param(rf_den_idx));
    scale_v.insert(denominator.clone(), s_v_den);

    for num in &numerators {
        let poi_name = format!("r_{num}_{denominator}");
        let (idx, added) = ensure_parameter(model, &poi_name, 1.0, (-5.0, 5.0), false, true)?;
        if added {
            added_params.push(poi_name.clone());
        }
        pois.push(idx);
        let (ef, af) = compile_named_expr(&format!("{rf_den_name} * {poi_name}"), &helpers, model)?;
        let (ev, av) = compile_named_expr(
            &format!("r_VF * {rf_den_name} * {poi_name}"),
            &helpers,
            model,
        )?;
        let (sf, _) = expr_to_yield_scale(model, format!("r_F_{num}"), ef, af)?;
        let (sv, _) = expr_to_yield_scale(model, format!("r_V_{num}"), ev, av)?;
        scale_f.insert(num.clone(), sf);
        scale_v.insert(num.clone(), sv);
    }

    let n_cells = model.cells.len();
    for i in 0..n_cells {
        if !model.is_signal[i] {
            model.structure_mut().cell_yield_scale[i] = YieldScale::One;
            continue;
        }
        let ch = model.channel_of[model.cell_bin[i]].clone();
        let proc_name = model.cells[i].1.clone();
        let (prod, decay_opt, _) = parse_higgs_prod_dec(&ch, &proc_name, "13TeV")?;
        let decay = decay_opt.ok_or_else(|| {
            format!("ratioBRSMHiggs: could not determine Higgs decay mode for {ch}/{proc_name}")
        })?;
        let is_f = is_fermion_prod(&prod)?;
        let scale = if is_f {
            scale_f.get(&decay).copied().ok_or_else(|| {
                format!(
                    "ratioBRSMHiggs: decay '{decay}' in {ch}/{proc_name} not in configured modes"
                )
            })?
        } else {
            scale_v.get(&decay).copied().ok_or_else(|| {
                format!(
                    "ratioBRSMHiggs: decay '{decay}' in {ch}/{proc_name} not in configured modes"
                )
            })?
        };
        model.structure_mut().cell_yield_scale[i] = scale;
        if verbose {
            notes.push(format!(
                "{ch}/{proc_name} ({prod}, {decay}) -> {}",
                if is_f {
                    format!("r_F_{decay}")
                } else {
                    format!("r_V_{decay}")
                }
            ));
        }
    }

    if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) =
            ensure_parameter(model, "MH", 125.09_f64.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        pois.push(mh_idx);
        warn_if_dead_mh(model, mh_idx, "ratioBRSMHiggs", lo, hi, &mut notes);
    }

    model.redefine_pois(pois)?;
    let mut freeze_candidates = old_pois;
    freeze_candidates.push(rvf_idx);
    freeze_candidates.push(rf_den_idx);
    freeze_unused_params(model, &freeze_candidates);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "ratioBRSMHiggs".into(),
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

// --- 8g. `PhysicsModel:rVFBRHiggs` & `thetaVFBRHiggs` ---

fn apply_rvf_br_higgs(
    model: &mut Model,
    options: &[String],
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut explicit_modes: Option<Vec<String>> = None;
    let mut mh_range: Option<(f64, f64)> = None;
    let mut verbose = false;
    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if let Some(v) = po.strip_prefix("modes=") {
            explicit_modes = Some(
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_ascii_lowercase())
                    .collect(),
            );
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else {
            return Err(format!("rVFBRHiggs: unknown physics option '{po}'"));
        }
    }

    let modes = match explicit_modes {
        Some(m) if !m.is_empty() => m,
        Some(_) => return Err("rVFBRHiggs: modes= must not be empty".into()),
        None => {
            let det = detect_signal_decays(model)?;
            if det.is_empty() {
                vec![
                    "hbb".into(),
                    "htt".into(),
                    "hgg".into(),
                    "hww".into(),
                    "hzz".into(),
                ]
            } else {
                det
            }
        }
    };

    let (rvf_idx, a1) = ensure_parameter(model, "Rvf", 1.0, (-5.0, 20.0), false, true)?;
    if a1 {
        added_params.push("Rvf".into());
    }
    let mut pois = vec![rvf_idx];
    let helpers = HashMap::new();
    let mut scale_f: HashMap<String, YieldScale> = HashMap::new();
    let mut scale_v: HashMap<String, YieldScale> = HashMap::new();
    for m in &modes {
        let pname = format!("r_{m}");
        let (idx, added) = ensure_parameter(model, &pname, 1.0, (0.0, 5.0), false, true)?;
        if added {
            added_params.push(pname.clone());
        }
        pois.push(idx);
        let (ev, av) = compile_named_expr(&format!("Rvf * {pname}"), &helpers, model)?;
        let (sv, _) = expr_to_yield_scale(model, format!("rv_{m}"), ev, av)?;
        scale_f.insert(m.clone(), YieldScale::Param(idx));
        scale_v.insert(m.clone(), sv);
    }

    let n_cells = model.cells.len();
    for i in 0..n_cells {
        if !model.is_signal[i] {
            model.structure_mut().cell_yield_scale[i] = YieldScale::One;
            continue;
        }
        let ch = model.channel_of[model.cell_bin[i]].clone();
        let proc_name = model.cells[i].1.clone();
        let (prod, decay_opt, _) = parse_higgs_prod_dec(&ch, &proc_name, "13TeV")?;
        let decay = decay_opt.ok_or_else(|| {
            format!("rVFBRHiggs: could not determine Higgs decay mode for {ch}/{proc_name}")
        })?;
        let is_f = is_fermion_prod(&prod)?;
        let scale = if is_f {
            scale_f
                .get(&decay)
                .copied()
                .ok_or_else(|| format!("rVFBRHiggs: decay '{decay}' not in configured modes"))?
        } else {
            scale_v
                .get(&decay)
                .copied()
                .ok_or_else(|| format!("rVFBRHiggs: decay '{decay}' not in configured modes"))?
        };
        model.structure_mut().cell_yield_scale[i] = scale;
        if verbose {
            notes.push(format!("{ch}/{proc_name} ({prod}, {decay}) -> scaled"));
        }
    }

    if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) =
            ensure_parameter(model, "MH", 125.09_f64.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        pois.push(mh_idx);
        warn_if_dead_mh(model, mh_idx, "rVFBRHiggs", lo, hi, &mut notes);
    }

    model.redefine_pois(pois)?;
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "rVFBRHiggs".into(),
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

fn apply_theta_vf_br_higgs(
    model: &mut Model,
    options: &[String],
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut explicit_modes: Option<Vec<String>> = None;
    let mut mh_range: Option<(f64, f64)> = None;
    let mut verbose = false;
    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if let Some(v) = po.strip_prefix("modes=") {
            explicit_modes = Some(
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_ascii_lowercase())
                    .collect(),
            );
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else {
            return Err(format!("thetaVFBRHiggs: unknown physics option '{po}'"));
        }
    }

    let modes = match explicit_modes {
        Some(m) if !m.is_empty() => m,
        Some(_) => return Err("thetaVFBRHiggs: modes= must not be empty".into()),
        None => {
            let det = detect_signal_decays(model)?;
            if det.is_empty() {
                vec![
                    "hbb".into(),
                    "htt".into(),
                    "hgg".into(),
                    "hww".into(),
                    "hzz".into(),
                ]
            } else {
                det
            }
        }
    };

    let (th_idx, a1) = ensure_parameter(
        model,
        "thetaVF",
        std::f64::consts::FRAC_PI_4,
        (-std::f64::consts::FRAC_PI_2, std::f64::consts::PI),
        false,
        true,
    )?;
    if a1 {
        added_params.push("thetaVF".into());
    }
    let mut pois = vec![th_idx];
    let helpers = HashMap::new();
    let mut scale_f: HashMap<String, YieldScale> = HashMap::new();
    let mut scale_v: HashMap<String, YieldScale> = HashMap::new();
    for m in &modes {
        let pname = format!("r_{m}");
        let (idx, added) = ensure_parameter(model, &pname, 1.0, (0.0, 5.0), false, true)?;
        if added {
            added_params.push(pname.clone());
        }
        pois.push(idx);
        let (ef, af) = compile_named_expr(&format!("cos(thetaVF) * {pname}"), &helpers, model)?;
        let (ev, av) = compile_named_expr(&format!("sin(thetaVF) * {pname}"), &helpers, model)?;
        let (sf, _) = expr_to_yield_scale(model, format!("rf_{m}"), ef, af)?;
        let (sv, _) = expr_to_yield_scale(model, format!("rv_{m}"), ev, av)?;
        scale_f.insert(m.clone(), sf);
        scale_v.insert(m.clone(), sv);
    }

    let n_cells = model.cells.len();
    for i in 0..n_cells {
        if !model.is_signal[i] {
            model.structure_mut().cell_yield_scale[i] = YieldScale::One;
            continue;
        }
        let ch = model.channel_of[model.cell_bin[i]].clone();
        let proc_name = model.cells[i].1.clone();
        let (prod, decay_opt, _) = parse_higgs_prod_dec(&ch, &proc_name, "13TeV")?;
        let decay = decay_opt.ok_or_else(|| {
            format!("thetaVFBRHiggs: could not determine Higgs decay mode for {ch}/{proc_name}")
        })?;
        let is_f = is_fermion_prod(&prod)?;
        let scale =
            if is_f {
                scale_f.get(&decay).copied().ok_or_else(|| {
                    format!("thetaVFBRHiggs: decay '{decay}' not in configured modes")
                })?
            } else {
                scale_v.get(&decay).copied().ok_or_else(|| {
                    format!("thetaVFBRHiggs: decay '{decay}' not in configured modes")
                })?
            };
        model.structure_mut().cell_yield_scale[i] = scale;
        if verbose {
            notes.push(format!("{ch}/{proc_name} ({prod}, {decay}) -> scaled"));
        }
    }

    if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) =
            ensure_parameter(model, "MH", 125.09_f64.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        pois.push(mh_idx);
        warn_if_dead_mh(model, mh_idx, "thetaVFBRHiggs", lo, hi, &mut notes);
    }

    model.redefine_pois(pois)?;
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "thetaVFBRHiggs".into(),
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

// --- 8h. `STXSModels:stage0`, `stage0ZZ`, `STXSModels:stage1_2` ---

/// Convert a CMS decay token (`hww`, `hzz`, ...) or LHCHCG decay label (`WW`, `ZZ`, ...) to the
/// canonical LHCHCG simple decay name used by Combine `STXSModels.py:20-31`.
fn cms_to_lhchcg_decay(raw: &str) -> Option<&'static str> {
    match raw.to_ascii_lowercase().as_str() {
        "hww" | "ww" => Some("WW"),
        "hzz" | "zz" => Some("ZZ"),
        "hgg" | "gamgam" | "hzg" => Some("gamgam"),
        "hbb" | "bb" => Some("bb"),
        "hcc" | "cc" => Some("cc"),
        "htt" | "tautau" => Some("tautau"),
        "hmm" | "mumu" => Some("mumu"),
        "hgluglu" | "gluglu" => Some("gluglu"),
        "hinv" | "inv" => Some("inv"),
        _ => None,
    }
}

/// Strip trailing Higgs decay (`_hgg`, `_hzz125`, ...) and energy (`_13TeV`, `_13p6TeV`, ...)
/// suffixes from an STXS process name so bins across channels share one POI.
fn strip_stxs_process_suffixes(proc_name: &str) -> String {
    let mut parts: Vec<&str> = proc_name.split('_').collect();
    while parts.len() > 1 {
        let Some(&last) = parts.last() else {
            break;
        };
        let lower = last.to_ascii_lowercase();
        let is_energy = matches!(
            lower.as_str(),
            "7tev" | "8tev" | "13tev" | "13p6tev" | "13.6tev" | "14tev"
        );
        let is_decay = KNOWN_DECAYS.iter().any(|&d| {
            lower == d
                || (lower.starts_with(d)
                    && lower[d.len()..]
                        .chars()
                        .all(|c| c.is_ascii_digit() || c == '.' || c == 'p'))
        });
        if is_energy || is_decay {
            parts.pop();
        } else {
            break;
        }
    }
    parts.join("_")
}

/// Extract decay mode from an STXS process or channel name (`STXSModels.py:34-68`).
fn extract_stxs_decay(channel: &str, proc_name: &str) -> Option<String> {
    for tok in proc_name.split('_').rev() {
        let lower = tok.to_ascii_lowercase();
        for &d in KNOWN_DECAYS {
            if lower == d
                || (lower.starts_with(d)
                    && lower[d.len()..]
                        .chars()
                        .all(|c| c.is_ascii_digit() || c == '.' || c == 'p'))
            {
                return Some(d.to_string());
            }
        }
    }
    let ch_lower = channel.to_ascii_lowercase();
    for &d in KNOWN_DECAYS {
        if ch_lower.contains(d) {
            return Some(d.to_string());
        }
    }
    None
}

/// Convert a simple shell glob (`*`, `?`) into a full-string regex.
fn glob_to_regex(pat: &str) -> Result<Regex, String> {
    let mut re_s = String::from("^");
    for ch in pat.chars() {
        match ch {
            '*' => re_s.push_str(".*"),
            '?' => re_s.push('.'),
            other => re_s.push_str(&regex::escape(&other.to_string())),
        }
    }
    re_s.push('$');
    Regex::new(&re_s).map_err(|e| format!("invalid glob pattern '{pat}': {e}"))
}

fn classify_stage0_mode(
    stripped: &str,
    split_vh: bool,
    merge_bbh: bool,
    merge_th: bool,
) -> Option<&'static str> {
    let head = stripped.split('_').next().unwrap_or(stripped);
    match head {
        "ggH" => Some("ggH"),
        "qqH" => Some("qqH"),
        "ttH" => Some("ttH"),
        "bbH" => Some(if merge_bbh { "ggH" } else { "bbH" }),
        "tH" | "tHq" | "tHW" => Some(if merge_th { "ttH" } else { "tH" }),
        "WH" | "WPlusH" | "WMinusH" => Some(if split_vh { "WH" } else { "VH" }),
        "ZH" => Some(if split_vh { "ZH" } else { "VH" }),
        "ggZH" => Some(if split_vh { "ggZH" } else { "VH" }),
        "VH" => Some("VH"),
        _ => None,
    }
}

/// Exact Combine `STXSModels.py:6-18` `ALL_STXS_PROCS["Stage0"]` `fnmatch` mapping:
/// - `ggH*`, `bbH*` -> `ggH`
/// - `qqH*` -> `qqH`
/// - `ttH*`, `tH[Wq]*` -> `ttH`
/// - `ggZH_lep*`, `ZH_lep*` -> `QQ2HLL`
/// - `WH_lep*` -> `QQ2HLNU`
/// - `[VWZ]H_had*` -> `VH2HQQ`
fn classify_stage0_combine_group(stripped: &str) -> Option<&'static str> {
    if stripped.starts_with("ggH") || stripped.starts_with("bbH") {
        Some("ggH")
    } else if stripped.starts_with("qqH") {
        Some("qqH")
    } else if stripped.starts_with("ttH")
        || stripped.starts_with("tHW")
        || stripped.starts_with("tHq")
    {
        Some("ttH")
    } else if stripped.starts_with("ggZH_lep") || stripped.starts_with("ZH_lep") {
        Some("QQ2HLL")
    } else if stripped.starts_with("WH_lep") {
        Some("QQ2HLNU")
    } else if stripped.starts_with("VH_had")
        || stripped.starts_with("WH_had")
        || stripped.starts_with("ZH_had")
    {
        Some("VH2HQQ")
    } else {
        None
    }
}

fn apply_stxs_stage0(
    model: &mut Model,
    options: &[String],
    default_denom: Option<&str>,
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut denom_opt: Option<String> = default_denom.map(str::to_string);
    let mut explicit_modes: Option<Vec<String>> = None;
    let mut all_pois = false;
    let mut split_vh = false;
    let mut merge_bbh = false;
    let mut merge_th = false;
    let mut float_fwd_opt: Option<bool> = None;
    let mut default_range = (0.0, 10.0);
    let mut per_mode_range: HashMap<String, (f64, f64)> = HashMap::new();
    let mut mh_range: Option<(f64, f64)> = None;
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if let Some(v) = po.strip_prefix("denominator=") {
            let d = cms_to_lhchcg_decay(v.trim())
                .ok_or_else(|| format!("STXSModels:stage0: unknown denominator decay '{v}'"))?;
            denom_opt = Some(d.to_string());
        } else if po == "ratioMode=1" || po == "ratioMode=true" || po == "ratioMode" {
            if denom_opt.is_none() {
                denom_opt = Some("WW".to_string());
            }
        } else if let Some(v) = po.strip_prefix("modes=") {
            explicit_modes = Some(
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect(),
            );
        } else if po == "allPOIs=1" || po == "allPOIs=true" || po == "allPOIs" {
            all_pois = true;
        } else if po == "splitVH" {
            split_vh = true;
        } else if let Some(v) = po.strip_prefix("splitVH=") {
            split_vh = parse_bool_val(po, v)?;
        } else if po == "mergebbH" {
            merge_bbh = true;
        } else if let Some(v) = po.strip_prefix("mergebbH=") {
            merge_bbh = parse_bool_val(po, v)?;
        } else if po == "mergetH" {
            merge_th = true;
        } else if let Some(v) = po.strip_prefix("mergetH=") {
            merge_th = parse_bool_val(po, v)?;
        } else if po == "floatFwd" {
            float_fwd_opt = Some(true);
        } else if let Some(v) = po.strip_prefix("floatFwd=") {
            float_fwd_opt = Some(parse_bool_val(po, v)?);
        } else if let Some(v) = po.strip_prefix("rRange=") {
            default_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else if let Some((k, v)) = po.split_once("Range=") {
            if matches!(
                k,
                "ggH" | "qqH" | "VH" | "WH" | "ZH" | "ggZH" | "ttH" | "bbH" | "tH"
            ) {
                per_mode_range.insert(k.to_string(), parse_range_pair(v)?);
            } else {
                return Err(format!("STXSModels:stage0: unknown range option '{po}'"));
            }
        } else {
            return Err(format!("STXSModels:stage0: unknown physics option '{po}'"));
        }
    }

    // Mode B (Combine `STXSModels.py:StageZero` default for `stage0` / `stage0ZZ`):
    // XS*BR_denom & BR_D/BR_denom ratio parameterization using exact `ALL_STXS_PROCS["Stage0"]`.
    if let Some(denom) = denom_opt {
        let float_fwd = float_fwd_opt.unwrap_or(true);
        let mut pois: Vec<usize> = Vec::new();
        let mut poi_map: HashMap<String, usize> = HashMap::new();
        let helpers = HashMap::new();
        let n_cells = model.cells.len();
        for i in 0..n_cells {
            if !model.is_signal[i] {
                model.structure_mut().cell_yield_scale[i] = YieldScale::One;
                continue;
            }
            let ch = model.channel_of[model.cell_bin[i]].clone();
            let proc_name = model.cells[i].1.clone();
            let stripped = strip_stxs_process_suffixes(&proc_name);
            let is_fwd = stripped
                .rsplit('_')
                .next()
                .is_some_and(|s| s.eq_ignore_ascii_case("fwdh"));
            if is_fwd && !float_fwd {
                model.structure_mut().cell_yield_scale[i] = YieldScale::One;
                continue;
            }
            let Some(group) = classify_stage0_combine_group(&stripped) else {
                notes.push(format!(
                    "WARNING: STXSModels:stage0: unmatched process {ch}/{proc_name} scaled by 1"
                ));
                model.structure_mut().cell_yield_scale[i] = YieldScale::One;
                continue;
            };
            let raw_dec = extract_stxs_decay(&ch, &proc_name).ok_or_else(|| {
                format!("STXSModels:stage0 (ratio): could not determine decay mode for {ch}/{proc_name}")
            })?;
            let dec = cms_to_lhchcg_decay(&raw_dec).ok_or_else(|| {
                format!("STXSModels:stage0 (ratio): unrecognized decay '{raw_dec}'")
            })?;

            let xs_name = format!("mu_XS_{group}_x_BR_{denom}");
            let xs_idx = if let Some(&existing) = poi_map.get(&xs_name) {
                existing
            } else {
                let (idx, added) = ensure_parameter(model, &xs_name, 1.0, (0.0, 5.0), false, true)?;
                if added {
                    added_params.push(xs_name.clone());
                }
                poi_map.insert(xs_name.clone(), idx);
                pois.push(idx);
                idx
            };

            if dec == denom.as_str() {
                model.structure_mut().cell_yield_scale[i] = YieldScale::Param(xs_idx);
                if verbose {
                    notes.push(format!("{ch}/{proc_name} -> {xs_name}"));
                }
            } else {
                let br_name = format!("mu_BR_{dec}_r_BR_{denom}");
                if !poi_map.contains_key(&br_name) {
                    let (idx, added) =
                        ensure_parameter(model, &br_name, 1.0, (0.0, 5.0), false, true)?;
                    if added {
                        added_params.push(br_name.clone());
                    }
                    poi_map.insert(br_name.clone(), idx);
                    pois.push(idx);
                }
                let (expr, args) =
                    compile_named_expr(&format!("{xs_name} * {br_name}"), &helpers, model)?;
                let (scale, _) =
                    expr_to_yield_scale(model, format!("stxs0_{group}_{dec}"), expr, args)?;
                model.structure_mut().cell_yield_scale[i] = scale;
                if verbose {
                    notes.push(format!("{ch}/{proc_name} -> {xs_name} * {br_name}"));
                }
            }
        }
        if let Some((lo, hi)) = mh_range {
            let (mh_idx, am) =
                ensure_parameter(model, "MH", 125.09_f64.clamp(lo, hi), (lo, hi), false, true)?;
            if am {
                added_params.push("MH".into());
            }
            pois.push(mh_idx);
            warn_if_dead_mh(model, mh_idx, "STXSModels:stage0", lo, hi, &mut notes);
        }
        if !pois.is_empty() {
            model.redefine_pois(pois)?;
        }
        freeze_unused_params(model, &old_pois);
        let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
        return Ok(PhysicsModelSummary {
            model_name: format!("STXSModels:stage0({denom})"),
            pois: model.pois.iter().map(|&k| model.names[k].clone()).collect(),
            added_params,
            scaled_cells,
            unity_cells,
            zero_cells,
            yield_exprs_added: model.yield_exprs.len() - ye_before,
            formula_constraints_added: model.formula_constraints.len() - fc_before,
            notes,
        });
    }

    // Mode A (`STXSModels:stage0PerProc` / `stage0SignalStrengths`): per-production-mode
    // signal-strength POIs (`r_ggH`, `r_qqH`, `r_VH` [or `r_WH`/`r_ZH`/`r_ggZH`], `r_ttH`, `r_bbH`, `r_tH`).
    let float_fwd = float_fwd_opt.unwrap_or(false);
    let canonical_order = ["ggH", "qqH", "VH", "WH", "ZH", "ggZH", "ttH", "bbH", "tH"];
    let mut cell_modes: Vec<Option<String>> = vec![None; model.cells.len()];
    let mut detected_modes: Vec<String> = Vec::new();
    for (i, slot) in cell_modes.iter_mut().enumerate() {
        if !model.is_signal[i] {
            continue;
        }
        let ch = &model.channel_of[model.cell_bin[i]];
        let proc_name = &model.cells[i].1;
        let stripped = strip_stxs_process_suffixes(proc_name);
        let is_fwd = stripped
            .rsplit('_')
            .next()
            .is_some_and(|s| s.eq_ignore_ascii_case("fwdh"));
        if is_fwd && !float_fwd {
            continue;
        }
        let Some(m) = classify_stage0_mode(&stripped, split_vh, merge_bbh, merge_th) else {
            return Err(format!(
                "STXSModels:stage0: unrecognized Higgs production process '{proc_name}' in {ch}"
            ));
        };
        *slot = Some(m.to_string());
        if !detected_modes.iter().any(|x| x == m) {
            detected_modes.push(m.to_string());
        }
    }

    let active_modes: Vec<String> = if let Some(exp) = explicit_modes {
        exp
    } else if all_pois {
        if split_vh {
            vec![
                "ggH".into(),
                "qqH".into(),
                "WH".into(),
                "ZH".into(),
                "ggZH".into(),
                "ttH".into(),
                "bbH".into(),
                "tH".into(),
            ]
        } else {
            vec![
                "ggH".into(),
                "qqH".into(),
                "VH".into(),
                "ttH".into(),
                "bbH".into(),
                "tH".into(),
            ]
        }
    } else {
        let mut ordered = Vec::new();
        for &c in &canonical_order {
            if detected_modes.iter().any(|x| x == c) {
                ordered.push(c.to_string());
            }
        }
        if ordered.is_empty() {
            vec!["ggH".into(), "qqH".into(), "VH".into(), "ttH".into()]
        } else {
            ordered
        }
    };

    let mut mode_idx: HashMap<String, usize> = HashMap::new();
    let mut pois = Vec::new();
    for m in &active_modes {
        let pname = format!("r_{m}");
        let bounds = per_mode_range.get(m).copied().unwrap_or(default_range);
        let init = 1.0_f64.clamp(bounds.0, bounds.1);
        let (idx, added) = ensure_parameter(model, &pname, init, bounds, false, true)?;
        if added {
            added_params.push(pname);
        }
        mode_idx.insert(m.clone(), idx);
        pois.push(idx);
    }

    for (i, mode_opt) in cell_modes.iter().enumerate() {
        if let Some(ref m) = mode_opt {
            if let Some(&idx) = mode_idx.get(m) {
                model.structure_mut().cell_yield_scale[i] = YieldScale::Param(idx);
                if verbose {
                    let ch = &model.channel_of[model.cell_bin[i]];
                    let p = &model.cells[i].1;
                    notes.push(format!("{ch}/{p} -> r_{m}"));
                }
            } else {
                model.structure_mut().cell_yield_scale[i] = YieldScale::One;
            }
        } else {
            model.structure_mut().cell_yield_scale[i] = YieldScale::One;
        }
    }

    if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) =
            ensure_parameter(model, "MH", 125.09_f64.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        pois.push(mh_idx);
        warn_if_dead_mh(model, mh_idx, "STXSModels:stage0", lo, hi, &mut notes);
    }

    model.redefine_pois(pois)?;
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "STXSModels:stage0PerProc".into(),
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

/// Complete CMS STXS Stage-1.2 canonical bin table (Combine `STXS.py:115-173`).
const STXS_STAGE1_2_BINS: &[&str] = &[
    // ggH (16 bins)
    "ggH_GE2J_MJJ_350_700_PTH_0_200_PTHJJ_0_25",
    "ggH_GE2J_MJJ_350_700_PTH_0_200_PTHJJ_GT25",
    "ggH_GE2J_MJJ_GT700_PTH_0_200_PTHJJ_0_25",
    "ggH_GE2J_MJJ_GT700_PTH_0_200_PTHJJ_GT25",
    "ggH_GE2J_MJJ_0_350_PTH_0_60",
    "ggH_GE2J_MJJ_0_350_PTH_60_120",
    "ggH_GE2J_MJJ_0_350_PTH_120_200",
    "ggH_1J_PTH_0_60",
    "ggH_1J_PTH_60_120",
    "ggH_1J_PTH_120_200",
    "ggH_0J_PTH_0_10",
    "ggH_0J_PTH_GT10",
    "ggH_PTH_200_300",
    "ggH_PTH_300_450",
    "ggH_PTH_450_650",
    "ggH_PTH_GT650",
    // qqH (10 bins)
    "qqH_GE2J_MJJ_350_700_PTH_0_200_PTHJJ_0_25",
    "qqH_GE2J_MJJ_350_700_PTH_0_200_PTHJJ_GT25",
    "qqH_GE2J_MJJ_GT700_PTH_0_200_PTHJJ_0_25",
    "qqH_GE2J_MJJ_GT700_PTH_0_200_PTHJJ_GT25",
    "qqH_GE2J_MJJ_GT350_PTH_GT200",
    "qqH_GE2J_MJJ_0_60",
    "qqH_GE2J_MJJ_60_120",
    "qqH_GE2J_MJJ_120_350",
    "qqH_0J",
    "qqH_1J",
    // WH_lep (5 bins)
    "WH_lep_PTV_150_250_GE1J",
    "WH_lep_PTV_150_250_0J",
    "WH_lep_PTV_0_75",
    "WH_lep_PTV_75_150",
    "WH_lep_PTV_GT250",
    // ZH_lep (5 bins)
    "ZH_lep_PTV_150_250_GE1J",
    "ZH_lep_PTV_150_250_0J",
    "ZH_lep_PTV_0_75",
    "ZH_lep_PTV_75_150",
    "ZH_lep_PTV_GT250",
    // ggZH_lep (5 bins)
    "ggZH_lep_PTV_150_250_GE1J",
    "ggZH_lep_PTV_150_250_0J",
    "ggZH_lep_PTV_0_75",
    "ggZH_lep_PTV_75_150",
    "ggZH_lep_PTV_GT250",
    // WH_had (10 bins)
    "WH_had_GE2J_MJJ_350_700_PTH_0_200_PTHJJ_0_25",
    "WH_had_GE2J_MJJ_350_700_PTH_0_200_PTHJJ_GT25",
    "WH_had_GE2J_MJJ_GT700_PTH_0_200_PTHJJ_0_25",
    "WH_had_GE2J_MJJ_GT700_PTH_0_200_PTHJJ_GT25",
    "WH_had_GE2J_MJJ_GT350_PTH_GT200",
    "WH_had_GE2J_MJJ_0_60",
    "WH_had_GE2J_MJJ_60_120",
    "WH_had_GE2J_MJJ_120_350",
    "WH_had_0J",
    "WH_had_1J",
    // ZH_had (10 bins)
    "ZH_had_GE2J_MJJ_350_700_PTH_0_200_PTHJJ_0_25",
    "ZH_had_GE2J_MJJ_350_700_PTH_0_200_PTHJJ_GT25",
    "ZH_had_GE2J_MJJ_GT700_PTH_0_200_PTHJJ_0_25",
    "ZH_had_GE2J_MJJ_GT700_PTH_0_200_PTHJJ_GT25",
    "ZH_had_GE2J_MJJ_GT350_PTH_GT200",
    "ZH_had_GE2J_MJJ_0_60",
    "ZH_had_GE2J_MJJ_60_120",
    "ZH_had_GE2J_MJJ_120_350",
    "ZH_had_0J",
    "ZH_had_1J",
    // ttH (5 bins)
    "ttH_PTH_0_60",
    "ttH_PTH_60_120",
    "ttH_PTH_120_200",
    "ttH_PTH_200_300",
    "ttH_PTH_GT300",
    // Other (3 bins)
    "tHq",
    "tHW",
    "bbH",
];

/// Fine Stage-1.2 sub-bin -> standard Stage-1.2 parent bin map (Combine `STXS.py:175-204`).
const STXS_STAGE1_2_FINE_MAP: &[(&str, &str)] = &[
    ("WH_lep_PTV_250_400", "WH_lep_PTV_GT250"),
    ("WH_lep_PTV_GT400", "WH_lep_PTV_GT250"),
    ("ZH_lep_PTV_250_400", "ZH_lep_PTV_GT250"),
    ("ZH_lep_PTV_GT400", "ZH_lep_PTV_GT250"),
    ("ttH_PTH_300_450", "ttH_PTH_GT300"),
    ("ttH_PTH_GT450", "ttH_PTH_GT300"),
    ("ggZH_ll_PTV_75_150", "ggZH_lep_PTV_75_150"),
    ("ggZH_nunu_PTV_75_150", "ggZH_lep_PTV_75_150"),
    ("ggZH_ll_PTV_150_250_GE1J", "ggZH_lep_PTV_150_250_GE1J"),
    ("ggZH_nunu_PTV_150_250_GE1J", "ggZH_lep_PTV_150_250_GE1J"),
    ("ggZH_ll_PTV_GT250", "ggZH_lep_PTV_GT250"),
    ("ggZH_nunu_PTV_GT250", "ggZH_lep_PTV_GT250"),
    (
        "ggZH_had_GE2J_MJJ_350_700_PTH_0_200_PTHJJ_0_25",
        "ggH_GE2J_MJJ_350_700_PTH_0_200_PTHJJ_0_25",
    ),
    (
        "ggZH_had_GE2J_MJJ_350_700_PTH_0_200_PTHJJ_GT25",
        "ggH_GE2J_MJJ_350_700_PTH_0_200_PTHJJ_GT25",
    ),
    (
        "ggZH_had_GE2J_MJJ_GT700_PTH_0_200_PTHJJ_0_25",
        "ggH_GE2J_MJJ_GT700_PTH_0_200_PTHJJ_0_25",
    ),
    (
        "ggZH_had_GE2J_MJJ_GT700_PTH_0_200_PTHJJ_GT25",
        "ggH_GE2J_MJJ_GT700_PTH_0_200_PTHJJ_GT25",
    ),
    (
        "ggZH_had_GE2J_MJJ_0_350_PTH_0_60",
        "ggH_GE2J_MJJ_0_350_PTH_0_60",
    ),
    (
        "ggZH_had_GE2J_MJJ_0_350_PTH_60_120",
        "ggH_GE2J_MJJ_0_350_PTH_60_120",
    ),
    (
        "ggZH_had_GE2J_MJJ_0_350_PTH_120_200",
        "ggH_GE2J_MJJ_0_350_PTH_120_200",
    ),
    ("ggZH_had_1J_PTH_0_60", "ggH_1J_PTH_0_60"),
    ("ggZH_had_1J_PTH_60_120", "ggH_1J_PTH_60_120"),
    ("ggZH_had_1J_PTH_120_200", "ggH_1J_PTH_120_200"),
    ("ggZH_had_0J_PTH_0_10", "ggH_0J_PTH_0_10"),
    ("ggZH_had_0J_PTH_GT10", "ggH_0J_PTH_GT10"),
    ("ggZH_had_PTH_200_300", "ggH_PTH_200_300"),
    ("ggZH_had_PTH_300_450", "ggH_PTH_300_450"),
    ("ggZH_had_PTH_450_650", "ggH_PTH_450_650"),
    ("ggZH_had_PTH_GT650", "ggH_PTH_GT650"),
    ("WH_lep_PTV_LT150", "WH_lep_PTV_0_75"),
    ("ZH_lep_PTV_LT150", "ZH_lep_PTV_0_75"),
    ("ggZH_lep_PTV_LT150", "ggZH_lep_PTV_0_75"),
    ("WH_lep_PTV_GT150", "WH_lep_PTV_150_250_0J"),
    ("ZH_lep_PTV_GT150", "ZH_lep_PTV_150_250_0J"),
    ("ggZH_lep_PTV_GT150", "ggZH_lep_PTV_150_250_0J"),
];

fn matches_bin_prefix(stripped: &str, bin_name: &str) -> bool {
    stripped == bin_name
        || (stripped.starts_with(bin_name)
            && stripped.as_bytes().get(bin_name.len()) == Some(&b'_'))
}

fn resolve_stage1_2_bin(stripped: &str, fine: bool) -> Option<String> {
    // 1. Check fine sub-bins first (longest match)
    let mut best_fine: Option<(&str, &str)> = None;
    for &(f_bin, c_bin) in STXS_STAGE1_2_FINE_MAP {
        if matches_bin_prefix(stripped, f_bin)
            && best_fine.is_none_or(|(prev, _)| f_bin.len() > prev.len())
        {
            best_fine = Some((f_bin, c_bin));
        }
    }
    if let Some((f_bin, c_bin)) = best_fine {
        return Some(if fine { f_bin } else { c_bin }.to_string());
    }

    // 2. Check standard Stage-1.2 bins (longest match)
    let mut best_std: Option<&str> = None;
    for &bin_name in STXS_STAGE1_2_BINS {
        if matches_bin_prefix(stripped, bin_name)
            && best_std.is_none_or(|prev| bin_name.len() > prev.len())
        {
            best_std = Some(bin_name);
        }
    }
    if let Some(b) = best_std {
        return Some(b.to_string());
    }

    // 3. Fallback for inclusive Stage-0 / unsplit processes (e.g. `ttH_hgg`, `ggH_hzz`, `VH_had_hbb`)
    let inclusive = [
        "ggZH_lep", "WH_lep", "ZH_lep", "VH_had", "WH_had", "ZH_had", "WPlusH", "WMinusH", "ggZH",
        "ggH", "qqH", "ttH", "WH", "ZH", "VH", "bbH", "tHq", "tHW", "tH",
    ];
    for &inc in &inclusive {
        if stripped == inc {
            return Some(inc.to_string());
        }
    }
    None
}

fn apply_stxs_stage1_2(
    model: &mut Model,
    options: &[String],
    fine_default: bool,
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut fine = fine_default;
    let mut float_fwd = false;
    let mut unmatched_one = false;
    let mut r_range = (0.0, 10.0);
    let mut mh_range: Option<(f64, f64)> = None;
    let mut merge_rules: Vec<(String, Vec<Regex>)> = Vec::new();
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if po == "fine" {
            fine = true;
        } else if let Some(v) = po.strip_prefix("fine=") {
            fine = parse_bool_val(po, v)?;
        } else if po == "floatFwd" {
            float_fwd = true;
        } else if let Some(v) = po.strip_prefix("floatFwd=") {
            float_fwd = parse_bool_val(po, v)?;
        } else if let Some(v) = po.strip_prefix("unmatched=") {
            unmatched_one = v.trim() == "1";
            if !unmatched_one {
                return Err(format!(
                    "STXSModels:stage1_2: unmatched= only supports '1' (scale unmatched by 1), got '{v}'"
                ));
            }
        } else if let Some(v) = po.strip_prefix("rRange=") {
            r_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else if let Some(rest) = po.strip_prefix("merge=") {
            let Some((poi_name, pats_str)) = rest.split_once('=') else {
                return Err(format!(
                    "STXSModels:stage1_2: merge option '{po}' must have syntax 'merge=<poi>=<pat1>,<pat2>,...'"
                ));
            };
            let poi_trimmed = poi_name.trim();
            if poi_trimmed.is_empty() {
                return Err(format!("STXSModels:stage1_2: empty POI name in '{po}'"));
            }
            let mut regexes = Vec::new();
            for pat in pats_str.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                regexes.push(glob_to_regex(pat)?);
            }
            if regexes.is_empty() {
                return Err(format!("STXSModels:stage1_2: empty pattern list in '{po}'"));
            }
            merge_rules.push((poi_trimmed.to_string(), regexes));
        } else {
            return Err(format!(
                "STXSModels:stage1_2: unknown physics option '{po}'"
            ));
        }
    }

    let mut poi_map: HashMap<String, usize> = HashMap::new();
    let mut pois: Vec<usize> = Vec::new();
    let n_cells = model.cells.len();

    for i in 0..n_cells {
        if !model.is_signal[i] {
            model.structure_mut().cell_yield_scale[i] = YieldScale::One;
            continue;
        }
        let ch = model.channel_of[model.cell_bin[i]].clone();
        let proc_name = model.cells[i].1.clone();
        let stripped = strip_stxs_process_suffixes(&proc_name);

        let is_fwd = stripped
            .rsplit('_')
            .next()
            .is_some_and(|s| s.eq_ignore_ascii_case("fwdh"));
        if is_fwd && !float_fwd {
            model.structure_mut().cell_yield_scale[i] = YieldScale::One;
            if verbose {
                notes.push(format!("{ch}/{proc_name} (fwdH) -> 1"));
            }
            continue;
        }

        // Check custom merge rules first (matches either full proc_name or stripped bin name)
        let mut custom_poi: Option<String> = None;
        for (target_poi, regexes) in &merge_rules {
            if regexes
                .iter()
                .any(|re| re.is_match(&stripped) || re.is_match(&proc_name))
            {
                custom_poi = Some(target_poi.clone());
                break;
            }
        }

        let poi_name = if let Some(cp) = custom_poi {
            cp
        } else if is_fwd {
            format!("r_{stripped}")
        } else if let Some(bin) = resolve_stage1_2_bin(&stripped, fine) {
            format!("r_{bin}")
        } else if unmatched_one {
            notes.push(format!(
                "WARNING: STXSModels:stage1_2: unmatched process {ch}/{proc_name} scaled by 1"
            ));
            model.structure_mut().cell_yield_scale[i] = YieldScale::One;
            continue;
        } else {
            return Err(format!(
                "STXSModels:stage1_2: process '{proc_name}' (stripped '{stripped}') in {ch} \
                 does not match any Stage-1.2 STXS bin (use --PO merge=<poi>=<glob> or --PO unmatched=1)"
            ));
        };

        let idx = if let Some(&existing) = poi_map.get(&poi_name) {
            existing
        } else {
            let init = 1.0_f64.clamp(r_range.0, r_range.1);
            let (idx, added) = ensure_parameter(model, &poi_name, init, r_range, false, true)?;
            if added {
                added_params.push(poi_name.clone());
            }
            poi_map.insert(poi_name.clone(), idx);
            pois.push(idx);
            idx
        };
        model.structure_mut().cell_yield_scale[i] = YieldScale::Param(idx);
        if verbose {
            notes.push(format!("{ch}/{proc_name} -> {poi_name}"));
        }
    }

    if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) =
            ensure_parameter(model, "MH", 125.09_f64.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        pois.push(mh_idx);
        warn_if_dead_mh(model, mh_idx, "STXSModels:stage1_2", lo, hi, &mut notes);
    }

    if !pois.is_empty() {
        model.redefine_pois(pois)?;
    }
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: if fine {
            "STXSModels:stage1_2_fine"
        } else {
            "STXSModels:stage1_2"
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

// --- 8i. `HiggsWidth:higgswidth` & `FloatingHiggsWidth:floatingHiggsWidth` ---

/// Classify a process name for `HiggsWidth:higgswidth` (`HiggsWidth.py:25-80`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HiggsWidthRole {
    GgHS,
    GgHB,
    GgHSbi,
    GgHI,
    QqHS,
    QqHB,
    QqHSbi,
    QqHI,
    OnShellF,
    OnShellV,
    Background,
}

fn classify_higgs_width_proc(proc_name: &str, is_signal: bool) -> HiggsWidthRole {
    if proc_name == "ggH_sbi" || proc_name.starts_with("ggH_sbi_") {
        HiggsWidthRole::GgHSbi
    } else if proc_name == "ggH_s" || proc_name.starts_with("ggH_s_") {
        HiggsWidthRole::GgHS
    } else if proc_name == "ggH_b" || proc_name.starts_with("ggH_b_") {
        HiggsWidthRole::GgHB
    } else if proc_name == "ggH_i" || proc_name.starts_with("ggH_i_") {
        HiggsWidthRole::GgHI
    } else if proc_name == "qqH_sbi" || proc_name.starts_with("qqH_sbi_") {
        HiggsWidthRole::QqHSbi
    } else if proc_name == "qqH_s" || proc_name.starts_with("qqH_s_") {
        HiggsWidthRole::QqHS
    } else if proc_name == "qqH_b" || proc_name.starts_with("qqH_b_") {
        HiggsWidthRole::QqHB
    } else if proc_name == "qqH_i" || proc_name.starts_with("qqH_i_") {
        HiggsWidthRole::QqHI
    } else if matches!(proc_name, "ggH" | "ttH") {
        HiggsWidthRole::OnShellF
    } else if matches!(proc_name, "qqH" | "WH" | "ZH" | "VH") {
        HiggsWidthRole::OnShellV
    } else if is_signal {
        let head = proc_name.split('_').next().unwrap_or(proc_name);
        match head {
            "ggH" | "ttH" | "bbH" | "tHq" | "tHW" => HiggsWidthRole::OnShellF,
            "qqH" | "WH" | "WPlusH" | "WMinusH" | "ZH" | "VH" | "ggZH" => HiggsWidthRole::OnShellV,
            _ => HiggsWidthRole::Background,
        }
    } else {
        HiggsWidthRole::Background
    }
}

fn apply_higgs_width(model: &mut Model, options: &[String]) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut ggsm_fixed = false;
    let mut rvrf_fixed = false;
    let mut ggsm_rvrf_fixed = false;
    let mut has_ac_fai1 = false;
    let mut forbid_pmf = false;
    let mut _is_2l2nu = false;
    let mut use_rv_over_rf = false;
    let mut mu_offshell = false;
    let mut float_kbkg = false;
    let mut ggsm_range = (0.0, 50.0);
    let mut r_range = (0.0, 100.0);
    let mut rv_range = (0.0, 100.0);
    let mut rf_range = (0.0, 100.0);
    let mut kbkg_range = (0.0, 2.0);
    let mut mh_range: Option<(f64, f64)> = None;
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if po == "GGsmRVRFfixed" || po == "GGsmRVRFfixed=1" {
            ggsm_rvrf_fixed = true;
        } else if po == "GGsmfixed" || po == "GGsmfixed=1" {
            ggsm_fixed = true;
        } else if po == "RVRFfixed" || po == "RVRFfixed=1" {
            rvrf_fixed = true;
        } else if po == "is2l2nu" || po == "is2l2nu=1" {
            _is_2l2nu = true;
        } else if po == "useRVoverRF" || po == "useRVoverRF=1" {
            use_rv_over_rf = true;
        } else if po == "ACfai1" || po == "ACfai1=1" {
            has_ac_fai1 = true;
        } else if po == "ACfai1,forbidPMF" || po == "ACfai1:forbidPMF" {
            has_ac_fai1 = true;
            forbid_pmf = true;
        } else if po == "forbidPMF" || po == "forbidPMF=1" {
            forbid_pmf = true;
        } else if po == "muOffshell" || po == "muOffshell=1" {
            mu_offshell = true;
            ggsm_fixed = true;
        } else if po == "floatKbkg" {
            float_kbkg = true;
        } else if let Some(v) = po.strip_prefix("floatKbkg=") {
            float_kbkg = parse_bool_val(po, v)?;
        } else if let Some(v) = po.strip_prefix("GGsmRange=") {
            ggsm_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("RRange=") {
            r_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("RVRange=") {
            rv_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("RFRange=") {
            rf_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("kbkgRange=") {
            kbkg_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else {
            return Err(format!("HiggsWidth: unknown physics option '{po}'"));
        }
    }

    let kbkg_preexisting = model.names.iter().any(|n| n == "CMS_widthH_kbkg");
    let fai1_preexisting = model.names.iter().any(|n| n == "CMS_zz4l_fai1");

    // Determine constant flags exactly matching Combine `HiggsWidth.py:140-165`
    let ggsm_const = ggsm_fixed || ggsm_rvrf_fixed;
    let r_const = if ggsm_fixed {
        !use_rv_over_rf
    } else if ggsm_rvrf_fixed {
        false
    } else {
        !rvrf_fixed && !use_rv_over_rf
    };
    let rv_const = ggsm_rvrf_fixed || (!ggsm_fixed && rvrf_fixed);
    let rf_const = if ggsm_fixed {
        use_rv_over_rf
    } else if ggsm_rvrf_fixed {
        true
    } else {
        rvrf_fixed || use_rv_over_rf
    };
    let kbkg_const = !kbkg_preexisting && !float_kbkg;

    let (r_cap_idx, a_r) = ensure_parameter(
        model,
        "R",
        1.0_f64.clamp(r_range.0, r_range.1),
        r_range,
        r_const,
        true,
    )?;
    let (rv_cap_idx, a_rv) = ensure_parameter(
        model,
        "RV",
        1.0_f64.clamp(rv_range.0, rv_range.1),
        rv_range,
        rv_const,
        true,
    )?;
    let (rf_cap_idx, a_rf) = ensure_parameter(
        model,
        "RF",
        1.0_f64.clamp(rf_range.0, rf_range.1),
        rf_range,
        rf_const,
        true,
    )?;
    let (ggsm_idx, a_gg) = ensure_parameter(
        model,
        "CMS_zz4l_GGsm",
        1.0_f64.clamp(ggsm_range.0, ggsm_range.1),
        ggsm_range,
        ggsm_const,
        true,
    )?;
    let (kbkg_idx, a_kb) = ensure_parameter(
        model,
        "CMS_widthH_kbkg",
        1.0_f64.clamp(kbkg_range.0, kbkg_range.1),
        kbkg_range,
        kbkg_const,
        !kbkg_preexisting,
    )?;
    for (added, name) in [
        (a_r, "R"),
        (a_rv, "RV"),
        (a_rf, "RF"),
        (a_gg, "CMS_zz4l_GGsm"),
        (a_kb, "CMS_widthH_kbkg"),
    ] {
        if added {
            added_params.push(name.into());
        }
    }

    let mut extra_aux: Vec<usize> = vec![r_cap_idx, rv_cap_idx, rf_cap_idx, kbkg_idx];
    let (r_lo_idx, rv_lo_idx, rf_lo_idx) = if mu_offshell {
        let (ir, ar) = ensure_parameter(model, "r", 1.0, r_range, false, true)?;
        let (irv, arv) = ensure_parameter(model, "rv", 1.0, rv_range, false, true)?;
        let (irf, arf) = ensure_parameter(model, "rf", 1.0, rf_range, false, true)?;
        if ar {
            added_params.push("r".into());
        }
        if arv {
            added_params.push("rv".into());
        }
        if arf {
            added_params.push("rf".into());
        }
        extra_aux.extend_from_slice(&[ir, irv, irf]);
        (Some(ir), Some(irv), Some(irf))
    } else {
        (None, None, None)
    };

    let mut pois: Vec<usize> = if ggsm_fixed {
        if use_rv_over_rf {
            vec![rv_cap_idx, r_cap_idx]
        } else {
            vec![rv_cap_idx, rf_cap_idx]
        }
    } else if ggsm_rvrf_fixed {
        vec![r_cap_idx]
    } else {
        vec![ggsm_idx]
    };

    if has_ac_fai1 {
        let fai1_bounds = if forbid_pmf { (0.0, 1.0) } else { (-1.0, 1.0) };
        let (fai1_idx, af) =
            ensure_parameter(model, "CMS_zz4l_fai1", 0.0, fai1_bounds, false, true)?;
        if af {
            added_params.push("CMS_zz4l_fai1".into());
        }
        pois.push(fai1_idx);
    } else if fai1_preexisting {
        let _ = ensure_parameter(model, "CMS_zz4l_fai1", 0.0, (-1.0, 1.0), true, true)?;
    }

    // Detect whether ggH / qqH use Combine's S/B/SBI templates (`ggH_sbi`) or direct S/I/B (`ggH_i`)
    let roles: Vec<HiggsWidthRole> = (0..model.cells.len())
        .map(|i| classify_higgs_width_proc(&model.cells[i].1, model.is_signal[i]))
        .collect();
    let has_ggh_sbi = roles.contains(&HiggsWidthRole::GgHSbi);
    let has_ggh_i = roles.contains(&HiggsWidthRole::GgHI);
    let has_qqh_sbi = roles.contains(&HiggsWidthRole::QqHSbi);
    let has_qqh_i = roles.contains(&HiggsWidthRole::QqHI);
    let ggh_direct_sib = has_ggh_i && !has_ggh_sbi;
    let qqh_direct_sib = has_qqh_i && !has_qqh_sbi;

    let helpers = HashMap::new();
    let (ggh_s_scale, ggh_b_scale, ggh_sbi_scale, ggh_i_scale) = if ggh_direct_sib {
        let (es, as_) = compile_named_expr("R * CMS_zz4l_GGsm * RF", &helpers, model)?;
        let (ei, ai) = compile_named_expr(
            "sqrt(R * CMS_zz4l_GGsm * CMS_widthH_kbkg * RF)",
            &helpers,
            model,
        )?;
        let (ss, _) = expr_to_yield_scale(model, "ggH_s_direct", es, as_)?;
        let (si, _) = expr_to_yield_scale(model, "ggH_i_direct", ei, ai)?;
        (ss, YieldScale::Param(kbkg_idx), si, si)
    } else {
        // Exact Combine `HiggsWidth.py:181-183`
        let (es, as_) = compile_named_expr(
            "R * CMS_zz4l_GGsm * RF - sqrt(R * CMS_zz4l_GGsm * CMS_widthH_kbkg * RF)",
            &helpers,
            model,
        )?;
        let (eb, ab) = compile_named_expr(
            "CMS_widthH_kbkg - sqrt(R * CMS_zz4l_GGsm * CMS_widthH_kbkg * RF)",
            &helpers,
            model,
        )?;
        let (esbi, asbi) = compile_named_expr(
            "sqrt(R * CMS_zz4l_GGsm * CMS_widthH_kbkg * RF)",
            &helpers,
            model,
        )?;
        let (ss, _) = expr_to_yield_scale(model, "ggH_s_func", es, as_)?;
        let (sb, _) = expr_to_yield_scale(model, "ggH_b_func", eb, ab)?;
        let (ssbi, _) = expr_to_yield_scale(model, "ggH_sbi_func", esbi, asbi)?;
        (ss, sb, ssbi, ssbi)
    };

    let (qqh_s_scale, qqh_b_scale, qqh_sbi_scale, qqh_i_scale) = if qqh_direct_sib {
        let (es, as_) = compile_named_expr("R * CMS_zz4l_GGsm * RV", &helpers, model)?;
        let (ei, ai) = compile_named_expr("sqrt(R * CMS_zz4l_GGsm * RV)", &helpers, model)?;
        let (ss, _) = expr_to_yield_scale(model, "qqH_s_direct", es, as_)?;
        let (si, _) = expr_to_yield_scale(model, "qqH_i_direct", ei, ai)?;
        (ss, YieldScale::One, si, si)
    } else {
        // Exact Combine `HiggsWidth.py:185-187`
        let (es, as_) = compile_named_expr(
            "R * CMS_zz4l_GGsm * RV - sqrt(R * CMS_zz4l_GGsm * RV)",
            &helpers,
            model,
        )?;
        let (eb, ab) = compile_named_expr("1.0 - sqrt(R * CMS_zz4l_GGsm * RV)", &helpers, model)?;
        let (esbi, asbi) = compile_named_expr("sqrt(R * CMS_zz4l_GGsm * RV)", &helpers, model)?;
        let (ss, _) = expr_to_yield_scale(model, "qqH_s_func", es, as_)?;
        let (sb, _) = expr_to_yield_scale(model, "qqH_b_func", eb, ab)?;
        let (ssbi, _) = expr_to_yield_scale(model, "qqH_sbi_func", esbi, asbi)?;
        (ss, sb, ssbi, ssbi)
    };

    // On-shell V/F scales matching `HiggsWidth.py:38-79, 189-194`
    let onshell_f_scale = if use_rv_over_rf || rvrf_fixed || ggsm_rvrf_fixed {
        if let Some(ir) = r_lo_idx {
            YieldScale::Param(ir)
        } else {
            YieldScale::Param(r_cap_idx)
        }
    } else if let Some(irf) = rf_lo_idx {
        YieldScale::Param(irf)
    } else {
        YieldScale::Param(rf_cap_idx)
    };

    let onshell_v_scale = if use_rv_over_rf {
        if rvrf_fixed || ggsm_rvrf_fixed {
            if let Some(ir) = r_lo_idx {
                YieldScale::Param(ir)
            } else {
                YieldScale::Param(r_cap_idx)
            }
        } else if mu_offshell {
            let (e, a) = compile_named_expr("r * rv", &helpers, model)?;
            expr_to_yield_scale(model, "rrv", e, a)?.0
        } else {
            let (e, a) = compile_named_expr("R * RV", &helpers, model)?;
            expr_to_yield_scale(model, "RRV", e, a)?.0
        }
    } else if rvrf_fixed || ggsm_rvrf_fixed {
        if let Some(ir) = r_lo_idx {
            YieldScale::Param(ir)
        } else {
            YieldScale::Param(r_cap_idx)
        }
    } else if let Some(irv) = rv_lo_idx {
        YieldScale::Param(irv)
    } else {
        YieldScale::Param(rv_cap_idx)
    };

    for (i, role) in roles.into_iter().enumerate() {
        let scale = match role {
            HiggsWidthRole::GgHS => ggh_s_scale,
            HiggsWidthRole::GgHB => ggh_b_scale,
            HiggsWidthRole::GgHSbi => ggh_sbi_scale,
            HiggsWidthRole::GgHI => ggh_i_scale,
            HiggsWidthRole::QqHS => qqh_s_scale,
            HiggsWidthRole::QqHB => qqh_b_scale,
            HiggsWidthRole::QqHSbi => qqh_sbi_scale,
            HiggsWidthRole::QqHI => qqh_i_scale,
            HiggsWidthRole::OnShellF => onshell_f_scale,
            HiggsWidthRole::OnShellV => onshell_v_scale,
            HiggsWidthRole::Background => YieldScale::One,
        };
        model.structure_mut().cell_yield_scale[i] = scale;
        if verbose && role != HiggsWidthRole::Background {
            let ch = &model.channel_of[model.cell_bin[i]];
            let p = &model.cells[i].1;
            notes.push(format!("{ch}/{p} -> {role:?}"));
        }
    }

    if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) =
            ensure_parameter(model, "MH", 125.09_f64.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        pois.push(mh_idx);
        warn_if_dead_mh(model, mh_idx, "HiggsWidth", lo, hi, &mut notes);
    }

    model.redefine_pois(pois)?;
    let mut freeze_candidates = old_pois;
    freeze_candidates.extend(extra_aux);
    freeze_unused_params(model, &freeze_candidates);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "HiggsWidth:higgswidth".into(),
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

fn apply_floating_higgs_width(
    model: &mut Model,
    options: &[String],
    default_mass: Option<f64>,
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut width_range = (0.001, 5000.0);
    let mut r_mode = "poi".to_string();
    let mut r_range = (0.0, 10.0);
    let mut mh_range: Option<(f64, f64)> = None;
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if let Some(v) = po.strip_prefix("higgsWidthRange=") {
            width_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("signalStrengthMode=") {
            r_mode = v.trim().to_string();
        } else if let Some(v) = po.strip_prefix("rRange=") {
            r_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else {
            return Err(format!("floatingHiggsWidth: unknown physics option '{po}'"));
        }
    }

    let r_init = 1.0_f64.clamp(r_range.0, r_range.1);
    let (r_idx, ar) = ensure_parameter(model, "r", r_init, r_range, false, true)?;
    if ar {
        added_params.push("r".into());
    }
    let mut pois = Vec::new();
    if r_mode == "poi" {
        pois.push(r_idx);
    } else if r_mode != "nuisance" {
        return Err(format!(
            "floatingHiggsWidth: signalStrengthMode must be 'poi' or 'nuisance', got '{r_mode}'"
        ));
    }

    let ref_mass = default_mass.unwrap_or(125.09);
    if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) =
            ensure_parameter(model, "MH", ref_mass.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        pois.push(mh_idx);
    }

    let sm_width = sm_higgs_total_width(ref_mass.clamp(120.0, 130.0))
        .map(|(w, _)| w)
        .unwrap_or(0.004088);
    let w_init = sm_width.clamp(width_range.0, width_range.1);
    let (w_idx, aw) = ensure_parameter(model, "HiggsDecayWidth", w_init, width_range, false, true)?;
    if aw {
        added_params.push("HiggsDecayWidth".into());
    }
    pois.push(w_idx);

    for i in 0..model.cells.len() {
        let scale = if model.is_signal[i] {
            YieldScale::Param(r_idx)
        } else {
            YieldScale::One
        };
        model.structure_mut().cell_yield_scale[i] = scale;
    }
    if verbose {
        notes.push(format!(
            "floatingHiggsWidth: rMode={r_mode}, HiggsDecayWidth in [{}, {}]",
            width_range.0, width_range.1
        ));
    }

    model.redefine_pois(pois)?;
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "floatingHiggsWidth".into(),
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

// --- 8j. `TrilinearCouplingModels:trilinearHiggskVkF` ---

/// NLO EW single-Higgs production `C1` and `EWK` coefficients from Combine
/// `TrilinearCouplingModels.py:147-176` (Degrassi et al., arXiv:1607.04251 Tab. 2 & arXiv:1709.08649 Eq. 18).
fn trilinear_prod_c1_ewk(prod: &str, energy: &str) -> Option<(f64, f64)> {
    let ewk = match prod {
        "ggH" => 1.049,
        "qqH" => 0.932,
        "WH" => 0.93,
        "ZH" => 0.947,
        "ttH" => 1.014,
        _ => return None,
    };
    let c1 = match (energy, prod) {
        ("7TeV", "ggH") => 0.66e-2,
        ("7TeV", "qqH") => 0.65e-2,
        ("7TeV", "WH") => 1.06e-2,
        ("7TeV", "ZH") => 1.23e-2,
        ("7TeV", "ttH") => 3.87e-2,

        ("8TeV", "ggH") => 0.66e-2,
        ("8TeV", "qqH") => 0.65e-2,
        ("8TeV", "WH") => 1.05e-2,
        ("8TeV", "ZH") => 1.22e-2,
        ("8TeV", "ttH") => 3.78e-2,

        (_, "ggH") => 0.66e-2,
        (_, "qqH") => 0.64e-2,
        (_, "WH") => 1.03e-2,
        (_, "ZH") => 1.19e-2,
        (_, "ttH") => 3.51e-2,
        _ => return None,
    };
    Some((c1, ewk))
}

/// NLO EW partial-width `C1_dec` coefficients from Combine `TrilinearCouplingModels.py:74-83`
/// (arXiv:1709.08649 Eq. 22).
fn trilinear_decay_c1(decay: &str) -> f64 {
    match decay {
        "hgg" => 0.49e-2,
        "hzz" => 0.83e-2,
        "hww" => 0.73e-2,
        "hgluglu" => 0.66e-2,
        _ => 0.0,
    }
}

fn apply_trilinear_kvkf(
    model: &mut Model,
    options: &[String],
    default_mass: Option<f64>,
) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut mass = default_mass.unwrap_or(125.09);
    let mut energy = "13TeV".to_string();
    let mut kv_range = (0.0, 2.0);
    let mut kf_range = (-2.0, 2.0);
    let mut kl_range = (-20.0, 20.0);
    let mut mh_range: Option<(f64, f64)> = None;
    let mut bru_opt: Option<bool> = None;
    let mut fix_kv = false;
    let mut fix_kf = false;
    let mut custom_pois: Option<Vec<String>> = None;
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if let Some(res) = parse_bru_option(po) {
            bru_opt = Some(res.map_err(|e| format!("trilinearHiggskVkF: {e}"))?);
        } else if let Some(v) = po.strip_prefix("mass=") {
            mass = parse_f64_or_inf(v)?;
        } else if let Some(v) = po.strip_prefix("energy=") {
            energy = v.to_string();
        } else if let Some(v) = po
            .strip_prefix("kVRange=")
            .or_else(|| po.strip_prefix("cVRange="))
        {
            kv_range = parse_range_pair(v)?;
        } else if let Some(v) = po
            .strip_prefix("kFRange=")
            .or_else(|| po.strip_prefix("cFRange="))
        {
            kf_range = parse_range_pair(v)?;
        } else if let Some(v) = po
            .strip_prefix("klRange=")
            .or_else(|| po.strip_prefix("kappaLambdaRange="))
        {
            kl_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else if po == "fixKV" || po == "fixKV=1" {
            fix_kv = true;
        } else if po == "fixKF" || po == "fixKF=1" {
            fix_kf = true;
        } else if let Some(v) = po.strip_prefix("pois=") {
            custom_pois = Some(
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect(),
            );
        } else {
            return Err(format!("trilinearHiggskVkF: unknown physics option '{po}'"));
        }
    }

    let do_bru = match bru_opt {
        Some(v) => v,
        None => {
            if model_has_bru_nuisances(model) {
                true
            } else {
                notes.push(
                    "WARNING: trilinearHiggskVkF: partial-width theoretical uncertainty nuisances (Combine default BRU=1) \
                     are not enabled because the card declares no BRU nuisances; running with BRU=0 \
                     (pass BRU=1 to create/enable YR4 BRU nuisances or BRU=0 to silence)"
                        .into(),
                );
                false
            }
        }
    };
    let bru_map = if do_bru {
        Some(setup_yr4_bru_nuisances(model, &mut added_params)?)
    } else {
        None
    };

    let (kv_idx, a1) = ensure_parameter(
        model,
        "kappa_V",
        1.0_f64.clamp(kv_range.0, kv_range.1),
        kv_range,
        fix_kv,
        true,
    )?;
    let (kf_idx, a2) = ensure_parameter(
        model,
        "kappa_F",
        1.0_f64.clamp(kf_range.0, kf_range.1),
        kf_range,
        fix_kf,
        true,
    )?;
    let (kl_idx, a3) = ensure_parameter(
        model,
        "kappa_lambda",
        1.0_f64.clamp(kl_range.0, kl_range.1),
        kl_range,
        false,
        true,
    )?;
    if a1 {
        added_params.push("kappa_V".into());
    }
    if a2 {
        added_params.push("kappa_F".into());
    }
    if a3 {
        added_params.push("kappa_lambda".into());
    }

    let mut pois = if let Some(explicit) = custom_pois {
        let mut out = Vec::new();
        for pname in explicit {
            let idx = model
                .names
                .iter()
                .position(|n| n == &pname)
                .ok_or_else(|| format!("trilinearHiggskVkF: unknown POI '{pname}'"))?;
            out.push(idx);
        }
        out
    } else {
        let mut p = Vec::new();
        if !fix_kv {
            p.push(kv_idx);
        }
        if !fix_kf {
            p.push(kf_idx);
        }
        p.push(kl_idx);
        p
    };

    let mh_poi = if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) =
            ensure_parameter(model, "MH", mass.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        pois.push(mh_idx);
        Some((mh_idx, lo, hi))
    } else {
        None
    };
    let floating_mh = mh_poi.is_some();
    let ast_helpers = if let Some((mh_idx, _, _)) = mh_poi {
        build_mh_br_ast_helpers(mh_idx)?
    } else {
        HashMap::new()
    };

    // Wavefunction renormalization constant dZ_H (`TrilinearCouplingModels.py:176`)
    const DZH: f64 = -1.536e-3;

    let (_, default_warns) = SmHiggsParams::for_mass_energy(mass, &energy)?;
    for w in default_warns {
        if !notes.contains(&w) {
            notes.push(w);
        }
    }

    let build_tri_helpers = |tbl: &SmHiggsParams, cell_energy: &str| -> HashMap<String, String> {
        let mut h = build_kappa_helpers(
            tbl,
            "kappa_V",
            "kappa_V",
            "kappa_F",
            "kappa_F",
            "kappa_F",
            "kappa_F",
            "kappa_F",
            None,
            None,
            None,
            None,
            None,
            bru_map.as_ref(),
            floating_mh,
        );

        // Partial widths with NLO EW trilinear shift: `pw_kl_d = pw_d + (kappa_lambda - 1) * C1_dec[d]`
        for &(dec, _) in YR4_SM_BR_ORDER {
            let c1 = trilinear_decay_c1(dec);
            if c1 != 0.0 {
                h.insert(
                    format!("pw_kl_{dec}"),
                    format!("(pw_{dec} + (kappa_lambda - 1.0) * ({c1:.15e}))"),
                );
            } else {
                h.insert(format!("pw_kl_{dec}"), format!("pw_{dec}"));
            }
        }

        // Total width normalized to SM (`TrilinearCouplingModels.py:113`)
        let (br_sum_sym, num) = if floating_mh {
            (
                "(sm_br_hbb + sm_br_htt + sm_br_hmm + sm_br_hcc + sm_br_hss \
                  + sm_br_hgluglu + sm_br_hgg + sm_br_hzg + sm_br_hww + sm_br_hzz)"
                    .to_string(),
                "sm_br_hbb*pw_kl_hbb*bru_hbb + sm_br_htt*pw_kl_htt*bru_htt + sm_br_hmm*pw_kl_hmm*bru_hmm \
                 + sm_br_hcc*pw_kl_hcc*bru_hcc + sm_br_hss*pw_kl_hss*bru_hss \
                 + sm_br_hgluglu*pw_kl_hgluglu*bru_hgluglu + sm_br_hgg*pw_kl_hgg*bru_hgg \
                 + sm_br_hzg*pw_kl_hzg*bru_hzg + sm_br_hww*pw_kl_hww*bru_hww + sm_br_hzz*pw_kl_hzz*bru_hzz"
                    .to_string(),
            )
        } else {
            let br_sum = tbl.sum_sm_br();
            let num = format!(
                "({:.15e})*pw_kl_hbb*bru_hbb + ({:.15e})*pw_kl_htt*bru_htt + ({:.15e})*pw_kl_hmm*bru_hmm \
                 + ({:.15e})*pw_kl_hcc*bru_hcc + ({:.15e})*pw_kl_hss*bru_hss \
                 + ({:.15e})*pw_kl_hgluglu*bru_hgluglu + ({:.15e})*pw_kl_hgg*bru_hgg \
                 + ({:.15e})*pw_kl_hzg*bru_hzg + ({:.15e})*pw_kl_hww*bru_hww + ({:.15e})*pw_kl_hzz*bru_hzz",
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
            (format!("({br_sum:.15e})"), num)
        };
        h.insert("kl_Gscal_tot".into(), format!("({num}) / ({br_sum_sym})"));

        // Production scaling with NLO EW trilinear correction (`TrilinearCouplingModels.py:180-215`)
        let dz_denom = format!("(1.0 - (kappa_lambda^2 - 1.0) * ({DZH:.15e}))");
        for prod in ["ggH", "qqH", "WH", "ZH", "ttH"] {
            if let Some((c1, ewk)) = trilinear_prod_c1_ewk(prod, cell_energy) {
                let ratio = c1 / ewk;
                h.insert(
                    format!("xs_kl_{prod}"),
                    format!("(xs_{prod} + (kappa_lambda - 1.0) * ({ratio:.15e})) / {dz_denom}"),
                );
            }
        }
        let vh_den = 1.0 + tbl.r_vh;
        h.insert(
            "xs_kl_VH".into(),
            format!(
                "(xs_kl_WH + ({:.15e}) * xs_kl_ZH) / ({:.15e})",
                tbl.r_vh, vh_den
            ),
        );
        for prod in ["ggZH", "tHq", "tHW", "bbH"] {
            h.insert(format!("xs_kl_{prod}"), format!("xs_{prod}"));
        }
        h
    };

    let mut cache: HashMap<String, HashMap<String, String>> = HashMap::new();
    let n_cells = model.cells.len();
    for i in 0..n_cells {
        if !model.is_signal[i] {
            model.structure_mut().cell_yield_scale[i] = YieldScale::One;
            continue;
        }
        let ch = model.channel_of[model.cell_bin[i]].clone();
        let proc_name = model.cells[i].1.clone();
        let (prod, decay_opt, cell_energy) = parse_higgs_prod_dec(&ch, &proc_name, &energy)?;
        let decay = decay_opt.ok_or_else(|| {
            format!("trilinearHiggskVkF: could not determine Higgs decay mode for {ch}/{proc_name}")
        })?;
        if decay == "hinv" {
            return Err(format!(
                "trilinearHiggskVkF: decay mode 'hinv' in {ch}/{proc_name} is not supported"
            ));
        }
        if !cache.contains_key(&cell_energy) {
            let (tbl, warns) = SmHiggsParams::for_mass_energy(mass, &cell_energy)?;
            for w in warns {
                if !notes.contains(&w) {
                    notes.push(w);
                }
            }
            if !matches!(cell_energy.as_str(), "7TeV" | "8TeV" | "13TeV") {
                let w = format!(
                    "WARNING: trilinearHiggskVkF: NLO EW C1_prod coefficients at {cell_energy} use 13 TeV table"
                );
                if !notes.contains(&w) {
                    notes.push(w);
                }
            }
            cache.insert(cell_energy.clone(), build_tri_helpers(&tbl, &cell_energy));
        }
        let helpers = &cache[&cell_energy];
        let formula = format!("xs_kl_{prod} * pw_kl_{decay} * bru_{decay} / kl_Gscal_tot");
        let (expr, args) = compile_named_expr_with_ast(&formula, helpers, &ast_helpers, model)?;
        let (scale, _) = expr_to_yield_scale(
            model,
            format!("kVkFkl_{prod}_{decay}_{cell_energy}"),
            expr,
            args,
        )?;
        model.structure_mut().cell_yield_scale[i] = scale;
        if verbose {
            notes.push(format!(
                "{ch}/{proc_name} ({prod}, {decay}, {cell_energy}) -> {formula}"
            ));
        }
    }

    if let Some((mh_idx, lo, hi)) = mh_poi {
        warn_if_dead_mh(model, mh_idx, "trilinearHiggskVkF", lo, hi, &mut notes);
    }

    model.redefine_pois(pois)?;
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "trilinearHiggskVkF".into(),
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

// --- 8k. `HHModel` / `HHModelPinv` (Di-Higgs ggF + VBF Interference Model) ---

/// Parse CMS HH coupling number tokens such as `2p45`, `0p5`, `m1`, `m1p5`, `-1.5`, `1`.
fn parse_hh_num_token(raw: &str) -> Result<f64, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("empty HH coupling token".into());
    }
    let normalized = if let Some(rest) = s.strip_prefix('m') {
        format!("-{}", rest.replace('p', "."))
    } else if let Some(rest) = s.strip_prefix("neg") {
        format!("-{}", rest.replace('p', "."))
    } else {
        s.replace('p', ".")
    };
    normalized
        .parse::<f64>()
        .map_err(|_| format!("cannot parse HH coupling token '{raw}'"))
}

/// Canonical bit key for deduplicating floating-point coupling tuples across channels/decays.
fn f64_key(v: f64) -> u64 {
    let clean = if v == 0.0 {
        0.0
    } else {
        (v * 1e9).round() * 1e-9
    };
    clean.to_bits()
}

#[derive(Debug, Clone, Copy)]
enum HhCellKind {
    GgfSample { kl: f64, kt: f64 },
    VbfSample { cv: f64, c2v: f64, kl: f64 },
    GgfDiagram(&'static str), // "box", "tri", "int"
    VbfDiagram(&'static str), // "CV4", "C2V2", "CV2kl2", "CV2C2V", "CV3kl", "CVC2Vkl"
}

fn classify_hh_process(
    proc_name: &str,
    ggf_explicit: &HashMap<String, (f64, f64)>,
    vbf_explicit: &HashMap<String, (f64, f64, f64)>,
) -> Result<Option<HhCellKind>, String> {
    if let Some(&(kl, kt)) = ggf_explicit.get(proc_name) {
        return Ok(Some(HhCellKind::GgfSample { kl, kt }));
    }
    if let Some(&(cv, c2v, kl)) = vbf_explicit.get(proc_name) {
        return Ok(Some(HhCellKind::VbfSample { cv, c2v, kl }));
    }
    let lower = proc_name.to_ascii_lowercase();
    let is_ggf = lower.starts_with("gghh") || lower.starts_with("ggf_hh");
    let is_vbf =
        lower.starts_with("qqhh") || lower.starts_with("vbfhh") || lower.starts_with("vbf_hh");

    if is_ggf {
        // Direct diagram templates
        let tokens: Vec<&str> = lower.split('_').collect();
        if tokens.contains(&"box") {
            return Ok(Some(HhCellKind::GgfDiagram("box")));
        }
        if tokens.contains(&"tri") || tokens.contains(&"triangle") {
            return Ok(Some(HhCellKind::GgfDiagram("tri")));
        }
        if tokens.contains(&"int") || tokens.contains(&"interference") {
            return Ok(Some(HhCellKind::GgfDiagram("int")));
        }
        // Parse `kl_<val>` and optional `kt_<val>` (default kt = 1.0)
        let mut kl_val: Option<f64> = None;
        let mut kt_val: Option<f64> = None;
        let orig_tokens: Vec<&str> = proc_name.split('_').collect();
        let mut idx = 0usize;
        while idx + 1 < orig_tokens.len() {
            let k = orig_tokens[idx].to_ascii_lowercase();
            if k == "kl" {
                kl_val = Some(parse_hh_num_token(orig_tokens[idx + 1])?);
                idx += 2;
                continue;
            }
            if k == "kt" {
                kt_val = Some(parse_hh_num_token(orig_tokens[idx + 1])?);
                idx += 2;
                continue;
            }
            idx += 1;
        }
        if let Some(kl) = kl_val {
            return Ok(Some(HhCellKind::GgfSample {
                kl,
                kt: kt_val.unwrap_or(1.0),
            }));
        }
    }

    if is_vbf {
        let orig_tokens: Vec<&str> = proc_name.split('_').collect();
        for &tok in &orig_tokens {
            match tok {
                "CV4" | "cv4" => return Ok(Some(HhCellKind::VbfDiagram("CV4"))),
                "C2V2" | "c2v2" => return Ok(Some(HhCellKind::VbfDiagram("C2V2"))),
                "CV2kl2" | "cv2kl2" => return Ok(Some(HhCellKind::VbfDiagram("CV2kl2"))),
                "CV2C2V" | "cv2c2v" => return Ok(Some(HhCellKind::VbfDiagram("CV2C2V"))),
                "CV3kl" | "cv3kl" => return Ok(Some(HhCellKind::VbfDiagram("CV3kl"))),
                "CVC2Vkl" | "cvc2vkl" => return Ok(Some(HhCellKind::VbfDiagram("CVC2Vkl"))),
                _ => {}
            }
        }
        let mut cv_val: Option<f64> = None;
        let mut c2v_val: Option<f64> = None;
        let mut kl_val: Option<f64> = None;
        let mut idx = 0usize;
        while idx + 1 < orig_tokens.len() {
            let k = orig_tokens[idx].to_ascii_lowercase();
            if k == "cv" {
                cv_val = Some(parse_hh_num_token(orig_tokens[idx + 1])?);
                idx += 2;
                continue;
            }
            if k == "c2v" {
                c2v_val = Some(parse_hh_num_token(orig_tokens[idx + 1])?);
                idx += 2;
                continue;
            }
            if k == "kl" {
                kl_val = Some(parse_hh_num_token(orig_tokens[idx + 1])?);
                idx += 2;
                continue;
            }
            idx += 1;
        }
        if let (Some(cv), Some(c2v), Some(kl)) = (cv_val, c2v_val, kl_val) {
            return Ok(Some(HhCellKind::VbfSample { cv, c2v, kl }));
        }
    }

    Ok(None)
}

/// Extract the normalized final-state / tag suffix of an HH process name after removing the
/// production prefix (`ggHH`/`qqHH`/...) and benchmark coupling tokens (`kl_<v>`, `kt_<v>`,
/// `CV_<v>`, `C2V_<v>`) or diagram tags. Ensures channels or final states with distinct benchmark
/// bases are solved independently (`REV-15`).
fn hh_final_state_suffix(proc_name: &str, is_explicit: bool) -> String {
    let tokens: Vec<&str> = proc_name.split('_').collect();
    if is_explicit {
        if let Some(&last) = tokens.last() {
            let l = last.to_ascii_lowercase();
            if tokens.len() > 1 && l.starts_with('h') && l.len() >= 4 {
                return l;
            }
        }
        return String::new();
    }
    let mut idx = 0usize;
    if let Some(&first) = tokens.first() {
        let fl = first.to_ascii_lowercase();
        if fl == "gghh" || fl == "qqhh" || fl == "vbfhh" {
            idx = 1;
        } else if (fl == "ggf" || fl == "vbf")
            && tokens.get(1).is_some_and(|s| s.eq_ignore_ascii_case("hh"))
        {
            idx = 2;
        }
    }
    let mut tail = Vec::new();
    while idx < tokens.len() {
        let lower = tokens[idx].to_ascii_lowercase();
        if matches!(lower.as_str(), "kl" | "kt" | "cv" | "c2v")
            && idx + 1 < tokens.len()
            && parse_hh_num_token(tokens[idx + 1]).is_ok()
        {
            idx += 2;
            continue;
        }
        if matches!(
            lower.as_str(),
            "box"
                | "tri"
                | "triangle"
                | "int"
                | "interference"
                | "cv4"
                | "c2v2"
                | "cv2kl2"
                | "cv2c2v"
                | "cv3kl"
                | "cvc2vkl"
        ) {
            idx += 1;
            continue;
        }
        tail.push(lower);
        idx += 1;
    }
    tail.join("_")
}

/// Format a human-readable `(channel, final_state)` group label for `HHModel` diagnostics.
fn hh_group_label(mode: &str, ch: &str, fs: &str) -> String {
    if fs.is_empty() {
        format!("{mode} [{ch}]")
    } else {
        format!("{mode} [{ch}/{fs}]")
    }
}

/// Compute the Moore-Penrose pseudoinverse `M^+` (size `k x n`) of an `n x k` design matrix `M`
/// (`n >= k`) with strict full-column-rank conditioning check.
fn invert_hh_design_matrix(
    rows: &[Vec<f64>],
    k: usize,
    label: &str,
) -> Result<DMatrix<f64>, String> {
    let n = rows.len();
    if n < k {
        return Err(format!(
            "HHModel ({label}): need at least {k} linearly independent benchmark samples, found {n}"
        ));
    }
    let mut flat = Vec::with_capacity(n * k);
    for row in rows {
        if row.len() != k {
            return Err(format!(
                "HHModel ({label}): internal row length mismatch ({} != {k})",
                row.len()
            ));
        }
        flat.extend_from_slice(row);
    }
    let m = DMatrix::from_row_slice(n, k, &flat);
    let svd = m.svd(true, true);
    let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let s_min = svd
        .singular_values
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if !(s_max > 0.0 && s_min.is_finite() && s_min > 1e-10 * s_max) {
        return Err(format!(
            "HHModel ({label}): benchmark design matrix is rank-deficient or ill-conditioned \
             (n={n}, k={k}, sigma_min={s_min:.3e}, sigma_max={s_max:.3e}); \
             supply {k} linearly independent coupling points"
        ));
    }
    svd.pseudo_inverse(1e-12 * s_max)
        .map_err(|e| format!("HHModel ({label}): SVD pseudoinverse failed: {e}"))
}

fn apply_hh_model(model: &mut Model, options: &[String]) -> Result<PhysicsModelSummary, String> {
    let old_pois = model.pois.clone();
    let ye_before = model.yield_exprs.len();
    let fc_before = model.formula_constraints.len();
    let mut added_params = Vec::new();
    let mut notes = Vec::new();

    let mut r_range = (-20.0, 20.0);
    let mut kl_range = (-20.0, 20.0);
    let mut kt_range = (-10.0, 10.0);
    let mut c2v_range = (-10.0, 10.0);
    let mut cv_range = (-10.0, 10.0);
    let mut do_split_r = false;
    let mut custom_pois: Option<Vec<String>> = None;
    let mut fixed_overrides: HashMap<String, f64> = HashMap::new();
    let mut ggf_explicit: HashMap<String, (f64, f64)> = HashMap::new();
    let mut vbf_explicit: HashMap<String, (f64, f64, f64)> = HashMap::new();
    let mut mh_range: Option<(f64, f64)> = None;
    let mut verbose = false;

    for po in options {
        if po == "verbose" {
            verbose = true;
        } else if po == "doSplitR" || po == "doSplitR=1" || po == "doSplitR=true" {
            do_split_r = true;
        } else if po == "doSplitR=0" || po == "doSplitR=false" {
            do_split_r = false;
        } else if let Some(v) = po.strip_prefix("rRange=") {
            r_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("klRange=") {
            kl_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("ktRange=") {
            kt_range = parse_range_pair(v)?;
        } else if let Some(v) = po
            .strip_prefix("C2VRange=")
            .or_else(|| po.strip_prefix("c2vRange="))
        {
            c2v_range = parse_range_pair(v)?;
        } else if let Some(v) = po
            .strip_prefix("CVRange=")
            .or_else(|| po.strip_prefix("cvRange="))
        {
            cv_range = parse_range_pair(v)?;
        } else if let Some(v) = po.strip_prefix("pois=") {
            let list: Vec<String> = v
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
            if list.is_empty() {
                return Err("HHModel: pois= must not be empty".into());
            }
            custom_pois = Some(list);
        } else if let Some(v) = po.strip_prefix("fix=") {
            for item in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if let Some((pname, val_s)) = item.split_once('=') {
                    let val = parse_f64_or_inf(val_s)?;
                    fixed_overrides.insert(pname.trim().to_string(), val);
                } else {
                    fixed_overrides.insert(item.to_string(), 1.0);
                }
            }
        } else if let Some(v) = po.strip_prefix("ggF_samples=") {
            // Syntax: `proc1:kl,kt;proc2:kl,kt;...`
            for entry in v.split(';').map(str::trim).filter(|s| !s.is_empty()) {
                let Some((pname, coords)) = entry.split_once(':') else {
                    return Err(format!(
                        "HHModel: ggF_samples entry '{entry}' must have syntax 'proc:kl,kt'"
                    ));
                };
                let parts: Vec<&str> = coords.split(',').map(str::trim).collect();
                if parts.len() != 2 {
                    return Err(format!(
                        "HHModel: ggF_samples entry '{entry}' requires exactly 2 values (kl,kt)"
                    ));
                }
                let kl = parse_f64_or_inf(parts[0])?;
                let kt = parse_f64_or_inf(parts[1])?;
                ggf_explicit.insert(pname.trim().to_string(), (kl, kt));
            }
        } else if let Some(v) = po.strip_prefix("vbf_samples=") {
            // Syntax: `proc1:CV,C2V,kl;proc2:CV,C2V,kl;...`
            for entry in v.split(';').map(str::trim).filter(|s| !s.is_empty()) {
                let Some((pname, coords)) = entry.split_once(':') else {
                    return Err(format!(
                        "HHModel: vbf_samples entry '{entry}' must have syntax 'proc:CV,C2V,kl'"
                    ));
                };
                let parts: Vec<&str> = coords.split(',').map(str::trim).collect();
                if parts.len() != 3 {
                    return Err(format!(
                        "HHModel: vbf_samples entry '{entry}' requires exactly 3 values (CV,C2V,kl)"
                    ));
                }
                let cv = parse_f64_or_inf(parts[0])?;
                let c2v = parse_f64_or_inf(parts[1])?;
                let kl = parse_f64_or_inf(parts[2])?;
                vbf_explicit.insert(pname.trim().to_string(), (cv, c2v, kl));
            }
        } else if let Some(v) = po.strip_prefix("higgsMassRange=") {
            mh_range = Some(parse_range_pair(v)?);
        } else {
            return Err(format!("HHModel: unknown physics option '{po}'"));
        }
    }

    // 1. Classify all cells and build benchmark bases PER `(channel, final_state)` group (`REV-15`).
    //    Each group must carry its own complete linearly independent ggF (>= 3) or VBF (>= 6) basis
    //    so heterogeneous channels never silently drop terms from a shared global pseudoinverse.
    type GgfGroupAccum = (Vec<(f64, f64)>, HashMap<(u64, u64), usize>);
    type VbfGroupAccum = (Vec<(f64, f64, f64)>, HashMap<(u64, u64, u64), usize>);

    let n_cells = model.cells.len();
    let mut cell_kinds: Vec<Option<HhCellKind>> = vec![None; n_cells];
    let mut cell_groups: Vec<Option<(String, String)>> = vec![None; n_cells];
    let mut ggf_groups: BTreeMap<(String, String), GgfGroupAccum> = BTreeMap::new();
    let mut vbf_groups: BTreeMap<(String, String), VbfGroupAccum> = BTreeMap::new();
    let mut ggf_diag_groups: HashSet<(String, String)> = HashSet::new();
    let mut vbf_diag_groups: HashSet<(String, String)> = HashSet::new();
    let mut has_ggf = false;
    let mut has_vbf = false;

    for i in 0..n_cells {
        let ch = model.channel_of[model.cell_bin[i]].clone();
        let proc_name = model.cells[i].1.clone();
        let kind_opt = classify_hh_process(&proc_name, &ggf_explicit, &vbf_explicit)?;
        if let Some(kind) = kind_opt {
            let is_explicit =
                ggf_explicit.contains_key(&proc_name) || vbf_explicit.contains_key(&proc_name);
            let fs = hh_final_state_suffix(&proc_name, is_explicit);
            let gkey = (ch.clone(), fs);
            cell_kinds[i] = Some(kind);
            cell_groups[i] = Some(gkey.clone());
            match kind {
                HhCellKind::GgfSample { kl, kt } => {
                    has_ggf = true;
                    let (pts, key_to_col) = ggf_groups.entry(gkey.clone()).or_default();
                    let key = (f64_key(kl), f64_key(kt));
                    if let std::collections::hash_map::Entry::Vacant(e) = key_to_col.entry(key) {
                        let col = pts.len();
                        e.insert(col);
                        pts.push((kl, kt));
                    } else {
                        return Err(format!(
                            "HHModel ({}): duplicate ggF benchmark coupling point (kl={kl}, kt={kt}) at process '{proc_name}'",
                            hh_group_label("ggF", &gkey.0, &gkey.1)
                        ));
                    }
                }
                HhCellKind::GgfDiagram(_) => {
                    has_ggf = true;
                    ggf_diag_groups.insert(gkey);
                }
                HhCellKind::VbfSample { cv, c2v, kl } => {
                    has_vbf = true;
                    let (pts, key_to_col) = vbf_groups.entry(gkey.clone()).or_default();
                    let key = (f64_key(cv), f64_key(c2v), f64_key(kl));
                    if let std::collections::hash_map::Entry::Vacant(e) = key_to_col.entry(key) {
                        let col = pts.len();
                        e.insert(col);
                        pts.push((cv, c2v, kl));
                    } else {
                        return Err(format!(
                            "HHModel ({}): duplicate VBF benchmark coupling point (CV={cv}, C2V={c2v}, kl={kl}) at process '{proc_name}'",
                            hh_group_label("VBF", &gkey.0, &gkey.1)
                        ));
                    }
                }
                HhCellKind::VbfDiagram(_) => {
                    has_vbf = true;
                    vbf_diag_groups.insert(gkey);
                }
            }
        } else if model.is_signal[i] {
            return Err(format!(
                "HHModel: signal process '{proc_name}' in {ch} does not match ggHH/qqHH benchmark \
                 or diagram naming (expected e.g. 'ggHH_kl_1_kt_1', 'qqHH_CV_1_C2V_1_kl_1', \
                 'ggHH_box/tri/int', or explicit --PO ggF_samples=... / vbf_samples=...)"
            ));
        }
    }

    if !has_ggf && !has_vbf {
        return Err("HHModel: no ggHH or qqHH signal processes matched in datacard".into());
    }

    // Reject mixing benchmark samples with diagram templates inside the same (channel, final_state).
    for gkey in ggf_groups.keys() {
        if ggf_diag_groups.contains(gkey) {
            return Err(format!(
                "HHModel ({}): cannot mix ggF benchmark samples with ggHH_box/tri/int diagram templates in the same channel/final-state",
                hh_group_label("ggF", &gkey.0, &gkey.1)
            ));
        }
    }
    for gkey in vbf_groups.keys() {
        if vbf_diag_groups.contains(gkey) {
            return Err(format!(
                "HHModel ({}): cannot mix VBF benchmark samples with qqHH diagram templates in the same channel/final-state",
                hh_group_label("VBF", &gkey.0, &gkey.1)
            ));
        }
    }

    // 2. Invert ggF (3-term) and VBF (6-term) design matrices per `(channel, final_state)` group.
    type HhGroupKey = (String, String);
    type HhGgfSolved = (usize, DMatrix<f64>, HashMap<(u64, u64), usize>);
    type HhVbfSolved = (usize, DMatrix<f64>, HashMap<(u64, u64, u64), usize>);

    let mut ggf_solved: HashMap<HhGroupKey, HhGgfSolved> = HashMap::with_capacity(ggf_groups.len());
    for (gid, (gkey, (pts, key_to_col))) in ggf_groups.into_iter().enumerate() {
        let rows: Vec<Vec<f64>> = pts
            .iter()
            .map(|&(kl, kt)| vec![kt.powi(4), kt.powi(2) * kl.powi(2), kt.powi(3) * kl])
            .collect();
        let label = hh_group_label("ggF", &gkey.0, &gkey.1);
        let pinv = invert_hh_design_matrix(&rows, 3, &label)?;
        ggf_solved.insert(gkey, (gid, pinv, key_to_col));
    }

    let mut vbf_solved: HashMap<HhGroupKey, HhVbfSolved> = HashMap::with_capacity(vbf_groups.len());
    for (gid, (gkey, (pts, key_to_col))) in vbf_groups.into_iter().enumerate() {
        let rows: Vec<Vec<f64>> = pts
            .iter()
            .map(|&(cv, c2v, kl)| {
                vec![
                    cv.powi(4),
                    c2v.powi(2),
                    cv.powi(2) * kl.powi(2),
                    cv.powi(2) * c2v,
                    cv.powi(3) * kl,
                    cv * c2v * kl,
                ]
            })
            .collect();
        let label = hh_group_label("VBF", &gkey.0, &gkey.1);
        let pinv = invert_hh_design_matrix(&rows, 6, &label)?;
        vbf_solved.insert(gkey, (gid, pinv, key_to_col));
    }

    // 3. Register parameters and determine POIs / constants
    let default_poi_names: Vec<&str> = match (has_ggf, has_vbf) {
        (true, true) => vec!["r", "kl", "kt", "C2V", "CV"],
        (true, false) => vec!["r", "kl", "kt"],
        (false, true) => vec!["r", "kl", "C2V", "CV"],
        (false, false) => vec!["r", "kl"],
    };
    let active_poi_names: Vec<String> = if let Some(ref cp) = custom_pois {
        cp.clone()
    } else {
        default_poi_names
            .iter()
            .filter(|&&n| !fixed_overrides.contains_key(n))
            .map(|&n| n.to_string())
            .collect()
    };

    if custom_pois
        .as_ref()
        .is_some_and(|cp| cp.iter().any(|p| p == "r_gghh" || p == "r_qqhh"))
    {
        do_split_r = true;
    }

    let param_defs: [(&str, (f64, f64), bool); 5] = [
        ("r", r_range, true),
        ("kl", kl_range, true),
        ("kt", kt_range, has_ggf),
        ("C2V", c2v_range, has_vbf),
        ("CV", cv_range, has_vbf),
    ];

    let mut param_indices: HashMap<String, usize> = HashMap::new();
    for (name, bounds, active_in_card) in param_defs {
        let is_poi = active_poi_names.iter().any(|p| p == name);
        let (init, is_const) = if let Some(&v) = fixed_overrides.get(name) {
            (v, true)
        } else if custom_pois.is_some() {
            // When user explicitly specifies `--PO pois=...`, keep unrequested couplings fixed to SM (1.0)
            (1.0_f64.clamp(bounds.0, bounds.1), !is_poi)
        } else {
            (1.0_f64.clamp(bounds.0, bounds.1), !active_in_card)
        };
        let eff_bounds = if is_const {
            (bounds.0.min(init), bounds.1.max(init))
        } else {
            bounds
        };
        let (idx, added) = ensure_parameter(model, name, init, eff_bounds, is_const, true)?;
        if added {
            added_params.push(name.into());
        }
        param_indices.insert(name.to_string(), idx);
    }

    if do_split_r {
        for name in ["r_gghh", "r_qqhh"] {
            let is_poi = active_poi_names.iter().any(|p| p == name);
            let is_const = fixed_overrides.contains_key(name) || (custom_pois.is_some() && !is_poi);
            let init = fixed_overrides
                .get(name)
                .copied()
                .unwrap_or_else(|| 1.0_f64.clamp(r_range.0, r_range.1));
            let (idx, added) = ensure_parameter(model, name, init, r_range, is_const, true)?;
            if added {
                added_params.push(name.into());
            }
            param_indices.insert(name.to_string(), idx);
        }
    }

    let mut pois: Vec<usize> = Vec::new();
    for pname in &active_poi_names {
        let &idx = param_indices.get(pname).ok_or_else(|| {
            format!(
                "HHModel: unknown POI '{pname}' (expected subset of r, kl, kt, C2V, CV, r_gghh, r_qqhh)"
            )
        })?;
        if fixed_overrides.contains_key(pname) {
            return Err(format!(
                "HHModel: parameter '{pname}' cannot be both POI and fixed"
            ));
        }
        pois.push(idx);
    }
    if pois.is_empty() {
        return Err("HHModel: at least one POI must remain floating".into());
    }

    // 4. Bind exact quadratic coupling scaling formulas onto every HH cell
    let helpers = HashMap::new();
    let ggf_pref = if do_split_r { "(r * r_gghh)" } else { "r" };
    let vbf_pref = if do_split_r { "(r * r_qqhh)" } else { "r" };

    for (i, (kind_opt, group_opt)) in cell_kinds.into_iter().zip(cell_groups).enumerate() {
        let Some(kind) = kind_opt else {
            model.structure_mut().cell_yield_scale[i] = YieldScale::One;
            continue;
        };
        let (label_tag, formula) = match kind {
            HhCellKind::GgfSample { kl, kt } => {
                let gkey = group_opt
                    .as_ref()
                    .ok_or_else(|| "HHModel: internal error: missing ggF cell group".to_string())?;
                let (gid, pinv, key_to_col) = ggf_solved.get(gkey).ok_or_else(|| {
                    "HHModel: internal error: missing ggF pseudoinverse for group".to_string()
                })?;
                let &col = key_to_col.get(&(f64_key(kl), f64_key(kt))).ok_or_else(|| {
                    "HHModel: internal error: missing ggF benchmark column".to_string()
                })?;
                let a0 = pinv[(0, col)];
                let a1 = pinv[(1, col)];
                let a2 = pinv[(2, col)];
                (
                    format!("ggHH_g{gid}_s{col}"),
                    format!(
                        "{ggf_pref} * (({a0:.15e})*kt^4 + ({a1:.15e})*kt^2*kl^2 + ({a2:.15e})*kt^3*kl)"
                    ),
                )
            }
            HhCellKind::GgfDiagram(diag) => {
                let expr = match diag {
                    "box" => format!("{ggf_pref} * kt^4"),
                    "tri" => format!("{ggf_pref} * kt^2 * kl^2"),
                    _ => format!("{ggf_pref} * kt^3 * kl"),
                };
                (format!("ggHH_{diag}"), expr)
            }
            HhCellKind::VbfSample { cv, c2v, kl } => {
                let gkey = group_opt
                    .as_ref()
                    .ok_or_else(|| "HHModel: internal error: missing VBF cell group".to_string())?;
                let (gid, pinv, key_to_col) = vbf_solved.get(gkey).ok_or_else(|| {
                    "HHModel: internal error: missing VBF pseudoinverse for group".to_string()
                })?;
                let &col = key_to_col
                    .get(&(f64_key(cv), f64_key(c2v), f64_key(kl)))
                    .ok_or_else(|| {
                        "HHModel: internal error: missing VBF benchmark column".to_string()
                    })?;
                let a0 = pinv[(0, col)];
                let a1 = pinv[(1, col)];
                let a2 = pinv[(2, col)];
                let a3 = pinv[(3, col)];
                let a4 = pinv[(4, col)];
                let a5 = pinv[(5, col)];
                (
                    format!("qqHH_g{gid}_s{col}"),
                    format!(
                        "{vbf_pref} * (({a0:.15e})*CV^4 + ({a1:.15e})*C2V^2 + ({a2:.15e})*CV^2*kl^2 \
                         + ({a3:.15e})*CV^2*C2V + ({a4:.15e})*CV^3*kl + ({a5:.15e})*CV*C2V*kl)"
                    ),
                )
            }
            HhCellKind::VbfDiagram(diag) => {
                let expr = match diag {
                    "CV4" => format!("{vbf_pref} * CV^4"),
                    "C2V2" => format!("{vbf_pref} * C2V^2"),
                    "CV2kl2" => format!("{vbf_pref} * CV^2 * kl^2"),
                    "CV2C2V" => format!("{vbf_pref} * CV^2 * C2V"),
                    "CV3kl" => format!("{vbf_pref} * CV^3 * kl"),
                    _ => format!("{vbf_pref} * CV * C2V * kl"),
                };
                (format!("qqHH_{diag}"), expr)
            }
        };
        let (expr, args) = compile_named_expr(&formula, &helpers, model)?;
        let (scale, _) = expr_to_yield_scale(model, label_tag, expr, args)?;
        model.structure_mut().cell_yield_scale[i] = scale;
        if verbose {
            let ch = &model.channel_of[model.cell_bin[i]];
            let p = &model.cells[i].1;
            notes.push(format!("{ch}/{p} -> {formula}"));
        }
    }

    if let Some((lo, hi)) = mh_range {
        let (mh_idx, am) =
            ensure_parameter(model, "MH", 125.09_f64.clamp(lo, hi), (lo, hi), false, true)?;
        if am {
            added_params.push("MH".into());
        }
        pois.push(mh_idx);
        warn_if_dead_mh(model, mh_idx, "HHModel", lo, hi, &mut notes);
    }

    model.redefine_pois(pois)?;
    freeze_unused_params(model, &old_pois);

    let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
    Ok(PhysicsModelSummary {
        model_name: "HHModel".into(),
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
