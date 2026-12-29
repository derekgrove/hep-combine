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
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
use std::fmt;
use std::hash::Hash;
use std::path::Path;

use nalgebra::DMatrix;
use regex::Regex;
use serde_json::Value;

use crate::formula::{CmpOp, Expr};
use crate::model::{Model, YieldScale};
use crate::physics_model::builder::{
    full_match, name_list, parse_flag, split_list, split_option, Cell, ModelBuilder,
};
use crate::physics_model::{
    compile_named_expr, expr_to_yield_scale, parse_f64_or_inf, parse_range_pair, parse_var_spec,
    toml_to_json, PhysicsModelSpec, PhysicsModelSummary,
};

/// Dispatch a built-in CMS physics model by Combine `module:object` path or short alias.
pub fn apply_builtin(
    model: &mut Model,
    spec: &PhysicsModelSpec,
) -> Result<PhysicsModelSummary, String> {
    let short = spec.short_name().to_ascii_lowercase();
    let options = &spec.options;
    match short.as_str() {
        "default" | "defaultmodel" | "physicsmodel" | "strictsmlikehiggs" => {
            apply_default(model, options)
        }
        "multisignalmodel" | "multisignal" | "multi_signal" => {
            apply_multi_signal(model, options)
        }
        "interferencemodel" | "interference" | "hh_interference" => {
            apply_interference(model, options)
        }
        "cvcf" | "kvkf" | "k3" | "kappavkappaf" => apply_cvcf(model, options, spec.mass, false),
        "cvcfinv" | "kvkfinv" | "k3inv" => apply_cvcf(model, options, spec.mass, true),
        "c5" | "k1" => apply_kappas(model, options, spec.mass, KappaVariant::C5),
        "c7" | "k2" => apply_kappas(model, options, spec.mass, KappaVariant::C7),
        "c7inv" | "k2inv" => apply_kappas(model, options, spec.mass, KappaVariant::C7Inv),
        "k2undet" => apply_kappas(model, options, spec.mass, KappaVariant::C7Undet),
        "l1" | "lambda7" | "lambdas" => apply_lambdas_l1(model, options, spec.mass),
        "floatinghiggsmass" | "floating_higgs_mass" => {
            apply_floating_higgs_mass(model, options, spec.mass)
        }
        "floatingxshiggs" | "floating_xs_higgs" => apply_floating_xs_higgs(model, options),
        "floatingbrhiggs" | "floating_br_higgs" => apply_floating_br_higgs(model, options),
        "floatingxsbrhiggs" | "floating_xsbr_higgs" => {
            apply_floating_xsbr_higgs(model, options)
        }
        "doubleratiohiggs" | "doublesratiohiggs" | "double_ratio_higgs" => {
            apply_double_ratio_higgs(model, options)
        }
        "ratiobrsmhiggs" | "ratio_br_sm_higgs" => apply_ratio_br_sm_higgs(model, options),
        "rvfbrhiggs" | "rvf_br_higgs" => apply_vf_br_higgs(model, options, false),
        "thetavfbrhiggs" | "theta_vf_br_higgs" => apply_vf_br_higgs(model, options, true),
        "rvrf" | "rvrfxshiggs" | "rv_rf" => apply_rvrf(model, options),
        "rwzrz" => apply_rwzrz(model, options, false),
        "rwz" | "rwzhiggs" => apply_rwzrz(model, options, true),
        "stage0" | "stxs_stage0" | "stagezero" => {
            apply_stxs_stage0(model, options, Some("WW"))
        }
        "stage0zz" | "stxs_stage0zz" => apply_stxs_stage0(model, options, Some("ZZ")),
        "stage0perproc"
        | "stage0_per_proc"
        | "stage0signalstrengths"
        | "stage0_signal_strengths"
        | "stxs_stage0_mu" => apply_stxs_stage0(model, options, None),
        "stage1_2" | "stage12" | "stxs_stage1_2" => apply_stxs_stage1_2(model, options, false),
        "stage1_2_fine" => apply_stxs_stage1_2(model, options, true),
        "higgswidth" | "higgs_width" => apply_higgs_width(model, options),
        "floatinghiggswidth" | "floating_higgs_width" => {
            apply_floating_higgs_width(model, options, spec.mass)
        }
        "trilinearhiggskvkf" | "trilinearhiggskappavkappaf" | "trilinear_kvkf" => {
            apply_trilinear_kvkf(model, options, spec.mass)
        }
        "hhmodel" | "hhmodelpinv" | "hh_model" | "hh" | "model_default" => {
            apply_hh_model(model, options)
        }
        "stxs_eft" | "stxstosmeftmodel" | "stxstosmeft" | "smeft" => {
            apply_stxs_eft(model, options, false)
        }
        "stxstoeftmodel" | "stxstoeft" | "stage0toeft" | "stage1toeft" | "stage1_1toeft"
        | "allstagestoeft" => apply_stxs_eft(model, options, true),
        "twohiggs" | "twohdm" | "2hdm" => apply_twohdm(model, options, spec.mass),
        "higgsplusbsm" | "bsm_higgs" | "bsmhiggs" => {
            apply_higgs_plus_bsm(model, options, false)
        }
        "twohiggsunconstrained" => apply_higgs_plus_bsm(model, options, true),
        "singletmixing" => apply_singlet_mixing(model, options),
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
    let mut b = ModelBuilder::new(model, "defaultModel");
    let mut r_range: Option<(f64, f64)> = None;
    for po in options {
        match split_option(po) {
            ("rRange", Some(v)) => r_range = Some(parse_range_pair(v)?),
            ("verbose", None) => b
                .notes
                .push("defaultModel: scaling all signals by r, backgrounds by 1".into()),
            _ => b.common_option(po)?,
        }
    }

    // Without `rRange=` an `r` the card already has keeps its value and range
    let bounds = r_range.unwrap_or((0.0, f64::INFINITY));
    let r = b.param("r", 1.0, bounds, false, r_range.is_some())?;
    b.pois.push(r);
    b.scale_signals(|_, _| Ok(YieldScale::Param(r)))?;
    b.mass_poi(125.0)?;
    b.finish()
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
    patterns: Vec<Regex>,
    target: MultiTarget,
}

/// The value, range and constness of a `name[...]` specification, see [`parse_var_spec`].
type VarSpec = Option<(f64, (f64, f64), bool)>;

/// Parse the `<patterns>:<target>` of a `map=` option, declaring a POI target in `poi_decls` at its first use.
fn parse_multi_map(
    po: &str,
    rule: &str,
    poi_decls: &mut Vec<(String, VarSpec)>,
) -> Result<MultiMapRule, String> {
    let Some((maplist, target)) = rule.split_once(':') else {
        return Err(format!(
            "multiSignalModel: map option '{po}' must have syntax 'map=<ch>/<proc>:<poi>'"
        ));
    };
    let mut patterns = Vec::new();
    for pat in split_list(maplist, ',') {
        // Combine uses Python re.match(pat, f"{bin}/{process}") -> start-anchored!
        let re = Regex::new(&format!("^(?:{pat})"))
            .map_err(|e| format!("multiSignalModel: invalid regex '{pat}' in '{po}': {e}"))?;
        patterns.push(re);
    }
    if patterns.is_empty() {
        return Err(format!("multiSignalModel: empty pattern list in '{po}'"));
    }
    let target = match target.trim() {
        "0" => MultiTarget::Zero,
        "1" => MultiTarget::One,
        "super" => MultiTarget::Super,
        target => match target.split_once('=') {
            Some((name, expr)) => MultiTarget::FactoryExpr {
                name: name.trim().to_string(),
                raw_expr: expr.trim().replace(';', ":"),
            },
            None => {
                let (name, spec) = parse_var_spec(target)?;
                match poi_decls.iter_mut().find(|(n, _)| *n == name) {
                    // a later rule may supply the bounds an earlier bare name had none of
                    Some((_, declared)) => *declared = declared.or(spec),
                    None => poi_decls.push((name.clone(), spec)),
                }
                MultiTarget::Param(name)
            }
        },
    };
    Ok(MultiMapRule { patterns, target })
}

fn apply_multi_signal(
    model: &mut Model,
    options: &[String],
) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "multiSignalModel");
    let mut no_default = false;
    let mut nobkg = false;
    let mut poi_only = false;
    let mut poi_only_list: Option<Vec<String>> = None;
    // POIs in order of first appearance
    let mut poi_decls: Vec<(String, VarSpec)> = Vec::new();
    let mut rules: Vec<MultiMapRule> = Vec::new();

    // `turnoff=p1,p2` is short for `map=.*/(p1|p2)$:0`, at its place among the other rules
    let mut expanded_options = Vec::with_capacity(options.len());
    for po in options {
        let Some(list) = po.strip_prefix("turnoff=") else {
            expanded_options.push(po.clone());
            continue;
        };
        let procs = name_list(list);
        if procs.is_empty() {
            return Err("multiSignalModel: turnoff= requires at least one process".into());
        }
        // Anchor with `$` so `turnoff=ggH` does NOT match prefix-sharing processes like `ggH_hgg` (`REV-PHYS-07.7a`).
        expanded_options.push(format!("map=.*/({})$:0", procs.join("|")));
    }

    for po in &expanded_options {
        match split_option(po) {
            ("noDefault", None | Some("1" | "true")) => no_default = true,
            ("noDefault", Some("0" | "false")) => no_default = false,
            ("nobkg", None) => nobkg = true,
            ("poiOnly", None) => poi_only = true,
            ("poiOnly", Some(v)) => {
                poi_only = true;
                let list = name_list(v);
                if list.is_empty() {
                    return Err("multiSignalModel: poiOnly= requires at least one POI name".into());
                }
                poi_only_list = Some(list);
            }
            ("map", Some(v)) => rules.push(parse_multi_map(po, v, &mut poi_decls)?),
            _ => b.common_option(po)?,
        }
    }

    // Create/update declared POIs first so factory expressions can reference them
    let mut created_pois: Vec<usize> = Vec::new();
    for (name, spec) in &poi_decls {
        let (init, bounds, is_const) = spec.unwrap_or((1.0, (0.0, 20.0), false));
        let idx = b.param(name, init, bounds, is_const, spec.is_some())?;
        if !is_const {
            created_pois.push(idx);
        }
        let (init, (lo, hi)) = (b.model.initial[idx], b.model.bounds[idx]);
        let constant = if is_const { " (const)" } else { "" };
        b.trace(|| format!("POI {name} = {init} [{lo}, {hi}]{constant}"));
    }

    // Compile any inline factory expressions
    let mut compiled_exprs: HashMap<&str, YieldScale> = HashMap::new();
    for rule in &rules {
        if let MultiTarget::FactoryExpr { name, raw_expr } = &rule.target {
            let (expr, args) = parse_combine_factory_or_named_expr(raw_expr, b.model)?;
            let (scale, _) = expr_to_yield_scale(b.model, name.clone(), expr, args)?;
            compiled_exprs.insert(name, scale);
            b.trace(|| format!("Expression {name} = {raw_expr}"));
        }
    }

    let mh = match b.mass_range {
        Some(range) => Some(b.floating("MH", 125.0, range)?),
        None => None,
    };

    // `r` scales the signals of a `super` rule, and all signals when no rules were given and !no_default
    let keep_default_signals = rules.is_empty() && !no_default;
    let default_r = b.model.index("r");

    // Apply mappings to every cell (last matching rule wins, exact Combine semantics)
    b.scale_cells(|b, cell| {
        if nobkg && !cell.is_signal {
            b.trace(|| format!("Will scale {cell} by 0 (nobkg)"));
            return b.zero();
        }
        let channel_key = cell.to_string();
        let bin_key = format!("{}/{}", cell.bin, cell.process);
        let matches = |re: &Regex| {
            re.is_match(&channel_key) || (cell.bin != cell.channel && re.is_match(&bin_key))
        };
        let rule = rules.iter().rev().find(|r| r.patterns.iter().any(&matches));
        let (scale, text) = match rule.map(|r| &r.target) {
            Some(MultiTarget::Zero) => (b.zero()?, "0"),
            Some(MultiTarget::One) => (YieldScale::One, "1"),
            Some(MultiTarget::Super) if cell.is_signal => match default_r {
                Some(r) => (YieldScale::Param(r), "r (super)"),
                None => return Ok(YieldScale::One),
            },
            Some(MultiTarget::Super) => (YieldScale::One, "1 (super)"),
            Some(MultiTarget::Param(name)) => {
                let idx = b
                    .model
                    .index(name)
                    .ok_or_else(|| format!("multiSignalModel: unknown parameter '{name}'"))?;
                (YieldScale::Param(idx), name.as_str())
            }
            Some(MultiTarget::FactoryExpr { name, .. }) => {
                (compiled_exprs[name.as_str()], name.as_str())
            }
            None if keep_default_signals && cell.is_signal => {
                return Ok(match default_r {
                    Some(r) => YieldScale::Param(r),
                    None => b.model.cell_yield_scale[cell.index],
                });
            }
            None => (YieldScale::One, "1"),
        };
        b.trace(|| format!("Will scale {cell} by {text}"));
        Ok(scale)
    })?;

    if let Some(names) = poi_only_list {
        for name in names {
            let idx = b
                .model
                .index(&name)
                .ok_or_else(|| format!("multiSignalModel: poiOnly parameter '{name}' not found"))?;
            b.pois.push(idx);
        }
    } else {
        b.pois = created_pois;
        if !poi_only {
            b.pois.extend(mh);
        }
        // `r` stays the POI when there is no other, unless `noDefault` is given and no rule scales by it
        let r_scales = |r: usize| b.model.cell_yield_scale.contains(&YieldScale::Param(r));
        if b.pois.is_empty() {
            let r = default_r.filter(|&r| !no_default || r_scales(r));
            b.pois.extend(r);
        }
    }
    b.finish_or_keep_pois()
}

/// Parse either a RooFit factory expression `expr::name("formula", arg0, arg1, ...)` or a plain named expression.
fn parse_combine_factory_or_named_expr(
    raw: &str,
    model: &Model,
) -> Result<(Expr, Vec<usize>), String> {
    let trimmed = raw.trim();
    let Some(rest) = trimmed
        .strip_prefix("expr::")
        .or_else(|| trimmed.strip_prefix("cexpr::"))
    else {
        return compile_named_expr(trimmed, &HashMap::new(), model);
    };
    let missing = |c: char| format!("malformed RooFit factory expr '{raw}': missing '{c}'");
    let inner = inside_parentheses(rest).map_err(missing)?;
    let (formula, arg_names) = split_quoted_formula(inner.trim())?;
    let args = split_list(&arg_names, ',')
        .map(|a| {
            model
                .index(a)
                .ok_or_else(|| format!("unknown parameter '{a}' in factory expression '{raw}'"))
        })
        .collect::<Result<_, _>>()?;
    let expr = crate::formula::parse(&formula)
        .map_err(|e| format!("failed to parse factory formula '{formula}': {e}"))?;
    expr.check()?;
    Ok((expr, args))
}

/// The text between the first `(` and the last `)` after it, or the parenthesis that is missing.
fn inside_parentheses(text: &str) -> Result<&str, char> {
    let (_, rest) = text.split_once('(').ok_or('(')?;
    let (inner, _) = rest.rsplit_once(')').ok_or(')')?;
    Ok(inner)
}

/// Split `"formula", arg0, arg1` into the formula and the argument list.
fn split_quoted_formula(inner: &str) -> Result<(String, String), String> {
    let Some(quote) = inner.chars().next() else {
        return Err("empty factory expression body".into());
    };
    let (formula, args) = if quote == '"' || quote == '\'' {
        inner[1..]
            .split_once(quote)
            .ok_or_else(|| format!("unterminated quote in factory expression '{inner}'"))?
    } else {
        let (formula, args) = inner.split_once(',').unwrap_or((inner, ""));
        (formula.trim(), args)
    };
    let args = args.trim().trim_start_matches(',').trim();
    Ok((formula.to_string(), args.to_string()))
}

// ===========================================================================
// 3. Interference Model (`interferenceModel` / `CMSInterferenceFunc` / HH / SBI)
// ===========================================================================

fn apply_interference(
    model: &mut Model,
    options: &[String],
) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "interferenceModel");
    let mut scaling_data_path: Option<&str> = None;
    let mut explicit_pois: Option<&str> = None;
    let mut mode: Option<String> = None;
    let mut hh = HhInterference {
        kl_range: (-20.0, 20.0),
        kt_range: (-5.0, 5.0),
        fix_kt: false,
    };
    let (mut box_pat, mut tri_pat, mut int_pat) = (".*box.*", ".*tri.*", ".*int.*");
    let mut hh_samples: Option<Vec<(String, f64)>> = None;
    let (mut s_pat, mut b_pat, mut sbi_pat) = (".*_s$", ".*_b$", ".*_sbi$");
    let mut sbi_poi = "r[1,0,20]";
    let mut inline_params: Option<&str> = None;
    let mut inline_maps: Vec<(String, Vec<f64>)> = Vec::new();

    for po in options {
        match split_option(po) {
            ("verbose", None) => b.verbose = true,
            ("scalingData", Some(v)) => scaling_data_path = Some(v),
            ("POIs" | "pois", Some(v)) => explicit_pois = Some(v),
            ("mode", Some(v)) => mode = Some(v.to_ascii_lowercase()),
            ("klRange", Some(v)) => hh.kl_range = parse_range_pair(v)?,
            ("ktRange", Some(v)) => hh.kt_range = parse_range_pair(v)?,
            ("fixKt", None | Some("1")) => hh.fix_kt = true,
            ("box", Some(v)) => box_pat = v,
            ("tri", Some(v)) => tri_pat = v,
            ("int", Some(v)) => int_pat = v,
            ("samples", Some(v)) => hh_samples = Some(parse_hh_benchmarks(v)?),
            ("s", Some(v)) => s_pat = v,
            ("b", Some(v)) => b_pat = v,
            ("sbi", Some(v)) => sbi_pat = v,
            ("poi", Some(v)) => sbi_poi = v,
            ("params", Some(v)) => inline_params = Some(v),
            ("map", Some(v)) => {
                let Some((pat, matrix)) = v.split_once(':') else {
                    return Err(format!(
                        "interferenceModel: map= '{po}' must have syntax 'map=<ch>/<proc>:m00,m10,m11,...'"
                    ));
                };
                let coeffs = split_list(matrix, ',').map(parse_f64_or_inf);
                inline_maps.push((pat.trim().to_string(), coeffs.collect::<Result<_, _>>()?));
            }
            _ => return Err(b.unknown_option(po)),
        }
    }

    // Dispatch to the chosen interference mode
    if let Some(path) = scaling_data_path {
        apply_interference_json(&mut b, Path::new(path), explicit_pois)?;
    } else if let Some(params) = inline_params {
        apply_interference_inline(&mut b, params, &inline_maps)?;
    } else {
        // Infer mode if not explicitly provided
        let is_sbi = |(_, p): &(String, String)| p.ends_with("_sbi") || p.ends_with("_SBI");
        let effective_mode = match mode.as_deref() {
            Some(m) => m,
            None if hh_samples.is_some() => "hh_samples",
            None if b.model.cells.iter().any(is_sbi) => "sbi",
            None => "hh",
        };
        match effective_mode {
            "sbi" => apply_interference_sbi(&mut b, sbi_poi, s_pat, b_pat, sbi_pat)?,
            "hh" | "diagram" | "diagrams" => {
                apply_interference_hh_diagrams(&mut b, &hh, box_pat, tri_pat, int_pat)?;
            }
            "hh_samples" | "lagrange" => {
                let samples = hh_samples.unwrap_or_else(|| {
                    vec![
                        (".*kl0.*".into(), 0.0),
                        (".*kl1.*".into(), 1.0),
                        (".*kl20.*".into(), 20.0),
                    ]
                });
                apply_interference_hh_samples(&mut b, &hh, &samples)?;
            }
            other => {
                return Err(format!(
                    "interferenceModel: unknown mode '{other}' (expected 'hh', 'hh_samples', or 'sbi')"
                ));
            }
        }
    }
    b.finish_or_keep_pois()
}

/// Parse the three `<proc_pattern>:<kl_value>` entries of `samples=`.
fn parse_hh_benchmarks(list: &str) -> Result<Vec<(String, f64)>, String> {
    let mut parsed = Vec::new();
    for entry in split_list(list, ',') {
        let Some((pattern, kl)) = entry.split_once(':') else {
            return Err(format!(
                "interferenceModel: samples entry '{entry}' must have syntax '<proc_pattern>:<kl_value>'"
            ));
        };
        parsed.push((pattern.trim().to_string(), parse_f64_or_inf(kl)?));
    }
    if parsed.len() != 3 {
        return Err(format!(
            "interferenceModel: samples= requires exactly 3 benchmark templates, got {}",
            parsed.len()
        ));
    }
    Ok(parsed)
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
    let mut entries = lower_tri.iter();
    let mut terms = Vec::new();
    for (i, a_i) in a_exprs.iter().enumerate() {
        for (j, (a_j, &c)) in a_exprs[..=i].iter().zip(&mut entries).enumerate() {
            if c != 0.0 {
                let c = if i == j { c } else { 2.0 * c };
                terms.push(format!("({c:.15e})*({a_i})*({a_j})"));
            }
        }
    }
    if terms.is_empty() {
        return Ok("0.0".into());
    }
    Ok(terms.join(" + "))
}

/// Read a JSON file, or a TOML file by its extension; `context` starts the error messages.
fn load_json_or_toml(path: &Path, context: &str) -> Result<Value, String> {
    let shown = path.display();
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("{context}: failed to read {shown}: {e}"))?;
    let is_toml = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("toml"));
    if is_toml {
        let table: toml::Table = text
            .parse()
            .map_err(|e| format!("{context}: invalid TOML in {shown}: {e}"))?;
        toml_to_json(&toml::Value::Table(table))
    } else {
        serde_json::from_str(&text).map_err(|e| format!("{context}: invalid JSON in {shown}: {e}"))
    }
}

/// Declare the parameter of a `name` or `name[init,lo,hi]` specification (floating in [-20, 20] by default) and
/// return its name, its index and whether it is constant.
fn declare_coupling(
    b: &mut ModelBuilder,
    spec: &str,
    update_bare: bool,
) -> Result<(String, usize, bool), String> {
    let (name, var) = parse_var_spec(spec)?;
    let (init, bounds, is_const) = var.unwrap_or((1.0, (-20.0, 20.0), false));
    let idx = b.param(&name, init, bounds, is_const, var.is_some() || update_bare)?;
    Ok((name, idx, is_const))
}

/// Mode A: the per-bin quadratic scalings of a `CMSInterferenceFunc` JSON (or TOML) file.
fn apply_interference_json(
    b: &mut ModelBuilder,
    path: &Path,
    explicit_pois: Option<&str>,
) -> Result<(), String> {
    let root = load_json_or_toml(path, "interferenceModel")?;
    let items = root
        .as_array()
        .or_else(|| root.get("items").and_then(Value::as_array))
        .ok_or("interferenceModel: scalingData must be a JSON array of scaling items")?;

    for spec in split_list(explicit_pois.unwrap_or_default(), ':') {
        let (_, idx, _) = declare_coupling(b, spec, true)?;
        b.pois.push(idx);
    }

    // Reset all cell scales to unity unless scaled by JSON
    b.model
        .structure_mut()
        .cell_yield_scale
        .fill(YieldScale::One);

    for item in items {
        let obj = item
            .as_object()
            .ok_or("interferenceModel: each scalingData entry must be an object")?;
        let name_of = |key: &str| {
            obj.get(key)
                .and_then(Value::as_str)
                .ok_or_else(|| format!("interferenceModel: missing '{key}'"))
        };
        let (channel, process) = (name_of("channel")?, name_of("process")?);
        let array_of = |key: &str| {
            obj.get(key).and_then(Value::as_array).ok_or_else(|| {
                format!("interferenceModel: missing '{key}' for {channel}/{process}")
            })
        };
        let (parameters, scaling) = (array_of("parameters")?, array_of("scaling")?);

        let mut a_exprs = Vec::with_capacity(parameters.len());
        for parameter in parameters {
            let text = parameter
                .as_str()
                .ok_or("interferenceModel: parameters entries must be strings")?
                .trim();
            if text.starts_with("expr::") || text.starts_with("cexpr::") {
                a_exprs.push(named_formula_of_factory(text)?);
            } else if !text.contains('[') && text.contains(['*', '+', '-', '/', '^']) {
                a_exprs.push(text.to_string());
            } else {
                let (name, idx, is_const) = declare_coupling(b, text, false)?;
                if explicit_pois.is_none() && !is_const {
                    b.pois.push(idx);
                }
                a_exprs.push(name);
            }
        }

        // Find matching cells in order (one per bin of channel for this process)
        let model = &*b.model;
        let matching_cells: Vec<usize> = (0..model.cells.len())
            .filter(|&c| {
                let (bin, p) = &model.cells[c];
                let ch = &model.channel_of[model.cell_bin[c]];
                (ch == channel || bin == channel) && p == process
            })
            .collect();
        if matching_cells.is_empty() {
            b.trace(|| {
                format!("interferenceModel: {channel}/{process} not present in model, skipping")
            });
            continue;
        }
        if scaling.len() != matching_cells.len() {
            return Err(format!(
                "interferenceModel: {channel}/{process} has {} bins in model, but scalingData has {} rows",
                matching_cells.len(),
                scaling.len()
            ));
        }
        for (bin, (&cell, row)) in matching_cells.iter().zip(scaling).enumerate() {
            let row = row.as_array().ok_or_else(|| {
                format!(
                    "interferenceModel: scaling[{bin}] for {channel}/{process} must be an array"
                )
            })?;
            let coeffs = row
                .iter()
                .map(|v| {
                    v.as_f64()
                        .ok_or_else(|| format!("non-numeric matrix entry in {channel}/{process}"))
                })
                .collect::<Result<Vec<f64>, _>>()?;
            let formula = build_quadratic_form_formula(&a_exprs, &coeffs)?;
            let scale = b.scale(format!("interf_{channel}_{process}_b{bin}"), &formula)?;
            b.model.structure_mut().cell_yield_scale[cell] = scale;
        }
        b.trace(|| {
            format!(
                "interferenceModel: scaled {channel}/{process} ({} bin(s)) via quadratic form in [{}]",
                matching_cells.len(),
                a_exprs.join(", ")
            )
        });
    }
    Ok(())
}

/// Convert RooFit's `expr::name("formula", arg0, ...)` into the formula with the arguments' names for its `@i`.
fn named_formula_of_factory(text: &str) -> Result<String, String> {
    let inner = inside_parentheses(text).map_err(|_| format!("bad expr '{text}'"))?;
    let (mut formula, args) = split_quoted_formula(inner)?;
    let names: Vec<&str> = split_list(&args, ',').collect();
    // from the last, so that `@1` does not replace part of `@10`
    for (slot, name) in names.iter().enumerate().rev() {
        formula = formula.replace(&format!("@{slot}"), name);
    }
    Ok(formula)
}

/// Mode D: Inline quadratic coupling scaling (`--PO params=a0[1,-5,5],a1[1,-5,5] --PO map=ch/proc:m00,m10,m11`).
fn apply_interference_inline(
    b: &mut ModelBuilder,
    params: &str,
    maps: &[(String, Vec<f64>)],
) -> Result<(), String> {
    let mut a_names = Vec::new();
    // Split params respecting `[init,lo,hi]` brackets
    for spec in split_top_level_commas(params) {
        let (name, idx, is_const) = declare_coupling(b, spec, true)?;
        if !is_const {
            b.pois.push(idx);
        }
        a_names.push(name);
    }
    if a_names.is_empty() {
        return Err("interferenceModel: params= requires at least one parameter".into());
    }

    let mut rules = Vec::with_capacity(maps.len());
    for (m_idx, (pat, coeffs)) in maps.iter().enumerate() {
        let re = Regex::new(&format!("^(?:{pat})"))
            .map_err(|e| format!("interferenceModel: invalid regex '{pat}': {e}"))?;
        let formula = build_quadratic_form_formula(&a_names, coeffs)?;
        rules.push((
            re,
            pat,
            b.scale(format!("interf_inline_{m_idx}"), &formula)?,
        ));
    }
    // the last matching rule wins
    b.scale_cells(|b, cell| {
        let key = cell.to_string();
        let mut assigned = YieldScale::One;
        for (_, pat, scale) in rules.iter().filter(|(re, ..)| re.is_match(&key)) {
            assigned = *scale;
            b.trace(|| format!("interferenceModel: {key} matched '{pat}'"));
        }
        Ok(assigned)
    })
}

/// The couplings of the two $HH$ interference modes.
struct HhInterference {
    kl_range: (f64, f64),
    kt_range: (f64, f64),
    fix_kt: bool,
}

impl HhInterference {
    fn declare_pois(&self, b: &mut ModelBuilder) -> Result<(), String> {
        b.poi("kl", 1.0, self.kl_range)?;
        let kt = b.param("kt", 1.0, self.kt_range, self.fix_kt, true)?;
        if !self.fix_kt {
            b.pois.push(kt);
        }
        Ok(())
    }
}

/// Mode B1: Classic 3-template $gg\to HH$ diagram decomposition (`box -> kt^4`, `tri -> kt^2 kl^2`, `int -> kt^3 kl`).
fn apply_interference_hh_diagrams(
    b: &mut ModelBuilder,
    hh: &HhInterference,
    box_pat: &str,
    tri_pat: &str,
    int_pat: &str,
) -> Result<(), String> {
    hh.declare_pois(b)?;
    let mut rules = Vec::with_capacity(3);
    for (diagram, pattern, formula) in [
        ("box", box_pat, "kt^4"),
        ("tri", tri_pat, "kt^2*kl^2"),
        ("int", int_pat, "kt^3*kl"),
    ] {
        let scale = b.scale(format!("hh_{diagram}"), formula)?;
        let re = full_match(pattern)
            .map_err(|e| format!("interferenceModel: bad {diagram} regex '{pattern}': {e}"))?;
        rules.push((re, scale, format!("{formula} ({diagram})")));
    }
    b.scale_by_process(&rules)
}

/// Mode B2: Positive 3-sample $HH$ Lagrange basis at `(k0, k1, k2)`:
/// `w_m(kt, kl) = kt^2 * prod_{j != m} (kl - k_j * kt) / (k_m - k_j)`.
fn apply_interference_hh_samples(
    b: &mut ModelBuilder,
    hh: &HhInterference,
    samples: &[(String, f64)],
) -> Result<(), String> {
    hh.declare_pois(b)?;
    let mut rules = Vec::with_capacity(3);
    // the other two samples of each, in order
    let others = [(1, 2), (0, 2), (0, 1)];
    for &(i, j) in others.iter().rev() {
        if (samples[i].1 - samples[j].1).abs() < 1e-12 {
            return Err(format!(
                "interferenceModel: duplicate kl sample value {}",
                samples[i].1
            ));
        }
    }
    for (m, (pattern, km)) in samples.iter().enumerate() {
        let (k1, k2) = (samples[others[m].0].1, samples[others[m].1].1);
        let denom = (km - k1) * (km - k2);
        let formula =
            format!("kt^2 * (kl - ({k1:.15e})*kt) * (kl - ({k2:.15e})*kt) / ({denom:.15e})");
        let scale = b.scale(format!("hh_sample_{m}"), &formula)?;
        let re = full_match(pattern)
            .map_err(|e| format!("interferenceModel: invalid sample regex '{pattern}': {e}"))?;
        rules.push((re, scale, format!("Lagrange(kl={km})")));
    }
    b.scale_by_process(&rules)
}

/// Mode C: 3-template positive S/B/SBI interference (`sqrt(r)`, `r - sqrt(r)`, `1 - sqrt(r)`).
fn apply_interference_sbi(
    b: &mut ModelBuilder,
    poi_spec: &str,
    s_pat: &str,
    b_pat: &str,
    sbi_pat: &str,
) -> Result<(), String> {
    let (poi, spec) = parse_var_spec(poi_spec)?;
    let (init, bounds, _) = spec.unwrap_or((1.0, (0.0, 20.0), false));
    if bounds.0 < 0.0 {
        return Err(format!(
            "interferenceModel (sbi): POI '{poi}' lower bound must be >= 0 (uses sqrt), got {}",
            bounds.0
        ));
    }
    b.poi(&poi, init, bounds)?;

    let mut rules = Vec::with_capacity(3);
    for (template, pattern, formula) in [
        ("sbi", sbi_pat, format!("sqrt({poi})")),
        ("s", s_pat, format!("{poi} - sqrt({poi})")),
        ("b", b_pat, format!("1 - sqrt({poi})")),
    ] {
        let scale = b.scale(format!("interf_{template}"), &formula)?;
        let re = full_match(pattern)
            .map_err(|e| format!("interferenceModel: bad {template} regex '{pattern}': {e}"))?;
        rules.push((re, scale, formula));
    }
    b.scale_by_process(&rules)
}

/// Split at the commas outside brackets: `a[1,0,5],b` is `a[1,0,5]` and `b`.
fn split_top_level_commas(list: &str) -> Vec<&str> {
    let mut depth = 0usize;
    list.split(|ch| {
        match ch {
            '[' | '(' => depth += 1,
            ']' | ')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        ch == ',' && depth == 0
    })
    .map(str::trim)
    .filter(|part| !part.is_empty())
    .collect()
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
        let last = self.xs.len() - 1;
        // Smooth C^1 linear continuation outside [x_0, x_{n-1}]
        let below = self.linear_expr(arg_idx, 0);
        let above = self.linear_expr(arg_idx, last);
        let inside = self.search_tree_expr(arg_idx, 0, last - 1);
        let not_below = if_arg(arg_idx, CmpOp::Gt, self.xs[last], above, inside);
        if_arg(arg_idx, CmpOp::Lt, self.xs[0], below, not_below)
    }

    /// The line through knot `i` with its slope.
    fn linear_expr(&self, arg_idx: usize, i: usize) -> Expr {
        let y = Expr::Number(self.ys[i]);
        if self.ms[i] == 0.0 {
            return y;
        }
        let u = binary('-', Expr::Arg(arg_idx), Expr::Number(self.xs[i]));
        binary('+', y, binary('*', Expr::Number(self.ms[i]), u))
    }

    fn cubic_expr(&self, arg_idx: usize, i: usize) -> Expr {
        let (c0, c1, c2, c3) = self.interval_coeffs(i);
        let u = binary('-', Expr::Arg(arg_idx), Expr::Number(self.xs[i]));
        // Horner form: ((c3 * u + c2) * u + c1) * u + c0
        [c2, c1, c0].into_iter().fold(Expr::Number(c3), |sum, c| {
            binary('+', binary('*', sum, u.clone()), Expr::Number(c))
        })
    }

    /// Intervals `lo..=hi`, found by bisection.
    fn search_tree_expr(&self, arg_idx: usize, lo: usize, hi: usize) -> Expr {
        if lo == hi {
            return self.cubic_expr(arg_idx, lo);
        }
        let mid = (lo + hi) / 2;
        let left = self.search_tree_expr(arg_idx, lo, mid);
        let right = self.search_tree_expr(arg_idx, mid + 1, hi);
        if_arg(arg_idx, CmpOp::Lt, self.xs[mid + 1], left, right)
    }
}

fn binary(op: char, left: Expr, right: Expr) -> Expr {
    Expr::Binary(op, Box::new(left), Box::new(right))
}

/// `@arg_idx <op> limit ? then : otherwise`
fn if_arg(arg_idx: usize, op: CmpOp, limit: f64, then: Expr, otherwise: Expr) -> Expr {
    let condition = Expr::Compare(
        op,
        Box::new(Expr::Arg(arg_idx)),
        Box::new(Expr::Number(limit)),
    );
    Expr::Ternary(Box::new(condition), Box::new(then), Box::new(otherwise))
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

const YR4_SM_BR_ORDER: [(&str, &[f64; 37]); 10] = [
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

/// The position of a decay (in any case) in [`YR4_SM_BR_ORDER`].
fn br_table_index(decay: &str) -> Result<usize, String> {
    let key = decay.to_ascii_lowercase();
    YR4_SM_BR_ORDER
        .iter()
        .position(|&(name, _)| name == key)
        .ok_or_else(|| {
            format!(
                "SM Higgs BR table: unknown decay '{decay}' \
                 (supported: hbb, htt, hmm, hcc, hss, hgluglu, hgg, hzg, hww, hzz)"
            )
        })
}

/// The unnormalised branching-ratio splines, in the order of [`YR4_SM_BR_ORDER`].
fn br_splines() -> Result<Vec<MonotoneCubicSpline>, String> {
    YR4_SM_BR_ORDER
        .iter()
        .map(|&(_, vals)| MonotoneCubicSpline::new(&YR4_MASS_KNOTS, vals))
        .collect()
}

/// Evaluate the normalized LHCHXSWG YR4 SM Higgs branching ratio `BR(decay; MH)` and its exact
/// smooth derivative `dBR/dMH` [GeV⁻¹] across `[120.0, 130.0]` GeV.
///
/// Raw Fritsch–Carlson cubic Hermite splines from Combine `BR4.txt` are normalized by their sum
/// `S(MH) = sum_d b_d(MH)` so that `sum_d BR_d(MH) == 1.0` and `sum_d dBR_d/dMH == 0.0` identically
/// across `[120.0, 130.0]` GeV (matching Combine `LHCHCGModels.py:538,553` `c7_SMBRs` closure).
pub fn sm_higgs_br_and_deriv(decay: &str, mass: f64) -> Result<(f64, f64), String> {
    validate_yr4_mass(mass)?;
    let target = br_table_index(decay)?;
    let brs: Vec<(f64, f64)> = br_splines()?
        .iter()
        .map(|sp| sp.eval_and_deriv(mass))
        .collect();
    let (sum_v, sum_d) = brs
        .iter()
        .fold((0.0, 0.0), |(v, d), &(br, dbr)| (v + br, d + dbr));
    let (v, dv) = brs[target];
    Ok((v / sum_v, (dv * sum_v - v * sum_d) / (sum_v * sum_v)))
}

/// Evaluate the normalized LHCHXSWG YR4 SM Higgs branching ratio `BR(decay; MH)` over `[120, 130]` GeV.
pub fn sm_higgs_br(decay: &str, mass: f64) -> Result<f64, String> {
    Ok(sm_higgs_br_and_deriv(decay, mass)?.0)
}

/// Build an exact differentiable [`Expr`] for normalized `BR(decay; MH)` referencing `Expr::Arg(mh_arg_idx)`.
pub fn sm_higgs_br_expr(decay: &str, mh_arg_idx: usize) -> Result<Expr, String> {
    let target = br_table_index(decay)?;
    let terms: Vec<Expr> = br_splines()?
        .iter()
        .map(|sp| sp.to_expr(mh_arg_idx))
        .collect();
    let numerator = terms[target].clone();
    let sum = terms
        .into_iter()
        .reduce(|sum, term| binary('+', sum, term))
        .ok_or("internal error: empty BR table")?;
    Ok(binary('/', numerator, sum))
}

/// Evaluate the LHCHXSWG YR4 SM Higgs total decay width `(Gamma_tot [GeV], dGamma_tot/dMH)` across `[120, 130]` GeV.
pub fn sm_higgs_total_width(mass: f64) -> Result<(f64, f64), String> {
    validate_yr4_mass(mass)?;
    let sp = MonotoneCubicSpline::new(&YR4_MASS_KNOTS, &YR4_GAMMA_TOT_GEV)?;
    Ok(sp.eval_and_deriv(mass))
}

/// The cross-section spline of one production mode (not the merged `VH`) at a tabulated energy.
fn xs_spline(prod: &str, energy: &str) -> Result<MonotoneCubicSpline, String> {
    let table: &[f64] = match (energy, prod) {
        ("7TeV", "ggH") => &YR4_XS_7TEV_GGH,
        ("7TeV", "qqH") => &YR4_XS_7TEV_QQH,
        ("7TeV", "WH") => &YR4_XS_7TEV_WH,
        ("7TeV", "ZH") => &YR4_XS_7TEV_ZH,
        ("7TeV", "ggZH") => &YR4_XS_7TEV_GGZH,
        ("7TeV", "ttH") => &YR4_XS_7TEV_TTH,
        ("7TeV", "bbH") => &YR4_XS_7TEV_BBH,
        ("7TeV", "tHq") => &YR4_XS_7TEV_THQ,
        ("7TeV", "tHW") => &YR4_XS_7TEV_THW,
        ("8TeV", "ggH") => &YR4_XS_8TEV_GGH,
        ("8TeV", "qqH") => &YR4_XS_8TEV_QQH,
        ("8TeV", "WH") => &YR4_XS_8TEV_WH,
        ("8TeV", "ZH") => &YR4_XS_8TEV_ZH,
        ("8TeV", "ggZH") => &YR4_XS_8TEV_GGZH,
        ("8TeV", "ttH") => &YR4_XS_8TEV_TTH,
        ("8TeV", "bbH") => &YR4_XS_8TEV_BBH,
        ("8TeV", "tHq") => &YR4_XS_8TEV_THQ,
        ("8TeV", "tHW") => &YR4_XS_8TEV_THW,
        ("13TeV", "ggH") => &YR4_XS_13TEV_GGH,
        ("13TeV", "qqH") => &YR4_XS_13TEV_QQH,
        ("13TeV", "WH") => &YR4_XS_13TEV_WH,
        ("13TeV", "ZH") => &YR4_XS_13TEV_ZH,
        ("13TeV", "ggZH") => &YR4_XS_13TEV_GGZH,
        ("13TeV", "ttH") => &YR4_XS_13TEV_TTH,
        ("13TeV", "bbH") => &YR4_XS_13TEV_BBH,
        ("13TeV", "tHq") => &YR4_XS_13TEV_THQ,
        ("13TeV", "tHW") => &YR4_XS_13TEV_THW,
        ("14TeV", "ggH") => &YR4_XS_14TEV_GGH,
        ("14TeV", "qqH") => &YR4_XS_14TEV_QQH,
        ("14TeV", "WH") => &YR4_XS_14TEV_WH,
        ("14TeV", "ZH") => &YR4_XS_14TEV_ZH,
        ("14TeV", "ggZH") => &YR4_XS_14TEV_GGZH,
        ("14TeV", "ttH") => &YR4_XS_14TEV_TTH,
        ("14TeV", "bbH") => &YR4_XS_14TEV_BBH,
        ("14TeV", "tHq") => &YR4_XS_14TEV_THQ,
        ("14TeV", "tHW") => &YR4_XS_14TEV_THW,
        _ => {
            return Err(format!(
                "SM Higgs XS table: unsupported (production='{prod}', energy='{energy}')"
            ))
        }
    };
    let knots: &[f64] = if prod == "tHW" {
        &YR4_THW_MASS_KNOTS
    } else {
        &YR4_MASS_KNOTS
    };
    MonotoneCubicSpline::new(knots, table)
}

/// The table name of a production mode given by one of its usual names.
fn canonical_xs_prod(production: &str) -> Result<&str, String> {
    match production {
        "ggF" => Ok("ggH"),
        "VBF" | "vbfH" => Ok("qqH"),
        "WPlusH" | "WMinusH" => Ok("WH"),
        "qqZH" => Ok("ZH"),
        "ggH" | "qqH" | "WH" | "ZH" | "VH" | "ggZH" | "ttH" | "bbH" | "tHq" | "tHW" => {
            Ok(production)
        }
        other => Err(format!(
            "SM Higgs XS table: unknown production mode '{other}' \
             (supported: ggH, qqH/VBF, WH, ZH, VH, ggZH, ttH, bbH, tHq, tHW)"
        )),
    }
}

/// 13.6 TeV is not tabulated: values are `XS(13) + 0.6 (XS(14) - XS(13))`.
const WEIGHT_14TEV_AT_13P6TEV: f64 = 0.6;

fn is_13p6tev(energy: &str) -> bool {
    matches!(energy, "13p6TeV" | "13.6TeV")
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
    if is_13p6tev(energy) {
        let (v13, d13) = sm_higgs_xs_and_deriv(prod, "13TeV", mass)?;
        let (v14, d14) = sm_higgs_xs_and_deriv(prod, "14TeV", mass)?;
        let w = WEIGHT_14TEV_AT_13P6TEV;
        return Ok((v13 + w * (v14 - v13), d13 + w * (d14 - d13)));
    }
    Ok(xs_spline(prod, energy)?.eval_and_deriv(mass))
}

/// Evaluate the LHCHXSWG YR4 SM Higgs production cross section `XS(production, energy; MH)` (pb).
pub fn sm_higgs_xs(production: &str, energy: &str, mass: f64) -> Result<f64, String> {
    Ok(sm_higgs_xs_and_deriv(production, energy, mass)?.0)
}

/// Build an exact differentiable [`Expr`] for `XS(production, energy; MH)` (pb) referencing `Expr::Arg(mh_arg_idx)`.
pub fn sm_higgs_xs_expr(production: &str, energy: &str, mh_arg_idx: usize) -> Result<Expr, String> {
    let xs = |prod: &str, energy: &str| sm_higgs_xs_expr(prod, energy, mh_arg_idx);
    let prod = canonical_xs_prod(production)?;
    if prod == "VH" {
        return Ok(binary('+', xs("WH", energy)?, xs("ZH", energy)?));
    }
    if is_13p6tev(energy) {
        return Ok(binary(
            '+',
            binary('*', Expr::Number(0.4), xs(prod, "13TeV")?),
            binary('*', Expr::Number(0.6), xs(prod, "14TeV")?),
        ));
    }
    Ok(xs_spline(prod, energy)?.to_expr(mh_arg_idx))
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

/// The names the parametric nuisances of [`YR4_BRU_PARAM_NAMES`] may have in a datacard instead.
const YR4_BRU_PARAM_ALIASES: [&str; 4] = [
    "HiggsDecayWidth_alphaS",
    "HiggsDecayWidth_mb",
    "HiggsDecayWidth_mc",
    "HiggsDecayWidth_mt",
];

/// The partial-width uncertainty factor of every SM decay, as an expression in the BRU nuisances.
type BruFactors = HashMap<&'static str, String>;

/// The value of a `BRU=` or `doBRU=` physics option.
fn parse_bru(label: &str, po: &str, value: &str) -> Result<bool, String> {
    parse_flag(po, Some(value)).map_err(|_| {
        format!("{label}: unsupported BRU option '{po}' (expected BRU=0|1|true|false|yes|no)")
    })
}

/// The partial-width uncertainties of a model, if it has any: as `BRU=` asks, or by default when the datacard
/// declares one of their nuisances.
fn bru_factors(
    b: &mut ModelBuilder,
    label: &str,
    requested: Option<bool>,
) -> Result<Option<BruFactors>, String> {
    let enabled = requested.unwrap_or_else(|| {
        let declared = b.model.names.iter().any(|n| {
            n.starts_with("HiggsDecayWidthTHU_")
                || YR4_BRU_PARAM_NAMES.contains(&n.as_str())
                || YR4_BRU_PARAM_ALIASES.contains(&n.as_str())
        });
        if !declared {
            b.notes.push(format!(
                "WARNING: {label}: partial-width theoretical uncertainty nuisances (Combine default BRU=1) \
                 are not enabled because the card declares no BRU nuisances; running with BRU=0 \
                 (pass BRU=1 to create/enable YR4 BRU nuisances or BRU=0 to silence)"
            ));
        }
        declared
    });
    enabled.then(|| setup_yr4_bru_nuisances(b)).transpose()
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
fn setup_yr4_bru_nuisances(b: &mut ModelBuilder) -> Result<BruFactors, String> {
    let mut parametric = [""; 4];
    for (i, name) in parametric.iter_mut().enumerate() {
        let (canonical, alias) = (YR4_BRU_PARAM_NAMES[i], YR4_BRU_PARAM_ALIASES[i]);
        let use_alias = b.model.index(canonical).is_none() && b.model.index(alias).is_some();
        *name = if use_alias { alias } else { canonical };
        b.unit_gaussian(name)?;
    }
    for &(theory, _) in YR4_BRU_THU_GROUPS {
        b.unit_gaussian(theory)?;
    }

    let [alpha_s, mb, mc, mt] = parametric;
    let theory = |shift: &str, group: &str| format!("({shift})*HiggsDecayWidthTHU_{group}");
    let factors = [
        (
            "hbb",
            format!(
                "(-0.014)*{alpha_s} + (0.017)*{mb} + {}",
                theory("0.005", "hqq")
            ),
        ),
        ("htt", theory("0.005", "hll")),
        ("hmm", theory("0.005", "hll")),
        (
            "hcc",
            format!(
                "(-0.019)*{alpha_s} + (0.053)*{mc} + {}",
                theory("0.005", "hqq")
            ),
        ),
        (
            "hgluglu",
            format!(
                "(0.030)*{alpha_s} + (-0.001)*{mt} + {}",
                theory("0.032", "hgluglu")
            ),
        ),
        ("hgg", theory("0.010", "hgg")),
        ("hzg", theory("0.050", "hzg")),
        ("hww", theory("0.005", "hvv")),
        ("hzz", theory("0.005", "hvv")),
    ];
    let mut factors: BruFactors = factors
        .into_iter()
        .map(|(decay, sum)| (decay, format!("exp({sum})")))
        .collect();
    factors.insert("hss", "1.0".to_string());
    Ok(factors)
}

/// The loop and interference coefficients tabulated for one centre-of-mass energy.
struct EnergyTable {
    /// `R_VBF = sigma_ZZH / sigma_WWH` at 120, 125 and 130 GeV
    r_vbf: [f64; 3],
    /// ggH: (kt^2, kb^2, kt*kb, kt*kc, kb*kc, kc^2)
    ggh: [f64; 6],
    /// ggZH: (kt^2, kb^2, kZ^2, kt*kb, kt*kZ, kb*kZ)
    ggzh: [f64; 6],
    /// tHq: (kt^2, kW^2, kt*kW), at m_H = 125 GeV
    thq: [f64; 3],
    /// tHW: (kt^2, kW^2, kt*kW), at m_H = 125 GeV
    thw: [f64; 3],
}

/// The tables at 7, 8, 13 and 14 TeV. Provenance for tHq / tHW: exact tables from Combine
/// `SMHiggsBuilder.py:245-265`.
fn energy_table(energy: &str) -> Option<EnergyTable> {
    Some(match energy {
        "7TeV" => EnergyTable {
            r_vbf: YR4_RVBF_7TEV,
            ggh: [1.043, 0.002, -0.041, -0.005, 0.0006, 0.00002],
            ggzh: [0.349, 0.0005, 2.256, 0.004, -1.595, -0.015],
            thq: [3.099, 3.980, -6.078], // SMHiggsBuilder.py:246
            thw: [2.306, 1.697, -3.003], // SMHiggsBuilder.py:261
        },
        "8TeV" => EnergyTable {
            r_vbf: YR4_RVBF_8TEV,
            ggh: [1.042, 0.002, -0.040, -0.005, 0.0005, 0.00002],
            ggzh: [0.372, 0.0004, 2.302, 0.003, -1.663, -0.013],
            thq: [2.984, 3.886, -5.870], // SMHiggsBuilder.py:247
            thw: [2.426, 1.818, -3.244], // SMHiggsBuilder.py:262
        },
        "13TeV" => EnergyTable {
            r_vbf: YR4_RVBF_13TEV,
            ggh: [1.04, 0.002, -0.038, -0.005, 0.0004, 0.00002],
            ggzh: [0.456, 0.0004, 2.455, 0.003, -1.902, -0.011],
            thq: [2.633, 3.578, -5.211], // SMHiggsBuilder.py:248
            thw: [2.909, 2.310, -4.220], // SMHiggsBuilder.py:263
        },
        "14TeV" => EnergyTable {
            r_vbf: YR4_RVBF_14TEV,
            ggh: [1.039, 0.002, -0.037, -0.005, 0.0004, 0.00002],
            ggzh: [0.468, 0.0004, 2.475, 0.003, -1.935, -0.010],
            thq: [2.582, 3.538, -5.120], // SMHiggsBuilder.py:249
            thw: [2.988, 2.397, -4.385], // SMHiggsBuilder.py:264
        },
        _ => return None,
    })
}

/// LHCHXSWG SM Higgs branching ratios and loop-scaling coefficients at a chosen `(mass, sqrts)`.
struct SmHiggsParams {
    /// SM branching ratios in the order of [`YR4_SM_BR_ORDER`] (raw YR4 spline values; normalized by their
    /// sum in `kappa_H2`)
    br: Vec<f64>,
    /// The coefficients of [`EnergyTable`], with VBF's `R_VBF` at this mass
    r_vbf: f64,
    ggh: [f64; 6],
    ggzh: [f64; 6],
    thq: [f64; 3],
    thw: [f64; 3],
    /// hgluglu: (kt^2, kb^2, kt*kb)
    hgluglu: Vec<f64>,
    /// hgg: (tt, bb, WW, tb, tW, bW, ll, tl, bl, lW)
    hgg: Vec<f64>,
    /// hzg: (tt, bb, WW, tb, tW, bW, ll, tl, bl, lW)
    hzg: Vec<f64>,
}

/// VH `R_VH = sigma_ZH / sigma_WH` at mH = 125 GeV (LHCHXSWG 13 TeV: 0.888 / 1.383 = 0.642;
/// documented extension for merged `VH_*` processes, which Combine's kappa models reject).
const R_VH: f64 = 0.642;

impl SmHiggsParams {
    /// LHCHXSWG YR4 tables matching Combine `data/lhc-hxswg/sm/br/BR4.txt` and
    /// `data/lhc-hxswg/couplings/*.txt` across $m_H \in [120.00, 130.00]$ GeV and
    /// 7/8/13/14 TeV (plus linear interpolation for approximate 13.6 TeV) via Fritsch–Carlson
    /// monotone cubic Hermite splines (`PHYS-08`). Returns the warning that goes with an approximate energy.
    ///
    /// Exact knot interpolation at `125.00` and `125.09` GeV guarantees bit-for-bit agreement with
    /// YR4 `BR4.txt` and all existing 125.00 / 125.09 GeV tests.
    fn for_mass_energy(mass: f64, energy: &str) -> Result<(Self, Option<String>), String> {
        validate_yr4_mass(mass)?;
        let br: Vec<f64> = br_splines()?.iter().map(|sp| sp.eval(mass)).collect();
        let unsupported = || {
            format!(
                "SM Higgs tables: unsupported center-of-mass energy '{energy}' \
                 (supported: 7TeV, 8TeV, 13TeV, 14TeV, and approximate 13p6TeV)"
            )
        };
        let r_vbf_at = |vals: &[f64; 3]| -> Result<f64, String> {
            Ok(MonotoneCubicSpline::new(&YR4_THW_MASS_KNOTS, vals)?.eval(mass))
        };

        let tabulated = if is_13p6tev(energy) { "13TeV" } else { energy };
        let mut table = energy_table(tabulated).ok_or_else(unsupported)?;
        let mut r_vbf = r_vbf_at(&table.r_vbf)?;
        let mut warning = None;
        if is_13p6tev(energy) {
            let table_14 = energy_table("14TeV").ok_or_else(unsupported)?;
            let mix = |a: &mut f64, b: f64| *a += WEIGHT_14TEV_AT_13P6TEV * (b - *a);
            mix(&mut r_vbf, r_vbf_at(&table_14.r_vbf)?);
            for (coeffs, coeffs_14) in [
                (&mut table.ggh[..], &table_14.ggh[..]),
                (&mut table.ggzh, &table_14.ggzh),
                (&mut table.thq, &table_14.thq),
                (&mut table.thw, &table_14.thw),
            ] {
                for (a, &b) in coeffs.iter_mut().zip(coeffs_14) {
                    mix(a, b);
                }
            }
            warning = Some(
                "WARNING: SM Higgs coupling table at 13.6 TeV is not tabulated in Combine/YR4; \
                 approximating via 60% linear interpolation between 13 TeV and 14 TeV tables"
                    .into(),
            );
        }

        let loop_coeffs = |rows: &[[f64; 7]]| -> Result<Vec<f64>, String> {
            rows.iter()
                .map(|row| Ok(MonotoneCubicSpline::new(&YR4_LOOP_MASS_KNOTS, row)?.eval(mass)))
                .collect()
        };
        let params = Self {
            br,
            r_vbf,
            ggh: table.ggh,
            ggzh: table.ggzh,
            thq: table.thq,
            thw: table.thw,
            hgluglu: loop_coeffs(&YR4_HGLUGLU_COEFFS)?,
            hgg: loop_coeffs(&YR4_HGG_COEFFS)?,
            hzg: loop_coeffs(&YR4_HZG_COEFFS)?,
        };
        Ok((params, warning))
    }
}

/// Named sub-expressions of a scaling formula, see [`compile_named_expr_with_ast`].
type Helpers = HashMap<String, String>;

const KNOWN_PROD: [&str; 12] = [
    "ggH", "qqH", "VH", "WH", "ZH", "ttH", "tHq", "tHW", "ggZH", "bbH", "WPlusH", "WMinusH",
];

/// The decay tags process and channel names may carry.
const KNOWN_DECAYS: [&str; 11] = [
    "hgluglu", "hww", "hzz", "hgg", "htt", "hbb", "hzg", "hcc", "hmm", "hss", "hinv",
];

/// The decays of the ratio and signal-strength models when the signals carry no tag.
const MAIN_DECAYS: [&str; 5] = ["hbb", "htt", "hgg", "hww", "hzz"];

/// `MH` of the LHC Run-1 combination, where the models since [`apply_lambdas_l1`] have their SM reference.
const REFERENCE_MASS: f64 = 125.09;

/// What the names of a signal's process and channel say about it.
struct HiggsMode<'e> {
    /// One of [`KNOWN_PROD`], with `WH` for both charges
    prod: &'static str,
    decay: Option<&'static str>,
    energy: &'e str,
}

impl<'e> HiggsMode<'e> {
    /// Extract the production mode, the optional decay and the energy following Combine's
    /// `getHiggsProdDecMode` without depending on datacard filenames!
    fn of(cell: &Cell, default_energy: &'e str) -> Result<Self, String> {
        let process = &cell.process;
        let prod_raw = process.split('_').next().unwrap_or(process);
        let known = KNOWN_PROD.into_iter().find(|&p| p == prod_raw);
        let prod = match known {
            Some("WPlusH" | "WMinusH") => "WH",
            Some(prod) => prod,
            None => {
                return Err(format!(
                    "Higgs model: unrecognized production mode '{prod_raw}' in {cell} \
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
        let decay_source = match process.rsplit_once('_') {
            Some((_, suffix)) => suffix,
            None => &cell.channel,
        };
        let lower = decay_source.to_ascii_lowercase();
        let matches: Vec<&str> = KNOWN_DECAYS
            .into_iter()
            .filter(|&d| lower.contains(d))
            .collect();
        if matches.len() > 1 {
            return Err(format!(
                "Higgs model: ambiguous decay mode in {cell}: '{decay_source}' matches multiple decays [{}]",
                matches.join(", ")
            ));
        }

        let tags = ["13p6TeV", "13.6TeV", "14TeV", "13TeV", "8TeV", "7TeV"];
        let tagged = tags
            .into_iter()
            .find(|tag| process.contains(tag) || cell.channel.contains(tag));
        Ok(Self {
            prod,
            decay: matches.first().copied(),
            energy: match tagged {
                Some("13.6TeV") => "13p6TeV",
                Some(energy) => energy,
                None => default_energy,
            },
        })
    }

    /// The decay of `cell` for a model that needs it.
    fn require_decay(&self, label: &str, cell: impl fmt::Display) -> Result<&'static str, String> {
        self.decay
            .ok_or_else(|| format!("{label}: could not determine Higgs decay mode for {cell}"))
    }

    /// Whether production is fermion-associated (`F`: ggH, ttH, bbH, tH) and not vector-boson-associated
    /// (`V`), matching Combine `PhysicsModel.py`.
    fn is_fermionic(&self) -> bool {
        matches!(self.prod, "ggH" | "ttH" | "bbH" | "tHq" | "tHW")
    }
}

/// The distinct decay modes of the signals, the main ones first.
fn detect_signal_decays(model: &Model) -> Result<Vec<String>, String> {
    let mut found = HashSet::new();
    for i in (0..model.cells.len()).filter(|&i| model.is_signal[i]) {
        found.extend(HiggsMode::of(&Cell::of(model, i), "13TeV")?.decay);
    }
    let rare = ["hmm", "hzg", "hcc", "hgluglu", "hss", "hinv"];
    let ordered = MAIN_DECAYS.into_iter().chain(rare);
    Ok(ordered
        .filter(|d| found.contains(d))
        .map(str::to_string)
        .collect())
}

/// The lower-case decays of a `modes=` option.
fn decay_list(list: &str) -> Vec<String> {
    name_list(&list.to_ascii_lowercase())
}

fn owned(names: &[&str]) -> Vec<String> {
    names.iter().map(|name| name.to_string()).collect()
}

/// `(c1*term1 + c2*term2 + ...) / (c1 + c2 + ...)`: a scaling that is 1 at the SM point. A term may be `1`.
fn normalized_sum(coeffs: &[f64], terms: &[String]) -> String {
    let sum: f64 = coeffs.iter().sum();
    let weighted: Vec<String> = coeffs
        .iter()
        .zip(terms)
        .map(|(c, term)| match term.as_str() {
            "1" => format!("({c:.15e})"),
            _ => format!("({c:.15e})*{term}"),
        })
        .collect();
    format!("({}) / ({sum:.15e})", weighted.join(" + "))
}

fn squared(k: &str) -> String {
    format!("({k})^2")
}

fn product(a: &str, b: &str) -> String {
    format!("({a})*({b})")
}

/// The scaling of a process with two couplings in its amplitude, such as tHq and tHW (top and W).
fn two_coupling_form(coeffs: &[f64], a: &str, b: &str) -> String {
    normalized_sum(coeffs, &[squared(a), squared(b), product(a, b)])
}

/// The scaling of the hgg and hzg loops by the top, bottom, W and tau couplings.
fn photon_loop_form(coeffs: &[f64], t: &str, b: &str, w: &str, l: &str) -> String {
    let terms = [
        squared(t),
        squared(b),
        squared(w),
        product(t, b),
        product(t, w),
        product(b, w),
        squared(l),
        product(t, l),
        product(b, l),
        product(w, l),
    ];
    normalized_sum(coeffs, &terms)
}

/// Expressions for the couplings' scale factors.
struct Kappas<'a> {
    w: &'a str,
    z: &'a str,
    t: &'a str,
    b: &'a str,
    tau: &'a str,
    mu: &'a str,
    c: &'a str,
    /// Effective couplings to gluons, photons and Z gamma; without one, the loop is resolved
    g: Option<&'a str>,
    gam: Option<&'a str>,
    zgam: Option<&'a str>,
    /// Branching ratios to invisible and undetected final states
    br_inv: Option<&'a str>,
    br_undet: Option<&'a str>,
}

impl<'a> Kappas<'a> {
    /// One coupling to vector bosons and one to fermions, loops resolved.
    fn universal(v: &'a str, f: &'a str) -> Self {
        Self {
            w: v,
            z: v,
            t: f,
            b: f,
            tau: f,
            mu: f,
            c: f,
            g: None,
            gam: None,
            zgam: None,
            br_inv: None,
            br_undet: None,
        }
    }

    /// Build the exact resolved-loop + total-width scaling expressions `xs_<production>`, `pw_<decay>` and
    /// `kappa_H2` for these couplings, with the reference's optional YR4 `BRU` partial-width uncertainty
    /// factors `bru_<decay>` (`PHYS-05`) and floating-`MH` spline placeholders (`PHYS-08`).
    fn helpers(&self, sm: &SmReference, table: &SmHiggsParams) -> Helpers {
        let &Self {
            w,
            z,
            t,
            b,
            tau,
            mu,
            c,
            ..
        } = self;
        let mut h = Helpers::new();

        // Production scalings
        let vector_mix = |r: f64| format!("(({w})^2 + ({r:.15e})*({z})^2) / ({:.15e})", 1.0 + r);
        h.insert("xs_qqH".into(), vector_mix(table.r_vbf));
        h.insert("xs_WH".into(), squared(w));
        h.insert("xs_ZH".into(), squared(z));
        // Merged VH cross-section weighting using sigma_ZH / sigma_WH = 0.642 (LHCHXSWG 13 TeV:
        // 0.888 pb / 1.383 pb), instead of VBF's sigma_ZZH / sigma_WWH = 0.364 (`REV-PHYS-05`).
        h.insert("xs_VH".into(), vector_mix(R_VH));
        h.insert("xs_ttH".into(), squared(t));
        h.insert("xs_bbH".into(), squared(b));
        let ggh_terms = [
            squared(t),
            squared(b),
            product(t, b),
            product(t, c),
            product(b, c),
            squared(c),
        ];
        h.insert(
            "xs_ggH".into(),
            self.g
                .map_or_else(|| normalized_sum(&table.ggh, &ggh_terms), squared),
        );
        let ggzh_terms = [
            squared(t),
            squared(b),
            squared(z),
            product(t, b),
            product(t, z),
            product(b, z),
        ];
        h.insert("xs_ggZH".into(), normalized_sum(&table.ggzh, &ggzh_terms));
        h.insert("xs_tHq".into(), two_coupling_form(&table.thq, t, w));
        h.insert("xs_tHW".into(), two_coupling_form(&table.thw, t, w));

        // Partial-width scalings
        for (decay, coupling) in [
            ("hww", w),
            ("hzz", z),
            ("hbb", b),
            ("hss", b),
            ("hcc", c),
            ("htt", tau),
            ("hmm", mu),
        ] {
            h.insert(format!("pw_{decay}"), squared(coupling));
        }
        h.insert(
            "pw_hgluglu".into(),
            self.g
                .map_or_else(|| two_coupling_form(&table.hgluglu, t, b), squared),
        );
        for (decay, effective, coeffs) in [
            ("hgg", self.gam, &table.hgg),
            ("hzg", self.zgam, &table.hzg),
        ] {
            let scaling = effective.map_or_else(|| photon_loop_form(coeffs, t, b, w, tau), squared);
            h.insert(format!("pw_{decay}"), scaling);
        }
        sm.insert_bru_factors(&mut h);

        // Total width closure kappa_H^2
        let (width, br_sum) = sm.width_sum(table, |d| format!("pw_{d}*bru_{d}"));
        // Guard BSM denominator `1 - BRinv - BRundet > 0` so unphysical points inside the POI box
        // evaluate as non-finite (NLL = +inf) instead of yielding 0 or negative partial/total widths
        // (`PHYS-18`), while preserving Combine's exact `BRundet` POI parameterization.
        let bsm_brs: Vec<&str> = [self.br_inv, self.br_undet].into_iter().flatten().collect();
        let denominator = if bsm_brs.is_empty() {
            br_sum
        } else {
            let visible = format!("1.0 - ({})", bsm_brs.join(") - ("));
            format!("(({visible}) > 0.0 ? ({br_sum} * ({visible})) : (0.0 / 0.0))")
        };
        h.insert("kappa_H2".into(), format!("({width}) / ({denominator})"));
        h
    }
}

/// The SM reference of a coupling model: where its tables are read and what varies them.
struct SmReference {
    mass: f64,
    energy: String,
    /// Partial-width uncertainties, if the model has them
    bru: Option<BruFactors>,
    /// The branching ratios `sm_br_<decay>` in a floating `MH`; none at fixed mass
    br_splines: HashMap<String, (Expr, usize)>,
}

impl SmReference {
    fn at_13tev(mass: f64) -> Self {
        Self {
            mass,
            energy: "13TeV".into(),
            bru: None,
            br_splines: HashMap::new(),
        }
    }

    /// Read `mass=`, `energy=` or an option every Higgs model has.
    fn option(&mut self, b: &mut ModelBuilder, po: &str) -> Result<(), String> {
        match split_option(po) {
            ("mass", Some(v)) => self.mass = parse_f64_or_inf(v)?,
            ("energy", Some(v)) => self.energy = v.to_string(),
            _ => b.common_option(po)?,
        }
        Ok(())
    }

    /// Let the branching ratios follow `MH`, declared as a POI if `higgsMassRange=` asks for it.
    fn float_mass(&mut self, b: &mut ModelBuilder, initial: f64) -> Result<(), String> {
        if let Some(mh) = b.mass_poi(initial)? {
            let splines = br_splines()?;
            self.br_splines = YR4_SM_BR_ORDER
                .iter()
                .zip(&splines)
                .map(|(&(name, _), sp)| (format!("sm_br_{name}"), (sp.to_expr(0), mh)))
                .collect();
        }
        Ok(())
    }

    /// YR4 partial-width uncertainty scalings (`PHYS-05`): `bru_d = exp(sum w_{d,k} theta_k)` or `1.0`
    fn insert_bru_factors(&self, h: &mut Helpers) {
        for &(decay, _) in &YR4_SM_BR_ORDER {
            let factor = self.bru.as_ref().and_then(|factors| factors.get(decay));
            let factor = factor.cloned().unwrap_or_else(|| "1.0".into());
            h.insert(format!("bru_{decay}"), factor);
        }
    }

    /// `sum_d BR_d * factor(d)` over all SM decays, and the sum of the branching ratios alone.
    fn width_sum(
        &self,
        table: &SmHiggsParams,
        factor: impl Fn(&str) -> String,
    ) -> (String, String) {
        let floating = !self.br_splines.is_empty();
        let mut terms = Vec::new();
        let mut brs = Vec::new();
        for (&(d, _), br) in YR4_SM_BR_ORDER.iter().zip(&table.br) {
            let br = if floating {
                format!("sm_br_{d}")
            } else {
                format!("({br:.15e})")
            };
            terms.push(format!("{br}*{}", factor(d)));
            brs.push(br);
        }
        let br_sum = if floating {
            format!("({})", brs.join(" + "))
        } else {
            format!("({:.15e})", table.br.iter().sum::<f64>())
        };
        (terms.join(" + "), br_sum)
    }

    /// Scale every signal by a formula in its production and decay mode.
    ///
    /// `formula_for` gives the decay and the formula of a cell, `helpers_at` the formula's named sub-expressions
    /// for the table of an energy (given by name, too). The scaling expressions are named
    /// `<prefix>_<production>_<decay>_<energy>`. `echo_warnings` prints warnings about the tables on stderr, too.
    fn scale_signals(
        &self,
        b: &mut ModelBuilder,
        prefix: &str,
        echo_warnings: bool,
        helpers_at: impl Fn(&mut ModelBuilder, &SmHiggsParams, &str) -> Helpers,
        mut formula_for: impl FnMut(
            &mut ModelBuilder,
            &Cell,
            &HiggsMode,
        ) -> Result<(&'static str, String), String>,
    ) -> Result<(), String> {
        let table_at = |b: &mut ModelBuilder, energy: &str| {
            let (table, warning) = SmHiggsParams::for_mass_energy(self.mass, energy)?;
            if let Some(warning) = warning {
                b.warn_once(warning, echo_warnings);
            }
            Ok::<_, String>(table)
        };
        // Validate default mass/energy eagerly even if card has 0 signal cells
        table_at(b, &self.energy)?;
        let mut helpers: HashMap<String, Helpers> = HashMap::new();
        let mut scales: HashMap<String, YieldScale> = HashMap::new();
        b.scale_signals(|b, cell| {
            let mode = HiggsMode::of(cell, &self.energy)?;
            let (decay, formula) = formula_for(b, cell, &mode)?;
            let HiggsMode { prod, energy, .. } = mode;
            if !helpers.contains_key(energy) {
                let table = table_at(b, energy)?;
                helpers.insert(energy.to_string(), helpers_at(b, &table, energy));
            }
            // The bins of a process share its expression
            let name = format!("{prefix}_{prod}_{decay}_{energy}");
            let scale = match scales.get(&name) {
                Some(&scale) => scale,
                None => {
                    let scale =
                        b.scale_with(&*name, &formula, &helpers[energy], &self.br_splines)?;
                    scales.insert(name, scale);
                    scale
                }
            };
            b.trace(|| format!("{cell} ({prod}, {decay}, {energy}) -> {formula}"));
            Ok(scale)
        })
    }

    /// Scale every signal by its production and partial width over the total width, all in `kappas`;
    /// `definitions` are named expressions the kappas are given in.
    fn scale_by_kappas(
        &self,
        b: &mut ModelBuilder,
        prefix: &str,
        kappas: &Kappas,
        definitions: &[(&str, &str)],
    ) -> Result<(), String> {
        let helpers_at = |_: &mut ModelBuilder, table: &SmHiggsParams, _: &str| {
            let mut h = kappas.helpers(self, table);
            h.extend(
                definitions
                    .iter()
                    .map(|&(name, text)| (name.into(), text.into())),
            );
            h
        };
        let mut warned_vh_energy = false;
        self.scale_signals(b, prefix, true, helpers_at, |b, cell, mode| {
            let decays = "_hgg, _hzz, _hww, _hbb, _htt, _hmm, _hzg, _hcc, _hgluglu, _hinv";
            let wanted = format_args!("signal {cell} (include one of {decays})");
            let decay = mode.require_decay(prefix, wanted)?;
            let HiggsMode { prod, energy, .. } = *mode;
            if prod == "VH" && energy != "13TeV" && !warned_vh_energy {
                warned_vh_energy = true;
                let warning = format!(
                    "WARNING: {prefix}: merged VH production at {energy} uses 13 TeV sigma_ZH/sigma_WH = 0.642 \
                     (split WH and ZH processes for exact {energy} weighting)"
                );
                b.warn_once(warning, true);
            }
            let formula = match (decay, kappas.br_inv) {
                ("hinv", Some(br_inv)) => format!("xs_{prod} * ({br_inv})"),
                ("hinv", None) => "0.0".to_string(),
                _ => format!("xs_{prod} * pw_{decay} * bru_{decay} / kappa_H2"),
            };
            Ok((decay, formula))
        })
    }
}

// --- 4a. cVcF / kVkF / K3 / K3Inv ---

fn apply_cvcf(
    model: &mut Model,
    options: &[String],
    default_mass: Option<f64>,
    default_inv: bool,
) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "cVcF");
    let mut sm = SmReference::at_13tev(default_mass.unwrap_or(125.0));
    let mut bru = None;
    let mut add_inv = default_inv;
    let mut kv_range = (0.0, 2.0);
    let mut kf_range = (-2.0, 2.0);
    for po in options {
        match split_option(po) {
            ("BRU" | "doBRU", Some(v)) => bru = Some(parse_bru(&b.label, po, v)?),
            ("doBSM" | "addInvisible" | "floatbrinv", Some("1")) => add_inv = true,
            ("doBSM" | "addInvisible" | "floatbrinv", Some("0")) => add_inv = false,
            ("kVRange" | "cVRange", Some(v)) => kv_range = parse_range_pair(v)?,
            ("kFRange" | "cFRange", Some(v)) => kf_range = parse_range_pair(v)?,
            ("dohmm" | "dohzg", Some(_)) => return Err(unsupported_by_cvcf(po)),
            (key, _) if key.starts_with("dohcc") => return Err(unsupported_by_cvcf(po)),
            _ => sm.option(&mut b, po)?,
        }
    }

    sm.bru = bru_factors(&mut b, "cVcF", bru)?;
    b.poi("kappa_V", 1.0, kv_range)?;
    b.poi("kappa_F", 1.0, kf_range)?;
    let mut kappas = Kappas::universal("kappa_V", "kappa_F");
    if add_inv {
        b.poi("BRinv", 0.0, (0.0, 1.0))?;
        kappas.br_inv = Some("BRinv");
        b.label = "cVcFinv".into();
    }
    sm.float_mass(&mut b, sm.mass)?;
    sm.scale_by_kappas(&mut b, "cVcF", &kappas, &[])?;
    b.warn_if_dead_mh();
    b.finish()
}

fn unsupported_by_cvcf(po: &str) -> String {
    format!(
        "cVcF: option '{po}' is not supported by cVcF/K3 (all fermions share kappa_F and loops are resolved)"
    )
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
    let mut b = ModelBuilder::new(model, "c5/c7");
    let mut sm = SmReference::at_13tev(default_mass.unwrap_or(125.0));
    let mut bru = None;
    let mut add_inv = matches!(variant, KappaVariant::C7Inv | KappaVariant::C7Undet);
    let mut add_undet = variant == KappaVariant::C7Undet;
    // Match Combine's `LHCHCGModels.py:51` (`self.promote_hmm = True`) when the card contains
    // an H->mumu signal process (auto-detected via exact decay parsing, matching `L1`), while
    // avoiding an unconstrained flat `kappa_mu` direction on cards with no H->mumu signal.
    let mut do_hmm: Option<bool> = None;
    let mut do_hzg = false;
    let mut add_kc = false;
    for po in options {
        match split_option(po) {
            ("BRU" | "doBRU", Some(v)) => bru = Some(parse_bru(&b.label, po, v)?),
            ("dohmm", v) => do_hmm = Some(b.flag(po, v)?),
            ("dohzg", v) => do_hzg = b.flag(po, v)?,
            ("addInvisible" | "doBSM", Some("1")) => add_inv = true,
            ("addInvisible", Some("0")) => add_inv = false,
            ("addUndetected", Some("1")) => add_undet = true,
            ("addKappaC", Some("1")) => add_kc = true,
            // Combine no-op on K1/K2 (LHCHCGModels.py:87-98 only affects ratio models)
            ("dohccgluglu", Some(_)) => {}
            _ => sm.option(&mut b, po)?,
        }
    }

    sm.bru = bru_factors(&mut b, "kappa model", bru)?;

    // Core 5 tree-level couplings (exact Combine LHCHCGModels bounds)
    b.poi("kappa_W", 1.0, (0.0, 2.0))?;
    b.poi("kappa_Z", 1.0, (0.0, 2.0))?;
    b.poi("kappa_tau", 1.0, (0.0, 3.0))?;
    b.poi("kappa_t", 1.0, (0.0, 4.0))?;
    b.poi("kappa_b", 1.0, (0.0, 3.0))?;
    let mut kappas = Kappas {
        w: "kappa_W",
        z: "kappa_Z",
        t: "kappa_t",
        b: "kappa_b",
        tau: "kappa_tau",
        mu: "kappa_tau",
        c: "kappa_t",
        g: None,
        gam: None,
        zgam: None,
        br_inv: None,
        br_undet: None,
    };

    let has_hmm_signal = has_hmm_signal(b.model)?;
    if do_hmm.unwrap_or(has_hmm_signal) {
        // Match Combine's `LHCHCGModels.py:455,467-481`: `kappa_mu` floats in [0, 5] as a
        // nuisance parameter and is not forced into the POI set.
        b.floating("kappa_mu", 1.0, (0.0, 5.0))?;
        kappas.mu = "kappa_mu";
    }
    if add_kc {
        b.poi("kappa_c", 1.0, (0.0, 10.0))?;
        kappas.c = "kappa_c";
    }
    if variant != KappaVariant::C5 {
        b.poi("kappa_g", 1.0, (0.0, 2.0))?;
        b.poi("kappa_gam", 1.0, (0.0, 2.5))?;
        kappas.g = Some("kappa_g");
        kappas.gam = Some("kappa_gam");
        // Upstream Combine LHCHCGModels.py:512-515: K2 without `dohzg` sets Scaling_hzg = kappa_gam^2.
        kappas.zgam = Some("kappa_gam");
        if do_hzg {
            b.poi("kappa_Zgam", 1.0, (0.0, 5.0))?;
            kappas.zgam = Some("kappa_Zgam");
        }
    }
    if add_inv {
        b.poi("BRinv", 0.0, (0.0, 1.0))?;
        kappas.br_inv = Some("BRinv");
    }
    if add_undet {
        b.poi("BRundet", 0.0, (0.0, 1.0))?;
        kappas.br_undet = Some("BRundet");
    }
    sm.float_mass(&mut b, 125.0)?;
    if add_inv && add_undet {
        b.notes.push(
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
    b.label = label.into();
    sm.scale_by_kappas(&mut b, label, &kappas, &[])?;
    b.warn_if_dead_mh();
    b.finish()
}

fn has_hmm_signal(model: &Model) -> Result<bool, String> {
    Ok(detect_signal_decays(model)?.iter().any(|d| d == "hmm"))
}

// --- 4c. floatingXSHiggs ---

fn apply_floating_xs_higgs(
    model: &mut Model,
    options: &[String],
) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "floatingXSHiggs");
    let mut modes = owned(&["ggH", "qqH", "VH", "ttH"]);
    let mut tth_as_ggh = false;
    let mut custom_pois: Option<Vec<String>> = None;
    let mut ranges: HashMap<&str, (f64, f64)> = HashMap::from([
        ("ggH", (0.0, 4.0)),
        ("qqH", (0.0, 10.0)),
        ("VH", (0.0, 20.0)),
        ("WH", (0.0, 20.0)),
        ("ZH", (0.0, 20.0)),
        ("ttH", (0.0, 20.0)),
    ]);
    for po in options {
        match split_option(po) {
            ("modes", Some(v)) => modes = name_list(v),
            ("ttH", Some("ggH")) => tth_as_ggh = true,
            ("poi", Some(v)) => custom_pois = Some(name_list(v)),
            ("higgsMassRange", Some(_)) => b.common_option(po)?,
            _ => match po.split_once("Range=") {
                Some((mode, v)) => {
                    let range = ranges
                        .get_mut(mode)
                        .ok_or_else(|| format!("floatingXSHiggs: unknown mode range '{po}'"))?;
                    *range = parse_range_pair(v)?;
                }
                None => b.common_option(po)?,
            },
        }
    }

    if tth_as_ggh {
        if !modes.iter().any(|m| m == "ggH") {
            return Err("floatingXSHiggs: cannot set ttH=ggH without ggH in modes".into());
        }
        modes.retain(|m| m != "ttH");
    }
    let mut mode_idx: HashMap<&str, usize> = HashMap::new();
    for m in &modes {
        let bounds = ranges.get(m.as_str()).copied().unwrap_or((0.0, 20.0));
        mode_idx.insert(m, b.poi(&format!("r_{m}"), 1.0, bounds)?);
    }

    b.scale_signals(|b, cell| {
        // The modes a production mode is scaled by, in order of preference
        let candidates: &[&str] = match HiggsMode::of(cell, "13TeV")?.prod {
            "ggH" | "bbH" => &["ggH"],
            "qqH" => &["qqH"],
            "ttH" | "tHq" | "tHW" if tth_as_ggh => &["ttH", "ggH"],
            "ttH" | "tHq" | "tHW" => &["ttH"],
            // Fixes Combine's PhysicsModel.py bug where r_WH and r_ZH were created but never wired!
            "WH" => &["WH", "VH"],
            "ZH" | "ggZH" => &["ZH", "VH"],
            _ => &["VH"],
        };
        Ok(
            match candidates.iter().find(|&m| mode_idx.contains_key(m)) {
                Some(mode) => {
                    b.trace(|| format!("{cell} -> r_{mode}"));
                    YieldScale::Param(mode_idx[mode])
                }
                None => {
                    b.trace(|| format!("{cell} -> 1"));
                    YieldScale::One
                }
            },
        )
    })?;

    if let Some(names) = custom_pois {
        b.pois = b.known_pois(&names)?;
    }
    b.unused_mass_poi(125.0)?;
    b.finish_or_keep_pois()
}

// --- 4d. rVrF (`rVrFXSHiggs`) ---

fn apply_rvrf(model: &mut Model, options: &[String]) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "rVrF");
    let mut rv_range = (-5.0, 15.0);
    let mut rf_range = (-4.0, 8.0);
    for po in options {
        match split_option(po) {
            ("RVRange" | "rVRange", Some(v)) => rv_range = parse_range_pair(v)?,
            ("RFRange" | "rFRange", Some(v)) => rf_range = parse_range_pair(v)?,
            _ => b.common_option(po)?,
        }
    }
    let rv = b.poi("RV", 1.0, rv_range)?;
    let rf = b.poi("RF", 1.0, rf_range)?;
    b.scale_signals(|b, cell| {
        let fermionic = HiggsMode::of(cell, "13TeV")?.is_fermionic();
        let (r, name) = if fermionic { (rf, "RF") } else { (rv, "RV") };
        b.trace(|| format!("{cell} -> {name}"));
        Ok(YieldScale::Param(r))
    })?;
    b.unused_mass_poi(125.0)?;
    b.finish()
}

// --- 4e. rWZrZ / rWZ (Custodial W/Z symmetry ratio) ---

fn apply_rwzrz(
    model: &mut Model,
    options: &[String],
    single_poi_default: bool,
) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "rWZrZ");
    let mut rwz_range = (0.0, 10.0);
    let mut rz_range = (0.0, 10.0);
    let mut single_poi = single_poi_default;
    for po in options {
        match split_option(po) {
            ("RwzRange" | "rWZRange", Some(v)) => rwz_range = parse_range_pair(v)?,
            ("RhzzRange" | "rZRange", Some(v)) => rz_range = parse_range_pair(v)?,
            ("poi", Some("Rwz")) => single_poi = true,
            ("poi", Some("Rwz,Rhzz")) => single_poi = false,
            _ => b.common_option(po)?,
        }
    }

    b.poi("Rwz", 1.0, rwz_range)?;
    let r_hzz = b.floating("Rhzz", 1.0, rz_range)?;
    if !single_poi {
        b.pois.push(r_hzz);
    }
    let r_hzz = YieldScale::Param(r_hzz);
    let r_hww = b.scale("Rhww", "Rhzz * Rwz")?;
    let zero = b.zero()?;

    // Without hww/hzz tags on any signal, the production mode tells W from Z
    let has_decay_tags = b.model.is_signal.iter().enumerate().any(|(i, &is_signal)| {
        let mode = || HiggsMode::of(&Cell::of(b.model, i), "13TeV");
        is_signal && mode().is_ok_and(|m| m.decay.is_some())
    });
    if has_decay_tags {
        b.scale_signals(|b, cell| {
            let (scale, text) = match HiggsMode::of(cell, "13TeV")?.decay {
                Some("hzz") => (r_hzz, "Rhzz"),
                Some("hww") => (r_hww, "Rhzz * Rwz"),
                _ => (zero, "0"),
            };
            b.trace(|| format!("{cell} -> {text}"));
            Ok(scale)
        })?;
    } else {
        let mix = |r: f64| format!("Rhzz * (Rwz + ({r:.15e})) / ({:.15e})", 1.0 + r);
        let (table, _) = SmHiggsParams::for_mass_energy(125.0, "13TeV")?;
        let r_vbf = b.scale("RqqH_wz", &mix(table.r_vbf))?;
        let r_vh = b.scale("RVH_wz", &mix(R_VH))?;
        b.scale_signals(|_, cell| {
            Ok(match HiggsMode::of(cell, "13TeV")?.prod {
                "ZH" | "ggZH" => r_hzz,
                "WH" => r_hww,
                "qqH" => r_vbf,
                "VH" => r_vh,
                _ => zero,
            })
        })?;
    }
    b.unused_mass_poi(125.0)?;
    b.finish()
}

// ===========================================================================
// 5. STXS-to-EFT / SMEFT Models (`stxs_eft`, `STXStoEFTModel`, `STXStoSMEFTModel`)
// ===========================================================================

struct EftPoiSpec {
    name: String,
    initial: f64,
    bounds: (f64, f64),
    /// Physical Wilson coefficient = `10^(-exponent) * poi_val`.
    exponent: i32,
}

/// `1 + sum_j A_j c_j + sum_{j <= k} B_jk c_j c_k` in the Wilson coefficients `c`.
#[derive(Clone, Default)]
struct EftPoly {
    /// Linear terms `A_j` indexed by Wilson coefficient name.
    linear: Vec<(String, f64)>,
    /// Quadratic terms `B_{jk}` (`j <= k`) indexed by `(name1, name2)`.
    quadratic: Vec<(String, String, f64)>,
}

struct EftParametrization {
    pois: Vec<EftPoiSpec>,
    /// Direct per-bin scaling entries (`mu_i = 1 + A c + B c c`), by a pattern for `channel/process`.
    bins: Vec<(String, EftPoly)>,
    /// Optional factorized production scaling (`prod_key -> EftPoly`).
    production: HashMap<String, EftPoly>,
    /// Optional factorized decay scaling (`decay_key -> EftPoly`).
    decay: HashMap<String, EftPoly>,
    /// Optional total-width scaling `S_tot(c)`.
    total_width: Option<EftPoly>,
}

impl EftPoly {
    /// The polynomial in the POIs, which are `scale_of` times smaller than the Wilson coefficients.
    fn to_formula(
        &self,
        scale_of: &HashMap<String, f64>,
        include_quad: bool,
    ) -> Result<String, String> {
        let scale = |kind: &str, poi: &str| {
            scale_of
                .get(poi)
                .copied()
                .ok_or_else(|| format!("STXS/EFT: {kind} term references undeclared POI '{poi}'"))
        };
        let mut terms = vec!["1.0".to_string()];
        for (p, a) in &self.linear {
            let eff = a * scale("linear", p)?;
            if eff != 0.0 {
                terms.push(format!("({eff:.15e})*{p}"));
            }
        }
        if include_quad {
            for (p1, p2, b) in &self.quadratic {
                let eff = b * scale("quadratic", p1)? * scale("quadratic", p2)?;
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
        fn ordered<'p>(a: &'p str, b: &'p str) -> (&'p str, &'p str) {
            if a <= b {
                (a, b)
            } else {
                (b, a)
            }
        }
        /// The sum of the coefficients of every key.
        fn collect<K: Eq + Hash>(terms: impl Iterator<Item = (K, f64)>) -> HashMap<K, f64> {
            let mut sums = HashMap::new();
            for (key, coefficient) in terms {
                *sums.entry(key).or_insert(0.0) += coefficient;
            }
            sums
        }

        let polys = [prod, dec, tot];
        let linear_terms = polys.map(|p| collect(p.linear.iter().map(|(k, a)| (k.as_str(), *a))));
        // `A` of production, decay and total width for every POI
        let first_order: Vec<[f64; 3]> = poi_names
            .iter()
            .map(|p| [0, 1, 2].map(|i| linear_terms[i].get(p.as_str()).copied().unwrap_or(0.0)))
            .collect();

        let mut expanded = EftPoly::default();
        for (name, [ap, ad, at]) in poi_names.iter().zip(&first_order) {
            let a = ap + ad - at;
            if a.abs() > 1e-15 {
                expanded.linear.push((name.clone(), a));
            }
        }
        if !include_quad {
            return expanded;
        }
        let quadratic_terms =
            polys.map(|p| collect(p.quadratic.iter().map(|(k1, k2, b)| (ordered(k1, k2), *b))));
        for (i, name_i) in poi_names.iter().enumerate() {
            let [api, adi, ati] = first_order[i];
            for (j, name_j) in poi_names.iter().enumerate().skip(i) {
                let key = ordered(name_i, name_j);
                let [bp, bd, bt] =
                    [0, 1, 2].map(|i| quadratic_terms[i].get(&key).copied().unwrap_or(0.0));
                let cross = if i == j {
                    api * adi - api * ati - adi * ati + ati * ati
                } else {
                    let [apj, adj, atj] = first_order[j];
                    api * adj + apj * adi - api * atj - apj * ati - adi * atj - adj * ati
                        + 2.0 * ati * atj
                };
                let b = (bp + bd - bt) + cross;
                if b.abs() > 1e-15 {
                    expanded.quadratic.push((name_i.clone(), name_j.clone(), b));
                }
            }
        }
        expanded
    }
}

/// The linear and the quadratic terms of an [`EftPoly`] of the built-in table.
type PresetPoly<'a> = (&'a [(&'a str, f64)], &'a [(&'a str, &'a str, f64)]);

/// The Warsaw-basis POIs of the built-in table: name, bound on `|c|`, exponent.
const EFT_PRESET_POIS: [(&str, f64, i32); 6] = [
    ("cHG", 5.0, 2),
    ("cHW", 5.0, 1),
    ("cHB", 5.0, 1),
    ("cHbox", 10.0, 0),
    ("cuH", 10.0, 0),
    ("cdH", 10.0, 0),
];

const EFT_PRESET_PRODUCTION: [(&str, PresetPoly); 6] = [
    (
        "ggH",
        (
            &[("cHG", 19.6), ("cHbox", 0.12), ("cuH", -0.125)],
            &[
                ("cHG", "cHG", 96.0),
                ("cHG", "cuH", -1.22),
                ("cuH", "cuH", 0.004),
            ],
        ),
    ),
    (
        "qqH",
        (
            &[("cHW", 1.85), ("cHB", 0.42), ("cHbox", 0.12)],
            &[
                ("cHW", "cHW", 0.92),
                ("cHW", "cHB", 0.31),
                ("cHB", "cHB", 0.08),
            ],
        ),
    ),
    (
        "WH",
        (&[("cHW", 2.90), ("cHbox", 0.12)], &[("cHW", "cHW", 2.15)]),
    ),
    (
        "ZH",
        (
            &[("cHW", 2.20), ("cHB", 0.85), ("cHbox", 0.12)],
            &[
                ("cHW", "cHW", 1.35),
                ("cHW", "cHB", 0.72),
                ("cHB", "cHB", 0.24),
            ],
        ),
    ),
    (
        "VH",
        (
            &[("cHW", 2.60), ("cHB", 0.35), ("cHbox", 0.12)],
            &[("cHW", "cHW", 1.75)],
        ),
    ),
    (
        "ttH",
        (
            &[("cuH", -0.122), ("cHG", 1.40), ("cHbox", 0.12)],
            &[("cuH", "cuH", 0.0038), ("cHG", "cHG", 1.80)],
        ),
    ),
];

const EFT_PRESET_DECAY: [(&str, PresetPoly); 6] = [
    (
        "hgg",
        (
            &[("cHW", -2.10), ("cHB", -7.05), ("cHbox", 0.12)],
            &[
                ("cHW", "cHW", 1.15),
                ("cHW", "cHB", 7.40),
                ("cHB", "cHB", 12.5),
            ],
        ),
    ),
    (
        "hzz",
        (
            &[("cHW", -0.45), ("cHB", -0.18), ("cHbox", 0.12)],
            &[("cHW", "cHW", 0.09)],
        ),
    ),
    (
        "hww",
        (&[("cHW", -0.58), ("cHbox", 0.12)], &[("cHW", "cHW", 0.11)]),
    ),
    (
        "hbb",
        (&[("cdH", -4.80), ("cHbox", 0.12)], &[("cdH", "cdH", 5.76)]),
    ),
    ("htt", (&[("cHbox", 0.12)], &[])),
    (
        "hgluglu",
        (
            &[("cHG", 19.6), ("cuH", -0.125), ("cHbox", 0.12)],
            &[("cHG", "cHG", 96.0)],
        ),
    ),
];

const EFT_PRESET_TOTAL_WIDTH: PresetPoly = (
    &[
        ("cHG", 1.61),
        ("cHW", -0.14),
        ("cHB", -0.02),
        ("cdH", -2.80),
        ("cHbox", 0.12),
    ],
    &[("cHG", "cHG", 7.86), ("cdH", "cdH", 3.35)],
);

const EFT_PRESET_STAGE1_2_BINS: [(&str, PresetPoly); 5] = [
    (
        ".*/ggH_0J.*",
        (
            &[("cHG", 19.6), ("cuH", -0.125), ("cHbox", 0.12)],
            &[("cHG", "cHG", 96.0)],
        ),
    ),
    (
        ".*/ggH_1J.*",
        (
            &[("cHG", 19.8), ("cuH", -0.122), ("cHbox", 0.12)],
            &[("cHG", "cHG", 98.0)],
        ),
    ),
    (
        ".*/ggH_GE2J.*",
        (
            &[("cHG", 20.4), ("cuH", -0.118), ("cHbox", 0.12)],
            &[("cHG", "cHG", 104.0)],
        ),
    ),
    (
        ".*/ggH_PTH_GT200.*",
        (
            &[("cHG", 24.5), ("cuH", -0.105), ("cHbox", 0.12)],
            &[("cHG", "cHG", 150.0)],
        ),
    ),
    (
        ".*/qqH_GE2J.*",
        (
            &[("cHW", 2.30), ("cHB", 0.55), ("cHbox", 0.12)],
            &[("cHW", "cHW", 1.45)],
        ),
    ),
];

fn builtin_eft_preset(name: &str) -> Result<EftParametrization, String> {
    fn poly(&(linear, quadratic): &PresetPoly) -> EftPoly {
        EftPoly {
            linear: linear.iter().map(|&(p, a)| (p.into(), a)).collect(),
            quadratic: quadratic
                .iter()
                .map(|&(p1, p2, b)| (p1.into(), p2.into(), b))
                .collect(),
        }
    }
    fn named<C: FromIterator<(String, EftPoly)>>(polys: &[(&str, PresetPoly)]) -> C {
        polys
            .iter()
            .map(|(key, p)| (key.to_string(), poly(p)))
            .collect()
    }

    let bins = match name.to_ascii_lowercase().as_str() {
        "illustrative" | "stage0_smeft" | "stage0" => Vec::new(),
        "illustrative_stage1_2" | "stage1_2_smeft" | "stage1_2" => named(&EFT_PRESET_STAGE1_2_BINS),
        other => {
            return Err(format!(
                "STXS/EFT: unknown built-in illustrative SMEFT preset '{other}' \
                 (expected 'illustrative', 'stage0_smeft', or 'stage1_2_smeft'; for publication-grade \
                 SMEFT or HEL-basis STXStoEFTModel supply an explicit paramFile=<file.toml|json>)"
            ));
        }
    };
    let pois = EFT_PRESET_POIS.map(|(name, bound, exponent)| EftPoiSpec {
        name: name.into(),
        initial: 0.0,
        bounds: (-bound, bound),
        exponent,
    });
    Ok(EftParametrization {
        pois: pois.into(),
        bins,
        production: named(&EFT_PRESET_PRODUCTION),
        decay: named(&EFT_PRESET_DECAY),
        total_width: Some(poly(&EFT_PRESET_TOTAL_WIDTH)),
    })
}

type JsonMap = serde_json::Map<String, Value>;

/// The value of the first of `keys` that is there.
fn first_of<'v>(obj: &'v JsonMap, keys: [&str; 2]) -> Option<&'v Value> {
    keys.into_iter().find_map(|key| obj.get(key))
}

fn parse_eft_poly(obj: &JsonMap) -> Result<EftPoly, String> {
    let mut poly = EftPoly::default();
    if let Some(linear) = first_of(obj, ["linear", "A"]) {
        let terms = linear
            .as_object()
            .ok_or("STXS/EFT: 'linear' must be a map of {poi: coeff}")?;
        for (poi, v) in terms {
            let a = v
                .as_f64()
                .ok_or_else(|| format!("STXS/EFT: non-numeric linear coeff for '{poi}'"))?;
            poly.linear.push((poi.clone(), a));
        }
    }
    match first_of(obj, ["quadratic", "B"]) {
        None => {}
        // `{"p1*p2": coeff}`, with `p` for `p*p`
        Some(Value::Object(terms)) => {
            for (key, v) in terms {
                let b = v
                    .as_f64()
                    .ok_or_else(|| format!("STXS/EFT: non-numeric quadratic coeff for '{key}'"))?;
                let separator = ['*', ':', ','].into_iter().find(|&c| key.contains(c));
                let (p1, p2) = separator
                    .and_then(|c| key.split_once(c))
                    .unwrap_or((key, key));
                poly.quadratic.push((p1.trim().into(), p2.trim().into(), b));
            }
        }
        // `[["p1", "p2", coeff], ...]`
        Some(Value::Array(terms)) => {
            for term in terms {
                let triple = term
                    .as_array()
                    .ok_or("STXS/EFT: quadratic array items must be [p1, p2, coeff]")?;
                let [p1, p2, b] = triple.as_slice() else {
                    return Err(
                        "STXS/EFT: quadratic entry must have 3 elements [p1, p2, coeff]".into(),
                    );
                };
                let p1 = p1.as_str().ok_or("STXS/EFT: quadratic p1 must be string")?;
                let p2 = p2.as_str().ok_or("STXS/EFT: quadratic p2 must be string")?;
                let b = b
                    .as_f64()
                    .ok_or("STXS/EFT: quadratic coeff must be number")?;
                poly.quadratic.push((p1.into(), p2.into(), b));
            }
        }
        Some(_) => return Err("STXS/EFT: 'quadratic' must be an object or array".into()),
    }
    Ok(poly)
}

fn parse_eft_poi(idx: usize, value: &Value) -> Result<EftPoiSpec, String> {
    let p = value
        .as_object()
        .ok_or_else(|| format!("STXS/EFT: poi[{idx}] must be an object"))?;
    let name = p
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("STXS/EFT: poi[{idx}] missing 'name'"))?;
    let bound = |v: &Value, side: &str| {
        v.as_f64()
            .or_else(|| v.as_str().and_then(|s| parse_f64_or_inf(s).ok()))
            .ok_or_else(|| format!("STXS/EFT: bad {side} bound for {name}"))
    };
    let bounds = match p.get("bounds").and_then(Value::as_array).map(Vec::as_slice) {
        None => (-10.0, 10.0),
        Some([lo, hi]) => (bound(lo, "lower")?, bound(hi, "upper")?),
        Some(_) => return Err(format!("STXS/EFT: poi[{idx}] bounds must have 2 entries")),
    };
    let exponent = p.get("exponent").and_then(Value::as_i64).unwrap_or(0);
    if !(-300..=300).contains(&exponent) {
        return Err(format!(
            "STXS/EFT: exponent {exponent} of {name} is not between -300 and 300"
        ));
    }
    Ok(EftPoiSpec {
        name: name.to_string(),
        initial: p.get("initial").and_then(Value::as_f64).unwrap_or(0.0),
        bounds,
        exponent: exponent as i32,
    })
}

fn load_eft_parametrization(path: &Path) -> Result<EftParametrization, String> {
    let root = load_json_or_toml(path, "STXS/EFT")?;
    let obj = root
        .as_object()
        .ok_or("STXS/EFT parameterization must be a JSON object / TOML table")?;

    let pois = first_of(obj, ["poi", "pois"])
        .and_then(Value::as_array)
        .ok_or("STXS/EFT parameterization requires 'poi' / 'pois' array")?
        .iter()
        .enumerate()
        .map(|(idx, value)| parse_eft_poi(idx, value))
        .collect::<Result<_, _>>()?;

    let mut bins = Vec::new();
    let bin_values = first_of(obj, ["bin", "bins"]).and_then(Value::as_array);
    for (idx, value) in bin_values.into_iter().flatten().enumerate() {
        let bin = value
            .as_object()
            .ok_or_else(|| format!("STXS/EFT: bin[{idx}] must be an object"))?;
        let pattern = first_of(bin, ["pattern", "process"])
            .and_then(Value::as_str)
            .ok_or_else(|| format!("STXS/EFT: bin[{idx}] missing 'pattern'"))?;
        bins.push((pattern.to_string(), parse_eft_poly(bin)?));
    }

    let polys_of = |key: &str| -> Result<HashMap<String, EftPoly>, String> {
        let polys = obj.get(key).and_then(Value::as_object);
        polys
            .into_iter()
            .flatten()
            .map(|(k, v)| {
                let poly = v
                    .as_object()
                    .ok_or_else(|| format!("STXS/EFT: {key}.{k} must be an object"))?;
                Ok((k.clone(), parse_eft_poly(poly)?))
            })
            .collect()
    };
    let total_width = obj.get("total_width").and_then(Value::as_object);
    Ok(EftParametrization {
        pois,
        bins,
        production: polys_of("production")?,
        decay: polys_of("decay")?,
        total_width: total_width.map(parse_eft_poly).transpose()?,
    })
}

fn apply_stxs_eft(
    model: &mut Model,
    options: &[String],
    is_hel: bool,
) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "STXS/EFT");
    let mut param_file: Option<&str> = None;
    let mut preset: Option<&str> = None;
    let mut include_quad = true;
    let mut expand_equations = false;
    let mut selected_pois: Option<Vec<String>> = None;
    let mut do_bru = false;
    for po in options {
        match split_option(po) {
            ("linear_only", None | Some("1" | "true"))
            | ("linearOnly", Some("1"))
            | ("linquad_only", Some("0")) => include_quad = false,
            ("linear_only", Some("0" | "false"))
            | ("linearOnly", Some("0"))
            | ("linquad_only", None | Some("1" | "true")) => include_quad = true,
            ("expand_equations", Some("1" | "true")) => expand_equations = true,
            ("expand_equations", Some("0" | "false")) => expand_equations = false,
            ("paramFile" | "parametrisation" | "parameterisation", Some(v)) => {
                if Path::new(v).exists() || v.ends_with(".json") || v.ends_with(".toml") {
                    param_file = Some(v);
                } else {
                    preset = Some(v);
                }
            }
            ("preset", Some(v)) => preset = Some(v),
            ("pois" | "POIs", Some(v)) => selected_pois = Some(name_list(v)),
            ("BRU" | "doBRU", Some(v)) => do_bru = parse_bru(&b.label, po, v)?,
            ("STXSU" | "stage0" | "freezeOtherParameters", Some(_)) => {
                return Err(format!(
                    "STXS/EFT: Combine option '{po}' is not yet implemented"
                ));
            }
            _ => b.common_option(po)?,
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
    let param = match (param_file, preset) {
        (Some(path), _) => load_eft_parametrization(Path::new(path))?,
        (None, Some(preset)) => {
            let warning = format!(
                "WARNING: STXStoSMEFTModel: using built-in illustrative 6-operator SMEFT table \
                 (preset='{preset}'); for publication-grade results supply an explicit \
                 parameterization via paramFile=<file.json|toml>"
            );
            b.warn_once(warning, true);
            builtin_eft_preset(preset)?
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
    for p in &param.pois {
        scale_of.insert(p.name.clone(), 10.0_f64.powi(-p.exponent));
        let selected = selected_pois
            .as_ref()
            .is_none_or(|names| names.contains(&p.name));
        let idx = b.param(&p.name, p.initial, p.bounds, !selected, true)?;
        if selected {
            b.pois.push(idx);
        }
        // EFT POIs no cell depends on are held constant, like an unused default `r`
        b.freeze_if_unused.push(idx);
    }
    for name in selected_pois.iter().flatten() {
        if !scale_of.contains_key(name) {
            return Err(format!(
                "STXS/EFT: requested POI '{name}' not defined in parameterization"
            ));
        }
    }

    let mut bins: Vec<(Regex, &EftPoly)> = Vec::with_capacity(param.bins.len());
    for (pattern, poly) in &param.bins {
        let channel = if pattern.contains('/') { "" } else { ".*/" };
        let re = full_match(&format!("{channel}{pattern}"))
            .map_err(|e| format!("STXS/EFT: invalid bin pattern '{pattern}': {e}"))?;
        bins.push((re, poly));
    }

    let mut helpers = Helpers::new();
    if do_bru {
        let mut sm = SmReference::at_13tev(125.09);
        sm.bru = Some(setup_yr4_bru_nuisances(&mut b)?);
        sm.insert_bru_factors(&mut helpers);
        let (table, _) = SmHiggsParams::for_mass_energy(sm.mass, &sm.energy)?;
        let (width, br_sum) = sm.width_sum(&table, |decay| format!("bru_{decay}"));
        helpers.insert("bru_Gtot".into(), format!("({width}) / {br_sum}"));
    }

    let has_decay_model = !param.decay.is_empty() || param.total_width.is_some();
    let total_width = param.total_width.unwrap_or_default();
    let no_scaling = EftPoly::default();
    let poi_names: Vec<String> = param.pois.iter().map(|p| p.name.clone()).collect();
    let formula_of = |poly: &EftPoly| poly.to_formula(&scale_of, include_quad);

    // The scaling formula of a signal process, if the parametrization has one
    let formula_for = |cell: &Cell| -> Result<Option<String>, String> {
        // Parse `(production, decay)` so BOTH bin-matched STXS processes AND production-fallback
        // processes always receive partial-width / total-width decay scaling (`REV-PHYS-02`).
        let mode = HiggsMode::of(cell, "13TeV").ok();
        let decay = mode.as_ref().and_then(|m| m.decay).or_else(|| {
            // Allow custom STXS bin names ending in `_<known_decay>` to pick up decay scaling too.
            let (_, suffix) = cell.process.rsplit_once('_')?;
            let suffix = suffix.to_ascii_lowercase();
            KNOWN_DECAYS.into_iter().find(|&d| suffix.contains(d))
        });
        // First try explicit per-bin pattern match (last match wins) for the production factor.
        let key = cell.to_string();
        let bin = bins.iter().rev().find(|(re, _)| re.is_match(&key));
        let production = match bin {
            Some((_, poly)) => Some(*poly),
            None => mode.and_then(|m| param.production.get(m.prod)),
        };
        let Some(production) = production else {
            return Ok(None);
        };
        let Some(decay) = decay.filter(|_| has_decay_model) else {
            return formula_of(production).map(Some);
        };
        let partial_width = param.decay.get(decay).unwrap_or(&no_scaling);
        let scaling = if expand_equations {
            formula_of(&EftPoly::taylor_expand(
                production,
                partial_width,
                &total_width,
                &poi_names,
                include_quad,
            ))?
        } else {
            let sp = formula_of(production)?;
            let sd = formula_of(partial_width)?;
            let st = formula_of(&total_width)?;
            // Guard total-width denominator S_tot > 0 so crossing a linear/quadratic EFT
            // pole evaluates as non-finite (NLL = +inf) instead of flipping yield signs (`PHYS-18`).
            format!("(({st}) > 0.0 ? (({sp}) * ({sd}) / ({st})) : (0.0 / 0.0))")
        };
        Ok(Some(if do_bru && decay != "hinv" {
            format!("({scaling}) * (bru_{decay} / bru_Gtot)")
        } else {
            scaling
        }))
    };

    // The bins of a channel share the scaling of a process
    let mut scales: HashMap<String, (YieldScale, String)> = HashMap::new();
    b.scale_signals(|b, cell| {
        let key = cell.to_string();
        if !scales.contains_key(&key) {
            let scaled = match formula_for(cell)? {
                Some(formula) => {
                    let name = format!("eft_{}_{}", cell.channel, cell.process);
                    let scale = b.scale_with(name, &formula, &helpers, &HashMap::new())?;
                    (scale, format!("-> {formula}"))
                }
                None => (YieldScale::One, "unmatched -> 1".to_string()),
            };
            scales.insert(key.clone(), scaled);
        }
        let (scale, text) = &scales[&key];
        b.trace(|| format!("STXS/EFT: {key} {text}"));
        Ok(*scale)
    })?;

    b.label = "STXStoSMEFTModel".into();
    b.unused_mass_poi(125.0)?;
    if is_hel {
        b.label = "STXStoEFTModel".into();
    }
    b.finish_or_keep_pois()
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
    let mut b = ModelBuilder::new(model, "twoHiggs");
    let mut sm = SmReference::at_13tev(default_mass.unwrap_or(125.0));
    let mut thdm_type: u8 = 2;
    let mut cosbma_range = (-1.0, 1.0);
    let mut tanbeta_range = (0.05, 50.0);
    for po in options {
        match split_option(po) {
            ("thdmtype" | "type", Some(v)) => {
                thdm_type = v.parse::<u8>().map_err(|_| {
                    format!("twoHiggs: invalid thdmtype '{v}' (expected 1, 2, 3, or 4)")
                })?;
                if !(1..=4).contains(&thdm_type) {
                    return Err(format!(
                        "twoHiggs: thdmtype must be 1, 2, 3, or 4, got {thdm_type}"
                    ));
                }
            }
            ("cosbmaRange", Some(v)) => cosbma_range = parse_range_pair(v)?,
            ("tanbetaRange", Some(v)) => {
                tanbeta_range = parse_range_pair(v)?;
                if tanbeta_range.0 <= 0.0 {
                    return Err(format!(
                        "twoHiggs: tanbeta lower bound must be > 0, got {}",
                        tanbeta_range.0
                    ));
                }
            }
            _ => sm.option(&mut b, po)?,
        }
    }

    b.poi("cosbma", 0.0, cosbma_range)?;
    b.poi("tanbeta", 1.0, tanbeta_range)?;
    sm.float_mass(&mut b, 125.0)?;

    // Smooth non-negative sin(beta - alpha) avoiding 1/(2*sqrt(0)) singularity at |cosbma| == 1
    let sinbma = "sqrt(max(1.0e-12, 1.0 - cosbma * cosbma))";
    let up = format!("({sinbma} + cosbma / tanbeta)");
    let down = format!("({sinbma} - tanbeta * cosbma)");
    let (down_type, lepton) = match thdm_type {
        1 => (&up, &up),
        2 => (&down, &down),
        3 => (&up, &down), // Lepton-specific
        _ => (&down, &up), // Flipped
    };
    let kappas = Kappas {
        b: "kd_2hdm",
        tau: "kl_2hdm",
        mu: "kl_2hdm",
        ..Kappas::universal("kV_2hdm", "ku_2hdm")
    };
    let definitions = [
        ("kV_2hdm", sinbma),
        ("ku_2hdm", &up),
        ("kd_2hdm", down_type),
        ("kl_2hdm", lepton),
    ];
    let prefix = format!("twohdm_type{thdm_type}");
    sm.scale_by_kappas(&mut b, &prefix, &kappas, &definitions)?;

    b.label = format!("twoHiggs(type={thdm_type})");
    b.warn_if_dead_mh();
    b.finish()
}

/// The options of Combine's `TwoHiggsModels` that are not there.
fn is_two_higgs_mass_option(po: &str) -> bool {
    po.starts_with("higgsMass") || po == "mHAsPOI" || po == "mHSMAsPOI"
}

/// Scale the SM Higgs processes by one scaling and the other signals by another (each with its text in the verbose
/// notes), as Combine's `TwoHiggsModels.py:29-37`.
fn scale_two_higgs(
    b: &mut ModelBuilder,
    name: &str,
    bsm_poi: &str,
    (sm_scale, sm_text): (YieldScale, &str),
    (bsm_scale, bsm_text): (YieldScale, &str),
    is_sm: impl Fn(&str) -> bool,
    is_bsm: impl Fn(&str) -> bool,
) -> Result<(), String> {
    let mut bsm_scaled_cells = 0usize;
    b.scale_cells(|b, cell| {
        let bsm = is_bsm(&cell.process);
        let (scale, text) = if !bsm && is_sm(&cell.process) {
            (sm_scale, sm_text)
        } else if bsm || cell.is_signal {
            bsm_scaled_cells += 1;
            (bsm_scale, bsm_text)
        } else {
            return Ok(YieldScale::One);
        };
        b.trace(|| format!("{cell} -> {text}"));
        Ok(scale)
    })?;
    if bsm_scaled_cells == 0 {
        return Err(format!(
            "{name}: BSM POI '{bsm_poi}' scales 0 cells (no non-SM signal process matched; \
             mark SM Higgs processes with '_SM' and declare BSM Higgs processes as signal)"
        ));
    }
    Ok(())
}

/// `HiggsPlusBSM` / `bsm_higgs` (`mu_SM`, `mu_BSM`) and `twoHiggsUnconstrained` (`r`, `r_SM`).
fn apply_higgs_plus_bsm(
    model: &mut Model,
    options: &[String],
    combine_twohiggs_names: bool,
) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "HiggsPlusBSM");
    let (name, sm_name, bsm_name, default_range) = if combine_twohiggs_names {
        ("twoHiggsUnconstrained", "r_SM", "r", (0.0, 4.0))
    } else {
        ("HiggsPlusBSM", "mu_SM", "mu_BSM", (0.0, 10.0))
    };
    let (mut sm_range, mut bsm_range) = (default_range, default_range);
    let mut fix_sm = combine_twohiggs_names;
    let mut sm_as_poi = !combine_twohiggs_names;
    let mut sm_pattern: Option<&str> = None;
    let mut bsm_pattern: Option<&str> = None;
    for po in options {
        match split_option(po) {
            ("fixSM", None | Some("1")) => (fix_sm, sm_as_poi) = (true, false),
            ("muSMFloating", None) => fix_sm = false,
            ("muSMAsPOI", None) => (fix_sm, sm_as_poi) = (false, true),
            ("muSMRange" | "rSMRange", Some(v)) => sm_range = parse_range_pair(v)?,
            ("muBSMRange" | "rRange", Some(v)) => bsm_range = parse_range_pair(v)?,
            ("smPattern" | "smRegex", Some(v)) => sm_pattern = Some(v),
            ("bsmPattern" | "bsmRegex", Some(v)) => bsm_pattern = Some(v),
            _ if is_two_higgs_mass_option(po) => {
                return Err(format!("{name}: option '{po}' is not yet implemented"));
            }
            _ => b.common_option(po)?,
        }
    }

    let sm = b.param(sm_name, 1.0, sm_range, fix_sm, true)?;
    if sm_as_poi {
        b.pois.push(sm);
    }
    let bsm = b.poi(bsm_name, 1.0, bsm_range)?;
    let compile = |option: &str, pattern: Option<&str>| {
        let re = pattern.map(full_match).transpose();
        re.map_err(|e| format!("HiggsPlusBSM: invalid {option}: {e}"))
    };
    let sm_re = compile("smPattern", sm_pattern)?;
    let bsm_re = compile("bsmPattern", bsm_pattern)?;

    // Upstream `TwoHiggsModels.py:29-37`:
    // - Processes ending in `_SM` (or matching user-supplied `smPattern`/`smRegex`) are scaled by
    //   `r_SM` EVEN IF declared as background!
    // - Non-SM signal processes (including plain `ggH`/`qqH`) are scaled by the BSM POI `r` (`mu_BSM`).
    // - Ordinary non-SM background processes remain unscaled (`YieldScale::One`).
    let is_sm = |p: &str| match &sm_re {
        Some(re) => re.is_match(p),
        None if combine_twohiggs_names => p.ends_with("_SM"),
        None => p.ends_with("_SM") || p.contains("_SM_") || p == "SMH" || p == "smH",
    };
    scale_two_higgs(
        &mut b,
        name,
        bsm_name,
        (YieldScale::Param(sm), sm_name),
        (YieldScale::Param(bsm), bsm_name),
        is_sm,
        |p| bsm_re.as_ref().is_some_and(|re| re.is_match(p)),
    )?;
    b.label = name.into();
    b.finish()
}

/// `TwoHiggsModels:singletMixing`: portal mixing between SM Higgs (`_SM`) and heavy scalar.
fn apply_singlet_mixing(
    model: &mut Model,
    options: &[String],
) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "singletMixing");
    let mut bsm_decays = false;
    let mut use_visible_mu = false;
    for po in options {
        match po.as_str() {
            "BSMDecays" => bsm_decays = true,
            "UseVisibleMu" => use_visible_mu = true,
            _ if is_two_higgs_mass_option(po) => {
                return Err(format!(
                    "singletMixing: option '{po}' is not yet implemented"
                ));
            }
            _ => b.common_option(po)?,
        }
    }

    let r = YieldScale::Param(b.poi("r", 0.2, (0.0, 1.0))?);
    if bsm_decays {
        b.poi("BR_BSM", 0.0, (0.0, 0.999))?;
    }
    let (sm_scale, bsm_scale) = if bsm_decays && use_visible_mu {
        let formula = "((1.0 - BR_BSM) > 0.0 ? max(0.0, 1.0 - r / (1.0 - BR_BSM)) : (0.0 / 0.0))";
        (b.scale("singlet_sm_vis", formula)?, r)
    } else {
        let sm_scale = b.scale("singlet_sm", "1.0 - r")?;
        let bsm_scale = if bsm_decays {
            b.scale("singlet_bsm", "r * (1.0 - BR_BSM)")?
        } else {
            r
        };
        (sm_scale, bsm_scale)
    };
    // `*_SM` processes receive SM singlet scaling even when declared as background.
    scale_two_higgs(
        &mut b,
        "singletMixing",
        "r",
        (sm_scale, "SM singlet scaling"),
        (bsm_scale, "BSM singlet scaling"),
        |p| p.ends_with("_SM"),
        |_| false,
    )?;
    b.finish()
}

// ===========================================================================
// 8. Wave 4 Combine Parity Models (`PHYS-27`, `PHYS-05`, `PHYS-08`)
// ===========================================================================

// --- 8a. `LHCHCGModels:L1` (`lambda7` / `Lambdas`) ---

/// The scalings `pw_xs_<production>` relative to `kappa_gZ^2` and `dec2_<decay>` in the coupling ratios.
fn l1_helpers(sm: &SmReference, table: &SmHiggsParams, do_hmm: bool, do_hzg: bool) -> Helpers {
    let (t, b, w, l) = ("lambda_tZ", "lambda_bZ", "lambda_WZ", "lambda_tauZ");
    // Production scaling factors relative to kappa_gZ^2 (`LHCHCGModels.py:665-679`)
    let vector_mix = |r: f64| {
        format!(
            "((lambda_WZ^2 + ({r:.15e})) / ({:.15e})) * lambda_Zg^2",
            1.0 + r
        )
    };
    let relative_to_zg = |scaling: String| format!("{scaling} * lambda_Zg^2");
    let ggzh_terms = [
        squared(t),
        squared(b),
        "1".to_string(),
        product(t, b),
        format!("({t})"),
        format!("({b})"),
    ];
    let mut h = Helpers::from([
        ("lambda_tZ".into(), "(lambda_tg / lambda_Zg)".into()),
        ("lambda_gZ".into(), "(1.0 / lambda_Zg)".into()),
        ("pw_xs_qqH".into(), vector_mix(table.r_vbf)),
        ("pw_xs_VH".into(), vector_mix(R_VH)),
        ("pw_xs_WH".into(), "(lambda_Zg^2 * lambda_WZ^2)".into()),
        ("pw_xs_ZH".into(), "(lambda_Zg^2)".into()),
        ("pw_xs_ttH".into(), "(lambda_tg^2)".into()),
        ("pw_xs_bbH".into(), "(lambda_Zg^2 * lambda_bZ^2)".into()),
        ("pw_xs_ggH".into(), "1.0".into()),
        (
            "pw_xs_tHq".into(),
            relative_to_zg(two_coupling_form(&table.thq, t, w)),
        ),
        (
            "pw_xs_tHW".into(),
            relative_to_zg(two_coupling_form(&table.thw, t, w)),
        ),
        (
            "pw_xs_ggZH".into(),
            relative_to_zg(normalized_sum(&table.ggzh, &ggzh_terms)),
        ),
    ]);
    // Decay scaling factors dscale^2 (`LHCHCGModels.py:680-694`)
    let hzg = if do_hzg {
        photon_loop_form(&table.hzg, t, b, w, l)
    } else {
        "(lambda_gamZ^2)".into()
    };
    let muon = if do_hmm { "lambda_muZ" } else { "lambda_tauZ" };
    h.insert("dec2_hzz".into(), "1.0".into());
    h.insert("dec2_hzg".into(), hzg);
    for (decay, ratio) in [
        ("hww", w),
        ("hgg", "lambda_gamZ"),
        ("hbb", b),
        ("hss", b),
        ("htt", l),
        ("hmm", muon),
        ("hcc", t),
        ("hgluglu", "lambda_gZ"),
    ] {
        h.insert(format!("dec2_{decay}"), format!("({ratio}^2)"));
    }
    sm.insert_bru_factors(&mut h);
    h
}

fn apply_lambdas_l1(
    model: &mut Model,
    options: &[String],
    default_mass: Option<f64>,
) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "L1");
    let mut sm = SmReference::at_13tev(default_mass.unwrap_or(REFERENCE_MASS));
    let mut bru = None;
    let mut do_hmm: Option<bool> = None;
    let mut do_hzg = false;
    for po in options {
        match split_option(po) {
            ("BRU" | "doBRU", Some(v)) => bru = Some(parse_bru(&b.label, po, v)?),
            ("dohmm", v) => do_hmm = Some(b.flag(po, v)?),
            ("dohzg", v) => do_hzg = b.flag(po, v)?,
            _ => sm.option(&mut b, po)?,
        }
    }

    sm.bru = bru_factors(&mut b, "L1", bru)?;
    let has_hmm_signal = has_hmm_signal(b.model)?;
    let do_hmm = do_hmm.unwrap_or(has_hmm_signal);

    // Exact Combine `LHCHCGModels.py:626-633` variable bounds
    b.poi("lambda_WZ", 1.0, (0.0, 2.0))?;
    b.poi("lambda_Zg", 1.0, (0.0, 4.0))?;
    b.poi("lambda_bZ", 1.0, (0.0, 4.0))?;
    b.poi("lambda_gamZ", 1.0, (0.0, 2.0))?;
    b.poi("lambda_tauZ", 1.0, (0.0, 4.0))?;
    if do_hmm {
        b.poi("lambda_muZ", 1.0, (0.0, 4.0))?;
    }
    b.poi("lambda_tg", 1.0, (0.0, 4.0))?;
    b.poi("kappa_gZ", 1.0, (0.0, 3.0))?;
    b.mass_poi(sm.mass)?;

    let do_bru = sm.bru.is_some();
    sm.scale_signals(
        &mut b,
        "L1",
        false,
        |_, table, _| l1_helpers(&sm, table, do_hmm, do_hzg),
        |_, cell, mode| {
            let decay = mode.require_decay("L1", format_args!("signal {cell}"))?;
            let scaling = format!("kappa_gZ^2 * pw_xs_{} * dec2_{decay}", mode.prod);
            let formula = match decay {
                "hinv" => "0.0".to_string(),
                "hzz" if do_bru => format!("{scaling} * bru_hzz"),
                _ if do_bru => format!("{scaling} * (bru_{decay} / bru_hzz)"),
                _ => scaling,
            };
            Ok((decay, formula))
        },
    )?;
    b.warn_if_dead_mh();
    b.finish()
}

// --- 8b. `PhysicsModel:floatingHiggsMass` ---

fn apply_floating_higgs_mass(
    model: &mut Model,
    options: &[String],
    default_mass: Option<f64>,
) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "floatingHiggsMass");
    let mut sm = SmReference::at_13tev(default_mass.unwrap_or(REFERENCE_MASS));
    let mut r_mode = "poi";
    let mut r_range = (0.0, 10.0);
    let mut scale_xs = false;
    let mut scale_br = false;
    for po in options {
        match split_option(po) {
            ("signalStrengthMode", Some(v)) => r_mode = v.trim(),
            ("rRange", Some(v)) => r_range = parse_range_pair(v)?,
            ("scaleXSBR" | "massScaling" | "doXSBR", v) => {
                scale_xs = parse_flag(po, v)?;
                scale_br = scale_xs;
            }
            ("scaleXS", Some(v)) => scale_xs = parse_flag(po, Some(v))?,
            ("scaleBR", Some(v)) => scale_br = parse_flag(po, Some(v))?,
            _ => sm.option(&mut b, po)?,
        }
    }

    let do_mass_scaling = scale_xs || scale_br;
    let default_range = if do_mass_scaling {
        (120.0, 130.0)
    } else {
        (115.0, 135.0)
    };
    let mh_range = *b.mass_range.get_or_insert(default_range);
    if do_mass_scaling {
        validate_yr4_mass(sm.mass)?;
        validate_yr4_mass(mh_range.0)?;
        validate_yr4_mass(mh_range.1)?;
    }

    let r = match (r_mode, r_mode.strip_prefix("fixed,")) {
        (_, Some(value)) => {
            let value = parse_f64_or_inf(value)?;
            b.param("r", value, (value, value), true, true)?
        }
        ("poi", _) => b.poi("r", 1.0, r_range)?,
        ("nuisance", _) => b.floating("r", 1.0, r_range)?,
        _ => {
            return Err(format!(
                "floatingHiggsMass: signalStrengthMode must be 'poi', 'nuisance', or 'fixed,<val>', got '{r_mode}'"
            ));
        }
    };
    let mh = b.poi("MH", sm.mass, mh_range)?;
    if !do_mass_scaling {
        b.scale_signals(|_, _| Ok(YieldScale::Param(r)))?;
        b.warn_if_dead_mh();
        return b.finish();
    }

    b.scale_signals(|b, cell| {
        let mode = HiggsMode::of(cell, &sm.energy)?;
        let HiggsMode { prod, energy, .. } = mode;
        let mut splines: HashMap<String, (Expr, usize)> = HashMap::new();
        let mut formula = "r".to_string();
        if scale_xs {
            let reference = sm_higgs_xs(prod, energy, sm.mass)?;
            splines.insert("sm_xs_mh".into(), (sm_higgs_xs_expr(prod, energy, 0)?, mh));
            formula += &format!(" * (sm_xs_mh / ({reference:.15e}))");
        }
        if scale_br {
            let decay = mode.require_decay("floatingHiggsMass (scaleBR)", cell)?;
            if decay != "hinv" {
                let reference = sm_higgs_br(decay, sm.mass)?;
                splines.insert("sm_br_mh".into(), (sm_higgs_br_expr(decay, 0)?, mh));
                formula += &format!(" * (sm_br_mh / ({reference:.15e}))");
            }
        }
        let name = format!("fhm_{prod}_{energy}_{}", cell.index);
        let scale = b.scale_with(name, &formula, &Helpers::new(), &splines)?;
        let reference = sm.mass;
        b.trace(|| format!("{cell} ({prod}, {energy}) -> {formula} (ref MH={reference})"));
        Ok(scale)
    })?;
    b.finish()
}

// --- 8c. `PhysicsModel:floatingBRHiggs` ---

fn apply_floating_br_higgs(
    model: &mut Model,
    options: &[String],
) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "floatingBRHiggs");
    let mut explicit_modes: Option<Vec<String>> = None;
    let mut all_modes = false;
    // Sorted: the targets below become POIs in this order
    let mut modemap: BTreeMap<String, &str> = BTreeMap::new();
    let mut default_range = (0.0, 10.0);
    let mut mode_ranges: HashMap<String, (f64, f64)> = HashMap::new();
    for po in options {
        match split_option(po) {
            ("modes", Some(v)) => {
                let modes = decay_list(v);
                if modes.is_empty() {
                    return Err("floatingBRHiggs: modes= requires at least one decay mode".into());
                }
                explicit_modes = Some(modes);
            }
            ("allModes", None | Some("1" | "true")) => all_modes = true,
            ("map", Some(v)) => {
                let Some((from, to)) = v.split_once(':') else {
                    return Err(format!(
                        "floatingBRHiggs: map option '{po}' must have syntax 'map=<from>:<to|0|1>'"
                    ));
                };
                modemap.insert(from.trim().to_ascii_lowercase(), to.trim());
            }
            ("rRange", Some(v)) => default_range = parse_range_pair(v)?,
            ("higgsMassRange", Some(_)) => b.common_option(po)?,
            _ => match po.split_once("Range=") {
                Some((decay, v)) => {
                    let decay = decay.to_ascii_lowercase();
                    if !KNOWN_DECAYS.contains(&decay.as_str()) {
                        return Err(format!("floatingBRHiggs: unknown decay range '{po}'"));
                    }
                    mode_ranges.insert(decay, parse_range_pair(v)?);
                }
                None => b.common_option(po)?,
            },
        }
    }

    let modes = match explicit_modes {
        Some(modes) => modes,
        None if all_modes => owned(&MAIN_DECAYS),
        None => {
            let mut present = detect_signal_decays(b.model)?;
            present.retain(|d| !modemap.contains_key(d));
            // Include any remap targets that are decay names (not "0"/"1")
            for target in modemap.values() {
                let target = target.to_ascii_lowercase();
                if target != "0" && target != "1" && !present.contains(&target) {
                    present.push(target);
                }
            }
            if present.is_empty() {
                present = owned(&MAIN_DECAYS);
            }
            present
        }
    };
    let mut mode_idx: HashMap<&str, usize> = HashMap::new();
    for m in &modes {
        let bounds = mode_ranges.get(m).copied().unwrap_or(default_range);
        mode_idx.insert(m, b.poi(&format!("r_{m}"), 1.0, bounds)?);
    }

    b.scale_signals(|b, cell| {
        let decay = HiggsMode::of(cell, "13TeV")?.require_decay("floatingBRHiggs", cell)?;
        let (scale, text) = if let Some(&idx) = mode_idx.get(decay) {
            (YieldScale::Param(idx), format!("r_{decay}"))
        } else {
            match modemap.get(decay) {
                Some(&"0") => (b.zero()?, "0".to_string()),
                Some(&"1") => (YieldScale::One, "1".to_string()),
                Some(mapped) => {
                    let target = mapped.to_ascii_lowercase();
                    let &idx = mode_idx.get(target.as_str()).ok_or_else(|| {
                        format!(
                            "floatingBRHiggs: map target '{mapped}' for decay '{decay}' is not in modes"
                        )
                    })?;
                    (YieldScale::Param(idx), format!("r_{target}"))
                }
                None => {
                    return Err(format!(
                        "floatingBRHiggs: decay mode '{decay}' in {cell} is not in modes [{}]",
                        modes.join(", ")
                    ));
                }
            }
        };
        b.trace(|| format!("{cell} ({decay}) -> {text}"));
        Ok(scale)
    })?;
    b.unused_mass_poi(REFERENCE_MASS)?;
    b.finish()
}

// --- 8d. `PhysicsModel:floatingXSBRHiggs` ---

fn apply_floating_xsbr_higgs(
    model: &mut Model,
    options: &[String],
) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "floatingXSBRHiggs");
    let mut r_range = (0.0, 10.0);
    let mut split_vh = false;
    for po in options {
        match split_option(po) {
            ("rRange", Some(v)) => r_range = parse_range_pair(v)?,
            ("splitVH", v) => split_vh = parse_flag(po, v)?,
            _ => b.common_option(po)?,
        }
    }

    // `MH` comes before the signal strengths among the parameters, and after them among the POIs
    if let Some(range) = b.mass_range {
        b.floating("MH", REFERENCE_MASS, range)?;
    }
    b.scale_signals(|b, cell| {
        let mode = HiggsMode::of(cell, "13TeV")?;
        let decay = mode.require_decay("floatingXSBRHiggs", cell)?;
        // Combine `PhysicsModel.py:818`: merge VH/WH/WPlusH/WMinusH/ZH/ggZH -> VH unless `splitVH=1`
        let prod = match mode.prod {
            "WH" | "ZH" | "ggZH" if !split_vh => "VH",
            prod => prod,
        };
        let name = format!("r_{prod}_{decay}");
        let idx = b.poi(&name, 1.0, r_range)?;
        b.trace(|| format!("{cell} -> {name}"));
        Ok(YieldScale::Param(idx))
    })?;
    b.unused_mass_poi(REFERENCE_MASS)?;
    b.finish_or_keep_pois()
}

/// Scale every signal by its decay's entry in `scales`: the first scaling for fermion-associated production, the
/// second for vector-boson-associated production. `other` gives the scalings (or the error) of any other decay,
/// and `text` what `--PO verbose` says about a decay.
fn scale_by_decay_and_coupling(
    b: &mut ModelBuilder,
    scales: &HashMap<String, (YieldScale, YieldScale)>,
    other: impl Fn(&mut ModelBuilder, &Cell, &str) -> Result<(YieldScale, YieldScale), String>,
    text: impl Fn(&str, bool) -> String,
) -> Result<(), String> {
    b.scale_signals(|b, cell| {
        let mode = HiggsMode::of(cell, "13TeV")?;
        let decay = mode.require_decay(&b.label, cell)?;
        let (fermionic, bosonic) = match scales.get(decay) {
            Some(&pair) => pair,
            None => other(b, cell, decay)?,
        };
        let is_fermionic = mode.is_fermionic();
        b.trace(|| {
            let (prod, text) = (mode.prod, text(decay, is_fermionic));
            format!("{cell} ({prod}, {decay}) -> {text}")
        });
        Ok(if is_fermionic { fermionic } else { bosonic })
    })
}

// --- 8e. `PhysicsModel:doubleRatioHiggs` / `doublesRatioHiggs` ---

fn apply_double_ratio_higgs(
    model: &mut Model,
    options: &[String],
) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "doubleRatioHiggs");
    let mut explicit_modes: Option<Vec<String>> = None;
    let mut rho_range = (0.0, 4.0);
    let mut rvf_range = (0.0, 4.0);
    let mut rf_range = (0.0, 4.0);
    for po in options {
        match split_option(po) {
            ("modes", Some(v)) => explicit_modes = Some(decay_list(v)),
            ("rhoRange", Some(v)) => rho_range = parse_range_pair(v)?,
            ("RvfRange" | "rvfRange", Some(v)) => rvf_range = parse_range_pair(v)?,
            ("rfRange", Some(v)) => rf_range = parse_range_pair(v)?,
            _ => b.common_option(po)?,
        }
    }

    let modes = match explicit_modes {
        Some(modes) => modes,
        None => {
            let detected = detect_signal_decays(b.model)?;
            if detected.len() != 2 {
                return Err("doubleRatioHiggs: must provide --PO modes=decay1,decay2 \
                     (could not auto-detect exactly 2 signal decay modes)"
                    .into());
            }
            detected
        }
    };
    let (d0, d1) = match modes.as_slice() {
        [d0, d1] if d0 != d1 => (d0, d1),
        _ => {
            return Err(format!(
                "doubleRatioHiggs: --PO modes=decay1,decay2 requires 2 distinct decay modes, got [{}]",
                modes.join(", ")
            ));
        }
    };

    b.poi("rho", 1.0, rho_range)?;
    let rvf = YieldScale::Param(b.poi("Rvf", 1.0, rvf_range)?);
    let rf_name = format!("rf_{d0}");
    let rf0 = YieldScale::Param(b.poi(&rf_name, 1.0, rf_range)?);
    let rf1 = b.scale(format!("rf_{d1}"), &format!("rho * {rf_name}"))?;
    let rv0 = b.scale(format!("rv_{d0}"), &format!("Rvf * {rf_name}"))?;
    let rv1 = b.scale(format!("rv_{d1}"), &format!("Rvf * rho * {rf_name}"))?;
    let scales = HashMap::from([(d0.clone(), (rf0, rv0)), (d1.clone(), (rf1, rv1))]);

    let at_sm_br = |b: &mut ModelBuilder, cell: &Cell, decay: &str| {
        let warning =
            format!("WARNING: doubleRatioHiggs: extra decay '{decay}' in {cell} kept at SM BR");
        b.warn_once(warning, false);
        Ok((YieldScale::One, rvf))
    };
    scale_by_decay_and_coupling(&mut b, &scales, at_sm_br, |_, _| "scaled".into())?;
    b.unused_mass_poi(REFERENCE_MASS)?;
    b.finish()
}

// --- 8f. `PhysicsModel:ratioBRSMHiggs` ---

fn apply_ratio_br_sm_higgs(
    model: &mut Model,
    options: &[String],
) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "ratioBRSMHiggs");
    let mut denominator = "hww".to_string();
    let mut explicit_modes: Option<Vec<String>> = None;
    for po in options {
        match split_option(po) {
            ("denominator", Some(v)) => denominator = v.trim().to_ascii_lowercase(),
            ("modes", Some(v)) => explicit_modes = Some(decay_list(v)),
            _ => b.common_option(po)?,
        }
    }

    let mut numerators = match explicit_modes {
        Some(modes) => modes,
        None => signal_or_main_decays(b.model)?,
    };
    numerators.retain(|d| *d != denominator);
    if numerators.is_empty() {
        return Err(format!(
            "ratioBRSMHiggs: no numerator decay modes remain after removing denominator '{denominator}'"
        ));
    }

    // Floating nuisances (`PhysicsModel.py:917-918`)
    let r_vf = b.floating("r_VF", 1.0, (-5.0, 5.0))?;
    let rf_name = format!("r_F_{denominator}");
    let r_f = b.floating(&rf_name, 1.0, (0.0, 5.0))?;
    b.freeze_if_unused.extend([r_vf, r_f]);
    let r_v = b.scale(format!("r_V_{denominator}"), &format!("r_VF * {rf_name}"))?;
    let mut scales = HashMap::from([(denominator.clone(), (YieldScale::Param(r_f), r_v))]);
    for num in &numerators {
        let ratio = format!("r_{num}_{denominator}");
        b.poi(&ratio, 1.0, (-5.0, 5.0))?;
        let r_f = b.scale(format!("r_F_{num}"), &format!("{rf_name} * {ratio}"))?;
        let r_v = b.scale(format!("r_V_{num}"), &format!("r_VF * {rf_name} * {ratio}"))?;
        scales.insert(num.clone(), (r_f, r_v));
    }

    let not_configured = |_: &mut ModelBuilder, cell: &Cell, decay: &str| {
        Err(format!(
            "ratioBRSMHiggs: decay '{decay}' in {cell} not in configured modes"
        ))
    };
    let text = |decay: &str, is_fermionic| {
        let coupling = if is_fermionic { 'F' } else { 'V' };
        format!("r_{coupling}_{decay}")
    };
    scale_by_decay_and_coupling(&mut b, &scales, not_configured, text)?;
    b.unused_mass_poi(REFERENCE_MASS)?;
    b.finish()
}

/// The decays of the signals, or the main ones if no signal is tagged.
fn signal_or_main_decays(model: &Model) -> Result<Vec<String>, String> {
    let detected = detect_signal_decays(model)?;
    Ok(if detected.is_empty() {
        owned(&MAIN_DECAYS)
    } else {
        detected
    })
}

// --- 8g. `PhysicsModel:rVFBRHiggs` & `thetaVFBRHiggs` ---

/// One signal strength per decay, and the ratio (`Rvf`) or the angle (`thetaVF`) between vector-boson- and
/// fermion-associated production.
fn apply_vf_br_higgs(
    model: &mut Model,
    options: &[String],
    as_angle: bool,
) -> Result<PhysicsModelSummary, String> {
    let name = if as_angle {
        "thetaVFBRHiggs"
    } else {
        "rVFBRHiggs"
    };
    let mut b = ModelBuilder::new(model, name);
    let mut explicit_modes: Option<Vec<String>> = None;
    for po in options {
        match split_option(po) {
            ("modes", Some(v)) => explicit_modes = Some(decay_list(v)),
            _ => b.common_option(po)?,
        }
    }
    let modes = match explicit_modes {
        Some(modes) if modes.is_empty() => return Err(format!("{name}: modes= must not be empty")),
        Some(modes) => modes,
        None => signal_or_main_decays(b.model)?,
    };

    if as_angle {
        b.poi("thetaVF", FRAC_PI_4, (-FRAC_PI_2, PI))?;
    } else {
        b.poi("Rvf", 1.0, (-5.0, 20.0))?;
    }
    let mut scales = HashMap::new();
    for m in &modes {
        let r = format!("r_{m}");
        let idx = b.poi(&r, 1.0, (0.0, 5.0))?;
        let pair = if as_angle {
            let fermionic = b.scale(format!("rf_{m}"), &format!("cos(thetaVF) * {r}"))?;
            let bosonic = b.scale(format!("rv_{m}"), &format!("sin(thetaVF) * {r}"))?;
            (fermionic, bosonic)
        } else {
            let bosonic = b.scale(format!("rv_{m}"), &format!("Rvf * {r}"))?;
            (YieldScale::Param(idx), bosonic)
        };
        scales.insert(m.clone(), pair);
    }

    let not_configured = |_: &mut ModelBuilder, _: &Cell, decay: &str| {
        Err(format!("{name}: decay '{decay}' not in configured modes"))
    };
    scale_by_decay_and_coupling(&mut b, &scales, not_configured, |_, _| "scaled".into())?;
    b.unused_mass_poi(REFERENCE_MASS)?;
    b.finish()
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

/// The decay a part of a process name stands for, with or without a mass (`hgg`, `hzz125`, `hzz125p38`).
fn decay_of_token(token: &str) -> Option<&'static str> {
    let lower = token.to_ascii_lowercase();
    let is_mass = |s: &str| {
        s.chars()
            .all(|c| c.is_ascii_digit() || c == '.' || c == 'p')
    };
    KNOWN_DECAYS
        .into_iter()
        .find(|&d| lower.strip_prefix(d).is_some_and(is_mass))
}

/// Strip trailing Higgs decay (`_hgg`, `_hzz125`, ...) and energy (`_13TeV`, `_13p6TeV`, ...)
/// suffixes from an STXS process name so bins across channels share one POI.
fn strip_stxs_process_suffixes(process: &str) -> &str {
    let mut name = process;
    while let Some((head, last)) = name.rsplit_once('_') {
        let is_energy = matches!(
            last.to_ascii_lowercase().as_str(),
            "7tev" | "8tev" | "13tev" | "13p6tev" | "13.6tev" | "14tev"
        );
        if !is_energy && decay_of_token(last).is_none() {
            break;
        }
        name = head;
    }
    name
}

/// Whether a (stripped) STXS process is the unmeasured forward part (`_fwdH`) of its production mode.
fn is_forward(stripped: &str) -> bool {
    let last = stripped.rsplit('_').next();
    last.is_some_and(|s| s.eq_ignore_ascii_case("fwdh"))
}

/// Extract decay mode from an STXS process or channel name (`STXSModels.py:34-68`).
fn extract_stxs_decay(cell: &Cell) -> Option<&'static str> {
    let channel = cell.channel.to_ascii_lowercase();
    let mut tokens = cell.process.rsplit('_');
    tokens
        .find_map(decay_of_token)
        .or_else(|| KNOWN_DECAYS.into_iter().find(|&d| channel.contains(d)))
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

/// The production modes of [`Stage0Options`], in the order of their POIs.
const STAGE0_MODES: [&str; 9] = ["ggH", "qqH", "VH", "WH", "ZH", "ggZH", "ttH", "bbH", "tH"];

/// How `STXSModels:stage0PerProc` groups the production modes.
#[derive(Default)]
struct Stage0Grouping {
    split_vh: bool,
    merge_bbh: bool,
    merge_th: bool,
}

impl Stage0Grouping {
    fn mode_of(&self, stripped: &str) -> Option<&'static str> {
        let head = stripped.split('_').next().unwrap_or(stripped);
        let vh = |split| if self.split_vh { split } else { "VH" };
        Some(match head {
            "ggH" => "ggH",
            "qqH" => "qqH",
            "ttH" => "ttH",
            "bbH" if self.merge_bbh => "ggH",
            "bbH" => "bbH",
            "tH" | "tHq" | "tHW" if self.merge_th => "ttH",
            "tH" | "tHq" | "tHW" => "tH",
            "WH" | "WPlusH" | "WMinusH" => vh("WH"),
            "ZH" => vh("ZH"),
            "ggZH" => vh("ggZH"),
            "VH" => "VH",
            _ => return None,
        })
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
    let groups = [
        ("ggH", "ggH"),
        ("bbH", "ggH"),
        ("qqH", "qqH"),
        ("ttH", "ttH"),
        ("tHW", "ttH"),
        ("tHq", "ttH"),
        ("ggZH_lep", "QQ2HLL"),
        ("ZH_lep", "QQ2HLL"),
        ("WH_lep", "QQ2HLNU"),
        ("VH_had", "VH2HQQ"),
        ("WH_had", "VH2HQQ"),
        ("ZH_had", "VH2HQQ"),
    ];
    let group = groups.iter().find(|(start, _)| stripped.starts_with(start));
    group.map(|&(_, group)| group)
}

fn apply_stxs_stage0(
    model: &mut Model,
    options: &[String],
    default_denominator: Option<&'static str>,
) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "STXSModels:stage0");
    let mut denominator = default_denominator;
    let mut explicit_modes: Option<Vec<String>> = None;
    let mut all_pois = false;
    let mut grouping = Stage0Grouping::default();
    let mut float_fwd: Option<bool> = None;
    let mut default_range = (0.0, 10.0);
    let mut mode_ranges: HashMap<&str, (f64, f64)> = HashMap::new();
    for po in options {
        match split_option(po) {
            ("denominator", Some(v)) => {
                denominator = Some(cms_to_lhchcg_decay(v.trim()).ok_or_else(|| {
                    format!("STXSModels:stage0: unknown denominator decay '{v}'")
                })?);
            }
            ("ratioMode", None | Some("1" | "true")) => {
                denominator.get_or_insert("WW");
            }
            ("modes", Some(v)) => explicit_modes = Some(name_list(v)),
            ("allPOIs", None | Some("1" | "true")) => all_pois = true,
            ("splitVH", v) => grouping.split_vh = parse_flag(po, v)?,
            ("mergebbH", v) => grouping.merge_bbh = parse_flag(po, v)?,
            ("mergetH", v) => grouping.merge_th = parse_flag(po, v)?,
            ("floatFwd", v) => float_fwd = Some(parse_flag(po, v)?),
            ("rRange", Some(v)) => default_range = parse_range_pair(v)?,
            ("higgsMassRange", Some(_)) => b.common_option(po)?,
            _ => match po.split_once("Range=") {
                Some((mode, v)) if STAGE0_MODES.contains(&mode) => {
                    mode_ranges.insert(mode, parse_range_pair(v)?);
                }
                Some(_) => return Err(format!("STXSModels:stage0: unknown range option '{po}'")),
                None => b.common_option(po)?,
            },
        }
    }

    // Mode B (Combine `STXSModels.py:StageZero` default for `stage0` / `stage0ZZ`):
    // XS*BR_denom & BR_D/BR_denom ratio parameterization using exact `ALL_STXS_PROCS["Stage0"]`.
    if let Some(denominator) = denominator {
        return apply_stage0_ratios(b, denominator, float_fwd.unwrap_or(true));
    }

    // Mode A (`STXSModels:stage0PerProc` / `stage0SignalStrengths`): per-production-mode
    // signal-strength POIs (`r_ggH`, `r_qqH`, `r_VH` [or `r_WH`/`r_ZH`/`r_ggZH`], `r_ttH`, `r_bbH`, `r_tH`).
    let float_fwd = float_fwd.unwrap_or(false);
    let mode_of = |cell: &Cell| -> Result<Option<&'static str>, String> {
        let stripped = strip_stxs_process_suffixes(&cell.process);
        if is_forward(stripped) && !float_fwd {
            return Ok(None);
        }
        let mode = grouping.mode_of(stripped).ok_or_else(|| {
            format!(
                "STXSModels:stage0: unrecognized Higgs production process '{}' in {}",
                cell.process, cell.channel
            )
        })?;
        Ok(Some(mode))
    };
    let mut detected = HashSet::new();
    for i in (0..b.model.cells.len()).filter(|&i| b.model.is_signal[i]) {
        detected.extend(mode_of(&Cell::of(b.model, i))?);
    }
    let is_active = |mode: &&str| match *mode {
        "VH" if all_pois => !grouping.split_vh,
        "WH" | "ZH" | "ggZH" if all_pois => grouping.split_vh,
        mode => all_pois || detected.contains(mode),
    };
    let modes = explicit_modes.unwrap_or_else(|| {
        let active: Vec<&str> = STAGE0_MODES.into_iter().filter(is_active).collect();
        if active.is_empty() {
            owned(&["ggH", "qqH", "VH", "ttH"])
        } else {
            owned(&active)
        }
    });
    let mut mode_idx: HashMap<&str, usize> = HashMap::new();
    for m in &modes {
        let bounds = mode_ranges
            .get(m.as_str())
            .copied()
            .unwrap_or(default_range);
        mode_idx.insert(m, b.poi(&format!("r_{m}"), 1.0, bounds)?);
    }

    b.scale_signals(|b, cell| {
        let Some((mode, &idx)) = mode_of(cell)?.and_then(|m| mode_idx.get_key_value(m)) else {
            return Ok(YieldScale::One);
        };
        b.trace(|| format!("{cell} -> r_{mode}"));
        Ok(YieldScale::Param(idx))
    })?;
    b.unused_mass_poi(REFERENCE_MASS)?;
    b.label = "STXSModels:stage0PerProc".into();
    b.finish()
}

/// One POI per production group for its cross section times the branching ratio of the `denominator` decay, and one per
/// other decay for the ratio of the branching ratios.
fn apply_stage0_ratios(
    mut b: ModelBuilder,
    denominator: &str,
    float_fwd: bool,
) -> Result<PhysicsModelSummary, String> {
    b.scale_signals(|b, cell| {
        let stripped = strip_stxs_process_suffixes(&cell.process);
        if is_forward(stripped) && !float_fwd {
            return Ok(YieldScale::One);
        }
        let Some(group) = classify_stage0_combine_group(stripped) else {
            b.notes.push(format!(
                "WARNING: STXSModels:stage0: unmatched process {cell} scaled by 1"
            ));
            return Ok(YieldScale::One);
        };
        let decay = extract_stxs_decay(cell).ok_or_else(|| {
            format!("STXSModels:stage0 (ratio): could not determine decay mode for {cell}")
        })?;
        let decay = cms_to_lhchcg_decay(decay)
            .ok_or_else(|| format!("STXSModels:stage0 (ratio): unrecognized decay '{decay}'"))?;

        let xs = format!("mu_XS_{group}_x_BR_{denominator}");
        let xs_idx = b.poi(&xs, 1.0, (0.0, 5.0))?;
        if decay == denominator {
            b.trace(|| format!("{cell} -> {xs}"));
            return Ok(YieldScale::Param(xs_idx));
        }
        let br = format!("mu_BR_{decay}_r_BR_{denominator}");
        b.poi(&br, 1.0, (0.0, 5.0))?;
        let formula = format!("{xs} * {br}");
        b.trace(|| format!("{cell} -> {formula}"));
        b.scale(format!("stxs0_{group}_{decay}"), &formula)
    })?;
    b.unused_mass_poi(REFERENCE_MASS)?;
    b.label = format!("STXSModels:stage0({denominator})");
    b.finish_or_keep_pois()
}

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

/// The STXS bin of a (stripped) process name.
fn resolve_stage1_2_bin(stripped: &str, fine: bool) -> Option<&str> {
    let is_in = |bin: &str| {
        let rest = stripped.strip_prefix(bin);
        rest.is_some_and(|rest| rest.is_empty() || rest.starts_with('_'))
    };
    // 1. Check fine sub-bins first (longest match)
    let fine_bin = STXS_STAGE1_2_FINE_MAP
        .iter()
        .filter(|(bin, _)| is_in(bin))
        .max_by_key(|(bin, _)| bin.len());
    if let Some(&(fine_bin, coarse_bin)) = fine_bin {
        return Some(if fine { fine_bin } else { coarse_bin });
    }
    // 2. Check standard Stage-1.2 bins (longest match)
    let standard_bin = STXS_STAGE1_2_BINS
        .iter()
        .copied()
        .filter(|bin| is_in(bin))
        .max_by_key(|bin| bin.len());
    // 3. Fallback for inclusive Stage-0 / unsplit processes (e.g. `ttH_hgg`, `ggH_hzz`, `VH_had_hbb`)
    let inclusive = [
        "ggZH_lep", "WH_lep", "ZH_lep", "VH_had", "WH_had", "ZH_had", "WPlusH", "WMinusH", "ggZH",
        "ggH", "qqH", "ttH", "WH", "ZH", "VH", "bbH", "tHq", "tHW", "tH",
    ];
    standard_bin.or_else(|| inclusive.into_iter().find(|&bin| bin == stripped))
}

/// Parse the `<poi>=<glob>,<glob>,...` of a `merge=` option.
fn parse_stxs_merge<'o>(po: &str, rule: &'o str) -> Result<(&'o str, Vec<Regex>), String> {
    let Some((poi, globs)) = rule.split_once('=') else {
        return Err(format!(
            "STXSModels:stage1_2: merge option '{po}' must have syntax 'merge=<poi>=<pat1>,<pat2>,...'"
        ));
    };
    let poi = poi.trim();
    if poi.is_empty() {
        return Err(format!("STXSModels:stage1_2: empty POI name in '{po}'"));
    }
    let patterns: Vec<Regex> = split_list(globs, ',')
        .map(glob_to_regex)
        .collect::<Result<_, _>>()?;
    if patterns.is_empty() {
        return Err(format!("STXSModels:stage1_2: empty pattern list in '{po}'"));
    }
    Ok((poi, patterns))
}

fn apply_stxs_stage1_2(
    model: &mut Model,
    options: &[String],
    fine_default: bool,
) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "STXSModels:stage1_2");
    let mut fine = fine_default;
    let mut float_fwd = false;
    let mut unmatched_one = false;
    let mut r_range = (0.0, 10.0);
    let mut merge_rules: Vec<(&str, Vec<Regex>)> = Vec::new();
    for po in options {
        match split_option(po) {
            ("fine", v) => fine = parse_flag(po, v)?,
            ("floatFwd", v) => float_fwd = parse_flag(po, v)?,
            ("unmatched", Some(v)) if v.trim() == "1" => unmatched_one = true,
            ("unmatched", Some(v)) => {
                return Err(format!(
                    "STXSModels:stage1_2: unmatched= only supports '1' (scale unmatched by 1), got '{v}'"
                ));
            }
            ("rRange", Some(v)) => r_range = parse_range_pair(v)?,
            ("merge", Some(v)) => merge_rules.push(parse_stxs_merge(po, v)?),
            _ => b.common_option(po)?,
        }
    }

    b.scale_signals(|b, cell| {
        let process = &cell.process;
        let stripped = strip_stxs_process_suffixes(process);
        let is_fwd = is_forward(stripped);
        if is_fwd && !float_fwd {
            b.trace(|| format!("{cell} (fwdH) -> 1"));
            return Ok(YieldScale::One);
        }
        // Check custom merge rules first (matches either the full process name or stripped bin name)
        let merged = merge_rules.iter().find(|(_, patterns)| {
            patterns
                .iter()
                .any(|re| re.is_match(stripped) || re.is_match(process))
        });
        let poi = if let Some((poi, _)) = merged {
            poi.to_string()
        } else if is_fwd {
            format!("r_{stripped}")
        } else if let Some(bin) = resolve_stage1_2_bin(stripped, fine) {
            format!("r_{bin}")
        } else if unmatched_one {
            b.notes.push(format!(
                "WARNING: STXSModels:stage1_2: unmatched process {cell} scaled by 1"
            ));
            return Ok(YieldScale::One);
        } else {
            return Err(format!(
                "STXSModels:stage1_2: process '{process}' (stripped '{stripped}') in {} \
                 does not match any Stage-1.2 STXS bin (use --PO merge=<poi>=<glob> or --PO unmatched=1)",
                cell.channel
            ));
        };
        let idx = b.poi(&poi, 1.0, r_range)?;
        b.trace(|| format!("{cell} -> {poi}"));
        Ok(YieldScale::Param(idx))
    })?;
    b.unused_mass_poi(REFERENCE_MASS)?;
    if fine {
        b.label = "STXSModels:stage1_2_fine".into();
    }
    b.finish_or_keep_pois()
}

// --- 8i. `HiggsWidth:higgswidth` & `FloatingHiggsWidth:floatingHiggsWidth` ---

/// What a process is in `HiggsWidth:higgswidth` (`HiggsWidth.py:25-80`).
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

fn classify_higgs_width_proc(process: &str, is_signal: bool) -> HiggsWidthRole {
    use HiggsWidthRole::*;
    let off_shell_templates = [
        ("ggH_sbi", GgHSbi),
        ("ggH_s", GgHS),
        ("ggH_b", GgHB),
        ("ggH_i", GgHI),
        ("qqH_sbi", QqHSbi),
        ("qqH_s", QqHS),
        ("qqH_b", QqHB),
        ("qqH_i", QqHI),
    ];
    for (template, role) in off_shell_templates {
        let rest = process.strip_prefix(template);
        if rest.is_some_and(|rest| rest.is_empty() || rest.starts_with('_')) {
            return role;
        }
    }
    // Only a signal's name may go on after the production mode
    let production = match process.split_once('_') {
        Some((production, _)) if is_signal => production,
        _ => process,
    };
    match production {
        "ggH" | "ttH" => OnShellF,
        "qqH" | "WH" | "ZH" | "VH" => OnShellV,
        "bbH" | "tHq" | "tHW" if is_signal => OnShellF,
        "WPlusH" | "WMinusH" | "ggZH" if is_signal => OnShellV,
        _ => Background,
    }
}

/// The scalings of the signal, the background and the third template of an off-shell production mode, exactly
/// Combine's `HiggsWidth.py:181-187`. The third template is the sum S+B+I, or the interference alone if `direct`.
fn off_shell_scales(
    b: &mut ModelBuilder,
    production: &str,
    direct: bool,
    signal: &str,
    background: &str,
    interference: &str,
) -> Result<[YieldScale; 3], String> {
    let mut scale = |template: &str, formula: &str| {
        let kind = if direct { "direct" } else { "func" };
        b.scale(format!("{production}_{template}_{kind}"), formula)
    };
    Ok(if direct {
        [
            scale("s", signal)?,
            scale("b", background)?,
            scale("i", interference)?,
        ]
    } else {
        [
            scale("s", &format!("{signal} - {interference}"))?,
            scale("b", &format!("{background} - {interference}"))?,
            scale("sbi", interference)?,
        ]
    })
}

fn apply_higgs_width(model: &mut Model, options: &[String]) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "HiggsWidth");
    let mut ggsm_fixed = false;
    let mut rvrf_fixed = false;
    let mut ggsm_rvrf_fixed = false;
    let mut has_ac_fai1 = false;
    let mut forbid_pmf = false;
    let mut use_rv_over_rf = false;
    let mut mu_offshell = false;
    let mut float_kbkg = false;
    let mut ggsm_range = (0.0, 50.0);
    let mut r_range = (0.0, 100.0);
    let mut rv_range = (0.0, 100.0);
    let mut rf_range = (0.0, 100.0);
    let mut kbkg_range = (0.0, 2.0);
    for po in options {
        match split_option(po) {
            ("GGsmRVRFfixed", None | Some("1")) => ggsm_rvrf_fixed = true,
            ("GGsmfixed", None | Some("1")) => ggsm_fixed = true,
            ("RVRFfixed", None | Some("1")) => rvrf_fixed = true,
            // The 2l2nu final state is scaled like the others
            ("is2l2nu", None | Some("1")) => {}
            ("useRVoverRF", None | Some("1")) => use_rv_over_rf = true,
            ("ACfai1", None | Some("1")) => has_ac_fai1 = true,
            ("ACfai1,forbidPMF" | "ACfai1:forbidPMF", None) => {
                has_ac_fai1 = true;
                forbid_pmf = true;
            }
            ("forbidPMF", None | Some("1")) => forbid_pmf = true,
            ("muOffshell", None | Some("1")) => {
                mu_offshell = true;
                ggsm_fixed = true;
            }
            ("floatKbkg", v) => float_kbkg = parse_flag(po, v)?,
            ("GGsmRange", Some(v)) => ggsm_range = parse_range_pair(v)?,
            ("RRange", Some(v)) => r_range = parse_range_pair(v)?,
            ("RVRange", Some(v)) => rv_range = parse_range_pair(v)?,
            ("RFRange", Some(v)) => rf_range = parse_range_pair(v)?,
            ("kbkgRange", Some(v)) => kbkg_range = parse_range_pair(v)?,
            _ => b.common_option(po)?,
        }
    }

    let kbkg_in_card = b.model.index("CMS_widthH_kbkg").is_some();
    let fai1_in_card = b.model.index("CMS_zz4l_fai1").is_some();

    // Determine constant flags exactly matching Combine `HiggsWidth.py:140-165`
    let (r_const, rv_const, rf_const) = if ggsm_fixed {
        (!use_rv_over_rf, ggsm_rvrf_fixed, use_rv_over_rf)
    } else if ggsm_rvrf_fixed {
        (false, true, true)
    } else {
        (
            !rvrf_fixed && !use_rv_over_rf,
            rvrf_fixed,
            rvrf_fixed || use_rv_over_rf,
        )
    };
    let r = b.param("R", 1.0, r_range, r_const, true)?;
    let rv = b.param("RV", 1.0, rv_range, rv_const, true)?;
    let rf = b.param("RF", 1.0, rf_range, rf_const, true)?;
    let ggsm_const = ggsm_fixed || ggsm_rvrf_fixed;
    let ggsm = b.param("CMS_zz4l_GGsm", 1.0, ggsm_range, ggsm_const, true)?;
    let kbkg_const = !kbkg_in_card && !float_kbkg;
    let kbkg = b.param(
        "CMS_widthH_kbkg",
        1.0,
        kbkg_range,
        kbkg_const,
        !kbkg_in_card,
    )?;
    b.freeze_if_unused.extend([r, rv, rf, kbkg]);
    // The signal strengths on shell: with `muOffshell`, they are not those off shell
    let on_shell = if mu_offshell {
        let on_shell = [
            b.floating("r", 1.0, r_range)?,
            b.floating("rv", 1.0, rv_range)?,
            b.floating("rf", 1.0, rf_range)?,
        ];
        b.freeze_if_unused.extend(on_shell);
        on_shell
    } else {
        [r, rv, rf]
    };

    if ggsm_fixed {
        b.pois.extend([rv, if use_rv_over_rf { r } else { rf }]);
    } else if ggsm_rvrf_fixed {
        b.pois.push(r);
    } else {
        b.pois.push(ggsm);
    }
    if has_ac_fai1 {
        let bounds = (if forbid_pmf { 0.0 } else { -1.0 }, 1.0);
        b.poi("CMS_zz4l_fai1", 0.0, bounds)?;
    } else if fai1_in_card {
        b.param("CMS_zz4l_fai1", 0.0, (-1.0, 1.0), true, true)?;
    }

    // Detect whether ggH / qqH use Combine's S/B/SBI templates (`ggH_sbi`) or direct S/I/B (`ggH_i`)
    let cells = b.model.cells.iter().zip(&b.model.is_signal);
    let roles: Vec<HiggsWidthRole> = cells
        .map(|((_, process), &is_signal)| classify_higgs_width_proc(process, is_signal))
        .collect();
    let is_direct = |i, sbi| roles.contains(&i) && !roles.contains(&sbi);
    let [ggh_s, ggh_b, ggh_i] = off_shell_scales(
        &mut b,
        "ggH",
        is_direct(HiggsWidthRole::GgHI, HiggsWidthRole::GgHSbi),
        "R * CMS_zz4l_GGsm * RF",
        "CMS_widthH_kbkg",
        "sqrt(R * CMS_zz4l_GGsm * CMS_widthH_kbkg * RF)",
    )?;
    let [qqh_s, qqh_b, qqh_i] = off_shell_scales(
        &mut b,
        "qqH",
        is_direct(HiggsWidthRole::QqHI, HiggsWidthRole::QqHSbi),
        "R * CMS_zz4l_GGsm * RV",
        "1.0",
        "sqrt(R * CMS_zz4l_GGsm * RV)",
    )?;

    // On-shell V/F scales matching `HiggsWidth.py:38-79, 189-194`
    let common_r = rvrf_fixed || ggsm_rvrf_fixed;
    let [r_on, rv_on, rf_on] = on_shell.map(YieldScale::Param);
    let on_shell_f = if common_r || use_rv_over_rf {
        r_on
    } else {
        rf_on
    };
    let on_shell_v = if common_r {
        r_on
    } else if !use_rv_over_rf {
        rv_on
    } else if mu_offshell {
        b.scale("rrv", "r * rv")?
    } else {
        b.scale("RRV", "R * RV")?
    };

    b.scale_cells(|b, cell| {
        let role = roles[cell.index];
        if role != HiggsWidthRole::Background {
            b.trace(|| format!("{cell} -> {role:?}"));
        }
        Ok(match role {
            HiggsWidthRole::GgHS => ggh_s,
            HiggsWidthRole::GgHB => ggh_b,
            HiggsWidthRole::GgHSbi | HiggsWidthRole::GgHI => ggh_i,
            HiggsWidthRole::QqHS => qqh_s,
            HiggsWidthRole::QqHB => qqh_b,
            HiggsWidthRole::QqHSbi | HiggsWidthRole::QqHI => qqh_i,
            HiggsWidthRole::OnShellF => on_shell_f,
            HiggsWidthRole::OnShellV => on_shell_v,
            HiggsWidthRole::Background => YieldScale::One,
        })
    })?;
    b.unused_mass_poi(REFERENCE_MASS)?;
    b.label = "HiggsWidth:higgswidth".into();
    b.finish()
}

fn apply_floating_higgs_width(
    model: &mut Model,
    options: &[String],
    default_mass: Option<f64>,
) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "floatingHiggsWidth");
    let mut width_range = (0.001, 5000.0);
    let mut r_mode = "poi";
    let mut r_range = (0.0, 10.0);
    for po in options {
        match split_option(po) {
            ("higgsWidthRange", Some(v)) => width_range = parse_range_pair(v)?,
            ("signalStrengthMode", Some(v)) => r_mode = v.trim(),
            ("rRange", Some(v)) => r_range = parse_range_pair(v)?,
            _ => b.common_option(po)?,
        }
    }

    let r = b.floating("r", 1.0, r_range)?;
    match r_mode {
        "poi" => b.pois.push(r),
        "nuisance" => {}
        _ => {
            return Err(format!(
                "floatingHiggsWidth: signalStrengthMode must be 'poi' or 'nuisance', got '{r_mode}'"
            ));
        }
    }
    let ref_mass = default_mass.unwrap_or(REFERENCE_MASS);
    b.mass_poi(ref_mass)?;
    let sm_width =
        sm_higgs_total_width(ref_mass.clamp(120.0, 130.0)).map_or(0.004088, |(width, _)| width);
    b.poi("HiggsDecayWidth", sm_width, width_range)?;

    b.scale_signals(|_, _| Ok(YieldScale::Param(r)))?;
    b.trace(|| {
        let (lo, hi) = width_range;
        format!("floatingHiggsWidth: rMode={r_mode}, HiggsDecayWidth in [{lo}, {hi}]")
    });
    b.finish()
}

// --- 8j. `TrilinearCouplingModels:trilinearHiggskVkF` ---

/// NLO EW single-Higgs production coefficients `EWK`, and `C1` at 7, 8 and 13 TeV, from Combine
/// `TrilinearCouplingModels.py:147-176` (Degrassi et al., arXiv:1607.04251 Tab. 2 & arXiv:1709.08649 Eq. 18).
const TRILINEAR_PRODUCTION: [(&str, f64, [f64; 3]); 5] = [
    ("ggH", 1.049, [0.66e-2, 0.66e-2, 0.66e-2]),
    ("qqH", 0.932, [0.65e-2, 0.65e-2, 0.64e-2]),
    ("WH", 0.93, [1.06e-2, 1.05e-2, 1.03e-2]),
    ("ZH", 0.947, [1.23e-2, 1.22e-2, 1.19e-2]),
    ("ttH", 1.014, [3.87e-2, 3.78e-2, 3.51e-2]),
];

/// NLO EW partial-width `C1_dec` coefficients from Combine `TrilinearCouplingModels.py:74-83`
/// (arXiv:1709.08649 Eq. 22).
fn trilinear_decay_c1(decay: &str) -> Option<f64> {
    match decay {
        "hgg" => Some(0.49e-2),
        "hzz" => Some(0.83e-2),
        "hww" => Some(0.73e-2),
        "hgluglu" => Some(0.66e-2),
        _ => None,
    }
}

/// Wavefunction renormalization constant dZ_H (`TrilinearCouplingModels.py:176`)
const TRILINEAR_DZH: f64 = -1.536e-3;

/// The kappa helpers with the NLO EW dependence on `kappa_lambda`: `xs_kl_<production>`, `pw_kl_<decay>` and the total
/// width `kl_Gscal_tot`.
fn trilinear_helpers(
    sm: &SmReference,
    kappas: &Kappas,
    table: &SmHiggsParams,
    energy: &str,
) -> Helpers {
    let mut h = kappas.helpers(sm, table);
    // Partial widths with NLO EW trilinear shift: `pw_kl_d = pw_d + (kappa_lambda - 1) * C1_dec[d]`
    for &(decay, _) in &YR4_SM_BR_ORDER {
        let width = match trilinear_decay_c1(decay) {
            Some(c1) => format!("(pw_{decay} + (kappa_lambda - 1.0) * ({c1:.15e}))"),
            None => format!("pw_{decay}"),
        };
        h.insert(format!("pw_kl_{decay}"), width);
    }
    // Total width normalized to SM (`TrilinearCouplingModels.py:113`)
    let (width, br_sum) = sm.width_sum(table, |d| format!("pw_kl_{d}*bru_{d}"));
    h.insert("kl_Gscal_tot".into(), format!("({width}) / ({br_sum})"));

    // Production scaling with NLO EW trilinear correction (`TrilinearCouplingModels.py:180-215`)
    let dz_denom = format!("(1.0 - (kappa_lambda^2 - 1.0) * ({TRILINEAR_DZH:.15e}))");
    for (prod, ewk, c1) in TRILINEAR_PRODUCTION {
        let c1 = match energy {
            "7TeV" => c1[0],
            "8TeV" => c1[1],
            _ => c1[2],
        };
        let ratio = c1 / ewk;
        h.insert(
            format!("xs_kl_{prod}"),
            format!("(xs_{prod} + (kappa_lambda - 1.0) * ({ratio:.15e})) / {dz_denom}"),
        );
    }
    let vh = format!(
        "(xs_kl_WH + ({R_VH:.15e}) * xs_kl_ZH) / ({:.15e})",
        1.0 + R_VH
    );
    h.insert("xs_kl_VH".into(), vh);
    for prod in ["ggZH", "tHq", "tHW", "bbH"] {
        h.insert(format!("xs_kl_{prod}"), format!("xs_{prod}"));
    }
    h
}

fn apply_trilinear_kvkf(
    model: &mut Model,
    options: &[String],
    default_mass: Option<f64>,
) -> Result<PhysicsModelSummary, String> {
    let mut b = ModelBuilder::new(model, "trilinearHiggskVkF");
    let mut sm = SmReference::at_13tev(default_mass.unwrap_or(REFERENCE_MASS));
    let mut bru = None;
    let mut kv_range = (0.0, 2.0);
    let mut kf_range = (-2.0, 2.0);
    let mut kl_range = (-20.0, 20.0);
    let mut fix_kv = false;
    let mut fix_kf = false;
    let mut custom_pois: Option<Vec<String>> = None;
    for po in options {
        match split_option(po) {
            ("BRU" | "doBRU", Some(v)) => bru = Some(parse_bru(&b.label, po, v)?),
            ("kVRange" | "cVRange", Some(v)) => kv_range = parse_range_pair(v)?,
            ("kFRange" | "cFRange", Some(v)) => kf_range = parse_range_pair(v)?,
            ("klRange" | "kappaLambdaRange", Some(v)) => kl_range = parse_range_pair(v)?,
            ("fixKV", None | Some("1")) => fix_kv = true,
            ("fixKF", None | Some("1")) => fix_kf = true,
            ("pois", Some(v)) => custom_pois = Some(name_list(v)),
            _ => sm.option(&mut b, po)?,
        }
    }

    sm.bru = bru_factors(&mut b, "trilinearHiggskVkF", bru)?;
    let kv = b.param("kappa_V", 1.0, kv_range, fix_kv, true)?;
    let kf = b.param("kappa_F", 1.0, kf_range, fix_kf, true)?;
    let kl = b.floating("kappa_lambda", 1.0, kl_range)?;
    if let Some(names) = custom_pois {
        b.pois = b.known_pois(&names)?;
    } else {
        b.pois.extend((!fix_kv).then_some(kv));
        b.pois.extend((!fix_kf).then_some(kf));
        b.pois.push(kl);
    }
    sm.float_mass(&mut b, sm.mass)?;

    let kappas = Kappas::universal("kappa_V", "kappa_F");
    sm.scale_signals(
        &mut b,
        "kVkFkl",
        false,
        |b, table, energy| {
            if !matches!(energy, "7TeV" | "8TeV" | "13TeV") {
                let warning = format!(
                    "WARNING: trilinearHiggskVkF: NLO EW C1_prod coefficients at {energy} use 13 TeV table"
                );
                b.warn_once(warning, false);
            }
            trilinear_helpers(&sm, &kappas, table, energy)
        },
        |_, cell, mode| {
            let decay = mode.require_decay("trilinearHiggskVkF", cell)?;
            if decay == "hinv" {
                return Err(format!(
                    "trilinearHiggskVkF: decay mode 'hinv' in {cell} is not supported"
                ));
            }
            let prod = mode.prod;
            let formula = format!("xs_kl_{prod} * pw_kl_{decay} * bru_{decay} / kl_Gscal_tot");
            Ok((decay, formula))
        },
    )?;
    b.warn_if_dead_mh();
    b.finish()
}

// --- 8k. `HHModel` / `HHModelPinv` (Di-Higgs ggF + VBF Interference Model) ---

/// A di-Higgs production mode: its yield is a sum of terms, each a product of couplings.
struct HhMode {
    name: &'static str,
    /// What scaling expressions and template names start with
    process: &'static str,
    /// The mode's own signal strength (`--PO doSplitR`)
    strength: &'static str,
    /// The couplings that identify a benchmark sample, in the order of the `<samples_option>=` values
    couplings: &'static [&'static str],
    samples_option: &'static str,
    diagram_templates: &'static str,
    /// The diagram tag and the coupling product of every term
    terms: &'static [(&'static str, &'static str)],
    /// The values of the terms for given values of the couplings
    term_values: fn(&[f64]) -> Vec<f64>,
}

const HH_GGF: HhMode = HhMode {
    name: "ggF",
    process: "ggHH",
    strength: "r_gghh",
    couplings: &["kl", "kt"],
    samples_option: "ggF_samples",
    diagram_templates: "ggHH_box/tri/int",
    terms: &[("box", "kt^4"), ("tri", "kt^2*kl^2"), ("int", "kt^3*kl")],
    term_values: |couplings| {
        let (kl, kt) = (couplings[0], couplings[1]);
        vec![kt.powi(4), kt.powi(2) * kl.powi(2), kt.powi(3) * kl]
    },
};

const HH_VBF: HhMode = HhMode {
    name: "VBF",
    process: "qqHH",
    strength: "r_qqhh",
    couplings: &["CV", "C2V", "kl"],
    samples_option: "vbf_samples",
    diagram_templates: "qqHH",
    terms: &[
        ("CV4", "CV^4"),
        ("C2V2", "C2V^2"),
        ("CV2kl2", "CV^2*kl^2"),
        ("CV2C2V", "CV^2*C2V"),
        ("CV3kl", "CV^3*kl"),
        ("CVC2Vkl", "CV*C2V*kl"),
    ],
    term_values: |couplings| {
        let (cv, c2v, kl) = (couplings[0], couplings[1], couplings[2]);
        vec![
            cv.powi(4),
            c2v.powi(2),
            cv.powi(2) * kl.powi(2),
            cv.powi(2) * c2v,
            cv.powi(3) * kl,
            cv * c2v * kl,
        ]
    },
};

/// The samples a mode's `ggF_samples=` or `vbf_samples=` lists: process name to couplings.
type HhSamples = HashMap<String, Vec<f64>>;

impl HhMode {
    /// Parse `proc1:kl,kt;proc2:kl,kt;...` into `samples`.
    fn parse_samples(&self, list: &str, samples: &mut HhSamples) -> Result<(), String> {
        let (option, names) = (self.samples_option, self.couplings.join(","));
        for entry in split_list(list, ';') {
            let Some((process, values)) = entry.split_once(':') else {
                return Err(format!(
                    "HHModel: {option} entry '{entry}' must have syntax 'proc:{names}'"
                ));
            };
            let values: Vec<&str> = values.split(',').collect();
            let expected = self.couplings.len();
            if values.len() != expected {
                return Err(format!(
                    "HHModel: {option} entry '{entry}' requires exactly {expected} values ({names})"
                ));
            }
            let point = values.into_iter().map(parse_f64_or_inf);
            samples.insert(process.trim().into(), point.collect::<Result<_, _>>()?);
        }
        Ok(())
    }

    /// Human-readable label of a `(channel, final_state)` group for diagnostics.
    fn group_label(&self, (channel, final_state): &(String, String)) -> String {
        let separator = if final_state.is_empty() { "" } else { "/" };
        format!("{} [{channel}{separator}{final_state}]", self.name)
    }

    /// The couplings of a sample, for messages: `kl=1, kt=1`.
    fn describe(&self, point: &[f64]) -> String {
        let values = self.couplings.iter().zip(point);
        let values: Vec<_> = values.map(|(name, v)| format!("{name}={v}")).collect();
        values.join(", ")
    }
}

/// Parse CMS HH coupling number tokens such as `2p45`, `0p5`, `m1`, `m1p5`, `-1.5`, `1`.
fn parse_hh_num_token(raw: &str) -> Result<f64, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("empty HH coupling token".into());
    }
    let magnitude = s.strip_prefix('m').or_else(|| s.strip_prefix("neg"));
    let sign = if magnitude.is_some() { "-" } else { "" };
    let normalized = format!("{sign}{}", magnitude.unwrap_or(s).replace('p', "."));
    normalized
        .parse::<f64>()
        .map_err(|_| format!("cannot parse HH coupling token '{raw}'"))
}

/// The couplings `names` where the tokens of a process name give them as `<name>_<value>`.
fn hh_couplings(tokens: &[&str], names: &[&str]) -> Result<Vec<Option<f64>>, String> {
    let mut values = vec![None; names.len()];
    let mut i = 0;
    while i + 1 < tokens.len() {
        if let Some(k) = names.iter().position(|n| n.eq_ignore_ascii_case(tokens[i])) {
            values[k] = Some(parse_hh_num_token(tokens[i + 1])?);
            i += 1;
        }
        i += 1;
    }
    Ok(values)
}

/// What an HH process is a template of, with an index into the production modes.
enum HhTemplate {
    /// The yield at a point in the mode's couplings
    Sample(usize, Vec<f64>),
    /// One of the mode's terms
    Diagram(usize, usize),
}

fn classify_hh_process(
    process: &str,
    modes: &[HhMode; 2],
    samples: &[HhSamples; 2],
) -> Result<Option<HhTemplate>, String> {
    for (mode, samples) in samples.iter().enumerate() {
        if let Some(point) = samples.get(process) {
            return Ok(Some(HhTemplate::Sample(mode, point.clone())));
        }
    }
    let lower = process.to_ascii_lowercase();
    let starts_with = |prefixes: &[&str]| prefixes.iter().any(|p| lower.starts_with(p));
    let tokens: Vec<&str> = process.split('_').collect();

    if starts_with(&["gghh", "ggf_hh"]) {
        let has = |tag: &str| tokens.iter().any(|t| t.eq_ignore_ascii_case(tag));
        let diagrams = [["box", "box"], ["tri", "triangle"], ["int", "interference"]];
        if let Some(term) = diagrams.iter().position(|tags| tags.iter().any(|t| has(t))) {
            return Ok(Some(HhTemplate::Diagram(0, term)));
        }
        // `kl_<val>` and optional `kt_<val>` (default kt = 1.0)
        let couplings = hh_couplings(&tokens, modes[0].couplings)?;
        if let Some(kl) = couplings[0] {
            let point = vec![kl, couplings[1].unwrap_or(1.0)];
            return Ok(Some(HhTemplate::Sample(0, point)));
        }
    }
    if starts_with(&["qqhh", "vbfhh", "vbf_hh"]) {
        let term_of = |token: &&str| {
            let is_tag = |tag: &str| *token == tag || *token == tag.to_ascii_lowercase();
            modes[1].terms.iter().position(|(tag, _)| is_tag(tag))
        };
        if let Some(term) = tokens.iter().find_map(term_of) {
            return Ok(Some(HhTemplate::Diagram(1, term)));
        }
        let couplings = hh_couplings(&tokens, modes[1].couplings)?;
        if let Some(point) = couplings.into_iter().collect() {
            return Ok(Some(HhTemplate::Sample(1, point)));
        }
    }
    Ok(None)
}

/// Extract the normalized final-state / tag suffix of an HH process name after removing the
/// production prefix (`ggHH`/`qqHH`/...) and benchmark coupling tokens (`kl_<v>`, `kt_<v>`,
/// `CV_<v>`, `C2V_<v>`) or diagram tags. Ensures channels or final states with distinct benchmark
/// bases are solved independently (`REV-15`).
fn hh_final_state_suffix(process: &str, is_explicit: bool) -> String {
    let lower = process.to_ascii_lowercase();
    let tokens: Vec<&str> = lower.split('_').collect();
    if is_explicit {
        return match tokens.as_slice() {
            [_, .., last] if last.starts_with('h') && last.len() >= 4 => last.to_string(),
            _ => String::new(),
        };
    }
    let mut rest = match tokens.as_slice() {
        ["gghh" | "qqhh" | "vbfhh", rest @ ..] => rest,
        ["ggf" | "vbf", "hh", rest @ ..] => rest,
        all => all,
    };
    let mut tail = Vec::new();
    while let [token, after @ ..] = rest {
        rest = match (*token, after) {
            ("kl" | "kt" | "cv" | "c2v", [value, after @ ..])
                if parse_hh_num_token(value).is_ok() =>
            {
                after
            }
            ("box" | "tri" | "triangle" | "int" | "interference", _) => after,
            ("cv4" | "c2v2" | "cv2kl2" | "cv2c2v" | "cv3kl" | "cvc2vkl", _) => after,
            _ => {
                tail.push(*token);
                after
            }
        };
    }
    tail.join("_")
}

/// Compute the Moore-Penrose pseudoinverse `M^+` (size `k x n`) of the `n x k` design matrix `M`
/// (`n >= k`) of a mode's samples with strict full-column-rank conditioning check.
fn invert_hh_design_matrix(
    mode: &HhMode,
    points: &[Vec<f64>],
    label: &str,
) -> Result<DMatrix<f64>, String> {
    let (n, k) = (points.len(), mode.terms.len());
    if n < k {
        return Err(format!(
            "HHModel ({label}): need at least {k} linearly independent benchmark samples, found {n}"
        ));
    }
    let rows: Vec<f64> = points.iter().flat_map(|p| (mode.term_values)(p)).collect();
    // The decomposition below never ends, or panics, on entries whose squares overflow
    if !rows.iter().map(|v| v * v).sum::<f64>().is_finite() {
        return Err(format!(
            "HHModel ({label}): a benchmark coupling is infinite or too large"
        ));
    }
    let svd = DMatrix::from_row_slice(n, k, &rows).svd(true, true);
    let singular = svd.singular_values.iter().copied();
    let s_max = singular.clone().fold(0.0_f64, f64::max);
    let s_min = singular.fold(f64::INFINITY, f64::min);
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

/// Whether two coupling points are the same up to rounding.
fn same_hh_point(a: &[f64], b: &[f64]) -> bool {
    let key = |v: f64| {
        let clean = if v == 0.0 {
            0.0
        } else {
            (v * 1e9).round() * 1e-9
        };
        clean.to_bits()
    };
    a.iter().zip(b).all(|(&a, &b)| key(a) == key(b))
}

fn apply_hh_model(model: &mut Model, options: &[String]) -> Result<PhysicsModelSummary, String> {
    let modes = [HH_GGF, HH_VBF];
    let mut b = ModelBuilder::new(model, "HHModel");
    let mut r_range = (-20.0, 20.0);
    let mut kl_range = (-20.0, 20.0);
    let mut kt_range = (-10.0, 10.0);
    let mut c2v_range = (-10.0, 10.0);
    let mut cv_range = (-10.0, 10.0);
    let mut do_split_r = false;
    let mut custom_pois: Option<Vec<String>> = None;
    let mut fixed: HashMap<&str, f64> = HashMap::new();
    let mut samples = [HhSamples::new(), HhSamples::new()];
    for po in options {
        match split_option(po) {
            ("doSplitR", None | Some("1" | "true")) => do_split_r = true,
            ("doSplitR", Some("0" | "false")) => do_split_r = false,
            ("rRange", Some(v)) => r_range = parse_range_pair(v)?,
            ("klRange", Some(v)) => kl_range = parse_range_pair(v)?,
            ("ktRange", Some(v)) => kt_range = parse_range_pair(v)?,
            ("C2VRange" | "c2vRange", Some(v)) => c2v_range = parse_range_pair(v)?,
            ("CVRange" | "cvRange", Some(v)) => cv_range = parse_range_pair(v)?,
            ("pois", Some(v)) => {
                let names = name_list(v);
                if names.is_empty() {
                    return Err("HHModel: pois= must not be empty".into());
                }
                custom_pois = Some(names);
            }
            ("fix", Some(v)) => {
                for item in split_list(v, ',') {
                    let (name, value) = match item.split_once('=') {
                        Some((name, value)) => (name.trim(), parse_f64_or_inf(value)?),
                        None => (item, 1.0),
                    };
                    fixed.insert(name, value);
                }
            }
            ("ggF_samples", Some(v)) => modes[0].parse_samples(v, &mut samples[0])?,
            ("vbf_samples", Some(v)) => modes[1].parse_samples(v, &mut samples[1])?,
            _ => b.common_option(po)?,
        }
    }

    // 1. Classify all cells and build benchmark bases PER `(channel, final_state)` group (`REV-15`).
    //    Each group must carry its own complete linearly independent ggF (>= 3) or VBF (>= 6) basis
    //    so heterogeneous channels never silently drop terms from a shared global pseudoinverse.
    type GroupKey = (String, String);
    /// The template of a cell; a sample is a column of its group's design matrix.
    enum CellTemplate {
        Sample(usize, GroupKey, usize),
        Diagram(usize, usize),
    }
    let mut sample_groups: [BTreeMap<GroupKey, Vec<(String, Vec<f64>)>>; 2] = Default::default();
    let mut diagram_groups: [HashSet<GroupKey>; 2] = Default::default();
    let mut templates: Vec<Option<CellTemplate>> = Vec::with_capacity(b.model.cells.len());
    for i in 0..b.model.cells.len() {
        let Cell {
            channel,
            process,
            is_signal,
            ..
        } = Cell::of(b.model, i);
        let Some(template) = classify_hh_process(&process, &modes, &samples)? else {
            if is_signal {
                return Err(format!(
                    "HHModel: signal process '{process}' in {channel} does not match ggHH/qqHH benchmark \
                     or diagram naming (expected e.g. 'ggHH_kl_1_kt_1', 'qqHH_CV_1_C2V_1_kl_1', \
                     'ggHH_box/tri/int', or explicit --PO ggF_samples=... / vbf_samples=...)"
                ));
            }
            templates.push(None);
            continue;
        };
        let is_explicit = samples.iter().any(|s| s.contains_key(&process));
        let group = (channel, hh_final_state_suffix(&process, is_explicit));
        templates.push(Some(match template {
            HhTemplate::Sample(m, point) => {
                let group_samples = sample_groups[m].entry(group.clone()).or_default();
                // The bins of a shape card repeat the process: they share its column
                let known = group_samples.iter().position(|(p, _)| *p == process);
                let column = known.unwrap_or(group_samples.len());
                if known.is_none() {
                    if group_samples.iter().any(|(_, p)| same_hh_point(p, &point)) {
                        return Err(format!(
                            "HHModel ({}): duplicate {} benchmark coupling point ({}) at process '{process}'",
                            modes[m].group_label(&group),
                            modes[m].name,
                            modes[m].describe(&point)
                        ));
                    }
                    group_samples.push((process, point));
                }
                CellTemplate::Sample(m, group, column)
            }
            HhTemplate::Diagram(m, term) => {
                diagram_groups[m].insert(group);
                CellTemplate::Diagram(m, term)
            }
        }));
    }
    let [has_ggf, has_vbf] =
        [0, 1].map(|m| !sample_groups[m].is_empty() || !diagram_groups[m].is_empty());
    if !has_ggf && !has_vbf {
        return Err("HHModel: no ggHH or qqHH signal processes matched in datacard".into());
    }

    // Reject mixing benchmark samples with diagram templates inside the same (channel, final_state).
    for (m, mode) in modes.iter().enumerate() {
        let mut keys = sample_groups[m].keys();
        if let Some(group) = keys.find(|group| diagram_groups[m].contains(group)) {
            return Err(format!(
                "HHModel ({}): cannot mix {} benchmark samples with {} diagram templates in the same channel/final-state",
                mode.group_label(group),
                mode.name,
                mode.diagram_templates
            ));
        }
    }

    // 2. Invert ggF (3-term) and VBF (6-term) design matrices per `(channel, final_state)` group.
    let mut inverses: [HashMap<GroupKey, (usize, DMatrix<f64>)>; 2] = Default::default();
    for (m, groups) in sample_groups.into_iter().enumerate() {
        for (number, (group, group_samples)) in groups.into_iter().enumerate() {
            let label = modes[m].group_label(&group);
            let points: Vec<Vec<f64>> = group_samples.into_iter().map(|(_, p)| p).collect();
            let inverse = invert_hh_design_matrix(&modes[m], &points, &label)?;
            inverses[m].insert(group, (number, inverse));
        }
    }

    // 3. Register parameters and determine POIs / constants
    let couplings = [
        ("r", r_range, true),
        ("kl", kl_range, true),
        ("kt", kt_range, has_ggf),
        ("C2V", c2v_range, has_vbf),
        ("CV", cv_range, has_vbf),
    ];
    let has_custom_pois = custom_pois.is_some();
    let poi_names = custom_pois.unwrap_or_else(|| {
        let free = couplings
            .iter()
            .filter(|(name, _, in_card)| *in_card && !fixed.contains_key(name));
        free.map(|(name, ..)| name.to_string()).collect()
    });
    let is_poi = |name: &str| poi_names.iter().any(|p| p == name);
    do_split_r |= has_custom_pois && modes.iter().any(|mode| is_poi(mode.strength));

    let mut indices: HashMap<&str, usize> = HashMap::new();
    for (name, (lo, hi), in_card) in couplings {
        let (init, constant) = match fixed.get(name) {
            Some(&value) => (value, true),
            // When user explicitly specifies `--PO pois=...`, keep unrequested couplings fixed to SM (1.0)
            None if has_custom_pois => (1.0_f64.clamp(lo, hi), !is_poi(name)),
            None => (1.0_f64.clamp(lo, hi), !in_card),
        };
        let bounds = if constant {
            (lo.min(init), hi.max(init))
        } else {
            (lo, hi)
        };
        indices.insert(name, b.param(name, init, bounds, constant, true)?);
    }
    if do_split_r {
        for HhMode { strength, .. } in &modes {
            let value = fixed.get(strength).copied();
            let constant = value.is_some() || (has_custom_pois && !is_poi(strength));
            let idx = b.param(strength, value.unwrap_or(1.0), r_range, constant, true)?;
            indices.insert(strength, idx);
        }
    }
    for name in &poi_names {
        let &idx = indices.get(name.as_str()).ok_or_else(|| {
            format!(
                "HHModel: unknown POI '{name}' (expected subset of r, kl, kt, C2V, CV, r_gghh, r_qqhh)"
            )
        })?;
        if fixed.contains_key(name.as_str()) {
            return Err(format!(
                "HHModel: parameter '{name}' cannot be both POI and fixed"
            ));
        }
        b.pois.push(idx);
    }
    if b.pois.is_empty() {
        return Err("HHModel: at least one POI must remain floating".into());
    }

    // 4. Bind exact quadratic coupling scaling formulas onto every HH cell
    let strengths = modes.each_ref().map(|mode| {
        if do_split_r {
            format!("(r * {})", mode.strength)
        } else {
            "r".to_string()
        }
    });
    b.scale_cells(|b, cell| {
        let (name, formula) = match &templates[cell.index] {
            None => return Ok(YieldScale::One),
            Some(CellTemplate::Sample(m, group, column)) => {
                let (number, inverse) = &inverses[*m][group];
                let terms = modes[*m].terms.iter().enumerate();
                let sum: Vec<String> = terms
                    .map(|(i, (_, product))| format!("({:.15e})*{product}", inverse[(i, *column)]))
                    .collect();
                (
                    format!("{}_g{number}_s{column}", modes[*m].process),
                    format!("{} * ({})", strengths[*m], sum.join(" + ")),
                )
            }
            Some(CellTemplate::Diagram(m, term)) => {
                let (tag, product) = modes[*m].terms[*term];
                (
                    format!("{}_{tag}", modes[*m].process),
                    format!("{} * {}", strengths[*m], product.replace('*', " * ")),
                )
            }
        };
        b.trace(|| format!("{cell} -> {formula}"));
        b.scale(name, &formula)
    })?;
    b.unused_mass_poi(REFERENCE_MASS)?;
    b.finish()
}
