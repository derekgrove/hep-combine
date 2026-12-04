//! Wave 4 Bayesian (`BayesianSimple`, `BayesianToyMC`, `MarkovChainMC`) &
//! `ChannelCompatibilityCheck` CLI handlers, `--X-rtd` runtime-define parsing, input
//! classification (`pyhf` / binned HS3 / RooWorkspace / parametric datacard), and Wave 3
//! workspace dispatch.

use std::path::Path;

use crate::bayesian::{self, BayesianOptions, IntervalKind, McmcOptions, PriorKind, ProposalKind};
use crate::ccc::{self, CccOptions};
use crate::discrete::{self, DiscreteModel, EnvelopeStrategy};
use crate::fit::fit;
use crate::model::Model;
use crate::parametric::{self, ParametricChannel, ParametricFitOptions, ParametricModel};
use crate::pyfmt::g;
use crate::workspace::{self, CompileOptions, CompiledWorkspace};

use super::diagnostics::wave3_fit_diagnostics;
use super::limits::{wave3_asymptotic_limits, wave3_significance};
use super::multidim::wave3_multidimfit;
use super::options::{
    apply_wave3_combine_options, atoi, save_workspace_snapshot, substitute_keywords, Options,
};
use super::root_out::{
    active_i_toy, chains_companion_path, file_name, finalize_limit_tree, limit_tree, mass_text, mh,
    snapshot_companion_path, write_result,
};
use super::toys_gof::wave3_generate_only;
use super::{check_fit_quality, combine_warn_log};

/// Combine's runtime defines (`--X-rtd NAME[=value]`) that change nothing this tool computes, on or off: how Combine
/// evaluates, caches and minimises its likelihood, how it looks for a crossing, and what it prints. A name ending in
/// `_` stands for every define that starts with it. (Combine's own numbers follow some of them, as they follow the
/// options of its minimiser: `MINIMIZER_MaxCalls` ends its fits at that many calls, and `FITTER_NEW_CROSSING_ALGO`
/// looks for the ends of the robust fit's interval to within the minimiser's tolerance.)
const HARMLESS_DEFINES: [&str; 11] = [
    "ADDNLL_",
    "CACHINGPDF_",
    "SIMNLL_",
    "MINIMIZER_",
    "FITTER_",
    "CMIN_",
    "DEBUG_",
    "DBG_",
    "FAST_VERTICAL_MORPH",
    "REMOVE_CONSTANT_ZERO_POINT",
    "NO_ADDNLL_FASTEXIT",
];

/// Whether `name` is one of the five documented Wave 4 semantic `--X-rtd` runtime defines (`G3.07`).
pub(super) fn is_semantic_rtd_key(name: &str) -> bool {
    matches!(
        name,
        "OPTIMIZE_BOUNDS"
            | "UNBOUND_GAUSSIANS"
            | "REMOVE_CONSTANT_ZERO_POINT"
            | "GENTLE_LEE"
            | "longName"
    ) || name.eq_ignore_ascii_case("longName")
}

/// Parse a boolean value for a semantic `--X-rtd` define, honoring both C `atoi` semantics
/// (`1.5` -> on, `0x1` -> off) and human-readable `true`/`false`/`yes`/`no`/`on`/`off`.
pub(super) fn parse_semantic_rtd_int(raw: &str) -> i32 {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("yes")
        || trimmed.eq_ignore_ascii_case("on")
    {
        1
    } else if trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("no")
        || trimmed.eq_ignore_ascii_case("off")
    {
        0
    } else {
        atoi(trimmed)
    }
}

/// Whether a non-semantic runtime define is on, where it changes nothing this tool computes; `None` where it may
/// change what Combine computes, and the run stops. A define that is 0 is the same to Combine as one that was not
/// given (`runtimedef::get`), so one that is off without the option is taken off, whatever it is.
pub(super) fn runtime_define(name: &str, value: i32) -> Option<bool> {
    let on = value != 0;
    let taken = match name {
        "ADDNLL_ROOREALSUM_KEEPZEROS" => on,
        "ADDNLL_ROOREALSUM_BASICINT" => value > 0,
        // (on in Combine, and a number that the toys of methods this tool does not have are made by)
        "TMCSO_AdaptivePseudoAsimov" => false,
        _ => {
            !on || HARMLESS_DEFINES.iter().any(|h| {
                if h.ends_with('_') {
                    name.starts_with(h)
                } else {
                    name == *h
                }
            })
        }
    };
    taken.then_some(on)
}

pub(super) fn parse_prior_kind(raw: &str) -> Result<PriorKind, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "flat" | "uniform" => Ok(PriorKind::Flat),
        "jeffreys" => Ok(PriorKind::Jeffreys),
        "log-uniform" | "log_uniform" | "loguniform" | "1/r" => Ok(PriorKind::LogUniform),
        other => Err(format!(
            "--prior {other}: expected flat, jeffreys, or log-uniform"
        )),
    }
}

pub(super) fn parse_proposal_kind(raw: &str) -> Result<ProposalKind, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "hmc" | "preconditioned-hmc" | "preconditioned_hmc" => {
            Ok(ProposalKind::PreconditionedHmc)
        }
        "ortho" | "mh" | "metropolis" | "metropolis-hastings" | "metropolis_hastings" => {
            Ok(ProposalKind::MetropolisHastings)
        }
        other => Err(format!("--proposal {other}: expected ortho, mh, or hmc")),
    }
}

pub(super) fn parse_ccc_group_spec(raw: &str) -> Result<(String, String), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("--group: group specification must not be empty".into());
    }
    if let Some((name, pat)) = trimmed.split_once('=') {
        let name = name.trim();
        let pat = pat.trim();
        if name.is_empty() || pat.is_empty() {
            return Err(format!("--group {raw}: expected NAME=PATTERN or PATTERN"));
        }
        Ok((name.to_string(), pat.to_string()))
    } else {
        Ok((trimmed.to_string(), trimmed.to_string()))
    }
}

fn effective_poi_bounds(model: &Model, default_lo: f64, default_hi: f64) -> (f64, f64) {
    let (lo, hi) = model.bounds[model.primary_poi()];
    let r_min = if lo.is_finite() { lo } else { default_lo };
    let r_max = if hi.is_finite() { hi } else { default_hi };
    (r_min, r_max)
}

/// Binned `BayesianSimple` CLI entry point.
pub(super) fn bayesian_simple_method(
    model: &Model,
    o: &Options,
    card_path: &str,
) -> Result<(), String> {
    if !(o.cl > 0.0 && o.cl < 1.0) {
        return Err(format!(
            "--cl {}: a credible limit requires a confidence level above 0 and below 1",
            g(o.cl, 6)
        ));
    }
    let prior = parse_prior_kind(&o.prior)?;
    let (r_min, r_max) = effective_poi_bounds(model, 0.0, 20.0);
    let opts = BayesianOptions {
        cl: o.cl,
        r_min,
        r_max,
        prior,
        interval: IntervalKind::UpperLimit,
        ..BayesianOptions::default()
    };
    let res = bayesian::bayesian_simple(model, &opts, &crate::quiet)?;
    println!("\n -- BayesianSimple ( {} ) --", res.prior.as_str());
    println!(
        "Limit: {} < {} @ {:.1}% CL",
        res.poi,
        g(res.upper, 6),
        100.0 * res.cl
    );
    println!(
        "Posterior summary: mean = {}, median = {}, mode = {}, std = {}",
        g(res.posterior_mean, 6),
        g(res.posterior_median, 6),
        g(res.posterior_mode, 6),
        g(res.posterior_std, 6)
    );
    let toy = active_i_toy(o);
    let root_path = file_name(o, "BayesianSimple");
    let tree = finalize_limit_tree(
        limit_tree(&[(res.upper, 0.0, toy, -1.0)], mh(o), o.seed),
        model,
        o,
        None,
    )?;
    write_result(&root_path, tree)?;
    if o.save_workspace {
        let best_fit = fit(model, &[], None, &crate::quiet).ok();
        save_workspace_snapshot(
            &root_path,
            card_path,
            model,
            best_fit.as_ref(),
            "BayesianSimple",
            mh(o),
        )?;
    }
    Ok(())
}

/// Binned `BayesianToyMC` CLI entry point.
pub(super) fn bayesian_toy_mc_method(
    model: &Model,
    o: &Options,
    card_path: &str,
) -> Result<(), String> {
    if !(o.cl > 0.0 && o.cl < 1.0) {
        return Err(format!(
            "--cl {}: a credible limit requires a confidence level above 0 and below 1",
            g(o.cl, 6)
        ));
    }
    let prior = parse_prior_kind(&o.prior)?;
    let (r_min, r_max) = effective_poi_bounds(model, 0.0, 20.0);
    let defaults = BayesianOptions::default();
    let n_toys = if o.toys > 0 && o.toys_file.is_none() {
        o.toys as usize
    } else {
        defaults.n_toys
    };
    let n_tries = o.tries.unwrap_or(defaults.n_tries);
    let opts = BayesianOptions {
        cl: o.cl,
        r_min,
        r_max,
        prior,
        interval: IntervalKind::UpperLimit,
        n_toys,
        n_tries,
        seed: o.seed as u64,
        ..defaults
    };
    let res = bayesian::bayesian_toy_mc(model, &opts, &crate::quiet)?;
    println!("\n -- BayesianToyMC ( {} ) --", res.prior.as_str());
    println!(
        "Limit: {} < {} +/- {} @ {:.1}% CL",
        res.poi,
        g(res.upper, 6),
        g(res.limit_err, 5),
        100.0 * res.cl
    );
    println!(
        "Posterior summary: mean = {}, median = {}, std = {} ({} toys, {} tries)",
        g(res.posterior_mean, 6),
        g(res.posterior_median, 6),
        g(res.posterior_std, 6),
        opts.n_toys,
        opts.n_tries
    );
    let toy = active_i_toy(o);
    let root_path = file_name(o, "BayesianToyMC");
    let tree = finalize_limit_tree(
        limit_tree(&[(res.upper, res.limit_err, toy, -1.0)], mh(o), o.seed),
        model,
        o,
        None,
    )?;
    write_result(&root_path, tree)?;
    if o.save_workspace {
        let best_fit = fit(model, &[], None, &crate::quiet).ok();
        save_workspace_snapshot(
            &root_path,
            card_path,
            model,
            best_fit.as_ref(),
            "BayesianToyMC",
            mh(o),
        )?;
    }
    Ok(())
}

/// Binned `MarkovChainMC` CLI entry point.
pub(super) fn markov_chain_mc_method(
    model: &Model,
    o: &Options,
    card_path: &str,
) -> Result<(), String> {
    if !(o.cl > 0.0 && o.cl < 1.0) {
        return Err(format!(
            "--cl {}: a credible limit requires a confidence level above 0 and below 1",
            g(o.cl, 6)
        ));
    }
    let prior = parse_prior_kind(&o.prior)?;
    let proposal = parse_proposal_kind(&o.proposal)?;
    let (r_min, r_max) = effective_poi_bounds(model, 0.0, 20.0);
    let defaults = McmcOptions::default();
    let opts = McmcOptions {
        cl: o.cl,
        r_min,
        r_max,
        prior,
        interval: IntervalKind::UpperLimit,
        proposal,
        n_chains: o.tries.unwrap_or(defaults.n_chains),
        n_samples: o.iterations.unwrap_or(defaults.n_samples),
        burn_in: o.burn_in_steps.unwrap_or(defaults.burn_in),
        seed: o.seed as u64,
        ..defaults
    };
    let res = bayesian::markov_chain_mc(model, &opts, &crate::quiet)?;
    println!(
        "\n -- MarkovChainMC ( {}, {} ) --",
        res.proposal.as_str(),
        res.prior.as_str()
    );
    println!(
        "Limit: {} < {} @ {:.1}% CL",
        res.poi,
        g(res.upper, 6),
        100.0 * res.cl
    );
    println!(
        "Posterior summary: mean = {}, median = {}, std = {} (split-Rhat = {}, ESS = {}, accept = {:.3})",
        g(res.posterior_mean, 6),
        g(res.posterior_median, 6),
        g(res.posterior_std, 6),
        g(res.split_rhat, 5),
        g(res.ess, 5),
        res.acceptance_rate
    );
    let toy = active_i_toy(o);
    let root_path = file_name(o, "MarkovChainMC");
    let tree = finalize_limit_tree(
        limit_tree(&[(res.upper, 0.0, toy, -1.0)], mh(o), o.seed),
        model,
        o,
        None,
    )?;
    write_result(&root_path, tree)?;
    if o.save_chain {
        let chains_path = chains_companion_path(&root_path);
        let text = serde_json::to_string_pretty(&res.debug_chains_json())
            .map_err(|e| format!("{}: {e}", chains_path.display()))?;
        std::fs::write(&chains_path, text + "\n")
            .map_err(|e| format!("{}: {e}", chains_path.display()))?;
        println!("Saved MCMC chains to {}", chains_path.display());
    }
    if o.save_workspace {
        let best_fit = fit(model, &[], None, &crate::quiet).ok();
        save_workspace_snapshot(
            &root_path,
            card_path,
            model,
            best_fit.as_ref(),
            "MarkovChainMC",
            mh(o),
        )?;
    }
    Ok(())
}

/// Binned `ChannelCompatibilityCheck` CLI entry point.
pub(super) fn channel_compatibility_check_method(
    model: &Model,
    o: &Options,
    card_path: &str,
) -> Result<(), String> {
    let groups: Vec<(String, String)> = o
        .ccc_groups
        .iter()
        .map(|s| parse_ccc_group_spec(s))
        .collect::<Result<Vec<_>, _>>()?;
    let poi_idx = model.primary_poi();
    let poi_range_explicit = o.r_min.is_some()
        || o.ranges
            .iter()
            .any(|(k, _, _)| k == &model.poi || k.contains('*') || k.starts_with("rgx{"));
    let (lo, hi) = model.bounds[poi_idx];
    let r_min = if poi_range_explicit && lo.is_finite() {
        lo
    } else {
        -20.0
    };
    let r_max = if hi.is_finite() { hi } else { 20.0 };
    let opts = CccOptions {
        groups,
        r_min,
        r_max,
        fixed_signal_strength: o.fixed_signal,
        ..CccOptions::default()
    };
    let res = ccc::channel_compatibility_check(model, &opts, &combine_warn_log)?;
    check_fit_quality("ChannelCompatibilityCheck", &res.nominal_fit, Some(model), false)?;
    println!("\n{}", res.summary_table());
    let toy = active_i_toy(o);
    let root_path = file_name(o, "ChannelCompatibilityCheck");
    let tree = finalize_limit_tree(
        limit_tree(&[(res.chi2, 0.0, toy, -1.0)], mh(o), o.seed),
        model,
        o,
        Some(&res.nominal_fit),
    )?;
    write_result(&root_path, tree)?;
    if o.save_workspace {
        save_workspace_snapshot(
            &root_path,
            card_path,
            model,
            Some(&res.nominal_fit),
            "ChannelCompatibilityCheck",
            mh(o),
        )?;
    }
    Ok(())
}

// ============================================================================
// Wave 3 Parametric / Unbinned / RooMultiPdf & Wave 4 Binned JSON Detection
// ============================================================================

/// Classification of a binned JSON workspace file (`pyhf` v1.0.0 or binned HS3 v0.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinnedJsonKind {
    Pyhf,
    BinnedHs3,
}

/// Detect whether `path` is a binned `pyhf` JSON workspace (top-level `"channels"` + `"observations"`)
/// or a binned HS3 `v0.2` JSON workspace (`"histfactory_dist"` without parametric PDFs).
pub fn detect_binned_json(path: &Path) -> Option<BinnedJsonKind> {
    let s = path.to_string_lossy();
    if s.ends_with(".snapshot.json") {
        return None;
    }
    let ext_ok = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "json" | "hs3"));
    if !ext_ok {
        return None;
    }
    let text = std::fs::read_to_string(path).ok()?;
    let val: serde_json::Value = serde_json::from_str(&text).ok()?;
    let obj = val.as_object()?;
    if obj
        .get("channels")
        .and_then(serde_json::Value::as_array)
        .is_some()
        && obj
            .get("observations")
            .and_then(serde_json::Value::as_array)
            .is_some()
    {
        return Some(BinnedJsonKind::Pyhf);
    }
    if let Some(dists) = obj.get("distributions").and_then(serde_json::Value::as_array) {
        let has_histfactory = dists
            .iter()
            .any(|d| d.get("type").and_then(serde_json::Value::as_str) == Some("histfactory_dist"));
        if has_histfactory {
            let has_parametric = dists.iter().any(|d| {
                let t = d.get("type").and_then(serde_json::Value::as_str).unwrap_or("");
                !matches!(
                    t,
                    "histfactory_dist"
                        | "gaussian_dist"
                        | "normal_dist"
                        | "poisson_dist"
                        | "lognormal_dist"
                        | "gamma_dist"
                        | "uniform_dist"
                        | "bifurcated_gaussian_dist"
                )
            });
            if !has_parametric {
                return Some(BinnedJsonKind::BinnedHs3);
            }
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum InputKind {
    Binned,
    BinnedJson(BinnedJsonKind),
    Workspace,
    ParametricDatacard,
}

fn is_workspace_shapes_line_cli(line: &crate::datacard::ShapesLine) -> bool {
    if line.file == "FAKE" {
        return false;
    }
    if line.histogram.contains(':') {
        return true;
    }
    let lower = line.file.to_ascii_lowercase();
    lower.ends_with(".toml") || lower.ends_with(".json") || lower.ends_with(".hs3")
}

/// Returns `true` when `path` is a Wave 3 parametric workspace (`.root`, `.toml`, parametric `.json`/`.hs3`,
/// or ROOT magic bytes) or a parametric/hybrid CMS Combine datacard referencing workspace shapes or
/// `discrete` parameters. Standard binned `.txt` datacards and binned `pyhf`/HS3 JSON workspaces return `false`.
pub fn is_workspace_or_parametric_path(path: &Path) -> bool {
    let s = path.to_string_lossy();
    if s.ends_with(".snapshot.json") {
        return false;
    }
    if detect_binned_json(path).is_some() {
        return false;
    }
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        if matches!(
            ext.to_ascii_lowercase().as_str(),
            "root" | "toml" | "json" | "hs3"
        ) {
            return true;
        }
    }
    let Ok(raw) = std::fs::read(path) else {
        return false;
    };
    if raw.starts_with(b"root") {
        return true;
    }
    let Ok(text) = String::from_utf8(raw) else {
        return false;
    };
    let Ok(card) = crate::datacard::parse(&s, &text) else {
        return false;
    };
    !card.discretes.is_empty() || card.shapes.iter().any(is_workspace_shapes_line_cli)
}

pub(super) fn classify_input(o: &Options) -> InputKind {
    let path = Path::new(&o.card);
    if o.card.ends_with(".snapshot.json") {
        return InputKind::Binned;
    }
    if o.card.ends_with(".root") {
        if snapshot_companion_path(path).exists() {
            return InputKind::Binned;
        }
        return InputKind::Workspace;
    }
    if let Some(kind) = detect_binned_json(path) {
        return InputKind::BinnedJson(kind);
    }
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        if matches!(ext.to_ascii_lowercase().as_str(), "toml" | "json" | "hs3") {
            return InputKind::Workspace;
        }
    }
    let Ok(raw) = std::fs::read(path) else {
        return InputKind::Binned;
    };
    if raw.starts_with(b"root") {
        return InputKind::Workspace;
    }
    let Ok(text) = String::from_utf8(raw) else {
        return InputKind::Binned;
    };
    let substituted = if o.keyword_values.is_empty() {
        text
    } else {
        substitute_keywords(&text, &o.keyword_values)
    };
    let Ok(card) = crate::datacard::parse(&o.card, &substituted) else {
        return InputKind::Binned;
    };
    if !card.discretes.is_empty() || card.shapes.iter().any(is_workspace_shapes_line_cli) {
        InputKind::ParametricDatacard
    } else {
        InputKind::Binned
    }
}

/// Ensure a compiled [`ParametricModel`] has at least one POI defined when a standalone workspace
/// (such as a bare RooFit workspace without `ModelConfig` or `"r"`) leaves `model.pois` empty.
pub fn ensure_primary_poi(model: &mut ParametricModel) {
    if !model.pois.is_empty() {
        return;
    }
    for cand in ["r", "mu", "nsig", "n_sig", "N_sig"] {
        if let Some(idx) = model.index(cand) {
            if !model.constant.contains(&idx) {
                model.pois.push(idx);
                return;
            }
        }
    }
    for ch in &model.channels {
        let comps = match ch {
            ParametricChannel::Unbinned { components, .. }
            | ParametricChannel::BinnedParametric { components, .. } => components.as_slice(),
            ParametricChannel::BinnedTemplate { .. } => &[],
        };
        for comp in comps {
            if comp.is_signal {
                let mut refs = Vec::new();
                comp.yield_ref.collect_params(&mut refs);
                for idx in refs {
                    if !model.constant.contains(&idx) {
                        model.pois.push(idx);
                        return;
                    }
                }
            }
        }
    }
    if let Some(idx) = (0..model.names.len()).find(|k| !model.constant.contains(k)) {
        model.pois.push(idx);
    } else if !model.names.is_empty() {
        model.pois.push(0);
    }
}

/// Returns `true` when `dm` has at least one floating `RooMultiPdf` slot with multiple candidates.
pub fn has_floating_discrete(dm: &DiscreteModel) -> bool {
    dm.slots
        .iter()
        .any(|s| s.frozen_index.is_none() && s.candidates.len() > 1)
}

/// Materialize a single locked (or slot-free) [`ParametricModel`] with all inactive candidate
/// parameters added to `model.constant`.
pub fn materialize_locked(dm: &DiscreteModel) -> Result<ParametricModel, String> {
    if dm.slots.is_empty() {
        return Ok(dm.base.clone());
    }
    let combo = dm.default_combo();
    let (mut mat, inactive_fixed, _) = dm.materialize(&combo)?;
    for (name, val) in inactive_fixed {
        if let Some(idx) = mat.index(&name) {
            mat.initial[idx] = val;
            if !mat.constant.contains(&idx) {
                mat.constant.push(idx);
            }
        }
    }
    Ok(mat)
}

pub(super) fn wave3_generated_signal(dm: &DiscreteModel, o: &Options) -> Result<f64, String> {
    let poi_idx = dm.base.primary_poi()?;
    let poi_name = &dm.base.names[poi_idx];
    let set = o
        .set
        .iter()
        .rev()
        .find(|(k, _)| k == poi_name)
        .map(|(_, v)| *v);
    let asked = o.expect_signal.or(set).unwrap_or(0.0);
    let (lo, hi) = dm.base.bounds[poi_idx];
    let r = asked.clamp(lo, hi);
    if r as f32 != asked as f32 {
        eprintln!(
            "combine: a signal strength of {} is outside {poi_name}'s range, {} to {}: the dataset is generated at {poi_name} = {}",
            g(asked, 6),
            g(lo, 6),
            g(hi, 6),
            g(r, 6)
        );
    }
    Ok(r)
}

fn prepare_wave3_dataset(dm: &DiscreteModel, o: &Options) -> Result<DiscreteModel, String> {
    if o.toys == 0 || o.method == "GenerateOnly" {
        return Ok(dm.clone());
    }
    if o.toys == -1 {
        let r_gen = wave3_generated_signal(dm, o)?;
        let poi_name = dm.base.primary_poi_name()?.to_string();
        if o.toys_frequentist && !o.bypass_frequentist_fit {
            let fast_opts = ParametricFitOptions {
                compute_covariance: false,
                ..ParametricFitOptions::default()
            };
            if has_floating_discrete(dm) {
                let cond = discrete::fit_discrete_with(
                    dm,
                    &[(poi_name, r_gen)],
                    None,
                    &fast_opts,
                    EnvelopeStrategy::Auto,
                    &crate::quiet,
                )?;
                return dm.with_asimov_from(&cond.best_combo, &cond.best_fit.point);
            }
            let mat = materialize_locked(dm)?;
            let cond = parametric::fit_parametric_with(
                &mat,
                &[(poi_name, r_gen)],
                None,
                &fast_opts,
                &crate::quiet,
            )?;
            let def = dm.default_combo();
            return dm.with_asimov_from(&def, &cond.point);
        }
        let nom = dm.base.nominal(r_gen);
        let def = dm.default_combo();
        return dm.with_asimov_from(&def, &nom);
    }
    Err(format!("{} with -t {}: not supported yet", o.method, o.toys))
}

fn compile_wave3_input(
    o: &Options,
    kind: InputKind,
    unique_redefined: &[String],
) -> Result<CompiledWorkspace, String> {
    let compile_opts = CompileOptions {
        pdf_name: None,
        data_name: o.dataset_name.clone(),
        pois: (!unique_redefined.is_empty()).then(|| unique_redefined.to_vec()),
        mass: o.mass_given.then(|| mh(o)),
        apply_snapshot: (!o.snapshot_name.is_empty() && o.snapshot_file.is_none())
            .then(|| o.snapshot_name.clone()),
    };
    let path = Path::new(&o.card);
    let ws_name = (!o.workspace_name.is_empty()).then_some(o.workspace_name.as_str());
    let mut compiled = match kind {
        InputKind::Workspace => {
            workspace::load_and_compile(path, ws_name, &compile_opts, &crate::quiet)?
        }
        InputKind::ParametricDatacard => {
            workspace::compile_parametric_datacard(path, &mass_text(o), &compile_opts, &crate::quiet)?
        }
        InputKind::Binned | InputKind::BinnedJson(_) => unreachable!(),
    };
    ensure_primary_poi(&mut compiled.model);
    Ok(compiled)
}

/// Dispatch a Combine CLI invocation on a Wave 3 parametric workspace or hybrid datacard.
pub(super) fn run_wave3_combine(
    o: &Options,
    kind: InputKind,
    unique_redefined: &[String],
) -> Result<(), String> {
    if !matches!(
        o.method.as_str(),
        "FitDiagnostics"
            | "MaxLikelihoodFit"
            | "MultiDimFit"
            | "Significance"
            | "ProfileLikelihood"
            | "AsymptoticLimits"
            | "GenerateOnly"
    ) {
        return Err(format!(
            "-M {} on parametric/workspace inputs: supported methods are FitDiagnostics, MultiDimFit, Significance, AsymptoticLimits, GenerateOnly",
            o.method
        ));
    }
    let compiled = compile_wave3_input(o, kind, unique_redefined)?;
    let mut dm = DiscreteModel::from_compiled(&compiled)?;
    apply_wave3_combine_options(&mut dm, o, unique_redefined)?;
    let dm = prepare_wave3_dataset(&dm, o)?;
    match o.method.as_str() {
        "FitDiagnostics" | "MaxLikelihoodFit" => wave3_fit_diagnostics(&dm, o),
        "MultiDimFit" => wave3_multidimfit(&dm, o),
        "Significance" | "ProfileLikelihood" => wave3_significance(&dm, o),
        "AsymptoticLimits" => wave3_asymptotic_limits(&dm, o),
        "GenerateOnly" => wave3_generate_only(&dm, o),
        _ => unreachable!(),
    }
}
