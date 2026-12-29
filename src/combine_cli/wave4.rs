//! Wave 4 Bayesian (`BayesianSimple`, `BayesianToyMC`, `MarkovChainMC`) &
//! `ChannelCompatibilityCheck` CLI handlers, `--X-rtd` runtime-define parsing, input
//! classification (`pyhf` / binned HS3 / RooWorkspace / parametric datacard), and Wave 3
//! workspace dispatch.

use std::path::Path;

use crate::bayesian::{
    self, BayesianOptions, BayesianResult, IntervalKind, McmcOptions, PriorKind, ProposalKind,
};
use crate::ccc::{self, CccOptions};
use crate::discrete::{self, DiscreteModel, EnvelopeStrategy};
use crate::fit::FitResult;
use crate::model::Model;
use crate::parametric::{self, ParametricChannel, ParametricFitOptions, ParametricModel};
use crate::pyfmt::g;
use crate::toys::{self, ToyMode};
use crate::workspace::{self, CompileOptions, CompiledWorkspace};

use super::diagnostics::wave3_fit_diagnostics;
use super::limits::{wave3_asymptotic_limits, wave3_significance};
use super::multidim::wave3_multidimfit;
use super::options::{
    apply_wave3_combine_options, atoi, redefined_pois, substitute_keywords, validate_wave3_options,
    Options,
};
use super::root_out::{active_i_toy, mass_text, mh, snapshot_companion_path, Output, Source};
use super::toys_gof::wave3_generate_only;
use super::{
    asked_signal, check_cl, check_fit_quality, check_likelihood_fit_quality,
    check_profile_best_fit, combine_warn_log, generated_signal, print_captured_warnings,
    profile_best_fit,
};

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
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" => 1,
        "false" | "no" | "off" => 0,
        number => atoi(number),
    }
}

/// Known Combine runtime defines that are off by default in Combine and are accepted ONLY when
/// explicitly set to `0` (`=0` / `=-0`); enabling them (`!= 0`) is refused.
pub(super) const KNOWN_OFF_BY_DEFAULT_DEFINES: [&str; 4] = [
    "NO_INITIAL_SNAP",
    "SETPARAMETERS_AFTER_NLL",
    "PLTSO_FULL_RESCAN",
    "ADD_DISCRETE_FALLBACK",
];

/// Whether a non-semantic runtime define is on, where it changes nothing this tool computes; `None` where it is
/// unknown or may change what Combine computes, and the run stops (`EXT-40`: unknown defines such as `FOO=0`
/// are rejected loudly instead of silently accepted).
pub(super) fn runtime_define(name: &str, value: i32) -> Option<bool> {
    let on = value != 0;
    let taken = match name {
        "ADDNLL_ROOREALSUM_KEEPZEROS" => on,
        "ADDNLL_ROOREALSUM_BASICINT" => value > 0,
        // (on in Combine, and a number that the toys of methods this tool does not have are made by)
        "TMCSO_AdaptivePseudoAsimov" => false,
        _ => {
            (!on && KNOWN_OFF_BY_DEFAULT_DEFINES.contains(&name))
                || HARMLESS_DEFINES.iter().any(|h| {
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

pub(super) type CccGroupSpec = (String, String, Option<(f64, f64)>);

pub(super) fn parse_ccc_group_spec(raw: &str) -> Result<CccGroupSpec, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("--group: group specification must not be empty".into());
    }
    if let Some((name, rhs)) = trimmed.split_once('=') {
        let name = name.trim();
        let rhs = rhs.trim();
        if name.is_empty() || rhs.is_empty() {
            return Err(format!(
                "--group {raw}: expected NAME=MIN,MAX, NAME=PATTERN, or PATTERN"
            ));
        }
        // Combine's `--group NAME=MIN,MAX` syntax: match channels containing `NAME` and apply
        // per-group bounds `[MIN, MAX]` (`EXT-32b`).
        if let Some((lo_s, hi_s)) = rhs.split_once(',') {
            if let (Ok(lo), Ok(hi)) = (lo_s.trim().parse::<f64>(), hi_s.trim().parse::<f64>()) {
                if !(lo.is_finite() && hi.is_finite() && lo < hi) {
                    return Err(format!(
                        "--group {raw}: invalid per-group range [{lo}, {hi}] (require finite min < max)"
                    ));
                }
                return Ok((name.to_string(), name.to_string(), Some((lo, hi))));
            }
        }
        Ok((name.to_string(), rhs.to_string(), None))
    } else {
        Ok((trimmed.to_string(), trimmed.to_string(), None))
    }
}

/// The primary POI's range, an infinite end replaced by that of Combine's default range of r, 0 to 20.
fn effective_poi_bounds(model: &Model) -> (f64, f64) {
    let (lo, hi) = model.bounds[model.primary_poi()];
    (
        if lo.is_finite() { lo } else { 0.0 },
        if hi.is_finite() { hi } else { 20.0 },
    )
}

/// Whether the user explicitly fixed the upper bound of the primary POI via `--rMax` or
/// `--setParameterRanges` (in which case Combine's Bayesian `rMax` auto-doubling is disabled).
fn poi_rmax_explicit(model: &Model, o: &Options) -> bool {
    if o.r_max.is_some() {
        return true;
    }
    o.ranges.iter().any(|(k, _, _)| {
        if k == &model.poi {
            return true;
        }
        if let Some(inner) = k.strip_prefix("rgx{").and_then(|s| s.strip_suffix('}')) {
            return regex::Regex::new(inner).is_ok_and(|re| re.is_match(&model.poi));
        }
        crate::datacard::matches(k, &model.poi)
    })
}

/// Maximum number of Combine-style `rMax *= 2` auto-extensions when the Bayesian upper limit
/// exceeds `0.5 * rMax` (`EXT-31a`).
const MAX_BAYESIAN_RMAX_DOUBLINGS: usize = 6;

/// The prior and the POI's range of a Bayesian method, and the model in that range.
fn bayesian_setup(
    method: &str,
    model: &Model,
    o: &Options,
) -> Result<(PriorKind, (f64, f64), Model), String> {
    let prior = parse_prior_kind(&o.prior)?;
    let (r_min, r_max) = effective_poi_bounds(model);
    if r_min >= r_max {
        return Err(format!(
            "{method}: invalid POI range [{}, {}] (require finite r_min < r_max)",
            g(r_min, 6),
            g(r_max, 6)
        ));
    }
    let mut in_range = model.clone();
    let poi_idx = in_range.primary_poi();
    in_range.bounds[poi_idx] = (r_min, r_max);
    in_range.initial[poi_idx] = in_range.initial[poi_idx].clamp(r_min, r_max);
    Ok((prior, (r_min, r_max), in_range))
}

/// Run `integrate`, and while the limit it finds is above half the POI's range (`rMax` not being the user's), again in
/// a range twice as wide, so that the tail of the posterior is not truncated, as Combine does (`EXT-31a`).
fn with_rmax_doubling(
    opts: &mut BayesianOptions,
    r_max_explicit: bool,
    log_as: Option<&str>,
    integrate: impl Fn(&BayesianOptions) -> Result<BayesianResult, String>,
) -> Result<BayesianResult, String> {
    let mut res = integrate(opts)?;
    if r_max_explicit || opts.r_max <= 0.0 {
        return Ok(res);
    }
    for _ in 0..MAX_BAYESIAN_RMAX_DOUBLINGS {
        if res.upper <= 0.5 * opts.r_max {
            break;
        }
        let next_r_max = opts.r_max * 2.0;
        if let Some(method) = log_as {
            eprintln!(
                "combine: note ({method}): limit {} > 0.5 * rMax ({}); extending rMax to {}",
                g(res.upper, 6),
                g(opts.r_max, 6),
                g(next_r_max, 6)
            );
        }
        opts.r_max = next_r_max;
        res = integrate(opts)?;
    }
    Ok(res)
}

/// Binned `BayesianSimple` CLI entry point.
pub(super) fn bayesian_simple(model: &Model, o: &Options, card_path: &str) -> Result<(), String> {
    check_cl(o, "a credible limit requires")?;
    let (prior, (r_min, r_max), in_range) = bayesian_setup("BayesianSimple", model, o)?;
    // Check primary fit quality honestly before marginalizing (`EXT-29`).
    check_profile_best_fit("BayesianSimple", &in_range, None)?;

    let mut opts = BayesianOptions {
        cl: o.cl,
        r_min,
        r_max,
        prior,
        interval: IntervalKind::UpperLimit,
        ..BayesianOptions::default()
    };
    let res = with_rmax_doubling(
        &mut opts,
        poi_rmax_explicit(model, o),
        Some("BayesianSimple"),
        |opts| bayesian::bayesian_simple(model, opts, &combine_warn_log),
    )?;
    println!("\n -- BayesianSimple -- ");
    println!(
        "Limit: {} < {} @ {}% credibility",
        res.poi,
        g(res.upper, 6),
        g(100.0 * res.cl, 6)
    );
    println!(
        "Posterior summary ({}): mean = {}, median = {}, mode = {}, std = {}",
        res.prior.as_str(),
        g(res.posterior_mean, 6),
        g(res.posterior_median, 6),
        g(res.posterior_mode, 6),
        g(res.posterior_std, 6)
    );
    let output = Output::new("BayesianSimple", Source::Binned(model, card_path), o);
    output.write(&[(res.upper, 0.0, active_i_toy(o), -1.0)], None, &[])?;
    output.save_snapshot_of_fit(&[])
}

/// Binned `BayesianToyMC` CLI entry point.
pub(super) fn bayesian_toy_mc(model: &Model, o: &Options, card_path: &str) -> Result<(), String> {
    check_cl(o, "a credible limit requires")?;
    let (prior, (r_min, r_max), in_range) = bayesian_setup("BayesianToyMC", model, o)?;
    // Check primary fit quality honestly (`EXT-29`).
    check_profile_best_fit("BayesianToyMC", &in_range, None)?;

    let r_max_explicit = poi_rmax_explicit(model, o);
    let defaults = BayesianOptions::default();
    // Combine contract (`EXT-31b`): `-i` / `--iterations` controls the number of nuisance MC draws
    // per integration (`opts.n_toys`), whereas `-t N` generates `N` independent toy datasets.
    let mut opts = BayesianOptions {
        cl: o.cl,
        r_min,
        r_max,
        prior,
        interval: IntervalKind::UpperLimit,
        n_toys: o.iterations.unwrap_or(defaults.n_toys),
        n_tries: o.tries.unwrap_or(defaults.n_tries),
        seed: o.seed as u64,
        ..defaults
    };

    let rows = if o.toys > 0 && o.toys_file.is_none() {
        let r_gen = generated_signal(model, o);
        // Not `toy_mode`: `--frequentist` is an option of HybridNew, and does not change these toys.
        let mode = match (o.toys_frequentist, o.toys_no_systematics) {
            (true, _) => ToyMode::Frequentist,
            (false, true) => ToyMode::NoSystematics,
            (false, false) => ToyMode::PriorPredictive,
        };
        let generated = toys::generate_toys(model, o.toys as usize, r_gen, mode, o.seed as u64)?;
        let mut rows = Vec::with_capacity(generated.len());
        for (idx, toy_data) in generated.iter().enumerate() {
            let toy_model = toy_data.to_model(model);
            let mut toy_opts = opts.clone();
            toy_opts.seed = (o.seed as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(((idx as u64) + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            let res = with_rmax_doubling(&mut toy_opts, r_max_explicit, None, |opts| {
                bayesian::bayesian_toy_mc(&toy_model, opts, &combine_warn_log)
            });
            if let Some(res) = res.ok().filter(|res| res.upper.is_finite()) {
                rows.push((res.upper, res.limit_err, (idx as i32) + 1, -1.0f32));
            }
        }
        if rows.len() < generated.len() {
            eprintln!(
                "combine: warning (BayesianToyMC): {} of {} toy dataset(s) failed to produce a finite limit",
                generated.len() - rows.len(),
                generated.len()
            );
        }
        if rows.is_empty() {
            return Err("BayesianToyMC: all toy datasets failed to produce a finite limit".into());
        }
        let sum_upper = rows.iter().fold(0.0, |sum, row| sum + row.0);
        println!("\n -- BayesianToyMC -- ");
        println!(
            "Toys: {} dataset(s); mean limit {} < {} @ {}% credibility ({}, {} nuisance draws, {} tries)",
            rows.len(),
            model.poi,
            g(sum_upper / rows.len() as f64, 6),
            g(100.0 * o.cl, 6),
            prior.as_str(),
            opts.n_toys,
            opts.n_tries
        );
        rows
    } else {
        let res = with_rmax_doubling(&mut opts, r_max_explicit, Some("BayesianToyMC"), |opts| {
            bayesian::bayesian_toy_mc(model, opts, &combine_warn_log)
        })?;
        println!("\n -- BayesianToyMC -- ");
        println!(
            "Limit: {} < {} +/- {} @ {}% credibility",
            res.poi,
            g(res.upper, 6),
            g(res.limit_err, 5),
            g(100.0 * res.cl, 6)
        );
        println!(
            "Posterior summary ({}): mean = {}, median = {}, std = {} ({} draws, {} tries)",
            res.prior.as_str(),
            g(res.posterior_mean, 6),
            g(res.posterior_median, 6),
            g(res.posterior_std, 6),
            opts.n_toys,
            opts.n_tries
        );
        vec![(res.upper, res.limit_err, active_i_toy(o), -1.0)]
    };
    let output = Output::new("BayesianToyMC", Source::Binned(model, card_path), o);
    output.write(&rows, None, &[])?;
    output.save_snapshot_of_fit(&[])
}

/// Binned `MarkovChainMC` CLI entry point.
pub(super) fn markov_chain_mc(model: &Model, o: &Options, card_path: &str) -> Result<(), String> {
    check_cl(o, "a credible limit requires")?;
    let proposal = parse_proposal_kind(&o.proposal)?;
    let (prior, (r_min, r_max), in_range) = bayesian_setup("MarkovChainMC", model, o)?;
    // Honest CLI contract notes for `--tries` and `--proposal ortho` (`EXT-31c`).
    if let Some(n_tries) = o.tries {
        eprintln!(
            "combine: note (MarkovChainMC): --tries {n_tries} runs {n_tries} parallel MCMC chain(s) for split-Rhat/ESS diagnostics"
        );
    }
    if o.proposal.eq_ignore_ascii_case("ortho") {
        eprintln!(
            "combine: note (MarkovChainMC): --proposal ortho uses Hessian-preconditioned Metropolis-Hastings (instead of Combine's RooStats TestProposal)"
        );
    }

    // Check primary fit quality (`EXT-29`). When the NLL is finite but the fit fails to converge
    // (e.g. pathological cliff), abort immediately. When the NLL is non-finite across the domain
    // (e.g. zero posterior on a negative r range), proceed to run the sampler so exact `split-Rhat
    // = NaN, ESS = 0, accept = 0.000` diagnostics are reported before failing.
    let (best_fit, best_logs) = profile_best_fit(&in_range, None)?;
    let posterior_finite = best_fit.nll.is_finite();
    if posterior_finite {
        print_captured_warnings("MarkovChainMC", &best_fit, &best_logs);
        check_fit_quality("MarkovChainMC", &best_fit, Some(&in_range))?;
    }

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
    let res = bayesian::markov_chain_mc(model, &opts, &combine_warn_log)?;

    // Sampler quality gate (`EXT-29`): refuse to emit a bogus limit when chains fail to mix,
    // accept zero proposals, have non-finite/elevated split-Rhat, low ESS, or zero posterior.
    let min_ess = 100.0 * (res.n_chains as f64);
    let accept_ok = res.acceptance_rate > 0.0 && res.acceptance_rate.is_finite();
    let rhat_ok = [res.split_rhat, res.max_split_rhat]
        .iter()
        .all(|rhat| rhat.is_finite() && *rhat <= 1.01);
    let ess_ok = [res.ess, res.min_ess]
        .iter()
        .all(|ess| ess.is_finite() && *ess >= min_ess);
    if !(posterior_finite && accept_ok && rhat_ok && ess_ok && res.upper.is_finite()) {
        let msg = format!(
            "MarkovChainMC sampler quality check failed (split-Rhat = {}, max-Rhat = {}, ESS = {}, min-ESS = {}, accept = {:.3}, posterior_finite = {})",
            g(res.split_rhat, 5),
            g(res.max_split_rhat, 5),
            g(res.ess, 5),
            g(res.min_ess, 5),
            res.acceptance_rate,
            posterior_finite
        );
        eprintln!("combine: warning: {msg}");
        return Err(msg);
    }

    println!("\n -- MarkovChainMC -- ");
    println!(
        "Limit: {} < {} +/- {} @ {}% credibility",
        res.poi,
        g(res.upper, 6),
        g(res.limit_err, 5),
        g(100.0 * res.cl, 6)
    );
    println!(
        "Posterior summary ({}, {}): mean = {}, median = {}, std = {} (split-Rhat = {}, ESS = {}, accept = {:.3})",
        res.proposal.as_str(),
        res.prior.as_str(),
        g(res.posterior_mean, 6),
        g(res.posterior_median, 6),
        g(res.posterior_std, 6),
        g(res.split_rhat, 5),
        g(res.ess, 5),
        res.acceptance_rate
    );
    let output = Output::new("MarkovChainMC", Source::Binned(model, card_path), o);
    output.write(
        &[(res.upper, res.limit_err, active_i_toy(o), -1.0)],
        None,
        &[],
    )?;
    if o.save_chain {
        let chains_path = output.save_companion("chains", &res.debug_chains_json())?;
        println!("Saved MCMC chains to {}", chains_path.display());
    }
    output.save_snapshot_of_fit(&[])
}

/// Binned `ChannelCompatibilityCheck` CLI entry point.
pub(super) fn channel_compatibility_check(
    model: &Model,
    o: &Options,
    card_path: &str,
) -> Result<(), String> {
    let mut groups: Vec<(String, String)> = Vec::with_capacity(o.ccc_groups.len());
    let mut group_ranges: Vec<(String, f64, f64)> = Vec::new();
    for s in &o.ccc_groups {
        let (name, pat, range) = parse_ccc_group_spec(s)?;
        if let Some((lo, hi)) = range {
            group_ranges.push((name.clone(), lo, hi));
        }
        groups.push((name, pat));
    }
    // Default per-channel POI bounds to the model's own POI range (e.g. `[0, 20]` for datacards,
    // matching Combine, unless `--rMin` / `--rMax` / `--setParameterRanges` were specified; `EXT-32a`).
    let (r_min, r_max) = effective_poi_bounds(model);
    let opts = CccOptions {
        groups,
        group_ranges,
        r_min,
        r_max,
        fixed_signal_strength: o.fixed_signal,
        ..CccOptions::default()
    };
    let res = ccc::channel_compatibility_check(model, &opts, &combine_warn_log)?;
    check_fit_quality("ChannelCompatibilityCheck", &res.nominal_fit, Some(model))?;
    check_fit_quality(
        "ChannelCompatibilityCheck (alternate fit)",
        &res.alternate_fit,
        None,
    )?;
    println!("\n{}", res.summary_table());
    let output = Output::new(
        "ChannelCompatibilityCheck",
        Source::Binned(model, card_path),
        o,
    );
    let row = (res.chi2, 0.0, active_i_toy(o), -1.0);
    output.write(&[row], Some(&res.nominal_fit), &[])?;
    output.save_snapshot(Some(&res.nominal_fit))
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
    let is_json = extension(path).is_some_and(|e| matches!(e.as_str(), "json" | "hs3"));
    if !is_json || is_snapshot(path) {
        return None;
    }
    let text = std::fs::read_to_string(path).ok()?;
    let val: serde_json::Value = serde_json::from_str(&text).ok()?;
    let array = |key: &str| val.as_object()?.get(key)?.as_array();
    if array("channels").is_some() && array("observations").is_some() {
        return Some(BinnedJsonKind::Pyhf);
    }
    let mut has_histfactory = false;
    for dist in array("distributions")? {
        match dist.get("type").and_then(serde_json::Value::as_str) {
            Some("histfactory_dist") => has_histfactory = true,
            Some(
                "gaussian_dist"
                | "normal_dist"
                | "poisson_dist"
                | "lognormal_dist"
                | "gamma_dist"
                | "uniform_dist"
                | "bifurcated_gaussian_dist",
            ) => {}
            // a parametric PDF
            _ => return None,
        }
    }
    has_histfactory.then_some(BinnedJsonKind::BinnedHs3)
}

fn is_snapshot(path: &Path) -> bool {
    path.to_string_lossy().ends_with(".snapshot.json")
}

/// The extension of `path`, in lower case.
fn extension(path: &Path) -> Option<String> {
    Some(path.extension()?.to_str()?.to_ascii_lowercase())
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
    let file = line.file.to_ascii_lowercase();
    [".toml", ".json", ".hs3"]
        .iter()
        .any(|ext| file.ends_with(ext))
}

/// Returns `true` when `path` is a Wave 3 parametric workspace (`.root`, `.toml`, parametric `.json`/`.hs3`,
/// or ROOT magic bytes) or a parametric/hybrid CMS Combine datacard referencing workspace shapes or
/// `discrete` parameters. Standard binned `.txt` datacards and binned `pyhf`/HS3 JSON workspaces return `false`.
pub fn is_workspace_or_parametric_path(path: &Path) -> bool {
    if is_snapshot(path) || detect_binned_json(path).is_some() {
        return false;
    }
    extension(path).as_deref() == Some("root")
        || matches!(
            classify_contents(path, &[]),
            InputKind::Workspace | InputKind::ParametricDatacard
        )
}

pub(super) fn classify_input(o: &Options) -> InputKind {
    let path = Path::new(&o.card);
    if is_snapshot(path) {
        return InputKind::Binned;
    }
    if o.card.ends_with(".root") {
        return if snapshot_companion_path(path).exists() {
            InputKind::Binned
        } else {
            InputKind::Workspace
        };
    }
    match detect_binned_json(path) {
        Some(kind) => InputKind::BinnedJson(kind),
        None => classify_contents(path, &o.keyword_values),
    }
}

/// Classify a non-binned-JSON input file by extension or header bytes. Unreadable files fall
/// through to the datacard loader so it can report the I/O error.
fn classify_contents(path: &Path, keyword_values: &[(String, String)]) -> InputKind {
    if extension(path).is_some_and(|e| matches!(e.as_str(), "toml" | "json" | "hs3")) {
        return InputKind::Workspace;
    }
    let raw = std::fs::read(path).unwrap_or_default();
    if raw.starts_with(b"root") {
        return InputKind::Workspace;
    }
    let Ok(text) = String::from_utf8(raw) else {
        return InputKind::Binned;
    };
    let text = substitute_keywords(&text, keyword_values);
    match crate::datacard::parse(&path.to_string_lossy(), &text) {
        Ok(card)
            if !card.discretes.is_empty()
                || card.shapes.iter().any(is_workspace_shapes_line_cli) =>
        {
            InputKind::ParametricDatacard
        }
        _ => InputKind::Binned,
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

/// Fit options when the caller does not need a covariance matrix.
pub(super) fn without_covariance() -> ParametricFitOptions {
    ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    }
}

/// Result of fitting a parametric or discrete-profiling workspace.
pub(super) struct WorkspaceFit {
    pub(super) fit: FitResult,
    /// Minimum NLL, including the discrete-envelope complexity penalty when discrete indices float.
    pub(super) nll: f64,
    /// Discrete-envelope complexity penalty at the winning combination (`0.0` when locked).
    pub(super) penalty: f64,
    /// Winning discrete category indices at the minimum.
    pub(super) combo: Vec<usize>,
}

/// Workspace fitter supporting both floating discrete-profiling combinations and single locked
/// parametric models.
pub(super) struct WorkspaceFitter<'a> {
    pub(super) dm: &'a DiscreteModel,
    /// Materialized locked model when no discrete indices float; `None` when discrete indices float.
    locked: Option<ParametricModel>,
    pub(super) floating: bool,
}

impl<'a> WorkspaceFitter<'a> {
    pub(super) fn new(dm: &'a DiscreteModel) -> Result<Self, String> {
        let floating = has_floating_discrete(dm);
        let locked = if floating {
            None
        } else {
            Some(materialize_locked(dm)?)
        };
        Ok(Self {
            dm,
            locked,
            floating,
        })
    }

    /// Borrow the locked parametric model when no discrete indices float (`None` if floating).
    pub(super) fn locked(&self) -> Option<&ParametricModel> {
        self.locked.as_ref()
    }

    /// Borrow the locked model when `!self.floating`, or materialize the default discrete
    /// combination on demand (e.g. to evaluate `nll0`).
    pub(super) fn default_model(&self) -> Result<std::borrow::Cow<'_, ParametricModel>, String> {
        match &self.locked {
            Some(model) => Ok(std::borrow::Cow::Borrowed(model)),
            None => Ok(std::borrow::Cow::Owned(materialize_locked(self.dm)?)),
        }
    }

    /// Fit with `fixed` parameters held, starting from the model's initial values.
    pub(super) fn fit(
        &self,
        fixed: &[(String, f64)],
        log: &dyn Fn(&str),
    ) -> Result<WorkspaceFit, String> {
        self.fit_with(fixed, None, &ParametricFitOptions::default(), log)
    }

    pub(super) fn fit_with(
        &self,
        fixed: &[(String, f64)],
        start: Option<&[f64]>,
        options: &ParametricFitOptions,
        log: &dyn Fn(&str),
    ) -> Result<WorkspaceFit, String> {
        let Some(locked) = &self.locked else {
            let strategy = EnvelopeStrategy::Auto;
            let res = discrete::fit_discrete_with(self.dm, fixed, start, options, strategy, log)?;
            return Ok(WorkspaceFit {
                fit: res.best_fit,
                nll: res.penalized_nll,
                penalty: res.penalty,
                combo: res.best_combo,
            });
        };
        let fit = parametric::fit_parametric_with(locked, fixed, start, options, log)?;
        Ok(WorkspaceFit {
            nll: fit.nll,
            penalty: 0.0,
            fit,
            combo: self.dm.default_combo(),
        })
    }

    /// Fit with `fixed` parameters held and verify fit quality. `start` is used only when no
    /// discrete indices float (the envelope solver manages its own starting points).
    pub(super) fn checked_fit(
        &self,
        context: &str,
        fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<WorkspaceFit, String> {
        let start = start.filter(|_| !self.floating);
        let options = ParametricFitOptions::default();
        let res = self.fit_with(fixed, start, &options, &combine_warn_log)?;
        if let Some(locked) = &self.locked {
            check_likelihood_fit_quality(context, &res.fit, Some(locked))?;
        } else {
            let (winner, _, _) = self.dm.materialize(&res.combo)?;
            check_likelihood_fit_quality(context, &res.fit, Some(&winner))?;
        }
        Ok(res)
    }
}

/// `generated_signal` of a workspace.
pub(super) fn wave3_generated_signal(dm: &DiscreteModel, o: &Options) -> Result<f64, String> {
    let poi_idx = dm.base.primary_poi()?;
    let poi_name = &dm.base.names[poi_idx];
    let asked = asked_signal(o, poi_name);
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

fn prepare_wave3_dataset(dm: DiscreteModel, o: &Options) -> Result<DiscreteModel, String> {
    if o.toys == 0 || o.method == "GenerateOnly" {
        return Ok(dm);
    }
    if o.toys != -1 {
        return Err(format!(
            "{} with -t {}: not supported yet",
            o.method, o.toys
        ));
    }
    let r = wave3_generated_signal(&dm, o)?;
    if o.toys_frequentist && !o.bypass_frequentist_fit {
        let fixed = [(dm.base.primary_poi_name()?.to_string(), r)];
        let options = without_covariance();
        let at = WorkspaceFitter::new(&dm)?.fit_with(&fixed, None, &options, &crate::quiet)?;
        return dm.with_asimov_from(&at.combo, &at.fit.point);
    }
    dm.with_asimov_from(&dm.default_combo(), &dm.base.nominal(r))
}

fn compile_wave3_input(o: &Options, kind: InputKind) -> Result<CompiledWorkspace, String> {
    let pois = redefined_pois(o);
    let compile_opts = CompileOptions {
        pdf_name: None,
        data_name: o.dataset_name.clone(),
        pois: (!pois.is_empty()).then_some(pois),
        mass: o.mass_given.then(|| mh(o)),
        apply_snapshot: (!o.snapshot_name.is_empty() && o.snapshot_file.is_none())
            .then(|| o.snapshot_name.clone()),
    };
    let path = Path::new(&o.card);
    let ws_name = (!o.workspace_name.is_empty()).then_some(o.workspace_name.as_str());
    let mut compiled = match kind {
        InputKind::Workspace => {
            // `load_and_compile` already forwards `compiled.warnings` to `combine_warn_log` (`WS-10`).
            workspace::load_and_compile(path, ws_name, &compile_opts, &combine_warn_log)?
        }
        InputKind::ParametricDatacard => {
            let compiled = workspace::compile_parametric_datacard(
                path,
                &mass_text(o),
                &compile_opts,
                &combine_warn_log,
            )?;
            for w in &compiled.warnings {
                combine_warn_log(&format!("warning: {w}"));
            }
            compiled
        }
        InputKind::Binned | InputKind::BinnedJson(_) => unreachable!(),
    };
    ensure_primary_poi(&mut compiled.model);
    Ok(compiled)
}

/// Dispatch a Combine CLI invocation on a Wave 3 parametric workspace or hybrid datacard.
pub(super) fn run_wave3_combine(o: &Options, method: &str, kind: InputKind) -> Result<(), String> {
    let run: fn(&DiscreteModel, &Options) -> Result<(), String> = match method {
        "FitDiagnostics" => wave3_fit_diagnostics,
        "MultiDimFit" => wave3_multidimfit,
        "Significance" => wave3_significance,
        "AsymptoticLimits" => wave3_asymptotic_limits,
        "GenerateOnly" => wave3_generate_only,
        _ => {
            return Err(format!(
                "-M {method} on parametric/workspace inputs: supported methods are FitDiagnostics, MultiDimFit, Significance, AsymptoticLimits, GenerateOnly"
            ));
        }
    };
    validate_wave3_options(o)?;
    let compiled = compile_wave3_input(o, kind)?;
    let mut dm = DiscreteModel::from_compiled(&compiled)?;
    apply_wave3_combine_options(&mut dm, o)?;
    run(&prepare_wave3_dataset(dm, o)?, o)
}
