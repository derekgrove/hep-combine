//! `MarkovChainMC`: the posterior from Markov chains.

use rayon::prelude::*;

use super::convergence::{mean_and_std, pooled, quantile_ess, split_rhat_and_ess, tail_ess};
use super::posterior::{credible_interval, Peak};
use super::prior::Prior;
use super::sampler::{Chain, Mass, Sampler};
use super::target::Target;
use super::{check_prior, free_nuisances, IntervalKind, McmcOptions, McmcResult, ParamMcmcSummary};
use crate::fit::hessian_fg;
use crate::lbfgs;
use crate::model::Model;
use crate::stats::quantile_sorted;

fn check_options(opts: &McmcOptions) -> Result<(), String> {
    check_prior(opts.cl, opts.r_min, opts.r_max, opts.prior)?;
    if opts.n_chains == 0 {
        return Err("markov_chain_mc: n_chains must be >= 1".into());
    }
    if opts.n_samples < 4 {
        return Err(format!(
            "markov_chain_mc: n_samples must be >= 4, got {}",
            opts.n_samples
        ));
    }
    if opts.hmc_leapfrog_steps == 0 {
        return Err("markov_chain_mc: hmc_leapfrog_steps must be >= 1".into());
    }
    match opts.hmc_step_size {
        Some(size) if !(size > 0.0 && size.is_finite()) => Err(format!(
            "markov_chain_mc: hmc_step_size must be finite and > 0, got {size}"
        )),
        _ => Ok(()),
    }
}

fn summarize_parameter(name: &str, traces: &[Vec<f64>]) -> ParamMcmcSummary {
    let draws = pooled(traces);
    let (mean, std) = mean_and_std(&draws);
    let quantile = |p: f64| quantile_sorted(&draws, p);
    let (split_rhat, ess) = split_rhat_and_ess(traces);
    ParamMcmcSummary {
        name: name.to_string(),
        mean,
        std,
        median: quantile(0.5),
        q025: quantile(0.025),
        q16: quantile(0.16),
        q84: quantile(0.84),
        q975: quantile(0.975),
        split_rhat,
        ess,
        ess_tail: tail_ess(traces),
    }
}

/// The statistical error of the interval's upper end: that of the probability below it, for as many independent draws as
/// the chains are worth there, divided by the density (`TOY-22`).
fn error_of_upper(
    opts: &McmcOptions,
    upper: f64,
    traces: &[Vec<f64>],
    summary: &ParamMcmcSummary,
) -> f64 {
    let draws = pooled(traces);
    let below = match opts.interval {
        IntervalKind::UpperLimit => opts.cl,
        IntervalKind::Central => 0.5 * (1.0 + opts.cl),
        IntervalKind::ShortestHpd => {
            let n_below = draws.partition_point(|&draw| draw <= upper);
            (n_below as f64 / draws.len() as f64).clamp(1e-4, 1.0 - 1e-4)
        }
    };
    let at_quantile = quantile_ess(traces, below);
    let n_independent = if at_quantile > 1.0 {
        at_quantile
    } else if summary.ess_tail > 1.0 {
        summary.ess_tail
    } else {
        summary.ess.max(1.0)
    };
    let error = (below * (1.0 - below) / n_independent).sqrt();
    // the density from the draws within the error, or within enough of them
    let enough = 0.015_f64.min(0.4 * (1.0 - below)).min(0.4 * below);
    let distance = error.max(enough).max(1e-4);
    let (low, high) = ((below - distance).max(0.0), (below + distance).min(1.0));
    let width = quantile_sorted(&draws, high) - quantile_sorted(&draws, low);
    let error_of_upper = error * width / (high - low).max(1e-6);
    if error_of_upper > 0.0 && error_of_upper.is_finite() {
        error_of_upper
    } else {
        summary.std / n_independent.sqrt()
    }
}

/// Parallel multi-chain Markov Chain Monte Carlo (`G4.01` + `REV-STAT-16`) supporting BOTH
/// covariance-tuned [`ProposalKind::MetropolisHastings`](super::ProposalKind::MetropolisHastings) and
/// Hessian-preconditioned [`ProposalKind::PreconditionedHmc`](super::ProposalKind::PreconditionedHmc).
pub fn markov_chain_mc(
    model: &Model,
    opts: &McmcOptions,
    log: &dyn Fn(&str),
) -> Result<McmcResult, String> {
    check_options(opts)?;
    let prior = Prior::new(model, opts.prior, (opts.r_min, opts.r_max));
    let mut parameters = vec![model.primary_poi()];
    parameters.extend(free_nuisances(model));
    let start = Peak::find(model, prior.range).point;
    let target = Target::new(model, &prior, parameters, start);

    // The maximum of the density in the coordinates of the chains, and the curvature there.
    let options = lbfgs::Options {
        max_iterations: 400,
        max_evaluations: 1200,
        gtol: 1e-7,
        ..lbfgs::Options::default()
    };
    let start = target.start();
    let unbounded = vec![(f64::NEG_INFINITY, f64::INFINITY); start.len()];
    let density = |u: &[f64]| target.potential_and_gradient(u, &mut model.new_scratch());
    let maximum = lbfgs::minimize(&mut |u: &[f64]| density(u), &start, &unbounded, &options);
    let mode = if maximum.f.is_finite() {
        maximum.x
    } else {
        start
    };
    let sampler = Sampler {
        target: &target,
        mass: Mass::new(&hessian_fg(&density, &mode, 1e-5, None)),
        mode,
        opts,
    };
    let chains: Vec<Chain> = (0..opts.n_chains)
        .into_par_iter()
        .map(|id| sampler.run(id))
        .collect();

    let traces_of = |i: usize| -> Vec<Vec<f64>> {
        chains.iter().map(|chain| chain.traces[i].clone()).collect()
    };
    let param_summaries: Vec<ParamMcmcSummary> = (0..target.parameters.len())
        .into_par_iter()
        .map(|i| summarize_parameter(&model.names[target.parameters[i]], &traces_of(i)))
        .collect();
    let summaries = param_summaries.iter();
    let max_split_rhat = summaries.clone().map(|parameter| parameter.split_rhat);
    // (a parameter that does not vary has no R-hat, and then there is no largest one)
    let max_split_rhat = max_split_rhat.fold(0.0, |largest: f64, rhat| {
        if largest.is_finite() && rhat.is_finite() {
            largest.max(rhat)
        } else {
            f64::NAN
        }
    });
    let smallest = |ess: f64, other: f64| {
        if other.is_finite() {
            ess.min(other)
        } else {
            ess
        }
    };
    let min_ess = summaries.clone().map(|parameter| parameter.ess);
    let min_ess = min_ess.fold(f64::INFINITY, smallest);
    let min_ess_tail = summaries.map(|parameter| parameter.ess_tail);
    let min_ess_tail = min_ess_tail.fold(f64::INFINITY, smallest);

    let n_chains = opts.n_chains as f64;
    let chain_acceptance_rates: Vec<f64> = chains.iter().map(|c| c.acceptance_rate).collect();
    let acceptance_rate = chain_acceptance_rates.iter().sum::<f64>() / n_chains;
    let adapted_step_size = chains.iter().map(|c| c.step_size).sum::<f64>() / n_chains;
    let n_divergences: usize = chains.iter().map(|c| c.n_divergences).sum();

    let poi = &param_summaries[0];
    let poi_chains = traces_of(0);
    let draws = pooled(&poi_chains);
    let quantile = |q: f64| quantile_sorted(&draws, q);
    let (lower, upper) = credible_interval(opts.interval, opts.cl, opts.r_min, &quantile);
    let has_moved = acceptance_rate > 0.0 && poi.split_rhat.is_finite() && poi.ess > 0.0;
    let limit_err = if has_moved {
        error_of_upper(opts, upper, &poi_chains, poi)
    } else {
        f64::NAN
    };

    let mut warnings = Vec::new();
    if max_split_rhat.is_nan() || max_split_rhat > 1.01 {
        warnings.push(format!(
            "elevated rank-normalized split-Rhat (max = {max_split_rhat:.4} > 1.01); increase burn_in or n_samples"
        ));
    }
    let enough = 100.0 * n_chains;
    if !min_ess.is_finite() || min_ess < enough {
        warnings.push(format!(
            "low bulk ESS (min_ess = {min_ess:.1} < {enough:.0}); increase n_samples"
        ));
    }
    let enough = 50.0 * n_chains;
    if !min_ess_tail.is_finite() || min_ess_tail < enough {
        warnings.push(format!(
            "low tail ESS (min_ess_tail = {min_ess_tail:.1} < {enough:.0}); quantile uncertainty may be noisy"
        ));
    }
    if n_divergences > 0 {
        warnings.push(format!(
            "{n_divergences} divergent HMC transition(s) observed after warmup"
        ));
    }

    log(&format!(
        "MarkovChainMC ({}, {}, {}x{} draws): [{lower:.5}, {upper:.5}] +/- {limit_err:.5} @ {:.1}% CL | split-Rhat = {:.4}, ESS(bulk/tail) = {:.0}/{:.0}, acc = {:.1}%, div = {n_divergences}",
        opts.proposal.as_str(),
        opts.prior.as_str(),
        opts.n_chains,
        opts.n_samples,
        opts.cl * 100.0,
        poi.split_rhat,
        poi.ess,
        poi.ess_tail,
        acceptance_rate * 100.0,
    ));

    Ok(McmcResult {
        poi: poi.name.clone(),
        cl: opts.cl,
        prior: opts.prior,
        interval_kind: opts.interval,
        proposal: opts.proposal,
        lower,
        upper,
        limit_err,
        posterior_mean: poi.mean,
        posterior_median: poi.median,
        posterior_std: poi.std,
        split_rhat: poi.split_rhat,
        max_split_rhat,
        ess: poi.ess,
        min_ess,
        ess_tail: poi.ess_tail,
        min_ess_tail,
        warnings,
        acceptance_rate,
        chain_acceptance_rates,
        n_chains: opts.n_chains,
        n_samples_per_chain: opts.n_samples,
        burn_in: opts.burn_in,
        total_samples: opts.n_chains * opts.n_samples,
        n_divergences,
        adapted_step_size,
        param_summaries,
        poi_chains,
    })
}
