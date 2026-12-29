//! `BayesianSimple`: the posterior by numerical integration.

use rayon::prelude::*;

use super::marginal::Marginal;
use super::posterior::{summarize, Peak, Precision};
use super::prior::Prior;
use super::spline::Spline;
use super::{check_prior, free_nuisances, BayesianOptions, BayesianResult};
use crate::model::Model;

/// Exact adaptive Gauss–Kronrod quadrature Bayesian inference for 0–3 free nuisance parameters
/// (`G4.01`, CMS Combine `-M BayesianSimple` parity + Jeffreys prior & exact HPD support).
pub fn bayesian_simple(
    model: &Model,
    opts: &BayesianOptions,
    log: &dyn Fn(&str),
) -> Result<BayesianResult, String> {
    check_prior(opts.cl, opts.r_min, opts.r_max, opts.prior)?;
    if !(opts.tolerance > 0.0 && opts.tolerance.is_finite()) {
        return Err(format!(
            "bayesian_simple: tolerance must be finite and > 0, got {}",
            opts.tolerance
        ));
    }
    let nuisances = free_nuisances(model);
    if nuisances.len() > opts.max_nuis_dim {
        return Err(format!(
            "bayesian_simple: model has {} free nuisances (max_nuis_dim = {}); use bayesian_toy_mc or markov_chain_mc for higher dimensions",
            nuisances.len(),
            opts.max_nuis_dim
        ));
    }

    let prior = Prior::new(model, opts.prior, (opts.r_min, opts.r_max));
    let peak = Peak::find(model, prior.range);
    let grid = peak.grid(&prior, opts.n_grid);
    let marginal = Marginal::new(model, &nuisances, &peak, opts.tolerance);
    let at_grid = grid.par_iter().map(|&r| marginal.ln_likelihood(r));
    let at_grid: Vec<f64> = at_grid.collect();
    // An integral over nuisance parameters at every step takes too long. The spline is of the likelihood alone, which
    // is smooth where a prior can be too steep for the grid.
    let spline = Spline::new(grid.clone(), at_grid.clone());
    let ln_likelihood = |r: f64| {
        if nuisances.is_empty() {
            marginal.ln_likelihood(r)
        } else {
            spline.value(r)
        }
    };
    let precision = Precision {
        tolerance: opts.tolerance.min(1e-8),
        max_panels: 32,
    };
    let summary = summarize(&grid, &at_grid, &ln_likelihood, &prior, precision, opts)?;

    log(&format!(
        "BayesianSimple ({}, {}): [{:.5}, {:.5}] @ {:.1}% CL (mean = {:.5}, std = {:.5})",
        opts.prior.as_str(),
        opts.interval.as_str(),
        summary.lower,
        summary.upper,
        opts.cl * 100.0,
        summary.mean,
        summary.std
    ));
    Ok(BayesianResult::new(
        "BayesianSimple",
        model,
        opts,
        nuisances.len(),
        grid,
        summary,
    ))
}
