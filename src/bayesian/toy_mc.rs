//! `BayesianToyMC`: the posterior by an average over random nuisance parameters.

use rayon::prelude::*;

use super::convergence::mean_and_std;
use super::posterior::{summarize, Peak, Precision, Summary};
use super::prior::Prior;
use super::quadrature::ln_sum_exp;
use super::spline::Spline;
use super::{check_prior, free_nuisances, BayesianOptions, BayesianResult};
use crate::fit::Rng;
use crate::model::{sample_within, Model};
use crate::toys::derive_toy_seed;

/// The NLL of the data alone, without the constraints, with the MC statistical parameters of the bins at `shifts`.
fn data_nll(model: &Model, point: &[f64], shifts: &[f64]) -> f64 {
    let coefficients = model.cell_coeffs(point);
    let mc_errors = model.mc_error(&coefficients);
    let yields = model
        .cell_yields_from_coeffs(point, &coefficients)
        .unwrap_or(coefficients);
    let expected = model.sum_by_bin(yields.into_iter());
    let mut nll = 0.0;
    for (bin, expected) in expected.into_iter().enumerate() {
        if model.channel_mask[bin] {
            continue;
        }
        let mu = expected + mc_errors[bin] * shifts[bin];
        let n = model.n_obs[bin];
        if !mu.is_finite() || (n > 0.0 && mu <= 0.0) {
            return f64::INFINITY;
        }
        nll += if n > 0.0 {
            mu - n * mu.ln()
        } else {
            mu.max(0.0)
        };
    }
    nll
}

/// Random nuisance parameters and MC statistical shifts from their priors.
fn draw_nuisances(model: &Model, nuisances: &[usize], rng: &mut Rng) -> (Vec<f64>, Vec<f64>) {
    let mut point = model.initial.clone();
    for &k in nuisances {
        let (lo, hi) = model.bounds[k];
        if let Some(value) = model.sample_prior_param(k, rng) {
            point[k] = value;
        } else if lo.is_finite() && hi.is_finite() && lo < hi {
            point[k] = lo + (hi - lo) * rng.uniform();
        }
    }
    let shift = |bin: usize| match model.bb_frozen[bin] {
        _ if !model.bb[bin] => 0.0,
        Some(frozen) => frozen,
        None => {
            let (lo, hi) = model.bb_effective_bounds(bin);
            sample_within(lo, hi, || rng.normal(model.bb_gobs[bin], 1.0))
        }
    };
    (point, (0..model.bins.len()).map(shift).collect())
}

/// Parallel `rayon` Monte Carlo nuisance marginalization (`G4.01`, CMS Combine `-M BayesianToyMC`
/// with exact log-sum-exp integration and bug-free batch standard error estimation).
pub fn bayesian_toy_mc(
    model: &Model,
    opts: &BayesianOptions,
    log: &dyn Fn(&str),
) -> Result<BayesianResult, String> {
    check_prior(opts.cl, opts.r_min, opts.r_max, opts.prior)?;
    if opts.n_toys == 0 {
        return Err("bayesian_toy_mc: n_toys must be >= 1".into());
    }
    let nuisances = free_nuisances(model);
    let has_prior = |k: usize| {
        let (lo, hi) = model.bounds[k];
        model.is_constrained(k) || model.has_uniform_prior(k) || (lo.is_finite() && hi.is_finite())
    };
    if let Some(&k) = nuisances.iter().find(|&&k| !has_prior(k)) {
        return Err(format!(
            "bayesian_toy_mc: free parameter '{}' has no constraint prior and infinite bounds",
            model.names[k]
        ));
    }

    let prior = Prior::new(model, opts.prior, (opts.r_min, opts.r_max));
    let grid = Peak::find(model, prior.range).grid(&prior, opts.n_grid.max(200));

    // Batches of toys, to see how much the result varies between them; more than asked for if that is one (`EXT-43.13`).
    let n_batches = if opts.n_tries >= 2 {
        opts.n_tries.min(opts.n_toys)
    } else if !nuisances.is_empty() && opts.n_toys >= 20 {
        10
    } else {
        1
    };
    let first_toy = |batch: usize| {
        let (size, rest) = (opts.n_toys / n_batches, opts.n_toys % n_batches);
        batch * size + batch.min(rest)
    };
    // `ln` of the sum of a batch's likelihoods at every point of the grid
    let sum_of_batch = |batch: usize| -> Vec<f64> {
        let toys = first_toy(batch)..first_toy(batch + 1);
        let mut ln_likelihoods = vec![Vec::with_capacity(toys.len()); grid.len()];
        for toy in toys {
            let mut rng = Rng::new(derive_toy_seed(opts.seed, 0x4254_4D43_0000_0001, toy));
            let (mut point, shifts) = draw_nuisances(model, &nuisances, &mut rng);
            for (&r, ln_likelihoods) in grid.iter().zip(&mut ln_likelihoods) {
                point[model.primary_poi()] = r;
                ln_likelihoods.push(-data_nll(model, &point, &shifts));
            }
        }
        let sum = |values: &Vec<f64>| ln_sum_exp(values.iter().copied());
        ln_likelihoods.iter().map(sum).collect()
    };
    let batches: Vec<Vec<f64>> = (0..n_batches).into_par_iter().map(sum_of_batch).collect();

    let summarize_mean = |grid: &[f64], sums: &[f64], n_toys: usize| -> Result<Summary, String> {
        let ln_n = (n_toys as f64).ln();
        let at_grid: Vec<f64> = sums.iter().map(|sum| sum - ln_n).collect();
        let spline = Spline::new(grid.to_vec(), at_grid.clone());
        let precision = Precision {
            tolerance: 1.0,
            max_panels: 1,
        };
        summarize(
            grid,
            &at_grid,
            &|r| spline.value(r),
            &prior,
            precision,
            opts,
        )
    };
    let sum_at = |i: usize| ln_sum_exp(batches.iter().map(|batch| batch[i]));
    let sums: Vec<f64> = (0..grid.len()).map(sum_at).collect();
    let summary = summarize_mean(&grid, &sums, opts.n_toys)?;

    let limit_err = if n_batches >= 2 && !nuisances.is_empty() {
        let upper_of = |batch: usize| {
            let n_toys = first_toy(batch + 1) - first_toy(batch);
            let summary = summarize_mean(&grid, &batches[batch], n_toys).ok()?;
            Some(summary.upper).filter(|upper| upper.is_finite())
        };
        let uppers: Vec<f64> = (0..n_batches)
            .into_par_iter()
            .filter_map(upper_of)
            .collect();
        if uppers.len() >= 2 {
            mean_and_std(&uppers).1 / (uppers.len() as f64).sqrt()
        } else {
            0.0
        }
    } else {
        // Without random numbers, the error is that of the grid: the difference to a grid with half of the points.
        let last = grid.len() - 1;
        let is_kept = |i: &usize| i % 2 == 0 || *i == last;
        let half = |values: &[f64]| -> Vec<f64> {
            (0..=last).filter(is_kept).map(|i| values[i]).collect()
        };
        let coarse = summarize_mean(&half(&grid), &half(&sums), opts.n_toys);
        let difference = coarse.map_or(0.0, |coarse| (summary.upper - coarse.upper).abs());
        if difference.is_finite() {
            difference
        } else {
            0.0
        }
    };

    log(&format!(
        "BayesianToyMC ({}, {}, {} toys): [{:.5}, {:.5}] +/- {:.5} @ {:.1}% CL",
        opts.prior.as_str(),
        opts.interval.as_str(),
        opts.n_toys,
        summary.lower,
        summary.upper,
        limit_err,
        opts.cl * 100.0
    ));
    let result = BayesianResult::new("BayesianToyMC", model, opts, nuisances.len(), grid, summary);
    Ok(BayesianResult {
        limit_err,
        ..result
    })
}
