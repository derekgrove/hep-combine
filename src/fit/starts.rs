//! Fits from many starting points, to find every minimum of a likelihood.

use super::{fit, FitResult, Rng};
use crate::error::EngineResult;
use crate::model::Model;

/// A distinct minimum found by `find_minima`: the best fit that reached it, and how many starts did.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Minimum {
    /// The fit, among those that reached this minimum, that came first.
    pub result: FitResult,
    /// How many starting points reached it.
    pub starts: usize,
}

/// The starting points `find_minima` uses: the model's initial values, then `starts` points with every
/// non-constant lnN/shape nuisance drawn from N(0, spread) and every non-constant POI perturbed across
/// its allowed range (including sign-flipped starts on signed/multimodal physics models such as `cVcF`,
/// HH `interferenceModel`, or quadratic SMEFT likelihoods).
pub fn random_starts(model: &Model, starts: usize, seed: u64, spread: f64) -> Vec<Vec<f64>> {
    let mut rng = Rng::new(seed);
    let spread = spread.abs().max(1e-6);
    let is_free = |k: &usize| !model.constant.contains(k);
    let mut points = vec![model.initial.clone()];
    for number in 1..=starts {
        let mut point = model.initial.clone();
        for k in (0..model.n_lnn).filter(is_free) {
            let (lo, hi) = model.bounds[k];
            point[k] = rng.normal(0.0, spread).clamp(lo, hi);
        }
        for k in model.pois.iter().copied().filter(is_free) {
            point[k] = random_poi(&mut rng, number, model.initial[k], model.bounds[k], spread);
        }
        points.push(point);
    }
    points
}

/// A value of a POI for starting point `number`: anywhere in its range for the odd ones, near its initial value or
/// (every other time, if it can be negative) near minus that for the even ones.
fn random_poi(
    rng: &mut Rng,
    number: usize,
    initial: f64,
    (lo, hi): (f64, f64),
    spread: f64,
) -> f64 {
    let is_signed = lo < 0.0 && hi > 0.0;
    let is_bounded = lo.is_finite() && hi.is_finite() && hi > lo;
    let value = if number % 2 == 1 && is_bounded {
        let reach = 10.0 * spread.max(1.0);
        let lowest = lo.max(initial.min(0.0) - reach);
        let highest = hi.min(initial.max(0.0) + reach);
        lowest + rng.uniform() * (highest - lowest)
    } else if number % 2 == 1 && is_signed {
        rng.normal(0.0, initial.abs().max(1.0) * spread)
    } else {
        let is_flipped = number % 4 == 2 && is_signed && initial.abs() > 1e-6;
        let centre = if is_flipped { -initial } else { initial };
        centre + rng.normal(0.0, spread)
    };
    value.clamp(lo, hi)
}

/// Whether two fitted minima represent the same local minimum (matching NLL and parameter vector).
fn same_minimum(a: &FitResult, b: &FitResult) -> bool {
    let is_near = |(x, y): (&f64, &f64)| (x - y).abs() < 1e-2 * (1.0 + x.abs().max(y.abs()));
    // (two infinite NLLs are equal, but their difference is not a number)
    (a.nll == b.nll || (a.nll - b.nll).abs() < 1e-3)
        && a.values.len() == b.values.len()
        && a.values.iter().zip(&b.values).all(is_near)
}

/// Fit from the initial point and from `starts` random points (nuisances drawn from N(0, spread) and
/// free POIs perturbed across their allowed range); return the distinct minima found, best first, each
/// with how many starts reached it. More than one means the likelihood is multimodal and a single fit
/// may stop in the wrong one.
pub fn find_minima(
    model: &Model,
    fixed: &[(String, f64)],
    starts: usize,
    seed: u64,
    spread: f64,
    log: &dyn Fn(&str),
) -> EngineResult<Vec<Minimum>> {
    let starts = random_starts(model, starts, seed, spread);
    find_minima_from(model, fixed, &starts, log)
}

/// `find_minima` from given starting points (full parameter vectors).
pub fn find_minima_from(
    model: &Model,
    fixed: &[(String, f64)],
    starts: &[Vec<f64>],
    log: &dyn Fn(&str),
) -> EngineResult<Vec<Minimum>> {
    let mut found: Vec<Minimum> = Vec::new();
    for start in starts {
        let result = fit(model, fixed, Some(start), &crate::quiet)?;
        match found.iter_mut().find(|m| same_minimum(&m.result, &result)) {
            Some(minimum) => {
                minimum.starts += 1;
                if result.nll < minimum.result.nll {
                    minimum.result = result;
                }
            }
            None => found.push(Minimum { result, starts: 1 }),
        }
    }
    found.sort_by(|a, b| a.result.nll.total_cmp(&b.result.nll));
    let best = found.first().map_or(0.0, |m| m.result.nll);
    log(&format!(
        "minima from {} starts: {}",
        starts.len(),
        found.len()
    ));
    for Minimum { result, starts } in &found {
        let status = if result.converged {
            "converged"
        } else {
            &result.message
        };
        log(&format!(
            "  NLL {:+10.4}  reached {starts:3}x  {status}",
            result.nll - best
        ));
    }
    Ok(found)
}
