//! The best fit of a signal hypothesis, started from that of the background, and the profile along r around it.

use super::background::{Curvature, Nuisances};
use crate::error::{EngineError, EngineResult};
use crate::fit::{fit, hesse_typed, minimize_typed, Metric, MinimizeResult};
use crate::krylov::{hinv_solve, poi_covariance_matrix_free};
use crate::likelihood::{improves, ProfileCache, ProfileFit};
use crate::model::{KinkKind, Model};
use crate::pyfmt::g;

/// The profile along r of the dataset of `model`, and a note if its likelihood has two minima.
///
/// `seed` is a point near the best fit without a signal (or, on an Asimov dataset with a signal, the parameters of that
/// dataset), and `nuisances` the curvature there. `second_start` is one more point to start from.
pub(super) fn fit_signal<'m>(
    model: &'m Model,
    seed: &[f64],
    nuisances: Option<&Nuisances>,
    second_start: Option<&[f64]>,
) -> EngineResult<(ProfileCache<'m, Model>, Option<String>)> {
    let poi = model.primary_poi();
    let (lo, hi) = model.bounds[poi];
    let near_seed = Curvature::new(model, seed, nuisances);
    let metric = near_seed.metric.as_deref();
    let mut search = Search {
        model,
        evaluations: 2,
    };

    let seed_is_allowed = near_seed.nll.is_finite() && (lo..=hi).contains(&seed[poi]);
    // A minimum in the nuisance parameters that r cannot leave downhill is one in all of them. The likelihood can have
    // a deeper one elsewhere (`REV-09`), which only a start without the curvature of this one finds.
    let slope = near_seed.slope;
    let seed_is_minimum = seed_is_allowed
        && (slope == 0.0 || (seed[poi] <= lo && slope > 0.0) || (seed[poi] >= hi && slope < 0.0));
    let mut note = None;
    let found = if seed_is_minimum {
        search.minimize(None, None).map(|mut found| {
            search.polish(&mut found);
            if found.nll.is_finite() && (found.nll - near_seed.nll).abs() > 1e-6 {
                note = Some(format!(
                    "bimodal profile: minima at {} = {} (NLL = {}) and {} (NLL = {})",
                    model.poi,
                    g(seed[poi], 6),
                    g(near_seed.nll, 8),
                    g(found.point[poi], 6),
                    g(found.nll, 8)
                ));
            }
            found
        })
    } else {
        search.minimize(Some(seed), metric)
    };
    let mut best = match found {
        Ok(found) if !seed_is_allowed || improves(found.nll, near_seed.nll, 0.0) => found,
        Err(error) if !seed_is_allowed => return Err(error),
        _ => known_minimum(seed, near_seed.nll),
    };

    // Of a fit on the lower bound: whether there is a deeper minimum about one standard deviation above it.
    let is_on_bound = best.point[poi] <= lo + 1e-6;
    let was_above = seed_is_minimum && model.initial[poi] > lo + 1e-6;
    let above_bound = (is_on_bound && !was_above).then(|| {
        let width = near_seed.width.unwrap_or(1.0).clamp(1e-3, 100.0);
        let mut start = seed.to_vec();
        start[poi] = (lo + width).min(hi);
        start
    });
    if let Some(start) = second_start.or(above_bound.as_deref()) {
        if let Ok(other) = search.minimize(Some(start), metric) {
            if improves(other.nll, best.nll, 1e-7) {
                best = other;
            }
        }
    }
    search.polish(&mut best);
    if !best.nll.is_finite() {
        return Err(EngineError::non_finite(
            "signal_grid",
            "the NLL of the best fit is not finite",
        ));
    }
    best.evaluations = search.evaluations;
    Ok((profile_around(model, best, near_seed), note))
}

/// The profile along r of an Asimov dataset: `model` with what it expects at `truth` (exactly that if `is_exact`).
/// `nuisances` is the curvature of the nuisance parameters without a signal.
pub(super) fn fit_asimov<'m>(
    model: &'m Model,
    truth: &[f64],
    is_exact: bool,
    nuisances: Option<&Nuisances>,
) -> EngineResult<ProfileCache<'m, Model>> {
    if is_exact && is_global_minimum(model, truth) {
        let there = Curvature::new(model, truth, nuisances);
        let best = MinimizeResult {
            evaluations: 3,
            ..known_minimum(truth, there.nll)
        };
        return Ok(profile_around(model, best, there));
    }
    let (profile, _) = fit_signal(model, truth, nuisances, Some(&model.initial))?;
    Ok(profile)
}

fn known_minimum(point: &[f64], nll: f64) -> MinimizeResult {
    MinimizeResult {
        point: point.to_vec(),
        nll,
        evaluations: 0,
        converged: true,
        at_bound: Vec::new(),
        warnings: Vec::new(),
    }
}

fn profile_around(
    model: &Model,
    best: MinimizeResult,
    curvature: Curvature,
) -> ProfileCache<'_, Model> {
    let best = ProfileFit::from_minimum(model, &[], best);
    ProfileCache::from_minimum(model, best, curvature.metric, curvature.width)
}

/// Whether the NLL of a dataset that is what `model` expects at `truth` has its global minimum there. Every term does
/// (Gibbs' inequality), the constraints' too if their observables are at `truth`; so it is enough that the model has
/// only terms of that kind and that `truth` is within the range of the parameters.
fn is_global_minimum(model: &Model, truth: &[f64]) -> bool {
    let has_other_terms = !model.formula_constraints.is_empty()
        || !model.exotic_constraints.is_empty()
        || model.flat_param_prior
        || model.bb_frozen.iter().any(Option::is_some);
    let poi = model.primary_poi();
    let (lo, hi) = model.bounds[poi];
    if has_other_terms || !(lo..=hi).contains(&truth[poi]) {
        return false;
    }
    let mut constrained = model
        .constraints
        .iter()
        .map(|c| c.index)
        .chain(model.poisson.iter().copied());
    if !constrained
        .all(|k| model.is_constraint_ignored(k) || (truth[k] - model.gobs[k]).abs() <= 1e-12)
    {
        return false;
    }
    let (nll, gradient) = model.nll_and_grad(truth);
    nll.is_finite()
        && (0..truth.len()).all(|k| {
            let (value, slope, (lo, hi)) = (truth[k], gradient[k], model.bounds[k]);
            let is_flat = slope.abs() <= 1e-8
                || (slope.is_finite() && value <= lo + 1e-12 && slope >= 0.0)
                || (slope.is_finite() && value >= hi - 1e-12 && slope <= 0.0);
            (lo - 1e-12..=hi + 1e-12).contains(&value)
                && (k == poi || model.constant.contains(&k) || is_flat)
        })
}

/// Minimizations of one NLL, with a count of its evaluations.
struct Search<'m> {
    model: &'m Model,
    evaluations: usize,
}

impl Search<'_> {
    fn minimize(
        &mut self,
        start: Option<&[f64]>,
        metric: Option<&Metric>,
    ) -> EngineResult<MinimizeResult> {
        let found = minimize_typed(self.model, &[], start, metric)?;
        self.evaluations += found.evaluations;
        Ok(found)
    }

    /// Up to three Newton steps, by conjugate gradients, from where L-BFGS-B stopped (at a gradient of about 1e-6),
    /// which give r as exactly as [`fit`] does.
    fn polish(&mut self, best: &mut MinimizeResult) {
        if !best.nll.is_finite() {
            return;
        }
        let model = self.model;
        let poi = model.primary_poi();
        let mut scratch = model.new_scratch();
        for _ in 0..3 {
            let (nll, gradient) = model.nll_and_grad_with_scratch(&best.point, &mut scratch);
            self.evaluations += 1;
            if !nll.is_finite() || gradient.iter().any(|slope| !slope.is_finite()) {
                return;
            }
            best.nll = nll;
            let mut held = model.constant.clone();
            held.extend(held_at_bounds(model, &best.point, &gradient));
            let moving: Vec<usize> = (0..gradient.len()).filter(|k| !held.contains(k)).collect();
            let steepest = |gradient: &[f64]| {
                let slopes = moving.iter().map(|&k| gradient[k].abs());
                slopes.fold(0.0, f64::max)
            };
            let steepness = steepest(&gradient);
            if steepness <= 1e-10 {
                return;
            }

            let mut downhill = vec![0.0; gradient.len()];
            for &k in &moving {
                downhill[k] = -gradient[k];
            }
            let has_products = model.exotic_constraints.is_empty();
            let step = Some((2 * moving.len()).clamp(30, 500))
                .filter(|_| has_products)
                .and_then(|most| hinv_solve(model, &best.point, &held, &downhill, 1e-10, most).ok())
                .filter(|solved| {
                    self.evaluations += solved.iterations + 1;
                    !solved.negative_curvature && solved.solution.iter().all(|v| v.is_finite())
                })
                .map(|solved| solved.solution);
            let Some(step) = step else {
                if !has_products || steepness > 1e-7 {
                    self.refit(best);
                }
                return;
            };
            let edm: f64 = moving.iter().map(|&k| 0.5 * downhill[k] * step[k]).sum();
            let r_is_exact = step[poi].abs() <= 1e-9 * best.point[poi].abs().max(1.0);
            if (0.0..=1e-14).contains(&edm) && r_is_exact {
                return;
            }

            let rounding = 1e-14 * nll.abs().max(1.0);
            let better = [1.0, 0.5, 0.25, 0.125, 0.0625].iter().find_map(|fraction| {
                let mut point = best.point.clone();
                for &k in &moving {
                    let (lo, hi) = model.bounds[k];
                    point[k] = (point[k] + fraction * step[k]).clamp(lo, hi);
                }
                let (value, slopes) = model.nll_and_grad_with_scratch(&point, &mut scratch);
                self.evaluations += 1;
                let is_better =
                    value < nll || (value <= nll + rounding && steepest(&slopes) < steepness);
                is_better.then_some((point, value))
            });
            let Some((point, value)) = better else {
                return;
            };
            (best.point, best.nll) = (point, value);
        }
    }

    /// The damped Newton steps of [`fit`], where the curvature is not positive or has no exact products.
    fn refit(&mut self, best: &mut MinimizeResult) {
        self.evaluations += 2;
        if let Ok(fitted) = fit(self.model, &[], Some(&best.point), &crate::quiet) {
            if improves(fitted.nll, best.nll, -1e-12) {
                (best.point, best.nll) = (fitted.point, fitted.nll);
            }
        }
    }
}

/// The parameters that are on one of their bounds with a slope that holds them there.
fn held_at_bounds(model: &Model, point: &[f64], gradient: &[f64]) -> Vec<usize> {
    let is_held = |&k: &usize| {
        let (value, (lo, hi)) = (point[k], model.bounds[k]);
        let near = 1e-8 * value.abs().max(1.0);
        (value <= lo + near && gradient[k] > 0.0) || (value >= hi - near && gradient[k] < 0.0)
    };
    (0..point.len())
        .filter(|k| !model.constant.contains(k))
        .filter(is_held)
        .collect()
}

/// The uncertainty of r at the best fit of `profile` from the Hessian. Without one, a note if that is because the
/// likelihood does not depend on r, and none if r is held at a bound (`REV-50`).
pub(super) fn poi_error(profile: &ProfileCache<'_, Model>) -> Result<f64, Option<String>> {
    let model = profile.backend();
    let point = &profile.best_fit().point;
    let poi = model.primary_poi();
    let is_valid = |error: &f64| error.is_finite() && *error > 0.0;
    let from_covariance = |model: &Model| {
        let covariance = hesse_typed(model, point, &[]).ok()?;
        let position = covariance
            .names
            .iter()
            .position(|name| *name == model.poi)?;
        let error = covariance.errors.get(position).copied();
        error.filter(|error| covariance.positive_definite && is_valid(error))
    };
    let flat = || {
        Some(format!(
            "singular profiled POI information I_r on '{}' (flat or non-identifiable POI); r_err unavailable",
            model.poi
        ))
    };

    let (_, gradient) = model.nll_and_grad(point);
    let (value, (lo, hi)) = (point[poi], model.bounds[poi]);
    let near = 1e-8 * value.abs().max(1.0);
    if value <= lo + near || value >= hi - near {
        if profile.width().is_some() || gradient[poi].abs() > 1e-6 {
            return Err(None);
        }
        let mut unbounded = model.clone();
        unbounded.bounds[poi] = (f64::NEG_INFINITY, f64::INFINITY);
        return Err(match from_covariance(&unbounded) {
            Some(_) => None,
            None => flat(),
        });
    }

    // (at a kink of the likelihood, exact second derivatives are those of one side of it)
    let mut kinks = model.kink_report(point, 1e-5).into_iter();
    if model.exotic_constraints.is_empty() && kinks.all(|kink| kink.kind == KinkKind::ActiveBound) {
        let mut held = model.constant.clone();
        held.extend(held_at_bounds(model, point, &gradient));
        if let Ok(covariance) = poi_covariance_matrix_free(model, point, &held, &[poi], 1e-10) {
            let error = covariance[(0, 0)].sqrt();
            if is_valid(&error) {
                return Ok(error);
            }
        }
    }
    from_covariance(model).ok_or_else(flat)
}
