//! The global fit before a scan.

use super::evaluate::hold;
use super::options::MultiDimOptions;
use crate::error::EngineResult;
use crate::fit::{fit_with, FitResult};
use crate::model::Model;

/// How often the range of a parameter of interest can grow.
const MAX_EXPANSIONS: usize = 8;

/// The global fit with `held` held: from the initial values, and from zero signal, where there can be another minimum.
/// Afterwards the ranges of parameters of interest that `--autoBoundsPOIs` and `--autoMaxPOIs` name grow until the best
/// fit is not near their ends. With `--skipInitialFit` it is the initial values.
pub(super) fn global_fit(
    model: &mut Model,
    pois: &[usize],
    held: &[(String, f64)],
    opts: &MultiDimOptions,
    warnings: &mut Vec<String>,
    log: &dyn Fn(&str),
) -> EngineResult<FitResult> {
    if opts.skip_initial_fit {
        return Ok(unfitted(model, held));
    }
    let mut best = fit_from(model, held, None, opts)?;
    let has_zero = |&k: &usize| model.bounds[k].0 <= 0.0 && 0.0 <= model.bounds[k].1;
    let starts_at_zero = |&k: &usize| model.initial[k].abs() <= 1e-12;
    if pois.iter().all(has_zero) && !pois.iter().all(starts_at_zero) {
        let zero: Vec<(String, f64)> = pois
            .iter()
            .map(|&k| (model.names[k].clone(), 0.0))
            .collect();
        let mut start = model.initial.clone();
        hold(model, &mut start, &zero);
        if let Ok(other) = fit_from(model, held, Some(&start), opts) {
            if other.nll.is_finite() && (!best.nll.is_finite() || other.nll < best.nll - 1e-7) {
                best = other;
            }
        }
    }
    for _ in 0..MAX_EXPANSIONS {
        let bounds = model.bounds.clone();
        let changes = expand_ranges(model, pois, &best, opts);
        if changes.is_empty() {
            break;
        }
        let next = fit_from(model, held, Some(&best.point), opts)?;
        if !next.nll.is_finite() || next.nll > best.nll + 1e-6 {
            model.bounds = bounds;
            break;
        }
        best = next;
        let message = format!("auto-expanded POI bounds: {}", changes.join(", "));
        log(&message);
        warnings.push(message);
    }
    Ok(best)
}

/// A fit with the settings of the scan.
pub(super) fn fit_from(
    model: &Model,
    held: &[(String, f64)],
    start: Option<&[f64]>,
    opts: &MultiDimOptions,
) -> EngineResult<FitResult> {
    let (tolerance, max_newton) = (opts.tolerance, opts.max_newton);
    fit_with(model, held, start, tolerance, max_newton, &crate::quiet)
}

fn unfitted(model: &Model, held: &[(String, f64)]) -> FitResult {
    let mut point = model.initial.clone();
    hold(model, &mut point, held);
    let nll = model.nll(&point);
    FitResult {
        nll,
        converged: nll.is_finite(),
        message: "skipped initial fit".into(),
        warnings: model.warnings(&point),
        point,
        ..FitResult::empty()
    }
}

/// Move the ends of ranges that are within a tenth of the range of the best fit. Describes what changed.
fn expand_ranges(
    model: &mut Model,
    pois: &[usize],
    best: &FitResult,
    opts: &MultiDimOptions,
) -> Vec<String> {
    let mut changes = Vec::new();
    for &k in pois {
        let name = &model.names[k];
        let is_in = |list: &[String]| list.iter().any(|entry| entry == "*" || entry == name);
        let can_move_lo = is_in(&opts.auto_bounds_pois);
        let can_move_hi = can_move_lo || is_in(&opts.auto_max_pois);
        let value = best.point[k];
        let (lo, hi) = model.bounds[k];
        let range = if lo.is_finite() && hi.is_finite() && lo < hi {
            hi - lo
        } else {
            value.abs().max(1.0)
        };
        let by = 0.5 * range.max(1.0);
        if can_move_hi && hi.is_finite() && hi - value < 0.1 * range {
            model.bounds[k].1 = hi + by;
            changes.push(format!("{name} max {hi} -> {}", hi + by));
        }
        if can_move_lo && lo.is_finite() && value - lo < 0.1 * range {
            model.bounds[k].0 = lo - by;
            changes.push(format!("{name} min {lo} -> {}", lo - by));
        }
    }
    changes
}

/// The model with its Barlow-Beeston parameters frozen at a fit (`--fastScan`).
pub(super) fn with_frozen_bins(model: &Model, best: &FitResult) -> Model {
    let mut frozen = model.clone();
    if model.bb.contains(&true) {
        let (_, fitted) = model.expected(&best.point);
        for (bin, value) in fitted.into_iter().enumerate() {
            if model.bb[bin] {
                frozen.bb_frozen[bin].get_or_insert(value);
            }
        }
    }
    frozen
}
