//! The lower envelope of a profile likelihood on a grid (`TOY-11`, `REV-STAT-14`, `REV-14`).
//!
//! Where the likelihood has several minima, fits at neighbouring points can end in different ones. Points that look
//! wrong are fitted again from the solutions of their neighbours, and what that improves is passed on to the points
//! around it, in parallel waves. On a smooth profile nothing looks wrong and no fit is repeated.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use rayon::prelude::*;

use super::evaluate::{Conditional, Scan};
use super::grid::Lattice;
use crate::error::EngineResult;

/// A fit to repeat: the point `at`, from the solution of the point `from`.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Repeat {
    pub at: usize,
    pub from: usize,
}

/// Fit every point from the best fit (the corners also from the initial values) and settle on the lower envelope.
pub(super) fn lower_envelope(scan: &Scan, lattice: &Lattice) -> EngineResult<Vec<Conditional>> {
    let (best, initial) = (&scan.best.point, &scan.model.initial);
    let mut jobs: Vec<(usize, &[f64])> = (0..lattice.len()).map(|at| (at, &best[..])).collect();
    let starts_differ = initial.iter().zip(best).any(|(a, b)| (a - b).abs() > 1e-6);
    if lattice.len() > 1 && starts_differ {
        jobs.extend(lattice.corners().into_iter().map(|at| (at, &initial[..])));
    }
    let mut fits: Vec<Conditional> = jobs
        .par_iter()
        .map(|&(at, start)| scan.fit_at(&lattice.coordinates(at), start))
        .collect::<EngineResult<_>>()?;
    let from_initial = fits.split_off(lattice.len());

    let corners = jobs[lattice.len()..].iter().map(|&(at, _)| at);
    let (_, mut repeats) = take_better(lattice, &mut fits, corners.zip(from_initial));
    repeats.extend(failures(lattice, &fits));
    let axes = 0..lattice.axes().len();
    repeats.extend(kinks(lattice, &fits));
    repeats.extend(jumps(scan, lattice, &fits, axes));
    propagate(scan, lattice, &mut fits, repeats)?;
    Ok(fits)
}

/// Put better fits in their places. The points that became clearly better, and their neighbours to repeat from there.
pub(super) fn take_better(
    lattice: &Lattice,
    fits: &mut [Conditional],
    better: impl IntoIterator<Item = (usize, Conditional)>,
) -> (BTreeSet<usize>, Vec<Repeat>) {
    let improved: BTreeSet<usize> = better
        .into_iter()
        .filter_map(|(at, fit)| fit.replace(&mut fits[at]).then_some(at))
        .collect();
    let around = |&from: &usize| lattice.neighbours(from).map(move |at| Repeat { at, from });
    let repeats = improved.iter().flat_map(around).collect();
    (improved, repeats)
}

/// Points without a good fit, from all their neighbours.
pub(super) fn failures(lattice: &Lattice, fits: &[Conditional]) -> Vec<Repeat> {
    (0..fits.len())
        .filter(|&at| !fits[at].converged)
        .flat_map(|at| lattice.neighbours(at).map(move |from| Repeat { at, from }))
        .collect()
}

/// Points where the NLL is above both its neighbours on an axis, or bends down sharply. A tail that is concave but
/// smooth, as from a log-normal constraint, does not count.
pub(super) fn kinks(lattice: &Lattice, fits: &[Conditional]) -> Vec<Repeat> {
    let mut repeats = Vec::new();
    for (axis, values) in lattice.axes().iter().enumerate() {
        for at in 0..fits.len() {
            let Some((before, after)) = lattice.previous(at, axis).zip(lattice.next(at, axis))
            else {
                continue;
            };
            let place = lattice.place(at, axis);
            let span = values[place + 1] - values[place - 1];
            let all_converged = [before, at, after].iter().all(|&k| fits[k].converged);
            if span.abs() <= 1e-15 || !all_converged {
                continue;
            }
            let [low, nll, high] = [before, at, after].map(|k| fits[k].nll);
            let t = ((values[place] - values[place - 1]) / span).clamp(0.0, 1.0);
            let excess = nll - ((1.0 - t) * low + t * high);
            let is_peak = nll > low + 1e-3 && nll > high + 1e-3;
            let change = (nll - low).abs() + (high - nll).abs();
            if is_peak || (excess > 1e-3 && excess > 0.05 * change) {
                repeats.extend([before, after].map(|from| Repeat { at, from }));
            }
        }
    }
    repeats
}

/// Neighbours along `axes` whose nuisance parameters differ much more than those of most others, both ways.
pub(super) fn jumps(
    scan: &Scan,
    lattice: &Lattice,
    fits: &[Conditional],
    axes: Range<usize>,
) -> Vec<Repeat> {
    let pairs = axes.flat_map(|axis| {
        (0..fits.len()).filter_map(move |a| lattice.next(a, axis).map(|b| (a, b)))
    });
    let distances: Vec<(usize, usize, f64)> = pairs
        .filter(|&(a, b)| fits[a].converged && fits[b].converged)
        .map(|(a, b)| (a, b, scan.nuisance_distance(&fits[a].point, &fits[b].point)))
        .collect();
    let mut sorted: Vec<f64> = distances.iter().map(|&(_, _, d)| d).collect();
    sorted.sort_by(f64::total_cmp);
    let median = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
    let limit = (5.0 * median).max(0.25);
    distances
        .into_iter()
        .filter(|&(_, _, distance)| distance > limit)
        .flat_map(|(a, b, _)| [Repeat { at: a, from: b }, Repeat { at: b, from: a }])
        .collect()
}

/// Repeat fits in waves until nothing improves clearly any more. Returns the points that did.
pub(super) fn propagate(
    scan: &Scan,
    lattice: &Lattice,
    fits: &mut [Conditional],
    repeats: Vec<Repeat>,
) -> EngineResult<BTreeSet<usize>> {
    let mut ever_improved = BTreeSet::new();
    let mut wave = distinct(scan, fits, repeats);
    let max_waves: usize = lattice.axes().iter().map(Vec::len).sum();
    for _ in 0..max_waves {
        if wave.is_empty() {
            break;
        }
        let refits: Vec<Conditional> = wave
            .par_iter()
            .map(|&Repeat { at, from }| scan.fit_at(&lattice.coordinates(at), &fits[from].point))
            .collect::<EngineResult<_>>()?;
        let mut improved: BTreeMap<usize, usize> = BTreeMap::new();
        for (&Repeat { at, from }, fit) in wave.iter().zip(refits) {
            if fit.replace(&mut fits[at]) {
                improved.insert(at, from);
            }
        }
        ever_improved.extend(improved.keys());
        let next = improved.iter().flat_map(|(&from, &origin)| {
            lattice
                .neighbours(from)
                .filter(move |&at| at != origin)
                .map(move |at| Repeat { at, from })
        });
        wave = distinct(scan, fits, next.collect());
    }
    Ok(ever_improved)
}

/// The repeats that can find something new: from fits that converged, elsewhere than the point's own fit, and at most
/// two per point, from different solutions, the deepest first.
fn distinct(scan: &Scan, fits: &[Conditional], mut repeats: Vec<Repeat>) -> Vec<Repeat> {
    let distance = |a: usize, b: usize| scan.nuisance_distance(&fits[a].point, &fits[b].point);
    repeats.retain(|&Repeat { at, from }| {
        fits[from].converged && !(fits[at].converged && distance(at, from) <= 1e-4)
    });
    repeats.sort_by(|a, b| {
        let by_depth = fits[a.from].nll.total_cmp(&fits[b.from].nll);
        a.at.cmp(&b.at).then(by_depth).then(a.from.cmp(&b.from))
    });
    let mut kept: Vec<Repeat> = Vec::with_capacity(repeats.len());
    for repeat in repeats {
        let same_point = kept.iter().rev().take_while(|other| other.at == repeat.at);
        let sources: Vec<usize> = same_point.map(|other| other.from).collect();
        if sources.len() < 2
            && sources
                .iter()
                .all(|&from| distance(from, repeat.from) > 0.05)
        {
            kept.push(repeat);
        }
    }
    kept
}

impl Scan<'_> {
    /// The largest difference between two points in a parameter that is not scanned.
    pub fn nuisance_distance(&self, a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .enumerate()
            .filter(|(k, _)| !self.pois.contains(k))
            .map(|(_, (x, y))| (x - y).abs())
            .fold(0.0, f64::max)
    }
}
