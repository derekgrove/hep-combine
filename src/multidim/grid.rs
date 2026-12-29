//! `--algo grid`: fits at the points of a regular grid.

use std::ops::Range;

use rayon::prelude::*;

use super::envelope::lower_envelope;
use super::evaluate::{invalid, Conditional, Findings, Scan};
use super::options::MultiDimOptions;
use super::result::{GridShape, TangentScanStats};
use super::tangent::follow_tangents;
use crate::error::EngineResult;

/// All combinations of the values on some axes; the last axis runs fastest, as in Combine.
pub(super) struct Lattice {
    axes: Vec<Vec<f64>>,
    /// Distance between neighbours along each axis.
    strides: Vec<usize>,
}

impl Lattice {
    pub fn new(axes: Vec<Vec<f64>>) -> Self {
        let mut strides = vec![1; axes.len()];
        for axis in (1..axes.len()).rev() {
            strides[axis - 1] = strides[axis] * axes[axis].len();
        }
        Self { axes, strides }
    }

    /// Number of points.
    pub fn len(&self) -> usize {
        self.axes.iter().map(Vec::len).product()
    }

    pub fn axes(&self) -> &[Vec<f64>] {
        &self.axes
    }

    pub fn into_axes(self) -> Vec<Vec<f64>> {
        self.axes
    }

    /// The place of a point on one axis.
    pub fn place(&self, point: usize, axis: usize) -> usize {
        point / self.strides[axis] % self.axes[axis].len()
    }

    pub fn coordinates(&self, point: usize) -> Vec<f64> {
        self.axes
            .iter()
            .enumerate()
            .map(|(axis, values)| values[self.place(point, axis)])
            .collect()
    }

    /// The next point along an axis.
    pub fn next(&self, point: usize, axis: usize) -> Option<usize> {
        let is_last = self.place(point, axis) + 1 == self.axes[axis].len();
        (!is_last).then(|| point + self.strides[axis])
    }

    /// The point before along an axis.
    pub fn previous(&self, point: usize, axis: usize) -> Option<usize> {
        (self.place(point, axis) > 0).then(|| point - self.strides[axis])
    }

    /// The points next to one, along all axes.
    pub fn neighbours(&self, point: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.axes.len())
            .flat_map(move |axis| [self.previous(point, axis), self.next(point, axis)])
            .flatten()
    }

    /// The outermost points: at an end of every axis.
    pub fn corners(&self) -> Vec<usize> {
        let is_corner = |&point: &usize| {
            (0..self.axes.len()).all(|axis| {
                self.previous(point, axis).is_none() || self.next(point, axis).is_none()
            })
        };
        (0..self.len()).filter(is_corner).collect()
    }
}

/// `n` values between `lo` and `hi`: the centres of `n` cells, or with `align_edges` from `lo` to `hi` themselves. With
/// `square_distance` they are denser towards the middle (`--squareDistPoiStep`).
pub(super) fn axis_values(
    (lo, hi): (f64, f64),
    n: usize,
    align_edges: bool,
    square_distance: bool,
) -> Vec<f64> {
    let half = 0.5 * (hi - lo);
    let value = |i: usize| {
        let x = match (align_edges, n) {
            (true, 1) => lo,
            (true, _) if i + 1 == n => hi,
            (true, _) => lo + (hi - lo) * (i as f64 / (n - 1) as f64),
            (false, _) => lo + (hi - lo) * ((i as f64 + 0.5) / n as f64),
        };
        let x = x.min(hi); // (rounding)
        if !square_distance || half <= 0.0 {
            x
        } else if x < lo + half {
            lo + ((x - lo) / half).sqrt() * half
        } else {
            hi - ((hi - x) / half).sqrt() * half
        }
    };
    (0..n).map(value).collect()
}

/// Number of points on each axis: `grid_points`, or the smallest equal numbers that make at least `points` in total.
fn points_per_axis(opts: &MultiDimOptions, dimensions: usize) -> EngineResult<Vec<usize>> {
    let given = &opts.grid_points;
    if given.is_empty() {
        let total = opts.points.max(1);
        let each = match dimensions {
            1 => total,
            _ => (total as f64).powf(1.0 / dimensions as f64).ceil() as usize,
        };
        return Ok(vec![each; dimensions]);
    }
    if given.len() != dimensions {
        return Err(invalid(format!(
            "MultiDimFit --algo grid: grid_points has {} entries but there are {dimensions} active POIs",
            given.len()
        )));
    }
    if given.contains(&0) {
        return Err(invalid(
            "MultiDimFit --algo grid: every grid_points entry must be >= 1",
        ));
    }
    Ok(given.clone())
}

/// How the fits of a grid help each other.
#[derive(Clone, Copy, PartialEq)]
enum Strategy {
    /// Every fit starts where the tangent of the one before leads.
    Tangents,
    /// Fits that look wrong are repeated from their neighbours.
    Envelope,
    Independent,
}

pub(super) fn run_grid(scan: &Scan, log: &dyn Fn(&str)) -> EngineResult<Findings> {
    let opts = scan.opts;
    let ranges = scan.finite_ranges("grid")?;
    let counts = points_per_axis(opts, ranges.len())?;
    let axes = ranges
        .iter()
        .zip(&counts)
        .map(|(&range, &n)| axis_values(range, n, opts.align_edges, opts.square_dist_poi_step))
        .collect();
    let lattice = Lattice::new(axes);
    let total = lattice.len();
    let first = opts.first_point.unwrap_or(0);
    let last = opts
        .last_point
        .map_or(total - 1, |last| last.min(total - 1));
    let complete = first == 0 && last + 1 == total;
    if first > last {
        let mut found = Findings::default();
        found.grid = Some(GridShape {
            axes: lattice.into_axes(),
            complete: false,
        });
        return Ok(found);
    }

    let has_neighbours = ranges.len() == 1 || (ranges.len() == 2 && complete);
    let strategy = if !has_neighbours || scan.frozen.is_some() {
        Strategy::Independent
    } else if opts.tangent_continuation && opts.track_errors.is_empty() {
        Strategy::Tangents
    } else if opts.continuation {
        Strategy::Envelope
    } else {
        Strategy::Independent
    };
    log(&format!(
        "MultiDimFit grid: {}D ({counts:?}), evaluating {} of {total} points{}",
        ranges.len(),
        last - first + 1,
        match strategy {
            Strategy::Tangents => " (predictor-corrector tangent continuation)",
            Strategy::Envelope => " (parallel continuation)",
            Strategy::Independent => "",
        }
    ));

    // a part of a one-dimensional grid is a grid itself
    let part = match &lattice.axes()[..] {
        [axis] => Some(Lattice::new(vec![axis[first..=last].to_vec()])),
        _ => None,
    };
    let part = part.as_ref().unwrap_or(&lattice);
    let mut found = Findings::default();
    let fits = match strategy {
        Strategy::Tangents => {
            let (fits, stats) = follow_tangents(scan, part)?;
            log(&tangent_summary(&stats, ranges.len()));
            found.tangent = Some(stats);
            fits
        }
        Strategy::Envelope => lower_envelope(scan, part)?,
        Strategy::Independent => independent_fits(scan, &lattice, first..last + 1)?,
    };
    for (point, fit) in (first..).zip(fits) {
        found.add(scan, lattice.coordinates(point), fit);
    }
    found.grid = Some(GridShape {
        axes: lattice.into_axes(),
        complete,
    });
    Ok(found)
}

/// Fits at some points of a grid, all from the best fit.
pub(super) fn independent_fits(
    scan: &Scan,
    lattice: &Lattice,
    points: Range<usize>,
) -> EngineResult<Vec<Conditional>> {
    points
        .into_par_iter()
        .map(|point| scan.fit_at(&lattice.coordinates(point), &scan.best.point))
        .collect()
}

fn tangent_summary(stats: &TangentScanStats, dimensions: usize) -> String {
    format!(
        "  {}tangent continuation: {} pts, mean {:.2} evals/pt ({} corrector, {} fallback, {} kink fallbacks, {} Hessian refreshes, {} cold probes, {} envelope replacements)",
        if dimensions == 2 { "2D " } else { "" },
        stats.points_evaluated,
        stats.mean_evals_per_point,
        stats.corrector_evals,
        stats.fallback_evals,
        stats.kink_fallbacks,
        stats.hessian_refreshes,
        stats.cold_probes,
        stats.envelope_replacements
    )
}
