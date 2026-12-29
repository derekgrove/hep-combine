//! `--algo contour2d`: confidence regions of two parameters of interest.
//!
//! A line through a grid of fits (marching squares) gives the contour whatever its shape; exact crossings along rays
//! from the best fit replace it where it is a single closed loop.

use std::f64::consts::TAU;

use rayon::prelude::*;

use super::chi2::{chi2_quantile, level_label, CL_1SIGMA};
use super::contour_lines::{count_nan_grid_cells, extract_contours_from_grid};
use super::crossing::{Crossing, Path};
use super::envelope::lower_envelope;
use super::evaluate::{invalid, Conditional, Findings, Scan};
use super::grid::{axis_values, independent_fits, Lattice};
use super::result::{Contour2DLevel, GridShape};
use crate::error::EngineResult;

type Line = Vec<(f64, f64)>;

pub(super) fn run_contour2d(scan: &Scan, log: &dyn Fn(&str)) -> EngineResult<Findings> {
    let opts = scan.opts;
    let &[x, y] = scan.pois else {
        return Err(invalid(format!(
            "MultiDimFit --algo contour2d requires exactly 2 active POIs, got {} ({:?})",
            scan.pois.len(),
            scan.poi_names
        )));
    };
    let cls = match &opts.contour_cls[..] {
        [] => &[CL_1SIGMA, 0.95],
        given => given,
    };
    let levels: Vec<f64> = cls
        .iter()
        .map(|&cl| chi2_quantile(cl, scan.ndof).map_err(invalid))
        .collect::<EngineResult<_>>()?;

    // the box around the widest contour
    let widest = levels.iter().copied().fold(0.0, f64::max);
    let ends: Vec<Crossing> = [(x, -1.0), (x, 1.0), (y, -1.0), (y, 1.0)]
        .into_par_iter()
        .map(|(index, direction)| {
            scan.crossing(&Path::Parameter { index, direction }, 0.5 * widest)
        })
        .collect::<EngineResult<_>>()?;
    let size = |k: usize, lo: &Crossing, hi: &Crossing| (hi.at - lo.at).abs().max(scan.scale(k));
    let sizes = [size(x, &ends[0], &ends[1]), size(y, &ends[2], &ends[3])];
    let range = |k: usize, size: f64, lo: &Crossing, hi: &Crossing| {
        let (min, max) = scan.model.bounds[k];
        (
            (lo.at - 0.25 * size).max(min),
            (hi.at + 0.25 * size).min(max),
        )
    };
    let range_x = range(x, sizes[0], &ends[0], &ends[1]);
    let range_y = range(y, sizes[1], &ends[2], &ends[3]);
    let mut found = Findings::default();
    for end in ends {
        found.note_deeper(end.deeper);
    }

    let n = opts.contour_grid_points.unwrap_or_else(|| {
        let from_total = (opts.points as f64).sqrt().ceil() as usize;
        from_total.max(21)
    });
    log(&format!(
        "MultiDimFit contour2d: {n}x{n} refined grid over [{:.3}, {:.3}] x [{:.3}, {:.3}]",
        range_x.0, range_x.1, range_y.0, range_y.1
    ));
    let axes = [range_x, range_y].map(|range| axis_values(range, n, true, false));
    let lattice = Lattice::new(axes.to_vec());
    let mut fits = if opts.continuation && scan.frozen.is_none() {
        lower_envelope(scan, &lattice)?
    } else {
        independent_fits(scan, &lattice, 0..lattice.len())?
    };
    if scan.frozen.is_none() {
        retry_failures(scan, &lattice, &mut fits);
    }

    // y is the outer index here
    let mut heights = vec![f64::NAN; lattice.len()];
    for (at, fit) in fits.into_iter().enumerate() {
        if fit.converged {
            let place = lattice.place(at, 1) * n + lattice.place(at, 0);
            heights[place] = 2.0 * (fit.nll - scan.best.nll);
        }
        found.add(scan, lattice.coordinates(at), fit);
    }
    found.contour_nan_cells = count_nan_grid_cells(&heights);
    if found.contour_nan_cells > 0 {
        let warning = format!(
            "contour2d: {} of {} grid cell(s) failed to converge after neighbor retries and were skipped in marching squares",
            found.contour_nan_cells,
            lattice.len()
        );
        log(&format!("WARNING: {warning}"));
        found.warnings.push(warning);
    }

    let n_rays = opts.contour_radial_rays.max(8);
    for (&cl, &level) in cls.iter().zip(&levels) {
        let ends: Vec<Crossing> = (0..n_rays)
            .into_par_iter()
            .map(|i| {
                let angle = TAU * i as f64 / n_rays as f64;
                let [half_x, half_y] = sizes.map(|size| (0.5 * size).max(1e-6));
                let direction = vec![half_x * angle.cos(), half_y * angle.sin()];
                scan.crossing(&Path::Ray(direction), 0.5 * level)
            })
            .collect::<EngineResult<_>>()?;
        let radial_points: Line = ends
            .iter()
            .filter(|end| end.fit.converged && !end.hit_bound && end.at > 1e-12)
            .map(|end| (end.fit.point[x], end.fit.point[y]))
            .collect();
        for end in ends {
            found.note_deeper(end.deeper);
        }
        let lines = extract_contours_from_grid(&axes[0], &axes[1], &heights, level);
        let is_simple = radial_points.len() == n_rays && is_one_loop(&lines, sizes);
        found.contours.push(Contour2DLevel {
            cl,
            level,
            label: level_label(cl),
            loops: if is_simple || (lines.is_empty() && radial_points.len() >= 3) {
                vec![closed(&radial_points)]
            } else {
                lines
            },
            radial_points,
        });
    }
    found.grid = Some(GridShape {
        axes: lattice.into_axes(),
        complete: true,
    });
    Ok(found)
}

/// Repeat fits that failed (`TOY-18`), from the two deepest solutions next to them, also diagonally; and once more, as
/// what that improves can help others.
fn retry_failures(scan: &Scan, lattice: &Lattice, fits: &mut [Conditional]) {
    let along = |at: usize, axis: usize| {
        [lattice.previous(at, axis), Some(at), lattice.next(at, axis)]
            .into_iter()
            .flatten()
    };
    for _ in 0..2 {
        let failed: Vec<usize> = (0..fits.len()).filter(|&at| !fits[at].converged).collect();
        let mut is_better = false;
        for at in failed {
            let mut around: Vec<&Conditional> = along(at, 0)
                .flat_map(|neighbour| along(neighbour, 1))
                .map(|neighbour| &fits[neighbour])
                .filter(|fit| fit.converged)
                .collect();
            around.sort_by(|a, b| a.nll.total_cmp(&b.nll));
            let starts: Vec<Vec<f64>> =
                around.iter().take(2).map(|fit| fit.point.clone()).collect();
            for start in starts {
                if fits[at].converged {
                    break;
                }
                if let Ok(fit) = scan.fit_at(&lattice.coordinates(at), &start) {
                    is_better |= fit.replace(&mut fits[at]);
                }
            }
        }
        if !is_better {
            break;
        }
    }
}

/// Whether the lines are a single closed one.
fn is_one_loop(lines: &[Line], [size_x, size_y]: [f64; 2]) -> bool {
    let [line] = lines else {
        return false;
    };
    let (Some(first), Some(last)) = (line.first(), line.last()) else {
        return false;
    };
    line.len() >= 4 && (first.0 - last.0).hypot(first.1 - last.1) <= 1e-6 * size_x.hypot(size_y)
}

fn closed(points: &[(f64, f64)]) -> Line {
    points.iter().chain(points.first()).copied().collect()
}
