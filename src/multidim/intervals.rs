//! Intervals: of each parameter of interest (`singles`, `mus`), of all of them together (`cross`), and of a nuisance
//! parameter with its impact on them (`impact`).

use rayon::prelude::*;

use super::chi2::{chi2_quantile, DELTA_NLL_95_1D};
use super::crossing::{Crossing, Path};
use super::evaluate::{invalid, Conditional, Findings, Scan};
use super::result::{ImpactEntry, PoiImpact, SinglesInterval};
use super::DEEPER_MIN_TOL;
use crate::error::EngineResult;
use crate::fit::fit_with;

/// Points at which the likelihood is looked at along a parameter, to find other minima.
const SLICE_POINTS: usize = 17;
/// Fits per parameter from possible other minima.
const MAX_OTHER_STARTS: usize = 4;

/// `--algo singles` and `mus`: the 68% (and with `do_95` the 95%) interval of every parameter of interest.
pub(super) fn run_singles(scan: &Scan, log: &dyn Fn(&str)) -> EngineResult<Findings> {
    let rise = scan.opts.effective_delta_nll_68();
    // direction, rise of the NLL, and Combine's quantile
    let mut sides = vec![(-1.0, rise, -0.32), (1.0, rise, 0.32)];
    if scan.opts.do_95 {
        sides.extend([(-1.0, DELTA_NLL_95_1D, -0.05), (1.0, DELTA_NLL_95_1D, 0.05)]);
    }
    let searches: Vec<(Path, f64)> = scan
        .pois
        .iter()
        .flat_map(|&index| {
            let search = move |&(direction, rise, _): &(f64, f64, f64)| {
                (Path::Parameter { index, direction }, rise)
            };
            sides.iter().map(search)
        })
        .collect();
    let ends: Vec<Crossing> = searches
        .par_iter()
        .map(|(path, rise)| scan.crossing(path, *rise))
        .collect::<EngineResult<_>>()?;

    let mut found = Findings::default();
    let best_values = scan.poi_values(&scan.best.point);
    for (i, ends) in ends.chunks(sides.len()).enumerate() {
        for (end, (_, _, quantile)) in ends.iter().zip(&sides) {
            let mut values = best_values.clone();
            values[i] = end.at;
            found.rows.push(scan.row(values, &end.fit, *quantile));
            found.note_deeper(end.deeper.clone());
        }
        let interval = interval(scan, i, best_values[i], ends);
        log(&format!(
            "  {} : {:+.4}  -{:.4}/+{:.4} (68%)",
            interval.name, interval.best, interval.err_lo_68, interval.err_hi_68
        ));
        found.intervals.push(interval);
    }
    Ok(found)
}

/// The interval of parameter of interest `i` from its ends: 68% down and up, and perhaps 95% down and up.
fn interval(scan: &Scan, i: usize, best: f64, ends: &[Crossing]) -> SinglesInterval {
    let (lo, hi) = (&ends[0], &ends[1]);
    let name = &scan.poi_names[i];
    let fitted = scan.best.names.iter().position(|n| n == name);
    SinglesInterval {
        name: name.clone(),
        best,
        lo_68: lo.at,
        hi_68: hi.at,
        err_lo_68: (best - lo.at).max(0.0),
        err_hi_68: (hi.at - best).max(0.0),
        hesse_err: fitted.map_or(f64::NAN, |k| scan.best.errors[k]),
        interval_95: ends.get(2).zip(ends.get(3)).map(|(lo, hi)| (lo.at, hi.at)),
        hit_lo_bound: lo.hit_bound,
        hit_hi_bound: hi.hit_bound,
    }
}

/// `--algo cross`: where the region at confidence level `cl` ends along every parameter of interest, and with
/// `include_diagonal_rays` along the diagonals of every pair of them.
pub(super) fn run_cross(scan: &Scan, log: &dyn Fn(&str)) -> EngineResult<Findings> {
    let (cl, pois) = (scan.opts.cl, scan.pois);
    let level = chi2_quantile(cl, scan.ndof).map_err(invalid)?;
    log(&format!(
        "MultiDimFit cross: {}D, cl={cl:.4}, ndof={}, target 2*dNLL={level:.4}",
        pois.len(),
        scan.ndof
    ));
    let both_ways =
        |&index: &usize| [-1.0, 1.0].map(|direction| Path::Parameter { index, direction });
    let mut paths: Vec<Path> = pois.iter().flat_map(both_ways).collect();
    if scan.opts.include_diagonal_rays {
        for (a, &poi_a) in pois.iter().enumerate() {
            for (b, &poi_b) in pois.iter().enumerate().skip(a + 1) {
                for (sign_a, sign_b) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                    let mut direction = vec![0.0; pois.len()];
                    direction[a] = sign_a * scan.scale(poi_a);
                    direction[b] = sign_b * scan.scale(poi_b);
                    paths.push(Path::Ray(direction));
                }
            }
        }
    }
    let ends: Vec<Crossing> = paths
        .par_iter()
        .map(|path| scan.crossing(path, 0.5 * level))
        .collect::<EngineResult<_>>()?;

    let mut found = Findings::default();
    for end in ends {
        let quantile = if end.hit_bound {
            scan.p_value(&end.fit)
        } else {
            1.0 - cl
        };
        let values = scan.poi_values(&end.fit.point);
        found.rows.push(scan.row(values, &end.fit, quantile));
        found.note_deeper(end.deeper);
    }
    Ok(found)
}

/// `--algo impact`: the 68% interval of a nuisance parameter, and the parameters of interest fitted at its ends.
///
/// The `first_pass` also looks for another minimum along the parameters of interest (`REV-STAT-04`, `EXT-43.11`). If
/// there is a deeper one, that is all it returns: the caller starts again from there.
pub(super) fn run_impact(
    scan: &Scan,
    nuisance: &str,
    first_pass: bool,
    log: &dyn Fn(&str),
) -> EngineResult<Findings> {
    let unknown = || {
        invalid(format!(
            "MultiDimFit --algo impact: unknown parameter '{nuisance}'"
        ))
    };
    let index = scan
        .model
        .names
        .iter()
        .position(|n| n == nuisance)
        .ok_or_else(unknown)?;
    if scan.model.constant.contains(&index) {
        return Err(invalid(format!(
            "MultiDimFit --algo impact: parameter '{nuisance}' is constant/frozen"
        )));
    }
    let opts = scan.opts;
    let mut found = Findings::default();
    if first_pass && !(opts.skip_initial_fit || opts.fast_scan || opts.preserve_initial_reference) {
        for &poi in scan.pois {
            found.note_deeper(other_minimum(scan, poi));
        }
        if found.deeper.is_some() {
            return Ok(found);
        }
    }

    let end = |direction| {
        let path = Path::Parameter { index, direction };
        scan.crossing(&path, opts.effective_delta_nll_68())
    };
    let (lo, hi) = rayon::join(|| end(-1.0), || end(1.0));
    let (lo, hi) = (lo?, hi?);
    let impact = |&poi: &usize| {
        let best = scan.best.point[poi];
        let (at_lo, at_hi) = (lo.fit.point[poi], hi.fit.point[poi]);
        let (shift_lo, shift_hi) = (at_lo - best, at_hi - best);
        PoiImpact {
            poi: scan.model.names[poi].clone(),
            best,
            at_lo,
            at_hi,
            shift_lo,
            shift_hi,
            impact: shift_lo.abs().max(shift_hi.abs()),
        }
    };
    let poi_impacts: Vec<PoiImpact> = scan.pois.iter().map(impact).collect();
    let best = scan.best.point[index];
    let shifts: Vec<String> = poi_impacts
        .iter()
        .map(|p| format!("d{}={:+.4}/{:+.4}", p.poi, p.shift_lo, p.shift_hi))
        .collect();
    log(&format!(
        "  impact of {nuisance} ({best:+.4} [{:+.4}, {:+.4}]): {}",
        lo.at,
        hi.at,
        shifts.join(", ")
    ));
    found.impact = Some(ImpactEntry {
        nuisance: nuisance.to_string(),
        nuisance_fit: [lo.at, best, hi.at],
        poi_impacts,
    });
    for end in [lo, hi] {
        let values = scan.poi_values(&end.fit.point);
        found.rows.push(scan.row(values, &end.fit, 0.32));
        found.note_deeper(end.deeper);
    }
    Ok(found)
}

/// A minimum below the best fit, from fits that start elsewhere along a parameter of interest: where the likelihood
/// (nothing refitted) is lower or has another minimum, and at three points of its range.
fn other_minimum(scan: &Scan, poi: usize) -> Option<Conditional> {
    let (lo, hi) = scan.model.bounds[poi];
    let range = hi - lo;
    if !(range.is_finite() && range > 0.0) {
        return None;
    }
    let at = |value: f64| {
        let mut point = scan.best.point.clone();
        point[poi] = value;
        point
    };
    let value = |i: usize| lo + range * (i as f64 / (SLICE_POINTS - 1) as f64);
    let slice: Vec<f64> = (0..SLICE_POINTS)
        .map(|i| scan.model.nll(&at(value(i))))
        .collect();
    let is_minimum = |i: usize| {
        let neighbours = (i > 0).then(|| (slice[i - 1], slice.get(i + 1)));
        let Some((before, Some(&after))) = neighbours else {
            return false;
        };
        before.is_finite() && after.is_finite() && slice[i] < before && slice[i] < after
    };
    let is_lower = |i: usize| slice[i] < scan.best.nll - DEEPER_MIN_TOL;

    let interesting = (0..SLICE_POINTS)
        .filter(|&i| slice[i].is_finite() && (is_lower(i) || is_minimum(i)))
        .map(|i| (value(i), 0.10));
    let everywhere = [0.2, 0.5, 0.8].map(|fraction| (lo + fraction * range, 0.12));
    let mut starts: Vec<f64> = Vec::new();
    for (value, distance) in interesting.chain(everywhere) {
        let is_new = (value - scan.best.point[poi]).abs() > distance * range
            && starts.iter().all(|s| (s - value).abs() > 0.08 * range);
        if is_new {
            starts.push(value);
        }
    }
    let fits = starts.iter().take(MAX_OTHER_STARTS).filter_map(|&start| {
        let (tolerance, max_newton) = (scan.opts.tolerance, scan.opts.max_newton);
        let fit = fit_with(
            scan.model,
            scan.held,
            Some(&at(start)),
            tolerance,
            max_newton,
            &crate::quiet,
        );
        fit.ok().map(Conditional::from)
    });
    fits.filter(|fit| scan.is_deeper(fit))
        .min_by(|a, b| a.nll.total_cmp(&b.nll))
}
