//! Grids that follow the profile likelihood along its tangent (`Wave 5 §2`, `REV-14`).
//!
//! From the solution at one point, the derivative of the nuisance parameters with respect to the scanned one,
//! -H_θθ⁻¹ H_θr, predicts the solution at the next. A few Newton steps with the same Hessian correct it. Where the
//! likelihood has a kink, a parameter reaches a bound or the Newton steps are slow, an ordinary fit takes over.
//! Because each fit starts from the one before, a line can stay in a minimum that is no longer the deepest: fits that
//! start elsewhere check that afterwards.

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

use super::envelope::{failures, jumps, kinks, propagate, take_better};
use super::evaluate::{hold, Conditional, Scan};
use super::grid::Lattice;
use super::TangentScanStats;
use crate::error::EngineResult;
use crate::fit::minimize_typed;
use crate::krylov::{exact_hessian, FactoredHessian};
use crate::model::Model;

/// Newton steps before an ordinary fit takes over.
const MAX_NEWTON_STEPS: usize = 4;
/// Steps along the line with the same Hessian.
const MAX_HESSIAN_AGE: usize = 8;
/// A parameter this near to a bound is at it.
const AT_BOUND: f64 = 1e-11;
/// Every how many points of a line a fit starts elsewhere.
const PROBE_DISTANCE: usize = 8;

/// The fits on a one- or two-dimensional grid: on a line from the best fit outwards, or first along the first axis and
/// from there along the second one.
pub(super) fn follow_tangents(
    scan: &Scan,
    lattice: &Lattice,
) -> EngineResult<(Vec<Conditional>, TangentScanStats)> {
    let best = &scan.best.point;
    let [xs, ys] = lattice.axes() else {
        return Line::new(scan, lattice, 0).follow(best);
    };
    let spine = Lattice::new(vec![xs.clone(), vec![best[scan.pois[1]]]]);
    let (anchors, spine_stats) = Line::new(scan, &spine, 0).follow(best)?;
    let rows = xs
        .par_iter()
        .zip(&anchors)
        .map(|(&x, anchor)| {
            let row = Lattice::new(vec![vec![x], ys.clone()]);
            let anchor = if anchor.converged {
                &anchor.point
            } else {
                best
            };
            Line::new(scan, &row, 1).follow(anchor)
        })
        .collect::<EngineResult<Vec<_>>>()?;

    // the first line is not part of the grid
    let mut stats = TangentScanStats {
        points_evaluated: 0,
        predictor_steps: 0,
        corrector_evals: 0,
        fallback_evals: 0,
        kink_fallbacks: 0,
        ..spine_stats
    };
    let mut fits = Vec::with_capacity(lattice.len());
    for (row, row_stats) in rows {
        fits.extend(row);
        stats.merge(&row_stats);
    }
    // a deeper minimum found in one row can go on into the next
    let mut repeats = failures(lattice, &fits);
    repeats.extend(jumps(scan, lattice, &fits, 0..1));
    stats.envelope_replacements += propagate(scan, lattice, &mut fits, repeats)?.len();
    Ok((fits, stats))
}

/// One line of a grid.
struct Line<'a> {
    scan: &'a Scan<'a>,
    lattice: &'a Lattice,
    /// The axis along the line.
    axis: usize,
    /// The parameter that changes along the line.
    poi: usize,
    /// The other scanned parameters.
    held: Vec<(String, f64)>,
    /// For each parameter of the model, whether it is not fitted.
    is_fixed: Vec<bool>,
}

/// A solution on the line, and what the prediction of the next one needs.
#[derive(Clone)]
struct Solution {
    point: Vec<f64>,
    /// The fitted parameters that are not at a bound.
    active: Vec<usize>,
    /// Their Hessian.
    hessian: Option<FactoredHessian>,
    /// Derivative of every parameter with respect to the scanned one.
    tangent: Vec<f64>,
    /// The scanned parameter and the tangent at the solution before, if the way from there was smooth.
    previous: Option<(f64, Vec<f64>)>,
    bins: Vec<BinRegime>,
    /// Solutions since the Hessian was computed.
    age: usize,
}

/// The state of a Barlow-Beeston parameter.
#[derive(Clone, Copy, PartialEq)]
enum BinRegime {
    /// Not fitted.
    Off,
    Free,
    PinnedAtZero,
    AtBound,
}

/// The NLL and its gradient at a point.
struct Evaluated {
    point: Vec<f64>,
    nll: f64,
    gradient: Vec<f64>,
    /// The largest component of the projected gradient.
    slope: f64,
}

/// The solution at a new point of the line.
struct Corrected {
    point: Vec<f64>,
    nll: f64,
    gradient: Vec<f64>,
    /// How many Newton steps it took; none if the way there was not smooth.
    smooth_steps: Option<usize>,
}

impl<'a> Line<'a> {
    fn new(scan: &'a Scan, lattice: &'a Lattice, axis: usize) -> Self {
        let mut held = scan.at(&lattice
            .axes()
            .iter()
            .map(|values| values[0])
            .collect::<Vec<_>>());
        held.remove(axis);
        let names = &scan.model.names;
        let is_held = |name: &String| scan.all_held(&held).iter().any(|(other, _)| other == name);
        let mut is_fixed: Vec<bool> = names.iter().map(is_held).collect();
        is_fixed[scan.pois[axis]] = true;
        for &k in &scan.model.constant {
            is_fixed[k] = true;
        }
        Self {
            scan,
            lattice,
            axis,
            poi: scan.pois[axis],
            held,
            is_fixed,
        }
    }

    /// The fits along the line, from `anchor` outwards.
    fn follow(&self, anchor: &[f64]) -> EngineResult<(Vec<Conditional>, TangentScanStats)> {
        let values = &self.lattice.axes()[self.axis];
        let mut anchor = anchor.to_vec();
        hold(self.scan.model, &mut anchor, &self.held);
        let (_, gradient) = self.scan.model.nll_and_grad(&anchor);
        let mut stats = TangentScanStats::default();
        let from = self.solution(anchor, &gradient, &mut stats);

        let march = |values: &mut dyn Iterator<Item = &f64>| {
            let mut stats = TangentScanStats::default();
            let mut last = from.clone();
            let fits: EngineResult<Vec<Conditional>> = values
                .map(|&value| self.advance(&mut last, value, &mut stats))
                .collect();
            fits.map(|fits| (fits, stats))
        };
        let (below, above) =
            values.split_at(values.partition_point(|&value| value < from.point[self.poi]));
        let (below, above) = rayon::join(
            || march(&mut below.iter().rev()),
            || march(&mut above.iter()),
        );
        let ((mut fits, stats_below), (above, stats_above)) = (below?, above?);
        fits.reverse();
        fits.extend(above);
        stats.merge(&stats_below);
        stats.merge(&stats_above);
        if self.is_fixed.contains(&false) {
            self.check(&mut fits, &mut stats)?;
        }
        stats.envelope_checked = true;
        Ok((fits, stats))
    }

    /// The solution at a point, with its Hessian and tangent.
    fn solution(
        &self,
        point: Vec<f64>,
        gradient: &[f64],
        stats: &mut TangentScanStats,
    ) -> Solution {
        let model = self.scan.model;
        let active = self.active(&point, gradient);
        let mut tangent = vec![0.0; point.len()];
        tangent[self.poi] = 1.0;
        let mut solution = Solution {
            bins: bin_regimes(model, &point),
            point,
            active,
            hessian: None,
            tangent,
            previous: None,
            age: 0,
        };
        if solution.active.is_empty() {
            return solution;
        }
        let is_left_out = |k: &usize| *k != self.poi && !solution.active.contains(k);
        let left_out: Vec<usize> = (0..model.names.len()).filter(is_left_out).collect();
        let full = exact_hessian(model, &solution.point, &left_out);
        stats.hessian_refreshes += 1;
        let rows: Option<Vec<usize>> = solution.active.iter().map(|&k| full.position(k)).collect();
        let Some((rows, column)) = rows.zip(full.position(self.poi)) else {
            return solution;
        };
        let hessian: DMatrix<f64> = full.matrix.select_rows(&rows).select_columns(&rows);
        if full.is_finite() {
            solution.hessian = FactoredHessian::new(&hessian).ok();
            solution.turn(self.poi, |i| full.matrix[(rows[i], column)]);
        }
        solution
    }

    /// The parameters that are fitted and not held at a bound by the gradient.
    fn active(&self, point: &[f64], gradient: &[f64]) -> Vec<usize> {
        (0..point.len())
            .filter(|&k| !self.is_fixed[k] && !self.is_at_bound(point, gradient, k))
            .collect()
    }

    fn is_at_bound(&self, point: &[f64], gradient: &[f64], k: usize) -> bool {
        let (lo, hi) = self.scan.model.bounds[k];
        (point[k] <= lo + AT_BOUND && gradient[k] > 0.0)
            || (point[k] >= hi - AT_BOUND && gradient[k] < 0.0)
    }

    /// Go on to the solution at `value` of the scanned parameter.
    fn advance(
        &self,
        last: &mut Solution,
        value: f64,
        stats: &mut TangentScanStats,
    ) -> EngineResult<Conditional> {
        let model = self.scan.model;
        stats.points_evaluated += 1;
        if !self.is_fixed.contains(&false) {
            stats.corrector_evals += 1;
            last.point[self.poi] = value;
            let nll = model.nll(&last.point);
            return Ok(Conditional {
                nll,
                converged: nll.is_finite(),
                point: last.point.clone(),
                errors: Vec::new(),
            });
        }
        stats.predictor_steps += 1;
        let (predicted, is_clipped) = self.predict(last, value);
        let corrected = if is_clipped {
            Err(last.point.clone())
        } else {
            self.correct(last, &predicted, stats)
        };
        let next = match corrected {
            Ok(next) => next,
            Err(start) => {
                stats.kink_fallbacks += 1;
                let mut held = self.held.clone();
                held.push((model.names[self.poi].clone(), value));
                let fit = self.scan.minimize(&held, &start)?;
                stats.fallback_evals += fit.evaluations;
                let fit = Conditional::from(fit);
                if !fit.converged {
                    return Ok(fit);
                }
                let (_, gradient) = model.nll_and_grad(&fit.point);
                Corrected {
                    point: fit.point,
                    nll: fit.nll,
                    gradient,
                    smooth_steps: None,
                }
            }
        };
        let fit = Conditional {
            nll: next.nll,
            converged: next.nll.is_finite(),
            point: next.point.clone(),
            errors: Vec::new(),
        };

        let is_same_problem = self.active(&next.point, &next.gradient) == last.active
            && bin_regimes(model, &next.point) == last.bins;
        let smooth_steps = next.smooth_steps.filter(|_| is_same_problem);
        let missed_by = last
            .active
            .iter()
            .map(|&k| (next.point[k] - predicted[k]).abs())
            .fold(0.0, f64::max);
        let previous = smooth_steps.map(|_| (last.point[self.poi], last.tangent.clone()));
        if smooth_steps.is_some_and(|steps| steps < 3)
            && missed_by <= 0.05
            && last.age < MAX_HESSIAN_AGE
        {
            last.point = next.point;
            last.age += 1;
            self.turn_with_same_hessian(last, stats);
        } else {
            *last = self.solution(next.point, &next.gradient, stats);
        }
        last.previous = previous;
        Ok(fit)
    }

    /// The tangent at a new point from one product with the Hessian there; its inverse is still the old one.
    fn turn_with_same_hessian(&self, solution: &mut Solution, stats: &mut TangentScanStats) {
        let mut along_poi = vec![0.0; solution.point.len()];
        along_poi[self.poi] = 1.0;
        let (nll, _, product) = self.scan.model.eval_dual(&solution.point, &along_poi);
        stats.tangent_hvps += 1;
        let active = solution.active.clone();
        if nll.is_finite() && active.iter().all(|&k| product[k].is_finite()) {
            solution.turn(self.poi, |i| product[active[i]]);
        }
    }

    /// The solution expected at `value`, and whether a bound cut it off. Of second order if the step before went the
    /// same way and was not much shorter.
    fn predict(&self, last: &Solution, value: f64) -> (Vec<f64>, bool) {
        let from = last.point[self.poi];
        let by = value - from;
        let bend = last.previous.as_ref().and_then(|(before, tangent)| {
            let step = from - before;
            let is_similar =
                step.abs() > 1e-12 && by.signum() == step.signum() && (by / step).abs() <= 2.5;
            is_similar.then(|| (0.5 * by * by / step, tangent))
        });
        let mut point = last.point.clone();
        point[self.poi] = value;
        let mut is_clipped = false;
        for &k in &last.active {
            let mut expected = point[k] + by * last.tangent[k];
            if let Some((factor, tangent)) = bend {
                expected += factor * (last.tangent[k] - tangent[k]);
            }
            let (lo, hi) = self.scan.model.bounds[k];
            point[k] = expected.clamp(lo, hi);
            is_clipped |= (point[k] - expected).abs() > 1e-15;
        }
        (point, is_clipped)
    }

    /// Newton steps from the predicted solution. Where they do not converge soon, the error is a start for a fit.
    fn correct(
        &self,
        last: &Solution,
        predicted: &[f64],
        stats: &mut TangentScanStats,
    ) -> Result<Corrected, Vec<f64>> {
        let model = self.scan.model;
        let hessian = last.hessian.as_ref().filter(|h| h.is_positive_definite);
        let start = hessian.and_then(|h| Some((h, self.evaluate(predicted.to_vec(), stats)?)));
        let Some((hessian, mut now)) = start else {
            return Err(last.point.clone());
        };
        let mut is_smooth = !crosses_kink(model, &last.point, predicted);
        let mut last_slope = f64::INFINITY;
        let mut steps = 0;
        loop {
            // A parameter previously held on a bound now has a gradient pulling it into the interior.
            let is_released = |k: usize| {
                !self.is_fixed[k]
                    && !last.active.contains(&k)
                    && !self.is_at_bound(&now.point, &now.gradient, k)
                    && now.gradient[k].abs() > 1e-8
            };
            if (0..now.point.len()).any(is_released) {
                return Err(now.point);
            }
            let gradient = DVector::from_fn(last.active.len(), |i, _| now.gradient[last.active[i]]);
            let Ok(step) = hessian.solve_vec(&gradient) else {
                return Err(now.point);
            };
            let distance = 0.5 * gradient.dot(&step);
            let is_close = (0.0..=1e-10).contains(&distance)
                && self.scaled_slope(&now, &last.active, hessian.hessian()) <= 1e-5;
            if now.slope <= 1e-9 || is_close {
                return Ok(Corrected {
                    point: now.point,
                    nll: now.nll,
                    gradient: now.gradient,
                    smooth_steps: is_smooth.then_some(steps),
                });
            }
            let is_slow = steps >= 2 && now.slope > 0.65 * last_slope;
            if steps == MAX_NEWTON_STEPS || is_slow || !distance.is_finite() || distance < 0.0 {
                return Err(now.point);
            }
            let moved = |fraction: f64| {
                let mut point = now.point.clone();
                for (&k, by) in last.active.iter().zip(&step) {
                    point[k] -= fraction * by;
                }
                point
            };
            let is_inside = |point: &[f64]| {
                last.active.iter().all(|&k| {
                    let (lo, hi) = model.bounds[k];
                    lo <= point[k] && point[k] <= hi
                })
            };
            if !is_inside(&moved(1.0)) {
                return Err(now.point);
            }
            let is_progress = |next: &Evaluated| {
                next.nll <= now.nll + 1e-12 * now.nll.abs().max(1.0)
                    && (next.nll < now.nll || next.slope < now.slope || next.slope <= 1e-9)
            };
            let next = [1.0, 0.5].into_iter().find_map(|fraction| {
                let next = self.evaluate(moved(fraction), stats);
                next.filter(is_progress)
            });
            let Some(next) = next else {
                return Err(now.point);
            };
            is_smooth &= !crosses_kink(model, &now.point, &next.point);
            last_slope = now.slope;
            now = next;
            steps += 1;
        }
    }

    /// The NLL and its gradient at a point, if they are finite.
    fn evaluate(&self, point: Vec<f64>, stats: &mut TangentScanStats) -> Option<Evaluated> {
        stats.corrector_evals += 1;
        let model = self.scan.model;
        let (nll, gradient) = model.nll_and_grad(&point);
        if !nll.is_finite() || gradient.iter().any(|g| !g.is_finite()) {
            return None;
        }
        let slope = (0..point.len())
            .filter(|&k| !self.is_fixed[k])
            .map(|k| projected_slope(point[k], gradient[k], 1.0, model.bounds[k]))
            .fold(0.0, f64::max);
        Some(Evaluated {
            point,
            nll,
            gradient,
            slope,
        })
    }

    /// The largest component of the projected gradient of the active parameters in units of their uncertainties.
    fn scaled_slope(&self, now: &Evaluated, active: &[usize], hessian: &DMatrix<f64>) -> f64 {
        let slope = |(i, &k): (usize, &usize)| {
            let curvature = hessian[(i, i)];
            let curvature = if curvature.is_finite() && curvature > 1e-30 {
                curvature
            } else {
                1.0
            };
            let bounds = self.scan.model.bounds[k];
            projected_slope(now.point[k], now.gradient[k], curvature, bounds)
        };
        active.iter().enumerate().map(slope).fold(0.0, f64::max)
    }

    /// Look for deeper minima than the line found: with fits that start elsewhere at its ends and at some points
    /// between, and where neighbours do not fit together.
    fn check(&self, fits: &mut [Conditional], stats: &mut TangentScanStats) -> EngineResult<()> {
        let (scan, lattice) = (self.scan, self.lattice);
        let model = scan.model;
        let differ = |a: &[f64], b: &[f64]| scan.nuisance_distance(a, b) > 1e-6;
        let (initial, best) = (&model.initial, &scan.best.point);
        let centred = self.centred();
        let mut starts: Vec<&[f64]> = vec![initial];
        if differ(&centred, initial) && differ(&centred, best) {
            starts.push(&centred);
        }
        let last = fits.len() - 1;
        let between = (PROBE_DISTANCE..last).step_by(PROBE_DISTANCE);
        let ends = [0, last].into_iter().take(fits.len());
        let mut probes: Vec<(usize, &[f64])> = between
            .chain(ends.clone())
            .flat_map(|at| starts.iter().map(move |&start| (at, start)))
            .collect();
        if differ(best, initial) {
            probes.extend(ends.map(|at| (at, &best[..])));
        }
        stats.cold_probes += probes.len();
        let found: Vec<Conditional> = probes
            .par_iter()
            .map(|&(at, start)| {
                let held = scan.all_held(&scan.at(&lattice.coordinates(at)));
                minimize_typed(model, &held, Some(start), None).map(Conditional::from)
            })
            .collect::<EngineResult<_>>()?;

        let found = probes.iter().map(|&(at, _)| at).zip(found);
        let (mut improved, mut repeats) = take_better(lattice, fits, found);
        repeats.extend(failures(lattice, fits));
        repeats.extend(kinks(lattice, fits));
        repeats.extend(jumps(scan, lattice, fits, 0..lattice.axes().len()));
        improved.extend(propagate(scan, lattice, fits, repeats)?);
        stats.envelope_replacements += improved.len();
        Ok(())
    }

    /// The initial values, with every constrained parameter where its constraint wants it.
    fn centred(&self) -> Vec<f64> {
        let model = self.scan.model;
        let mut point = model.initial.clone();
        let gaussian = model.constraints.iter().map(|c| c.index);
        for k in gaussian.chain(model.poisson.iter().copied()) {
            if !model.is_constraint_ignored(k) && !self.is_fixed[k] {
                let (lo, hi) = model.bounds[k];
                point[k] = model.gobs[k].clamp(lo, hi);
            }
        }
        point
    }
}

impl Solution {
    /// Set the tangent from the column of the full Hessian that belongs to the scanned parameter `poi`, given for each
    /// active parameter.
    fn turn(&mut self, poi: usize, column: impl Fn(usize) -> f64) {
        let column = DVector::from_fn(self.active.len(), |i, _| column(i));
        let slopes = self.hessian.as_ref().map(|h| h.solve_vec(&column));
        let Some(Ok(slopes)) = slopes else {
            return;
        };
        self.tangent.fill(0.0);
        self.tangent[poi] = 1.0;
        for (&k, slope) in self.active.iter().zip(&slopes) {
            if slope.is_finite() {
                self.tangent[k] = -slope;
            }
        }
    }
}

/// How far a Newton step with this `curvature` moves a parameter within its bounds, in units of its uncertainty.
fn projected_slope(x: f64, gradient: f64, curvature: f64, (lo, hi): (f64, f64)) -> f64 {
    (((x - gradient / curvature).clamp(lo, hi) - x) * curvature.sqrt()).abs()
}

/// Whether a kink of the likelihood lies between two points: the end of the range where a shape is interpolated, or the
/// middle of an asymmetric constraint.
fn crosses_kink(model: &Model, from: &[f64], to: &[f64]) -> bool {
    let region = |x: f64, limit: f64| match x {
        x if x <= -limit => -1,
        x if x >= limit => 1,
        _ => 0,
    };
    let mut morphs = model.templates.iter().flat_map(|t| &t.morphs);
    let mut constraints = model.constraints.iter();
    morphs.any(|m| {
        let [before, after] = [from, to].map(|point| region(m.scale * point[m.param], m.region));
        m.region > 0.0 && before != after
    }) || constraints.any(|c| {
        let centre = model.gobs[c.index];
        c.is_asymmetric()
            && !model.ignored_constraints.contains(&c.index)
            && (from[c.index] < centre) != (to[c.index] < centre)
    })
}

/// The state of the Barlow-Beeston parameter of every bin; empty without any.
fn bin_regimes(model: &Model, point: &[f64]) -> Vec<BinRegime> {
    if !model.bb.contains(&true) {
        return Vec::new();
    }
    let yields = model.sum_by_bin(model.cell_yields(point).into_iter());
    let errors = model.mc_error(&model.cell_coeffs(point));
    let regime = |bin: usize| {
        if !model.bb[bin] || model.bb_frozen[bin].is_some() || model.channel_mask[bin] {
            return BinRegime::Off;
        }
        let state = model.bb_bin_sensitivity(bin, yields[bin], errors[bin], false);
        if state.pinned_zero {
            BinRegime::PinnedAtZero
        } else if state.active {
            BinRegime::Free
        } else {
            BinRegime::AtBound
        }
    };
    (0..model.bins.len()).map(regime).collect()
}
