//! One parameter's slice: the points along it, and what is wrong with them.

use super::{Anomaly, AnomalyKind, FastScanConfig, ParamSlice, ScanPoint};
use crate::model::Model;
use crate::pyfmt::g;

/// The NLL as a function of one parameter, all others at the reference point.
#[derive(Clone, Copy)]
struct Line<'a> {
    model: &'a Model,
    reference: &'a [f64],
    /// The parameter.
    k: usize,
    /// The range from which derivatives are taken.
    lo: f64,
    hi: f64,
}

impl Line<'_> {
    /// The NLL and its slope.
    fn at(&self, theta: f64) -> (f64, f64) {
        let mut point = self.reference.to_vec();
        point[self.k] = theta;
        let (nll, gradient) = self.model.nll_and_grad(&point);
        (nll, gradient[self.k])
    }

    /// The slope, if it and the NLL are finite.
    fn slope(&self, theta: f64) -> Option<f64> {
        let (nll, slope) = self.at(theta);
        (nll.is_finite() && slope.is_finite()).then_some(slope)
    }

    /// The slope, if `theta` is in the range and the slope and the NLL are finite.
    fn slope_in_range(&self, theta: f64) -> Option<f64> {
        if theta < self.lo || theta > self.hi {
            return None;
        }
        self.slope(theta)
    }

    /// The second derivative at `theta`, where the slope is `slope`: from the slopes at the distance `eps` on both
    /// sides, or on one side if the other has none.
    fn curvature(&self, theta: f64, slope: f64, eps: f64) -> f64 {
        if !slope.is_finite() {
            return f64::NAN;
        }
        let below = self.slope_in_range(theta - eps);
        let above = self.slope_in_range(theta + eps);
        match (below, above) {
            (Some(below), Some(above)) => (above - below) / (2.0 * eps),
            (None, Some(above)) => (above - slope) / eps,
            (Some(below), None) => (slope - below) / eps,
            (None, None) => f64::NAN,
        }
    }

    fn finite_curvature(&self, theta: f64, eps: f64) -> Option<f64> {
        let curvature = self.curvature(theta, self.slope(theta)?, eps);
        curvature.is_finite().then_some(curvature)
    }
}

/// The smallest and the largest finite value; NaN if there is none.
fn finite_range(values: impl Iterator<Item = f64>) -> (f64, f64) {
    let finite = values.filter(|v| v.is_finite());
    finite.fold((f64::NAN, f64::NAN), |(lo, hi), v| (lo.min(v), hi.max(v)))
}

pub(super) fn scan(
    model: &Model,
    reference: &[f64],
    ref_nll: f64,
    k: usize,
    range: (f64, f64),
    config: &FastScanConfig,
) -> ParamSlice {
    let (lo, hi) = range;
    let line = Line {
        model,
        reference,
        k,
        lo,
        hi,
    };
    let last = config.points - 1;
    let step = (hi - lo) / last as f64;
    // (a narrow range has steps so small that the last limit is below the first)
    let eps = ((hi - lo) * 1e-5).clamp(1e-7, 1e-4).min(0.05 * step);

    let point = |i: usize| {
        let theta = if i == last { hi } else { lo + step * i as f64 };
        let (nll, grad) = line.at(theta);
        let is_finite = nll.is_finite() && grad.is_finite();
        ScanPoint {
            theta,
            nll,
            delta_nll: if is_finite && ref_nll.is_finite() {
                nll - ref_nll
            } else {
                f64::NAN
            },
            grad,
            d2nll: if is_finite {
                line.curvature(theta, grad, eps)
            } else {
                f64::NAN
            },
        }
    };
    let points: Vec<ScanPoint> = (0..=last).map(point).collect();

    let x0 = reference[k];
    let (_, slope) = line.at(x0);
    let around_reference = Line {
        lo: lo.min(x0),
        hi: hi.max(x0),
        ..line
    };
    let (min_delta_nll, max_delta_nll) = finite_range(points.iter().map(|p| p.delta_nll));
    let (min_d2nll, max_d2nll) = finite_range(points.iter().map(|p| p.d2nll));

    let is_cliff = |p: &&ScanPoint| !(p.nll.is_finite() && p.grad.is_finite());
    let cliffs: Vec<f64> = (points.iter().filter(is_cliff)).map(|p| p.theta).collect();
    let mut anomalies = Vec::new();
    if let Some(&first) = cliffs.first() {
        anomalies.push(Anomaly {
            kind: AnomalyKind::DomainCliff,
            theta: Some(first),
            severity: cliffs.len() as f64,
            message: format!(
                "{} of {} points non-finite (first at theta = {})",
                cliffs.len(),
                points.len(),
                g(first, 4)
            ),
        });
    }

    let largest_curvature = min_d2nll.abs().max(max_d2nll.abs());
    let (_, largest_slope) = finite_range(points.iter().map(|p| p.grad.abs()));
    let flat = config.flat_curvature_eps;
    if largest_curvature < flat && largest_slope < flat.sqrt().max(1e-6) {
        anomalies.push(Anomaly {
            kind: AnomalyKind::FlatDirection,
            theta: Some(x0),
            severity: largest_curvature,
            message: format!(
                "flat direction: max |d2NLL/dtheta2| = {} (< {})",
                g(largest_curvature, 3),
                g(flat, 3)
            ),
        });
    }

    if min_d2nll < -config.neg_curvature_eps {
        let lowest = points.iter().find(|p| p.d2nll == min_d2nll);
        let theta = lowest.map(|p| p.theta);
        anomalies.push(Anomaly {
            kind: AnomalyKind::NegativeCurvature,
            theta,
            severity: -min_d2nll,
            message: format!(
                "non-convex: min d2NLL/dtheta2 = {} at theta = {}",
                g(min_d2nll, 4),
                g(theta.unwrap_or(f64::NAN), 4)
            ),
        });
    }

    anomalies.extend(kinks(&line, &points, step, config));

    let (asymmetry, distance) = asymmetry(&line, x0, ref_nll, slope);
    if asymmetry > config.asymmetry_threshold {
        anomalies.push(Anomaly {
            kind: AnomalyKind::Asymmetry,
            theta: Some(x0 + distance),
            severity: asymmetry,
            message: format!(
                "asymmetric DeltaNLL around ref {}: peak asymmetry {:.1}% (at +/-{})",
                g(x0, 4),
                100.0 * asymmetry,
                g(distance, 3)
            ),
        });
    }

    ParamSlice {
        name: model.names[k].clone(),
        index: k,
        reference: x0,
        range,
        points,
        min_delta_nll,
        max_delta_nll,
        min_d2nll,
        max_d2nll,
        d2nll_at_ref: around_reference.curvature(x0, slope, eps),
        asymmetry,
        non_finite_count: cliffs.len(),
        anomalies,
    }
}

/// A place where the slope or the curvature of the NLL jumps.
struct Kink {
    theta: f64,
    jump: f64,
    message: String,
}

/// The $C^0$ gradient discontinuities and sharp $C^1$ curvature jumps between the points, each confirmed by bisection.
/// Of those within one and a half steps of each other, only the largest is kept.
fn kinks(
    line: &Line,
    points: &[ScanPoint],
    step: f64,
    config: &FastScanConfig,
) -> impl Iterator<Item = Anomaly> {
    let mut found: Vec<Kink> = Vec::new();
    for pair in points.windows(2) {
        let Some(kink) = kink_between(line, pair[0], pair[1], config) else {
            continue;
        };
        let is_near = |other: &&mut Kink| (other.theta - kink.theta).abs() <= 1.5 * step;
        match found.iter_mut().find(is_near) {
            Some(other) if kink.jump > other.jump => *other = kink,
            Some(_) => {}
            None => found.push(kink),
        }
    }
    found.into_iter().map(|kink| Anomaly {
        kind: AnomalyKind::Kink,
        theta: Some(kink.theta),
        severity: kink.jump,
        message: kink.message,
    })
}

fn kink_between(line: &Line, a: ScanPoint, b: ScanPoint, config: &FastScanConfig) -> Option<Kink> {
    let is_finite = |p: ScanPoint| p.nll.is_finite() && p.grad.is_finite() && p.d2nll.is_finite();
    let width = b.theta - a.theta;
    if !(is_finite(a) && is_finite(b) && width > 0.0) {
        return None;
    }
    let slope_change = b.grad - a.grad;
    let curvature_change = (b.d2nll - a.d2nll).abs();
    let curvature_scale = a.d2nll.abs().max(b.d2nll.abs()).max(1.0);
    let slope_scale = a.grad.abs().max(b.grad.abs()).max(1.0);
    // how far the points are from what a smooth curve would give
    let secant_error = (slope_change / width - 0.5 * (a.d2nll + b.d2nll)).abs();
    let trapezoid_error = ((b.nll - a.nll) - 0.5 * width * (a.grad + b.grad)).abs();

    let slope_may_jump = (secant_error > 0.35 * curvature_scale
        && slope_change.abs() > config.kink_grad_jump_abs)
        || trapezoid_error > 0.1 * width * slope_scale;
    let curvature_may_jump = curvature_change > 0.25 * curvature_scale && curvature_change > 0.05;
    if !slope_may_jump && !curvature_may_jump {
        return None;
    }
    slope_jump(line, a, b, config).or_else(|| {
        if curvature_may_jump {
            curvature_jump(line, a, b)
        } else {
            None
        }
    })
}

/// Halves the interval between two points (theta, value) `times` times, each time keeping the half over which the
/// value changes more. `None` if the value does not exist somewhere on the way.
fn steepest_part(
    mut a: (f64, f64),
    mut b: (f64, f64),
    times: usize,
    value: impl Fn(f64) -> Option<f64>,
) -> Option<[(f64, f64); 2]> {
    for _ in 0..times {
        let theta = 0.5 * (a.0 + b.0);
        let middle = (theta, value(theta)?);
        if (middle.1 - a.1).abs() >= (b.1 - middle.1).abs() {
            b = middle;
        } else {
            a = middle;
        }
    }
    (b.0 > a.0).then_some([a, b])
}

fn slope_jump(line: &Line, a: ScanPoint, b: ScanPoint, config: &FastScanConfig) -> Option<Kink> {
    let slope = |theta: f64| line.slope(theta);
    let [left, right] = steepest_part((a.theta, a.grad), (b.theta, b.grad), 14, slope)?;
    let width = right.0 - left.0;
    // the curvature next to the bracket, on the side away from it
    let probe = (0.5 * width).max(1e-8);
    let curvature_beyond = |(theta, slope): (f64, f64), step: f64, otherwise: f64| {
        let next = line.slope_in_range(theta + step);
        next.map_or(otherwise, |next| (next - slope) / step)
    };
    let before = curvature_beyond(left, -probe, a.d2nll);
    let after = curvature_beyond(right, probe, b.d2nll);

    let jump = (right.1 - left.1).abs();
    let secant = (right.1 - left.1) / width;
    let curvature_scale = before.abs().max(after.abs()).max(1.0);
    let slope_scale = left.1.abs().max(right.1.abs()).max(1.0);
    let (lowest, highest) = (before.min(after), before.max(after));

    // Confirm a C0 gradient discontinuity in either of two regimes:
    // 1. Classic step jump: the slope changes much more than the curvature on either side explains.
    // 2. One-sided floor/cliff kink (e.g. Template 1e-9 crop on n_obs > 0): the bracket secant lies far outside
    //    the curvatures on the two sides (impossible for a smooth C1 function by the Mean Value Theorem).
    let is_step = jump > 10.0 * curvature_scale * width;
    let is_far_below = secant < lowest - 5.0 * lowest.abs().max(1.0)
        && (lowest >= 0.0 || secant < lowest - 0.5 * curvature_scale);
    let is_far_above = secant > highest + 5.0 * highest.abs().max(1.0)
        && (highest <= 0.0 || secant > highest + 0.5 * curvature_scale);
    let is_large =
        jump > config.kink_grad_jump_abs && jump / slope_scale > config.kink_grad_jump_rel;
    let theta = 0.5 * (left.0 + right.0);
    (is_large && (is_step || is_far_below || is_far_above)).then(|| Kink {
        theta,
        jump,
        message: format!(
            "gradient discontinuity (C0 kink) at theta = {}: Delta(dNLL/dtheta) = {}",
            g(theta, 4),
            g(jump, 3)
        ),
    })
}

fn curvature_jump(line: &Line, a: ScanPoint, b: ScanPoint) -> Option<Kink> {
    let eps = ((b.theta - a.theta) * 1e-4).clamp(1e-7, 1e-5);
    let curvature = |theta: f64| line.finite_curvature(theta, eps);
    let [(left, _), (right, _)] =
        steepest_part((a.theta, a.d2nll), (b.theta, b.d2nll), 12, curvature)?;
    let width = right - left;
    if left - 2.0 * width < line.lo || right + 2.0 * width > line.hi {
        return None;
    }
    let curvature = |theta: f64| line.finite_curvature(theta, eps.min(0.25 * width));
    let before = curvature(left - width)?;
    let further_before = curvature(left - 2.0 * width)?;
    let after = curvature(right + width)?;
    let further_after = curvature(right + 2.0 * width)?;

    let jump = (after - before).abs();
    let variation = (before - further_before)
        .abs()
        .max((after - further_after).abs());
    let scale = before.abs().max(after.abs()).max(1.0);
    let theta = 0.5 * (left + right);
    (jump > 0.35 * scale && jump > 0.1 && jump > 10.0 * variation.max(1e-4)).then(|| Kink {
        theta,
        jump,
        message: format!(
            "curvature jump (C1 kink) at theta = {}: d2NLL/dtheta2 {} -> {}",
            g(theta, 4),
            g(before, 3),
            g(after, 3)
        ),
    })
}

/// Symmetric relative asymmetry of linear-detrended $\Delta\mathrm{NLL}$ around the reference value `x0` within the
/// range, and the distance at which it is largest.
///
/// Subtracts the local tangent `slope * d` so an exact quadratic curve evaluated at a non-stationary
/// reference (such as the pre-fit point) has zero asymmetry, measuring genuine odd-order skewness.
fn asymmetry(line: &Line, x0: f64, ref_nll: f64, slope: f64) -> (f64, f64) {
    let mut worst = (0.0, 0.0);
    let furthest = (x0 - line.lo).min(line.hi - x0);
    if !(ref_nll.is_finite() && slope.is_finite() && furthest > 0.0) {
        return worst;
    }
    for fraction in [0.25, 0.5, 0.75, 1.0] {
        let distance = furthest * fraction;
        let (above, _) = line.at(x0 + distance);
        let (below, _) = line.at(x0 - distance);
        if !(above.is_finite() && below.is_finite()) {
            continue;
        }
        let above = (above - ref_nll) - slope * distance;
        let below = (below - ref_nll) + slope * distance;
        if above.abs().max(below.abs()) < 1e-3 {
            continue;
        }
        let asymmetry = (above - below).abs() / (above.abs() + below.abs());
        if asymmetry > worst.0 {
            worst = (asymmetry, distance);
        }
    }
    worst
}
