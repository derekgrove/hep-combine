//! Where the NLL has risen by a given amount on the way out from the best fit.

use super::evaluate::{Conditional, Scan};
use crate::error::EngineResult;
use crate::roots::brentq;

/// Doublings of the distance from the best fit, and bisections before a point where the NLL is not finite.
const MAX_STEPS: usize = 48;
/// A search ends at a limit when it is this near.
const AT_LIMIT: f64 = 1e-12;

/// A way out from the best fit.
pub(super) enum Path {
    /// Up (1) or down (-1) one parameter, with all others refitted. Positions are its values.
    Parameter { index: usize, direction: f64 },
    /// A straight line through the scanned parameters, in this direction. Positions are multiples of it.
    Ray(Vec<f64>),
}

/// The end of a search along a [`Path`].
pub(super) struct Crossing {
    /// The position on the path.
    pub at: f64,
    /// Whether the path, or the region with a finite likelihood, ended before the NLL rose enough.
    pub hit_bound: bool,
    pub fit: Conditional,
    /// The deepest fit on the way, if it is below the best one.
    pub deeper: Option<Conditional>,
}

impl Scan<'_> {
    /// Roughly the uncertainty of a parameter: its error, else a part of its range.
    pub fn scale(&self, parameter: usize) -> f64 {
        let name = &self.model.names[parameter];
        let fitted = self.best.names.iter().position(|n| n == name);
        if let Some(error) = fitted.map(|k| self.best.errors[k]) {
            if error.is_finite() && error > 1e-9 {
                return error;
            }
        }
        let (lo, hi) = self.model.bounds[parameter];
        if lo.is_finite() && hi.is_finite() && lo < hi {
            0.1 * (hi - lo)
        } else {
            0.25 * self.best.point[parameter].abs().max(1.0)
        }
    }

    /// The first position on `path` where the NLL is `rise` above its minimum.
    pub fn crossing(&self, path: &Path, rise: f64) -> EngineResult<Crossing> {
        let distance = (2.0 * rise).sqrt().max(0.5);
        let (origin, step, limit) = match path {
            Path::Parameter { index, direction } => {
                let (lo, hi) = self.model.bounds[*index];
                (
                    self.best.point[*index],
                    direction * (self.scale(*index) * distance),
                    if *direction < 0.0 { lo } else { hi },
                )
            }
            Path::Ray(direction) => (0.0, distance, self.length(direction)),
        };
        let mut visited: Vec<(f64, Conditional)> = Vec::new();
        let mut rise_at = |at: f64| -> EngineResult<f64> {
            let known = visited.iter().find(|(other, _)| *other == at);
            let nll = match known {
                Some((_, fit)) => fit.nll,
                None => {
                    let start = nearest(&visited, at)
                        .filter(|(other, _)| (other - at).abs() <= (origin - at).abs());
                    let start = start.map_or(&self.best.point, |(_, fit)| &fit.point);
                    let fit = self.minimum(&self.held_on(path, at), start)?;
                    let nll = fit.nll;
                    visited.push((at, fit));
                    nll
                }
            };
            Ok(nll - self.best.nll - rise)
        };
        let (at, hit_bound) = first_zero(&mut rise_at, origin, step, limit)?;
        rise_at(at)?;

        let deeper = visited
            .iter()
            .map(|(_, fit)| fit)
            .filter(|fit| self.is_deeper(fit))
            .min_by(|a, b| a.nll.total_cmp(&b.nll))
            .cloned();
        let end = visited.iter().position(|(other, _)| *other == at);
        let (_, fit) = visited.swap_remove(end.unwrap_or(visited.len() - 1));
        Ok(Crossing {
            at,
            hit_bound,
            fit: self.with_errors(fit, &self.held_on(path, at))?,
            deeper,
        })
    }

    /// The parameters held at a position of a path.
    fn held_on(&self, path: &Path, at: f64) -> Vec<(String, f64)> {
        match path {
            Path::Parameter { index, .. } => vec![(self.model.names[*index].clone(), at)],
            Path::Ray(direction) => {
                let coordinate = |(&k, slope): (&usize, &f64)| {
                    let (lo, hi) = self.model.bounds[k];
                    (self.best.point[k] + at * slope).clamp(lo, hi)
                };
                let coordinates: Vec<f64> =
                    self.pois.iter().zip(direction).map(coordinate).collect();
                self.at(&coordinates)
            }
        }
    }

    /// How far a ray goes before it leaves the ranges of the scanned parameters.
    fn length(&self, direction: &[f64]) -> f64 {
        let mut length = f64::INFINITY;
        for (&k, &slope) in self.pois.iter().zip(direction) {
            let (lo, hi) = self.model.bounds[k];
            if slope.abs() > 1e-15 {
                let limit = if slope > 0.0 { hi } else { lo };
                length = length.min(((limit - self.best.point[k]) / slope).max(0.0));
            }
        }
        length
    }
}

/// The nearest of the visited positions with a finite NLL.
fn nearest(visited: &[(f64, Conditional)], at: f64) -> Option<&(f64, Conditional)> {
    let distance = |(other, _): &(f64, Conditional)| (other - at).abs();
    visited
        .iter()
        .filter(|(_, fit)| fit.nll.is_finite())
        .min_by(|a, b| distance(a).total_cmp(&distance(b)))
}

/// The first zero of `f`, which is negative at `origin`, in the direction of `step` and not beyond `limit`; or the
/// limit, or the last position with a finite value, and `true`.
fn first_zero(
    f: &mut dyn FnMut(f64) -> EngineResult<f64>,
    origin: f64,
    step: f64,
    limit: f64,
) -> EngineResult<(f64, bool)> {
    let is_at_limit = |at: f64| (limit - at) * step.signum() <= AT_LIMIT;
    if is_at_limit(origin) {
        return Ok((limit, true));
    }
    let mut below = origin;
    let mut probe = origin + step;
    for _ in 0..MAX_STEPS {
        if is_at_limit(probe) {
            probe = limit;
        }
        let value = f(probe)?;
        if !value.is_finite() {
            return match last_finite(f, below, probe)? {
                (below, Some(above)) => Ok((zero_between(f, below, above)?, false)),
                (last, None) => Ok((last, true)),
            };
        }
        if value >= 0.0 {
            return Ok((zero_between(f, below, probe)?, false));
        }
        if probe == limit {
            return Ok((limit, true));
        }
        below = probe;
        probe = origin + 2.0 * (probe - origin);
    }
    Ok((probe, false))
}

/// Bisect between a position where `f` is negative and one where it is not finite: the last negative position, and one
/// where `f` is positive if there is any.
fn last_finite(
    f: &mut dyn FnMut(f64) -> EngineResult<f64>,
    mut below: f64,
    mut beyond: f64,
) -> EngineResult<(f64, Option<f64>)> {
    for _ in 0..MAX_STEPS {
        let middle = 0.5 * (below + beyond);
        let value = f(middle)?;
        if !value.is_finite() {
            beyond = middle;
        } else if value >= 0.0 {
            return Ok((below, Some(middle)));
        } else {
            below = middle;
        }
    }
    Ok((below, None))
}

/// The zero of `f` between two positions; their middle where the root finder fails.
fn zero_between(f: &mut dyn FnMut(f64) -> EngineResult<f64>, a: f64, b: f64) -> EngineResult<f64> {
    let mut error = None;
    let mut value = |at: f64| {
        f(at).unwrap_or_else(|e| {
            error = Some(e);
            f64::NAN
        })
    };
    let zero = brentq(&mut value, a.min(b), a.max(b), 1e-7, 1e-7, 100);
    match error {
        Some(error) => Err(error),
        None => Ok(zero.unwrap_or(0.5 * (a + b))),
    }
}
