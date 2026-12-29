//! The profile likelihood in one parameter around a best fit, and where it has risen by a given amount.

use crate::fit::{fit, minimize, FitResult, Metric, MinimizeResult};
use crate::likelihood::should_retry_from_best;
use crate::model::Model;
use crate::roots::brentq;

/// The profile NLL in one parameter, remembering every solution and reusing the global curvature metric.
pub(crate) struct ProfileScan<'a> {
    model: &'a Model,
    k: usize,
    best: &'a FitResult,
    /// Other parameters held at a value in every fit, as in the best fit.
    fixed: &'a [(String, f64)],
    metric: Option<&'a Metric>,
    /// Whether a minimization that does not converge is followed by a full [`fit`].
    refit: bool,
    /// Each value fitted so far, its NLL, and the full parameter vector there.
    solutions: Vec<(f64, f64, Vec<f64>)>,
}

impl<'a> ProfileScan<'a> {
    /// The scan of parameter `k` of the model around `best`.
    pub(crate) fn new(
        model: &'a Model,
        k: usize,
        best: &'a FitResult,
        metric: Option<&'a Metric>,
    ) -> Self {
        ProfileScan {
            model,
            k,
            best,
            fixed: &[],
            metric,
            refit: false,
            solutions: vec![(best.point[k], best.nll, best.point.clone())],
        }
    }

    /// The scan with other parameters held where the best fit had them.
    pub(crate) fn holding(self, fixed: &'a [(String, f64)]) -> Self {
        ProfileScan { fixed, ..self }
    }

    /// The scan with a full [`fit`] where a minimization does not converge.
    pub(crate) fn with_refits(self) -> Self {
        ProfileScan {
            refit: true,
            ..self
        }
    }

    /// The number of values fitted so far, with the best fit's.
    pub(crate) fn n_solutions(&self) -> usize {
        self.solutions.len()
    }

    /// The conditional fit with the parameter held at `value`: warm-started from the nearest
    /// solution so far with cached Hessian preconditioning, and double-checked from the global
    /// best fit only when convergence/continuity heuristics indicate a possible anomaly (`PERF-03`).
    pub(crate) fn at(&mut self, value: f64) -> Result<MinimizeResult, String> {
        if let Some((_, nll, point)) = self.solutions.iter().find(|s| s.0 == value) {
            return Ok(MinimizeResult {
                point: point.clone(),
                nll: *nll,
                evaluations: 0,
                converged: true,
                at_bound: Vec::new(),
                warnings: Vec::new(),
            });
        }
        let mut near = &self.solutions[0];
        for solution in &self.solutions {
            if (solution.0 - value).abs() < (near.0 - value).abs() {
                near = solution;
            }
        }
        let best = self.best;
        let mut fixed = self.fixed.to_vec();
        fixed.push((self.model.names[self.k].clone(), value));
        let mut res = minimize(self.model, &fixed, Some(&near.2), self.metric)?;
        if near.0 != best.point[self.k] {
            let cached: Vec<(f64, f64)> = self.solutions.iter().map(|s| (s.0, s.1)).collect();
            if should_retry_from_best(
                value,
                Some(res.nll),
                res.converged,
                best.point[self.k],
                best.nll,
                &cached,
            ) {
                let retry = minimize(self.model, &fixed, Some(&best.point), self.metric)?;
                res = lower(res, retry);
            }
        }
        if self.refit && !(res.converged && res.nll.is_finite()) {
            let start = if res.nll.is_finite() {
                &res.point
            } else {
                &best.point
            };
            if let Ok(full) = fit(self.model, &fixed, Some(start), &crate::quiet) {
                if full.nll.is_finite() && (!res.nll.is_finite() || full.nll <= res.nll) {
                    res.point = full.point;
                    res.nll = full.nll;
                    res.converged = full.converged;
                }
            }
        }
        if res.nll.is_finite() {
            self.solutions.push((value, res.nll, res.point.clone()));
        }
        Ok(res)
    }

    /// How far the profile NLL at `value` is above the level: its rise from the best fit, minus `level`.
    pub(crate) fn excess(&mut self, value: f64, level: f64) -> Result<f64, String> {
        Ok(self.at(value)?.nll - self.best.nll - level)
    }

    /// The value on one side (`direction` -1 or +1) where NLL - NLL_min = `level`, or the parameter's bound if it is
    /// reached first.
    pub(crate) fn crossing(
        &mut self,
        direction: f64,
        step: f64,
        level: f64,
    ) -> Result<f64, String> {
        self.crossing_or_end(direction, step, level)
            .map(|(value, _)| value)
    }

    /// [`Self::crossing`], and whether the NLL is still below the level there, where the parameter's range or the
    /// region with a finite NLL ends: steps of `step`, quadratic-guided tight bracketing, then Brent's method inside
    /// the bracket.
    pub(crate) fn crossing_or_end(
        &mut self,
        direction: f64,
        step: f64,
        level: f64,
    ) -> Result<(f64, bool), String> {
        let (lo, hi) = self.model.bounds[self.k];
        let x0 = self.best.point[self.k];
        if !self.best.nll.is_finite() {
            return Err(format!(
                "profile likelihood: the NLL of the best fit is {}",
                self.best.nll
            ));
        }
        let (mut inner, mut outer) = (x0, x0 + direction * step);
        for _ in 0..40 {
            outer = outer.max(lo).min(hi);
            let nll = self.at(outer)?.nll;
            let rise = nll - self.best.nll;
            if !nll.is_finite() {
                return self.crossing_before_wall(inner, outer, level);
            }
            if rise - level > 0.0 {
                if inner == x0 {
                    (inner, outer) = self.tighten(inner, outer, rise, level)?;
                }
                let value = self.crossing_between(inner, outer, level)?;
                return Ok((value, false));
            }
            if outer == lo || outer == hi {
                return Ok((outer, true));
            }
            let factor = if rise > 0.05 * level {
                ((level / rise).sqrt() * 1.03).clamp(1.03, 2.0)
            } else {
                2.0
            };
            (inner, outer) = (outer, x0 + factor * (outer - x0));
        }
        Ok((outer, true))
    }

    /// The crossing when the NLL at `wall` is infinite: halves the way from `inside` until the NLL is finite and
    /// above the level. If the NLL stays below it up to the wall, the last finite value and `true`.
    pub(crate) fn crossing_before_wall(
        &mut self,
        mut inside: f64,
        mut wall: f64,
        level: f64,
    ) -> Result<(f64, bool), String> {
        for _ in 0..40 {
            let middle = 0.5 * (inside + wall);
            let excess = self.excess(middle, level)?;
            if !excess.is_finite() {
                wall = middle;
            } else if excess > 0.0 {
                let value = self.crossing_between(inside, middle, level)?;
                return Ok((value, false));
            } else {
                inside = middle;
            }
            if (wall - inside).abs() <= 1e-7 * (1.0 + inside.abs()) {
                break;
            }
        }
        Ok((inside, true))
    }

    /// The bracket from the best fit to `outer`, where the NLL has risen by `rise`, narrowed by one probe just inside
    /// the crossing of a parabola.
    fn tighten(
        &mut self,
        x0: f64,
        outer: f64,
        rise: f64,
        level: f64,
    ) -> Result<(f64, f64), String> {
        let (lo, hi) = self.model.bounds[self.k];
        let fraction = ((level / rise).sqrt() * 0.97).clamp(0.1, 0.99);
        let probe = (x0 + (outer - x0) * fraction).clamp(lo, hi);
        if (probe - x0).abs() <= 1e-9 || (outer - probe).abs() <= 1e-9 {
            return Ok((x0, outer));
        }
        let excess = self.excess(probe, level)?;
        Ok(if !excess.is_finite() {
            (x0, outer)
        } else if excess < 0.0 {
            (probe, outer)
        } else if excess > 0.0 {
            (x0, probe)
        } else {
            (probe, probe)
        })
    }

    /// Brent's method between two values, one on each side of the level. An infinite NLL between them counts as far
    /// above it.
    pub(crate) fn crossing_between(&mut self, a: f64, b: f64, level: f64) -> Result<f64, String> {
        if a == b {
            return Ok(a);
        }
        let mut failure: Option<String> = None;
        let mut excess = |value: f64| match self.excess(value, level) {
            Ok(excess) if excess.is_finite() => excess,
            Ok(_) => 1e30,
            Err(e) => {
                failure.get_or_insert(e);
                f64::NAN
            }
        };
        let root = brentq(&mut excess, a.min(b), a.max(b), 1e-6, 1e-6, 100);
        failure.map_or(root, Err)
    }
}

/// The result of two minimizations with the lower NLL, the first unless the second is better.
pub(crate) fn lower(first: MinimizeResult, second: MinimizeResult) -> MinimizeResult {
    if second.nll.is_finite() && (!first.nll.is_finite() || second.nll < first.nll) {
        second
    } else {
        first
    }
}
