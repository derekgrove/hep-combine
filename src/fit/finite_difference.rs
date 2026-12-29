//! Hessians by finite differences of the gradient.

use std::sync::OnceLock;

use nalgebra::DMatrix;
use rayon::prelude::*;

/// A thread-safe `(value, gradient)` callback for Hessian finite differences.
pub type ValueGradFn<'a> = dyn Fn(&[f64]) -> (f64, Vec<f64>) + Sync + 'a;

/// The Hessian by finite differences of `(value, gradient)` `fg` at `x` with relative base `step`
/// (the fit uses 1e-5), symmetrised: central differences using a per-parameter scale-relative step
/// `h_k = step * scale_k` that accounts for parameter magnitude, bound span, and proximity to finite
/// bounds, or adaptive / one-sided differences where a step would cross a box bound in `bounds` or a
/// non-finite likelihood domain wall (such as negative expected bin yields when `r < 0`).
pub fn hessian_fg(
    fg: &ValueGradFn<'_>,
    x: &[f64],
    step: f64,
    bounds: Option<&[(f64, f64)]>,
) -> DMatrix<f64> {
    hessian_with_state(|| (), |(), p| fg(p), x, step, bounds)
}

/// The Hessian by finite differences of the gradient `grad` at `x` with `step` (the fit uses 1e-5), symmetrised:
/// central differences, or adaptive / one-sided ones where a step would cross a bound in `bounds` (one (min, max)
/// per variable; `None` for no bounds) or a non-finite gradient region.
pub fn hessian(
    grad: &(dyn Fn(&[f64]) -> Vec<f64> + Sync),
    x: &[f64],
    step: f64,
    bounds: Option<&[(f64, f64)]>,
) -> DMatrix<f64> {
    hessian_fg(&|p| (0.0, grad(p)), x, step, bounds)
}

/// [`hessian_fg`] with a state for `fg` in every thread, made by `init`, so that model-backed callers can reuse
/// their buffers (`PROP-07`).
pub(super) fn hessian_with_state<S>(
    init: impl Fn() -> S + Sync + Send,
    fg: impl Fn(&mut S, &[f64]) -> (f64, Vec<f64>) + Sync,
    x: &[f64],
    step: f64,
    bounds: Option<&[(f64, f64)]>,
) -> DMatrix<f64> {
    let n = x.len();
    let at_x = OnceLock::new();
    // the columns are independent: one gradient pair each
    let columns: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map_init(init, |state, i| {
            let bounds = bounds.map_or((f64::NEG_INFINITY, f64::INFINITY), |b| b[i]);
            let mut line = GradientLine {
                fg: |point: &[f64]| fg(state, point),
                point: x.to_vec(),
                at_x: &at_x,
                x: x[i],
                i,
            };
            line.derivative(step, bounds)
                .unwrap_or_else(|| vec![0.0; n])
        })
        .collect();
    let h = DMatrix::from_iterator(n, n, columns.into_iter().flatten());
    (&h + h.transpose()) * 0.5
}

/// The gradient along coordinate `i` through the point `x`.
struct GradientLine<'a, F> {
    fg: F,
    point: Vec<f64>,
    /// The gradient at `x`, shared by all coordinates.
    at_x: &'a OnceLock<Option<Vec<f64>>>,
    x: f64,
    i: usize,
}

impl<F: FnMut(&[f64]) -> (f64, Vec<f64>)> GradientLine<'_, F> {
    /// The gradient with the coordinate at `value`, if it and the function are finite there.
    fn gradient(&mut self, value: f64) -> Option<Vec<f64>> {
        let is_at_x = value == self.x;
        if let Some(known) = self.at_x.get().filter(|_| is_at_x) {
            return known.clone();
        }
        self.point[self.i] = value;
        let (f, gradient) = (self.fg)(&self.point);
        let is_finite = f.is_finite() && gradient.iter().all(|g| g.is_finite());
        let found = is_finite.then_some(gradient);
        if is_at_x {
            // Not `get_or_init`: a function that runs in parallel itself can take up another coordinate while it waits,
            // which would then wait for this one forever.
            let _ = self.at_x.set(found.clone());
        }
        found
    }

    /// The difference quotient of the gradient between two values.
    fn quotient(&mut self, low: f64, high: f64) -> Option<Vec<f64>> {
        let distance = high - low;
        if distance.is_nan() || distance <= 0.0 {
            return None;
        }
        let (at_high, at_low) = (self.gradient(high)?, self.gradient(low)?);
        let pairs = at_high.iter().zip(&at_low);
        Some(pairs.map(|(high, low)| (high - low) / distance).collect())
    }

    fn central(&mut self, step: f64) -> Option<Vec<f64>> {
        self.quotient(self.x - step, self.x + step)
    }

    fn forward(&mut self, step: f64) -> Option<Vec<f64>> {
        self.quotient(self.x, self.x + step)
    }

    fn backward(&mut self, step: f64) -> Option<Vec<f64>> {
        self.quotient(self.x - step, self.x)
    }

    /// The derivative of the gradient at `x`, with relative step `step`. `None` for a coordinate that cannot move
    /// and where no step leads to a finite gradient.
    fn derivative(&mut self, step: f64, (lo, hi): (f64, f64)) -> Option<Vec<f64>> {
        let x = self.x;
        let is_bounded = lo.is_finite() && hi.is_finite();
        if is_bounded && hi <= lo {
            return None;
        }
        let span = if is_bounded { hi - lo } else { 1.0 };
        let mut step = step * x.abs().max(span.min(1.0));
        // Keep interior probes well clear of finite bounds (e.g. small positive parameters
        // near a pole at 0 on [0, 1]), while letting parameters already sitting on a bound
        // (distance <= 1e-12 * scale) take the clean one-sided branch.
        for distance in [(x - lo).max(0.0), (hi - x).max(0.0)] {
            if distance > 1e-12 * span.min(1.0) {
                step = step.min(0.01 * distance);
            }
        }
        step = step.max(16.0 * f64::EPSILON * x.abs().max(1e-300));

        let can_go_down = x - step >= lo;
        let can_go_up = x + step <= hi;
        if can_go_down && can_go_up {
            return self.central(step).or_else(|| self.near_wall(step));
        }
        self.gradient(x)?;
        let up_first = if can_go_up != can_go_down {
            can_go_up
        } else {
            hi - x >= x - lo
        };
        let mut one_sided = |up: bool| {
            halvings(step, 24).find_map(|h| match up {
                true if x + h <= hi => self.forward(h),
                false if x - h >= lo => self.backward(h),
                _ => None,
            })
        };
        one_sided(up_first).or_else(|| one_sided(!up_first))
    }

    /// The derivative where the function is not finite at a distance `step` on one side or both.
    fn near_wall(&mut self, step: f64) -> Option<Vec<f64>> {
        let x = self.x;
        let is_finite_above = self.gradient(x + step).is_some();
        let is_finite_below = self.gradient(x - step).is_some();
        if is_finite_above == is_finite_below {
            return halvings(0.5 * step, 32).find_map(|h| {
                self.central(h)
                    .or_else(|| self.forward(h))
                    .or_else(|| self.backward(h))
            });
        }
        let towards_wall = if is_finite_above { -1.0 } else { 1.0 };
        let smallest = 16.0 * f64::EPSILON * x.abs().max(1e-15);
        let mut steps = halvings(0.5 * step, 50).take_while(|h| *h >= smallest);
        let between = steps.find_map(|h| {
            self.gradient(x + towards_wall * h)?;
            // Back well away from the domain-wall pole (h <= dist/32) so curvature stays accurate.
            self.central((h * 0.03125).max(smallest))
                .or_else(|| self.central(h))
        });
        between.or_else(|| {
            if is_finite_above {
                self.forward(step)
            } else {
                self.backward(step)
            }
        })
    }
}

/// `n` steps, each half the one before.
fn halvings(first: f64, n: usize) -> impl Iterator<Item = f64> {
    std::iter::successors(Some(first), |h| Some(0.5 * h)).take(n)
}
