//! Newton steps to the bottom of a minimum.

use nalgebra::{DMatrix, DVector};

use super::problem::FreeNll;
use crate::equilibrated::{selected, Equilibrated};
use crate::krylov::exact_hessian;

/// How well the Newton steps of a fit must do.
#[derive(Clone, Copy)]
pub(super) struct Goal {
    /// The largest estimated distance to the minimum (EDM) of a converged fit.
    pub tolerance: f64,
    pub max_steps: usize,
    /// Whether to go on until the EDM is at the rounding error, with exact Hessians, so that the parameters are as
    /// accurate as those of a long descent by L-BFGS-B, and so that the gradient left on a nonlinear flat manifold
    /// (`k1 * k2 = const`) does not hide that it is flat (`EXT-16`).
    pub polish: bool,
}

/// Where Newton steps ended.
pub(super) struct NewtonEnd {
    pub x: Vec<f64>,
    /// The NLL there.
    pub value: f64,
    pub gradient: Vec<f64>,
    /// The Hessian there by finite differences, if it is known.
    pub hessian: Option<DMatrix<f64>>,
    pub edm: f64,
    pub steps: usize,
}

impl NewtonEnd {
    /// Whether the EDM is below `tolerance`, or below the rounding error of the NLL.
    pub(super) fn is_minimum(&self, tolerance: f64) -> bool {
        self.value.is_finite()
            && (0.0..at_least_rounding(tolerance, self.value)).contains(&self.edm)
    }
}

/// `tolerance`, but no less than the rounding error of an NLL of the size of `value`.
fn at_least_rounding(tolerance: f64, value: f64) -> f64 {
    tolerance.max(4.0 * f64::EPSILON * value.abs().max(1.0))
}

impl FreeNll<'_> {
    /// Newton steps from `x`, along the bounds that hold a parameter, halved while they lead uphill.
    pub(super) fn newton(&mut self, mut x: Vec<f64>, goal: Goal, log: &dyn Fn(&str)) -> NewtonEnd {
        let polished = if goal.polish {
            goal.tolerance.min(1e-14)
        } else {
            goal.tolerance
        };
        let (mut value, mut gradient) = self.value_and_gradient(&x);
        let mut known: Option<DMatrix<f64>> = None;
        let mut is_exact = false;
        let mut edm = f64::INFINITY;
        let mut steps = 0;
        while value.is_finite() && steps < goal.max_steps {
            steps += 1;
            let exact = goal.polish.then(|| self.exact_hessian(&x)).flatten();
            is_exact = exact.is_some();
            let hessian = known.insert(exact.unwrap_or_else(|| self.hessian(&x)));

            let moving = self.moving(&x, &gradient);
            let slope = selected(&gradient, &moving);
            let steepest = slope.amax();
            let block = hessian.select_rows(&moving).select_columns(&moving);
            let solved = newton_step(&block, &slope);
            edm = solved.as_ref().map_or(f64::INFINITY, |(_, edm)| *edm);
            let step = match solved {
                Some((step, _)) if edm.is_finite() && edm >= 0.0 => {
                    if edm < polished && (polished >= goal.tolerance || steepest <= 1e-10) {
                        break;
                    }
                    step
                }
                _ => match self.step_off_saddle(&x, &moving, &block, &slope) {
                    Some(step) => step,
                    None => {
                        log("  Newton: singular Hessian, stopping");
                        break;
                    }
                },
            };

            // Near the minimum the NLL change can fall below floating-point round-off. In that
            // regime, accept a full Newton step if it halves the infinity norm of the gradient.
            let tolerance = at_least_rounding(goal.tolerance, value);
            let is_near = edm < tolerance;
            let steepest_of = |gradient: &[f64]| selected(gradient, &moving).amax();
            let mut scale = 1.0;
            let mut new = self.after_step(&x, &moving, &step, scale);
            let (mut new_value, mut new_gradient) = self.value_and_gradient(&new);
            let halves_gradient = is_near
                && new_value.is_finite()
                && new_value <= value + 2.0 * at_least_rounding(0.0, value)
                && steepest_of(&new_gradient) < 0.5 * steepest;
            if !halves_gradient {
                let smallest = if is_near { 0.25 } else { 1e-12 };
                while (!new_value.is_finite() || new_value > value) && scale > smallest {
                    scale /= 2.0;
                    new = self.after_step(&x, &moving, &step, scale);
                    (new_value, new_gradient) = self.value_and_gradient(&new);
                }
            }
            let is_better = halves_gradient
                || (new_value.is_finite()
                    && (new_value < value || (new_value == value && !is_near)));
            if !is_better || new == x {
                break;
            }
            (x, value, gradient) = (new, new_value, new_gradient);

            // The Hessian of the last point is still good for the EDM: at the rounding error, another one would only
            // confirm it.
            if goal.polish && steepest_of(&gradient) <= 1e-10 {
                let new_edm = self.edm(hessian, &x, &gradient);
                let rounding = 0.25 * f64::EPSILON * value.abs().max(1.0);
                if (0.0..polished.max(rounding).min(tolerance)).contains(&new_edm) {
                    edm = new_edm;
                    known = None;
                    break;
                }
            }
            known = None;
        }
        NewtonEnd {
            x,
            value,
            gradient,
            hessian: known.filter(|_| !is_exact),
            edm,
            steps,
        }
    }

    /// Make sure that the Hessian by finite differences at the end of Newton steps is known, and the EDM from it.
    pub(super) fn finish(&self, end: &mut NewtonEnd) {
        if end.hessian.is_none() && end.value.is_finite() {
            let hessian = self.hessian(&end.x);
            end.edm = self.edm(&hessian, &end.x, &end.gradient);
            end.hessian = Some(hessian);
        }
    }

    /// The exact Hessian at `x`, unless it is not finite or not symmetric.
    fn exact_hessian(&mut self, x: &[f64]) -> Option<DMatrix<f64>> {
        let model = self.model;
        let held: Vec<usize> = (0..model.names.len())
            .filter(|k| self.free.binary_search(k).is_err())
            .collect();
        let exact = exact_hessian(model, self.expand(x), &held);
        let largest = exact.matrix.diagonal().amax().max(1.0);
        let is_good =
            exact.is_finite() && largest.is_finite() && exact.max_asymmetry <= 1e-8 * largest;
        is_good.then_some(exact.matrix)
    }

    /// The estimated distance to the minimum, g^T H^-1 g / 2, over the parameters that no bound holds.
    fn edm(&self, hessian: &DMatrix<f64>, x: &[f64], gradient: &[f64]) -> f64 {
        let moving = self.moving(x, gradient);
        let block = hessian.select_rows(&moving).select_columns(&moving);
        let edm = newton_step(&block, &selected(gradient, &moving)).map(|(_, edm)| edm);
        edm.filter(|edm| edm.is_finite()).unwrap_or(f64::INFINITY)
    }

    /// `x` less `scale` times a step of the parameters `moving`, within the bounds.
    fn after_step(&self, x: &[f64], moving: &[usize], step: &DVector<f64>, scale: f64) -> Vec<f64> {
        let mut new = x.to_vec();
        for (&i, by) in moving.iter().zip(step) {
            new[i] -= scale * by;
        }
        self.clamped(new)
    }

    /// The step downhill (to subtract) where the Hessian `block` is singular or has a negative curvature: that of a
    /// Hessian shifted until it is positive definite, or exactly on a saddle point a small one along the most
    /// negative curvature, to the lower side. `None` in a flat valley.
    fn step_off_saddle(
        &mut self,
        x: &[f64],
        moving: &[usize],
        block: &DMatrix<f64>,
        slope: &DVector<f64>,
    ) -> Option<DVector<f64>> {
        let scale = block.diagonal().map(|curvature| {
            if curvature.is_finite() && curvature != 0.0 {
                1.0 / curvature.abs().sqrt()
            } else {
                1.0
            }
        });
        let equilibrated = DMatrix::from_fn(moving.len(), moving.len(), |r, c| {
            0.5 * (block[(r, c)] + block[(c, r)]) * scale[r] * scale[c]
        });
        if equilibrated.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let eigen = equilibrated.symmetric_eigen();
        let curvatures = &eigen.eigenvalues;
        if curvatures.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let (lowest, smallest) = curvatures.argmin();
        if slope.norm() > 0.0 {
            let shift = (-smallest).max(0.0) + 1e-3 * curvatures.amax().max(1.0);
            let slope = scale.component_mul(slope);
            let mut step = DVector::zeros(moving.len());
            for (direction, curvature) in eigen.eigenvectors.column_iter().zip(curvatures) {
                step += direction * (direction.dot(&slope) / (curvature + shift));
            }
            Some(scale.component_mul(&step))
        } else if smallest < 0.0 {
            let step = scale.component_mul(&eigen.eigenvectors.column(lowest)) * 1e-3;
            let mut value_after = |sign: f64| {
                let there = self.after_step(x, moving, &step, sign);
                self.value_and_gradient(&there).0
            };
            let (forth, back) = (value_after(1.0), value_after(-1.0));
            Some(if back < forth { -step } else { step })
        } else {
            None
        }
    }
}

/// The step H^-1 g and the EDM g^T H^-1 g / 2, which is not positive if the Hessian is not positive definite.
fn newton_step(hessian: &DMatrix<f64>, slope: &DVector<f64>) -> Option<(DVector<f64>, f64)> {
    if slope.is_empty() {
        return Some((DVector::zeros(0), 0.0));
    }
    if hessian.iter().chain(slope).any(|v| !v.is_finite()) {
        return None;
    }
    let all: Vec<usize> = (0..slope.len()).collect();
    let factor = Equilibrated::new(hessian, &all).and_then(|e| e.cholesky(1e-12));
    let step = match factor {
        Some(factor) => factor.solve(slope),
        None => hessian.clone().lu().solve(slope)?,
    };
    let edm = 0.5 * slope.dot(&step);
    Some((step, edm))
}
