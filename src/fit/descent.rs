//! Descent by L-BFGS-B to the neighbourhood of a minimum.

use nalgebra::DMatrix;

use super::problem::FreeNll;
use super::stationary::{is_stationary_with_diagonal, is_stationary_with_hessian};
use crate::krylov::hessian_diag;
use crate::lbfgs;
use crate::model::Model;

/// Where L-BFGS-B stopped.
pub(super) struct Descent {
    pub x: Vec<f64>,
    /// The NLL there, less the offset of the descent.
    pub value: f64,
    pub gradient: Vec<f64>,
    pub iterations: usize,
    pub evaluations: usize,
    /// Why it stopped.
    pub message: String,
    /// Whether `x` is a minimum, judged by more than the criteria of L-BFGS-B, which depend on the parameters' units.
    pub is_stationary: bool,
}

impl FreeNll<'_> {
    /// L-BFGS-B from `x0`, in variables of comparable size. If it does not end on a minimum although some parameter
    /// turned out to have a very different scale, once more from there with the scales that the curvature gives
    /// (`REV-19`). `offset` is subtracted from the NLL, to make the relative tolerance of `options` one on the
    /// difference.
    pub(super) fn descend(&mut self, x0: &[f64], options: &lbfgs::Options, offset: f64) -> Descent {
        let scales = natural_scales(self.model, self.free, x0, &self.bounds);
        let (first, curvature) = self.descend_scaled(x0, &scales, options, offset);
        if first.is_stationary || !first.value.is_finite() {
            return first;
        }
        let from_curvature = |(&k, &scale): (&usize, &f64)| {
            let curvature = curvature[k];
            if curvature.is_finite() && curvature > 0.0 {
                unless_near_one(1.0 / curvature.sqrt())
            } else {
                scale
            }
        };
        let better: Vec<f64> = self.free.iter().zip(&scales).map(from_curvature).collect();
        let is_far = |(a, b): (&f64, &f64)| (a / b).max(b / a) > 10.0;
        if !better.iter().zip(&scales).any(is_far) {
            return first;
        }
        let (second, _) = self.descend_scaled(&first.x, &better, options, offset);
        Descent {
            evaluations: first.evaluations + second.evaluations,
            ..if second.value <= first.value {
                second
            } else {
                first
            }
        }
    }

    /// L-BFGS-B in the variables x / `scales`; also the diagonal of the Hessian where it stopped, for all parameters
    /// of the model (empty if the NLL is not finite there).
    fn descend_scaled(
        &mut self,
        x0: &[f64],
        scales: &[f64],
        options: &lbfgs::Options,
        offset: f64,
    ) -> (Descent, Vec<f64>) {
        let physical =
            |nll: &Self, u: &[f64]| nll.clamped(u.iter().zip(scales).map(|(u, s)| u * s));
        let start: Vec<f64> = self.clamped(x0.iter().copied());
        let start: Vec<f64> = start.iter().zip(scales).map(|(x, s)| x / s).collect();
        let bounds: Vec<(f64, f64)> = (self.bounds.iter().zip(scales))
            .map(|((lo, hi), s)| (lo / s, hi / s))
            .collect();
        let mut objective = |u: &[f64]| {
            let (value, mut gradient) = self.value_and_gradient(&physical(self, u));
            for (slope, scale) in gradient.iter_mut().zip(scales) {
                *slope *= scale;
            }
            (value - offset, gradient)
        };
        let end = lbfgs::minimize(&mut objective, &start, &bounds, options);

        let x = physical(self, &end.x);
        let gradient = if scales.iter().all(|s| *s == 1.0) {
            end.gradient
        } else {
            self.value_and_gradient(&x).1
        };
        let curvature = if end.f.is_finite() {
            hessian_diag(self.model, self.expand(&x))
        } else {
            Vec::new()
        };
        let is_stationary = end.f.is_finite()
            && end.message.starts_with("CONVERGENCE")
            && is_stationary_with_diagonal(
                self.model,
                self.free,
                &curvature,
                &x,
                &gradient,
                &self.bounds,
                end.f + offset,
            );
        let descent = Descent {
            x,
            value: end.f,
            gradient,
            iterations: end.iterations,
            evaluations: end.evaluations,
            message: end.message,
            is_stationary,
        };
        (descent, curvature)
    }

    /// L-BFGS-B from `x0` with the Hessian of a point nearby, in few evaluations.
    pub(super) fn descend_with_hessian(&mut self, x0: &[f64], hessian: &DMatrix<f64>) -> Descent {
        let options = lbfgs::Options {
            max_evaluations: 120,
            ..lbfgs::Options::default()
        };
        let bounds = self.bounds.clone();
        let mut objective = |x: &[f64]| self.value_and_gradient(x);
        let end = lbfgs::minimize_preconditioned(&mut objective, x0, &bounds, &options, hessian);
        Descent {
            is_stationary: end.message.starts_with("CONVERGENCE")
                && self.is_stationary(hessian, &end.x, &end.gradient, end.f),
            x: end.x,
            value: end.f,
            gradient: end.gradient,
            iterations: end.iterations,
            evaluations: end.evaluations,
            message: end.message,
        }
    }

    /// Whether `x` is a minimum, by the Hessian `hessian`.
    pub(super) fn is_stationary(
        &self,
        hessian: &DMatrix<f64>,
        x: &[f64],
        gradient: &[f64],
        value: f64,
    ) -> bool {
        is_stationary_with_hessian(
            self.model,
            self.free,
            hessian,
            x,
            gradient,
            &self.bounds,
            value,
        )
    }
}

/// `scale`, or 1 if it is near that: standard fits then run in the parameters themselves.
fn unless_near_one(scale: f64) -> f64 {
    if !scale.is_finite() || scale <= 0.0 || (0.05..=20.0).contains(&scale) {
        1.0
    } else {
        scale.clamp(1e-15, 1e15)
    }
}

/// The size of a typical change of each free parameter (`REV-NUM-16`): the width of its constraint, else the size of
/// its value, else a tenth of its range.
fn natural_scales(model: &Model, free: &[usize], x0: &[f64], bounds: &[(f64, f64)]) -> Vec<f64> {
    let scale = |((&k, x0), &(lo, hi)): ((&usize, &f64), &(f64, f64))| {
        let mut cell_stats = model.cell_stats.iter();
        if k < model.n_lnn || cell_stats.any(|s| s.param == k && s.poisson.is_none()) {
            return 1.0;
        }
        if !model.is_constraint_ignored(k) {
            if let Some(constraint) = model.constraints.iter().find(|c| c.index == k) {
                let sigma = 0.5 * (constraint.sigma_up + constraint.sigma_down);
                if sigma.is_finite() && sigma > 0.0 {
                    return unless_near_one(sigma);
                }
            }
            if model.poisson.contains(&k) {
                return unless_near_one(model.gobs[k].max(1.0).sqrt());
            }
        }
        let size = x0.clamp(lo, hi).abs().max(model.initial[k].abs());
        if size > 0.0 && size.is_finite() {
            unless_near_one(size)
        } else {
            unless_near_one(0.1 * (hi - lo))
        }
    };
    free.iter().zip(x0).zip(bounds).map(scale).collect()
}
