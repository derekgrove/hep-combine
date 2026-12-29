//! The NLL as a function of the parameters that a fit may move.

use std::borrow::Cow;

use nalgebra::DMatrix;

use super::finite_difference::hessian_with_state;
use super::stationary::held_at_bound;
use crate::error::{EngineError, EngineResult};
use crate::model::{Model, NllScratch};

/// A model with some parameters held.
pub(super) struct Held<'a> {
    /// The model, with the bins' MC-statistical parameters among the held ones frozen.
    pub model: Cow<'a, Model>,
    /// The held parameters of `Model::names` with their values, the constant ones included.
    pub held: Vec<(usize, f64)>,
    /// All others, ascending.
    pub free: Vec<usize>,
}

impl<'a> Held<'a> {
    /// `fixed` names parameters of the model or MC-statistical parameters of bins (`prop_bin...`); of two values for
    /// one parameter the last counts.
    pub fn new(model: &'a Model, fixed: &[(String, f64)]) -> EngineResult<Self> {
        let mut model = Cow::Borrowed(model);
        let mut value_of: Vec<Option<f64>> = vec![None; model.names.len()];
        let mut held: Vec<usize> = Vec::with_capacity(fixed.len() + model.constant.len());
        for (name, value) in fixed {
            if !value.is_finite() {
                return Err(EngineError::invalid_argument(
                    "fit",
                    format!("fixed parameter '{name}' value must be finite, got {value}"),
                ));
            }
            if let Some(k) = model.index(name) {
                if value_of[k].replace(*value).is_none() {
                    held.push(k);
                }
            } else if let Some(bin) = model.bb_index(name) {
                model.to_mut().bb_frozen[bin] = Some(*value);
            } else {
                return Err(EngineError::invalid_argument(
                    "",
                    format!("cannot fix {name}: no such parameter"),
                ));
            }
        }
        for &k in &model.constant {
            if value_of[k].is_none() {
                value_of[k] = Some(model.initial[k]);
                held.push(k);
            }
        }
        let free = (0..value_of.len()).filter(|&k| value_of[k].is_none());
        Ok(Held {
            free: free.collect(),
            held: held
                .into_iter()
                .filter_map(|k| Some((k, value_of[k]?)))
                .collect(),
            model,
        })
    }

    /// `start`, or the initial values, of all parameters; `purpose` names the caller in errors.
    pub fn start(&self, start: Option<&[f64]>, purpose: &'static str) -> EngineResult<Vec<f64>> {
        let start = start.unwrap_or(&self.model.initial);
        let expected = self.model.names.len();
        if start.len() != expected {
            return Err(EngineError::invalid_argument(
                purpose,
                format!(
                    "start length ({}) does not match model ({expected})",
                    start.len()
                ),
            ));
        }
        Ok(start.to_vec())
    }

    pub fn free_names(&self) -> Vec<String> {
        let names = self.free.iter().map(|&k| self.model.names[k].clone());
        names.collect()
    }
}

/// The NLL and its gradient in the free parameters, with buffers for repeated evaluation (`PROP-07`).
pub(super) struct FreeNll<'a> {
    pub model: &'a Model,
    pub free: &'a [usize],
    /// The bounds of the free parameters.
    pub bounds: Vec<(f64, f64)>,
    full: Vec<f64>,
    scratch: NllScratch,
}

impl<'a> FreeNll<'a> {
    /// `full` has the values of the parameters that are not `free`.
    pub fn new(model: &'a Model, full: &[f64], free: &'a [usize]) -> Self {
        FreeNll {
            model,
            free,
            bounds: free.iter().map(|&k| model.bounds[k]).collect(),
            full: full.to_vec(),
            scratch: model.new_scratch(),
        }
    }

    /// The values of the free parameters in `full`.
    pub fn free_part(&self, full: &[f64]) -> Vec<f64> {
        self.free.iter().map(|&k| full[k]).collect()
    }

    /// All parameters, the free ones at `x`.
    pub fn expand(&mut self, x: &[f64]) -> &[f64] {
        for (&k, value) in self.free.iter().zip(x) {
            self.full[k] = *value;
        }
        &self.full
    }

    pub fn value(&mut self, x: &[f64]) -> f64 {
        self.expand(x);
        self.model.nll_with_scratch(&self.full, &mut self.scratch)
    }

    /// The NLL and its gradient; infinite, with gradient 0, where either is not finite.
    pub fn value_and_gradient(&mut self, x: &[f64]) -> (f64, Vec<f64>) {
        self.expand(x);
        let (value, gradient) = self
            .model
            .nll_and_grad_with_scratch(&self.full, &mut self.scratch);
        let gradient: Vec<f64> = self.free.iter().map(|&k| gradient[k]).collect();
        if value.is_finite() && gradient.iter().all(|g| g.is_finite()) {
            (value, gradient)
        } else {
            (f64::INFINITY, vec![0.0; self.free.len()])
        }
    }

    /// The Hessian by finite differences that straddle `x`, bit-reproducible across threads.
    pub fn hessian(&self, x: &[f64]) -> DMatrix<f64> {
        hessian_with_state(
            || FreeNll::new(self.model, &self.full, self.free),
            |nll, point| nll.value_and_gradient(point),
            x,
            1e-5,
            Some(&self.bounds),
        )
    }

    /// The free parameters (by position) that their gradient does not hold on a bound at `x`.
    pub fn moving(&self, x: &[f64], gradient: &[f64]) -> Vec<usize> {
        let held = held_at_bound(x, gradient, &self.bounds);
        (0..x.len()).filter(|&i| !held[i]).collect()
    }

    /// `x` within the bounds.
    pub fn clamped(&self, x: impl IntoIterator<Item = f64>) -> Vec<f64> {
        let bounded = x.into_iter().zip(&self.bounds);
        bounded.map(|(x, &(lo, hi))| x.clamp(lo, hi)).collect()
    }

    /// Where to start a minimization, and the `value` there: `x`, or where that is not finite (a negative POI can make
    /// a bin's yield negative) `x` with the POIs at 0, or with the first POI at one of `others`; `x` if none helps.
    pub fn finite_start(
        &mut self,
        x: Vec<f64>,
        others: &[f64],
        value: impl Fn(&mut Self, &[f64]) -> f64,
    ) -> (Vec<f64>, f64) {
        let at_x = value(self, &x);
        if at_x.is_finite() {
            return (x, at_x);
        }
        let mut trial = x.clone();
        for (i, k) in self.free.iter().enumerate() {
            if self.model.pois.contains(k) {
                let (lo, hi) = self.bounds[i];
                trial[i] = 0.0_f64.clamp(lo, hi);
            }
        }
        let at_zero = value(self, &trial);
        if at_zero.is_finite() {
            return (trial, at_zero);
        }
        let poi = self.model.primary_poi();
        if let Some(i) = self.free.iter().position(|&k| k == poi) {
            let (lo, hi) = self.bounds[i];
            for other in others {
                trial[i] = other.clamp(lo, hi);
                let at_other = value(self, &trial);
                if at_other.is_finite() {
                    return (trial, at_other);
                }
            }
        }
        (x, at_x)
    }
}
