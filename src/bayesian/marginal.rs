//! The likelihood of the POI with up to three nuisance parameters integrated out.

use nalgebra::DMatrix;
use statrs::function::gamma::{gamma_lr, ln_gamma};

use super::posterior::Peak;
use super::quadrature::{ln_integral, ln_sum_exp, GAUSS_HERMITE};
use crate::fit::hessian_fg;
use crate::lbfgs;
use crate::model::{Constraint, Model, NllScratch};
use crate::toys::bifur_gauss_cdf;

/// The most nuisance parameters that are integrated over by the Gauss–Hermite rule.
const MAX_HERMITE: usize = 3;

/// The term of a nuisance parameter in the likelihood.
enum Term<'a> {
    Gaussian(&'a Constraint),
    Poisson,
    Free,
}

fn term_of(model: &Model, k: usize) -> Term<'_> {
    if model.is_constraint_ignored(k) {
        Term::Free
    } else if let Some(constraint) = model.constraints.iter().find(|c| c.index == k) {
        Term::Gaussian(constraint)
    } else if model.poisson.contains(&k) {
        Term::Poisson
    } else {
        Term::Free
    }
}

/// The likelihood as a function of the POI, integrated over the free nuisance parameters.
pub(super) struct Marginal<'a> {
    model: &'a Model,
    nuisances: &'a [usize],
    peak: &'a Peak,
    tolerance: f64,
    /// `ln` of the integral over the constraints alone.
    ln_norm: f64,
}

/// Where a nuisance parameter is integrated by the Gauss–Kronrod rule, and where the first panels meet.
struct Window {
    range: (f64, f64),
    splits: Vec<f64>,
}

impl<'a> Marginal<'a> {
    pub fn new(model: &'a Model, nuisances: &'a [usize], peak: &'a Peak, tolerance: f64) -> Self {
        let norms = nuisances.iter().map(|&k| ln_constraint_integral(model, k));
        Marginal {
            model,
            nuisances,
            peak,
            tolerance,
            ln_norm: norms.sum(),
        }
    }

    /// `ln` of the likelihood of the POI, for constraints that are normalized (`TOY-08`).
    ///
    /// Where the likelihood is like a Gaussian well within the ranges of the nuisance parameters, the integral is an
    /// 11-point Gauss–Hermite sum around the conditional maximum, along the axes of its curvature. This is precise to
    /// about 1e-10 also for tight constraints from the data and for free parameters of any scale (`TOY-23`). Near
    /// bounds and with kinks, it is a nested Gauss–Kronrod integral.
    pub fn ln_likelihood(&self, mu: f64) -> f64 {
        let mut point = self.peak.point.clone();
        point[self.model.primary_poi()] = mu;
        let mut scratch = self.model.new_scratch();
        let integral = if self.nuisances.is_empty() {
            self.at(&point, &mut scratch)
        } else {
            let curvature = self.go_to_conditional_maximum(&mut point);
            self.gauss_hermite(&point, &curvature, &mut scratch)
                .unwrap_or_else(|| self.gauss_kronrod(&point, &curvature, &mut scratch))
        };
        integral - self.ln_norm
    }

    /// `ln` of the likelihood at a point.
    fn at(&self, point: &[f64], scratch: &mut NllScratch) -> f64 {
        let nll = self.model.nll_with_scratch(point, scratch);
        if nll.is_finite() {
            -nll
        } else {
            f64::NEG_INFINITY
        }
    }

    /// Move the nuisance parameters of `point` to the maximum for its POI; the Hessian of the NLL in them there.
    fn go_to_conditional_maximum(&self, point: &mut Vec<f64>) -> DMatrix<f64> {
        let bounds: Vec<(f64, f64)> = self
            .nuisances
            .iter()
            .map(|&k| self.model.bounds[k])
            .collect();
        let start = self.nuisances.iter().zip(&bounds);
        let start: Vec<f64> = start
            .map(|(&k, &(lo, hi))| point[k].clamp(lo, hi))
            .collect();
        let at_values = |values: &[f64]| {
            let mut point = point.clone();
            for (&k, &value) in self.nuisances.iter().zip(values) {
                point[k] = value;
            }
            point
        };
        let evaluate = |values: &[f64]| {
            let (nll, gradient) = self.model.nll_and_grad(&at_values(values));
            let gradient: Vec<f64> = self.nuisances.iter().map(|&k| gradient[k]).collect();
            if nll.is_finite() && gradient.iter().all(|g| g.is_finite()) {
                (nll, gradient)
            } else {
                (f64::INFINITY, vec![0.0; values.len()])
            }
        };
        let options = lbfgs::Options {
            max_iterations: 120,
            max_evaluations: 400,
            ..lbfgs::Options::default()
        };
        let minimum = lbfgs::minimize(&mut |x: &[f64]| evaluate(x), &start, &bounds, &options);
        let mode = if minimum.f.is_finite() {
            minimum.x
        } else {
            start
        };
        let curvature = hessian_fg(&evaluate, &mode, 1e-5, Some(&bounds));
        *point = at_values(&mode);
        curvature
    }

    /// Whether the likelihood has no kink and no edge in a nuisance parameter, but for its bounds.
    fn is_smooth(&self, k: usize) -> bool {
        !self.model.has_uniform_prior(k)
            && match term_of(self.model, k) {
                Term::Gaussian(c) => {
                    let sigma = c.sigma_down.max(c.sigma_up);
                    (c.sigma_down - c.sigma_up).abs() <= 1e-12 * sigma.max(1.0)
                }
                _ => true,
            }
    }

    /// The Gauss–Hermite sum around `mode`, if the curvature is that of a maximum and all points are within bounds.
    fn gauss_hermite(
        &self,
        mode: &[f64],
        curvature: &DMatrix<f64>,
        scratch: &mut NllScratch,
    ) -> Option<f64> {
        let n = self.nuisances.len();
        if n > MAX_HERMITE || !self.nuisances.iter().all(|&k| self.is_smooth(k)) {
            return None;
        }
        let eigenvalues = curvature.clone().symmetric_eigen().eigenvalues;
        let largest = eigenvalues.iter().copied().fold(0.0, f64::max);
        let smallest = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
        if !(largest > 0.0 && largest.is_finite() && smallest > 1e-10 * largest) {
            return None;
        }
        // point = mode + axes * z, where the likelihood falls about like e^(-z^2/2)
        let axes = curvature.clone().try_inverse()?.cholesky()?.l();
        let outermost = GAUSS_HERMITE[GAUSS_HERMITE.len() - 1].0;
        for (row, &k) in self.nuisances.iter().enumerate() {
            let reach = outermost * axes.row(row).iter().map(|x| x.abs()).sum::<f64>();
            let (lo, hi) = self.model.bounds[k];
            if mode[k] - reach < lo || mode[k] + reach > hi {
                return None;
            }
        }

        let mut point = mode.to_vec();
        let n_nodes = GAUSS_HERMITE.len();
        let n_points = n_nodes.pow(n as u32);
        let mut terms = Vec::with_capacity(n_points);
        for number in 0..n_points {
            // the digits of the number are those of the nodes
            let node = |axis: usize| GAUSS_HERMITE[number / n_nodes.pow(axis as u32) % n_nodes];
            for (row, &k) in self.nuisances.iter().enumerate() {
                let shift: f64 = (0..=row).map(|axis| axes[(row, axis)] * node(axis).0).sum();
                point[k] = mode[k] + shift;
            }
            let nll = self.model.nll_with_scratch(&point, scratch);
            if !nll.is_finite() {
                return None;
            }
            let weight = |(z, ln_weight): (f64, f64)| ln_weight + 0.5 * z * z;
            terms.push((0..n).map(|axis| weight(node(axis))).sum::<f64>() - nll);
        }
        let ln_volume: f64 = axes.diagonal().iter().map(|x| x.ln()).sum();
        Some(ln_sum_exp(terms.into_iter()) + ln_volume).filter(|integral| integral.is_finite())
    }

    /// The nested Gauss–Kronrod integral around `mode`.
    fn gauss_kronrod(
        &self,
        mode: &[f64],
        curvature: &DMatrix<f64>,
        scratch: &mut NllScratch,
    ) -> f64 {
        let covariance = curvature.clone().try_inverse();
        let window_of = |(i, &k): (usize, &usize)| {
            let variance = covariance.as_ref().map(|covariance| covariance[(i, i)]);
            let sigma = variance
                .filter(|v| v.is_finite() && *v > 1e-24)
                .or_else(|| Some(1.0 / curvature[(i, i)]).filter(|v| *v > 0.0 && *v < 1e12))
                .map(f64::sqrt)
                .or_else(|| self.peak.fit.as_ref()?.error_of(&self.model.names[k]))
                .filter(|sigma| sigma.is_finite() && *sigma > 1e-12);
            self.window(k, mode[k], sigma)
        };
        let windows: Vec<Window> = self.nuisances.iter().enumerate().map(window_of).collect();
        self.nested(&windows, &mut mode.to_vec(), scratch)
    }

    /// The range of a nuisance parameter with practically all of the integral: ten widths around its conditional
    /// maximum, or all of a uniform prior.
    fn window(&self, k: usize, mode: f64, sigma: Option<f64>) -> Window {
        let model = self.model;
        let (lo, hi) = model.bounds[k];
        let is_bounded = lo.is_finite() && hi.is_finite() && lo < hi;
        if model.has_uniform_prior(k) && is_bounded {
            return Window {
                range: (lo, hi),
                splits: vec![mode],
            };
        }
        let term = term_of(model, k);
        let prior_width = match term {
            Term::Gaussian(c) => Some(c.sigma_down.max(c.sigma_up).max(1e-6)),
            Term::Poisson => Some((model.gobs[k] + 1.0).sqrt()),
            Term::Free => None,
        };
        let width = match (sigma, prior_width) {
            (Some(sigma), Some(prior)) => sigma.min(prior).max(1e-8),
            (Some(width), None) | (None, Some(width)) => width,
            (None, None) => 0.5 * mode.abs().max(1.0),
        };
        let (below, above) = (mode - 10.0 * width, mode + 10.0 * width);
        let mut range = (below.max(lo), above.min(hi));
        if range.0 >= range.1 {
            range = if is_bounded { (lo, hi) } else { (below, above) };
        }
        let mut splits = vec![mode];
        if let Term::Gaussian(constraint) = term {
            // an asymmetric constraint has a kink at its centre
            let centre = model.gobs[k];
            let is_symmetric = (constraint.sigma_down - constraint.sigma_up).abs() <= 1e-12;
            if !is_symmetric && (centre - mode).abs() > 1e-9 * (range.1 - range.0) {
                splits.push(centre);
            }
        }
        Window { range, splits }
    }

    /// The integral over the nuisance parameters of `windows`, which are the last ones, with all others at `point`.
    fn nested(&self, windows: &[Window], point: &mut [f64], scratch: &mut NllScratch) -> f64 {
        let Some((window, inner)) = windows.split_first() else {
            return self.at(point, scratch);
        };
        let k = self.nuisances[self.nuisances.len() - windows.len()];
        let (tolerance, max_panels) = match self.nuisances.len() {
            1 => (1e-7, 24),
            2 => (1e-5, 6),
            _ => (1e-4, 4),
        };
        let mut at_value = |value: f64| {
            point[k] = value;
            self.nested(inner, point, scratch)
        };
        let tolerance = self.tolerance.max(tolerance);
        ln_integral(
            &mut at_value,
            window.range,
            &window.splits,
            tolerance,
            max_panels,
        )
    }
}

/// `ln` of the integral of a nuisance parameter's constraint over its range, as it is in the NLL. This makes the
/// evidence the same as with nuisance parameters drawn from their priors (`TOY-08`).
fn ln_constraint_integral(model: &Model, k: usize) -> f64 {
    let (lo, hi) = model.bounds[k];
    let centre = model.gobs[k];
    let ln_integral = match term_of(model, k) {
        Term::Gaussian(c) => {
            let cdf = |x: f64| bifur_gauss_cdf(x, centre, c.sigma_down, c.sigma_up);
            let within = (cdf(hi) - cdf(lo)).max(1e-300);
            let all = (0.5 * std::f64::consts::PI).sqrt() * (c.sigma_down + c.sigma_up);
            (all * within).ln()
        }
        Term::Poisson => {
            let shape = centre + 1.0;
            let cdf = |x: f64| match x {
                _ if x <= 0.0 => 0.0,
                f64::INFINITY => 1.0,
                _ => gamma_lr(shape, x).clamp(0.0, 1.0),
            };
            ln_gamma(shape) + (cdf(hi) - cdf(lo)).max(1e-300).ln()
        }
        Term::Free => (hi - lo).ln(),
    };
    if ln_integral.is_finite() {
        ln_integral
    } else {
        0.0
    }
}
