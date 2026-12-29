//! The prior density of the POI.

use std::sync::OnceLock;

use nalgebra::{DMatrix, DVector};

use super::{free_nuisances, spline::Spline, PriorKind};
use crate::model::Model;

/// Points of the table that gives the slope of the Jeffreys prior.
const TABLE_POINTS: usize = 256;

/// The prior density of the POI on its range, not normalized.
pub(super) struct Prior<'a> {
    pub model: &'a Model,
    pub kind: PriorKind,
    pub range: (f64, f64),
    /// `ln` of the Jeffreys prior, for its slope.
    table: OnceLock<Spline>,
}

impl<'a> Prior<'a> {
    pub fn new(model: &'a Model, kind: PriorKind, range: (f64, f64)) -> Self {
        Prior {
            model,
            kind,
            range,
            table: OnceLock::new(),
        }
    }

    fn contains(&self, mu: f64) -> bool {
        self.range.0 <= mu && mu <= self.range.1
    }

    /// `ln` of the density at `mu`: minus infinity outside of the range.
    pub fn ln(&self, mu: f64) -> f64 {
        if !self.contains(mu) {
            return f64::NEG_INFINITY;
        }
        match self.kind {
            PriorKind::Jeffreys => {
                let (lo, hi) = self.range;
                let inside = mu.max(lo + 1e-12 * (hi - lo).max(1.0));
                0.5 * jeffreys_fisher_info(self.model, inside).ln()
            }
            _ => self.ln_and_slope(mu).0,
        }
    }

    /// `ln` of the density and its slope at `mu`, for the Jeffreys prior from a table.
    pub fn ln_and_slope(&self, mu: f64) -> (f64, f64) {
        if !self.contains(mu) {
            return (f64::NEG_INFINITY, 0.0);
        }
        match self.kind {
            PriorKind::Flat => (0.0, 0.0),
            PriorKind::LogUniform => (-mu.ln(), -1.0 / mu),
            PriorKind::Gaussian { mean, sigma } => {
                let pull = (mu - mean) / sigma;
                (-0.5 * pull * pull, -(mu - mean) / (sigma * sigma))
            }
            PriorKind::Jeffreys => {
                let table = self.table.get_or_init(|| self.jeffreys_table());
                table.value_and_slope(mu)
            }
        }
    }

    /// The Jeffreys prior at points that are denser near the lower end, where it can be as steep as `1/sqrt(mu)`.
    fn jeffreys_table(&self) -> Spline {
        let (lo, hi) = self.range;
        let margin = ((hi - lo) * 1e-9).max(1e-12);
        let xs = (0..TABLE_POINTS).map(|i| {
            let u = i as f64 / (TABLE_POINTS - 1) as f64;
            lo + margin + (hi - lo - 2.0 * margin) * (0.25 * u + 0.75 * u * u)
        });
        let xs: Vec<f64> = xs.collect();
        let ys = xs.iter().map(|&x| self.ln(x)).collect();
        Spline::new(xs, ys)
    }
}

/// Compute the 1D expected Fisher information $I(\mu)$ of `model` for the primary POI at
/// value `mu` (evaluated at nominal nuisances, with Schur complement profiling over free nuisances).
///
/// For a 1-bin counting experiment $\nu(\mu) = s\mu + b$ with no nuisances, this evaluates to
/// $I(\mu) = s^2 / (s\mu + b)$, yielding the exact Demortier–Jain–Prosper Jeffreys prior
/// $\pi_J(\mu) \propto 1 / \sqrt{s\mu + b}$ (reducing to Combine's `1/sqrt(r)` when $b = 0$).
/// When free nuisances are present, this is the **nominal-nuisance Schur-complement Fisher prior**
/// (holding nuisances fixed at nominal rather than computing multivariate $\sqrt{\det F}$ or a
/// Bernardo reference prior — `TOY-16`). Under smooth 1D reparameterizations $\mu = \phi(g)$,
/// $I_g(g) = (\phi'(g))^2 I_\mu(\phi(g))$ preserves 1D reparameterization invariance.
pub fn jeffreys_fisher_info(model: &Model, mu: f64) -> f64 {
    /// What stands for no information.
    const NONE: f64 = 1e-30;

    let poi = model.primary_poi();
    let nuisances = free_nuisances(model);
    let point = model.nominal(mu);
    let jacobian = model.sparse_yield_jacobian(&point);

    // The information in the bins, with the variance `nu + T^2` of a bin with MC statistics.
    let parameters = [&[poi], nuisances.as_slice()].concat();
    let mut slopes = jacobian.bin_slopes(model, &parameters);
    for bin in 0..model.bins.len() {
        let mc_stat = if model.bb[bin] {
            jacobian.t_b[bin]
        } else {
            0.0
        };
        let variance = jacobian.nu_b[bin] + mc_stat * mc_stat;
        let is_usable = variance > 1e-18 && variance.is_finite();
        for slopes in &mut slopes {
            slopes[bin] = if is_usable {
                slopes[bin] / variance.sqrt()
            } else {
                0.0
            };
        }
    }
    let of_bins = |i: usize, j: usize| -> f64 {
        let products = slopes[i].iter().zip(&slopes[j]);
        products.map(|(a, b)| a * b).sum()
    };
    let of_poi = of_bins(0, 0);
    if nuisances.is_empty() {
        return of_poi.max(NONE);
    }

    // The information on the nuisance parameters, with that of their constraints.
    let n = nuisances.len();
    let mut on_nuisances = DMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let information = of_bins(1 + i, 1 + j);
            on_nuisances[(i, j)] = information;
            on_nuisances[(j, i)] = information;
        }
    }
    for (i, &k) in nuisances.iter().enumerate() {
        on_nuisances[(i, i)] += 1e-12;
        if model.is_constraint_ignored(k) {
            continue;
        }
        if let Some(c) = model.constraints.iter().find(|c| c.index == k) {
            let sigma = 0.5 * (c.sigma_down + c.sigma_up);
            if sigma > 0.0 && sigma.is_finite() {
                on_nuisances[(i, i)] += 1.0 / (sigma * sigma);
            }
        } else if model.poisson.contains(&k) {
            on_nuisances[(i, i)] += 1.0 / point[k].max(1e-9);
        }
    }

    // What is left for the POI after a fit of the nuisance parameters.
    let shared = DVector::from_fn(n, |i, _| of_bins(1 + i, 0));
    let lost = on_nuisances
        .lu()
        .solve(&shared)
        .map_or(0.0, |solution| shared.dot(&solution));
    let information = (of_poi - lost).max(NONE);
    if information.is_finite() {
        information
    } else {
        NONE
    }
}
