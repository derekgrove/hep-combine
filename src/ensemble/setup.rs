//! What the same fit of many toys has in common: the held parameters, the ranges of the others, and the curvature of
//! the likelihood near all the minima.

use std::borrow::Cow;

use hep_combine_gpu::{FitSetting, FlatMetric};
use nalgebra::{DMatrix, DVector};

use super::certify::Certificate;
use crate::equilibrated::{Equilibrated, EquilibratedCholesky};
use crate::fit::Metric;
use crate::model::Model;

/// The smallest pivot of a curvature matrix with a unit diagonal, as for the warm starts of the CPU's fits.
const SMALLEST_PIVOT: f64 = 1e-8;

/// The curvature of the likelihood in the free parameters of a fit, with its Cholesky factors.
pub struct Curvature {
    /// Over all parameters of the model, 0 where one is held.
    hessian: DMatrix<f64>,
    /// The factors for the sets of moving parameters that most toys have.
    known: Vec<(Vec<usize>, EquilibratedCholesky)>,
}

impl Curvature {
    /// The curvature in `free` from `metric`, with the factors for all of them and for those that are not `pois`.
    /// `None` if it is not positive definite.
    fn new(metric: &Metric, parameters: usize, free: &[usize], pois: &[usize]) -> Option<Self> {
        let mut hessian = DMatrix::zeros(parameters, parameters);
        let of_free = metric.sub_hessian(free)?;
        for (r, &i) in free.iter().enumerate() {
            for (c, &j) in free.iter().enumerate() {
                hessian[(i, j)] = of_free[(r, c)];
            }
        }
        let mut curvature = Self {
            hessian,
            known: Vec::new(),
        };
        let without_pois: Vec<usize> = free.iter().copied().filter(|k| !pois.contains(k)).collect();
        for moving in [free.to_vec(), without_pois] {
            if !moving.is_empty() {
                let factor = curvature.factorize(&moving)?;
                curvature.known.push((moving, factor));
            }
        }
        Some(curvature)
    }

    fn factorize(&self, moving: &[usize]) -> Option<EquilibratedCholesky> {
        Equilibrated::new(&self.hessian, moving)?.cholesky(SMALLEST_PIVOT)
    }

    /// The factor for a set of moving parameters.
    fn factor(&self, moving: &[usize]) -> Option<Cow<'_, EquilibratedCholesky>> {
        let known = self.known.iter().find(|(known, _)| known == moving);
        match known {
            Some((_, factor)) => Some(Cow::Borrowed(factor)),
            None => self.factorize(moving).map(Cow::Owned),
        }
    }

    /// The diagonal curvature entry `H_kk` for parameter `k`.
    pub fn diagonal(&self, k: usize) -> f64 {
        self.hessian[(k, k)]
    }

    /// H^-1 `gradient` over the parameters `moving`, in their order.
    pub fn solve(&self, moving: &[usize], gradient: &[f64]) -> Option<DVector<f64>> {
        if moving.is_empty() {
            return Some(DVector::zeros(0));
        }
        let of_moving = moving.iter().map(|&k| gradient[k]);
        let of_moving = DVector::from_iterator(moving.len(), of_moving);
        Some(self.factor(moving)?.solve(&of_moving))
    }

    /// The inverse over `moving`, as a matrix over all parameters with zeros elsewhere, row by row.
    fn padded_inverse(&self, moving: &[usize]) -> Option<Vec<f64>> {
        let parameters = self.hessian.nrows();
        let mut padded = vec![0.0; parameters * parameters];
        if moving.is_empty() {
            return Some(padded);
        }
        let inverse = self.factor(moving)?.inverse();
        for (r, &i) in moving.iter().enumerate() {
            for (c, &j) in moving.iter().enumerate() {
                padded[i * parameters + j] = inverse[(r, c)];
            }
        }
        Some(padded)
    }
}

/// One fit that every toy of an ensemble gets.
pub struct FitSetup {
    /// The parameters that are held, with their values.
    pub held: Vec<(usize, f64)>,
    /// All others, ascending.
    pub free: Vec<usize>,
    /// The range of every parameter; that of a held one is empty.
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub curvature: Curvature,
    /// Per-parameter lower-bound curvature estimate accounting for bifurcated Gaussian width jumps (`sigma_up != sigma_down`).
    pub conservative_curvature: Vec<f64>,
    /// The curvature for the device.
    pub metric: FlatMetric,
    /// What the end points have to fulfil.
    pub certificate: Certificate,
    /// For each held parameter that the metric knows, how the minimum in the free ones moves with it.
    responses: Vec<(usize, DVector<f64>)>,
}

impl FitSetup {
    /// The fit of `model` with `fixed` and the constant parameters held.
    ///
    /// `metric` is the curvature at a point near the minima, `pois` are the parameters of interest that are free or
    /// held in different fits, and `poi_range` replaces the range of the primary one. `None` if the curvature is not
    /// that of a minimum: there is nothing to steer the device with.
    pub fn new(
        model: &Model,
        metric: &Metric,
        fixed: &[(usize, f64)],
        pois: &[usize],
        poi_range: Option<(f64, f64)>,
    ) -> Option<Self> {
        let parameters = model.names.len();
        let mut held = fixed.to_vec();
        for &k in &model.constant {
            if !held.iter().any(|&(other, _)| other == k) {
                held.push((k, model.initial[k]));
            }
        }
        let is_held = |k: &usize| held.iter().any(|(other, _)| other == k);
        let free: Vec<usize> = (0..parameters).filter(|k| !is_held(k)).collect();

        let mut bounds = model.bounds.clone();
        if let Some(range) = poi_range {
            bounds[model.primary_poi()] = range;
        }
        for &(k, value) in &held {
            bounds[k] = (value, value);
        }

        let curvature = Curvature::new(metric, parameters, &free, pois)?;
        let without_pois: Vec<usize> = free.iter().copied().filter(|k| !pois.contains(k)).collect();
        let metric_of_device = FlatMetric {
            pois: pois.iter().map(|&k| k as u32).collect(),
            inverse_poi_free: curvature.padded_inverse(&free)?,
            inverse_poi_held: curvature.padded_inverse(&without_pois)?,
        };
        let responses = held.iter().filter_map(|&(k, _)| {
            let response = response_to(metric, k, &free, &curvature)?;
            Some((k, response))
        });
        let conservative_curvature = conservative_curvatures(model, &curvature);
        Some(Self {
            responses: responses.collect(),
            lower: bounds.iter().map(|range| range.0).collect(),
            upper: bounds.iter().map(|range| range.1).collect(),
            held,
            free,
            curvature,
            conservative_curvature,
            metric: metric_of_device,
            certificate: Certificate::OF_THE_LIKELIHOOD,
        })
    }

    /// This fit as a device needs it.
    pub fn for_device(&self) -> FitSetting<'_> {
        FitSetting {
            lower: &self.lower,
            upper: &self.upper,
            metric: &self.metric,
        }
    }

    /// Where the minimum of this fit should be, if `point` is a minimum with other values of the held parameters.
    pub fn start_from(&self, point: &[f64]) -> Vec<f64> {
        let mut start = point.to_vec();
        for &(k, value) in &self.held {
            let by = value - point[k];
            let response = self.responses.iter().find(|(other, _)| *other == k);
            if let (Some((_, response)), true) = (response, by != 0.0) {
                for (&free, slope) in self.free.iter().zip(response) {
                    start[free] += slope * by;
                }
            }
        }
        self.clamp(&mut start);
        start
    }

    /// Put `point` into the ranges, and the held parameters at their values.
    pub fn clamp(&self, point: &mut [f64]) {
        for ((x, &lower), &upper) in point.iter_mut().zip(&self.lower).zip(&self.upper) {
            *x = x.clamp(lower, upper);
        }
    }

    /// The end point of a 32-bit device in double precision: a parameter that the device put at a finite end of its
    /// range is placed exactly there rather than at its `f32`-rounded bound. On 64-bit devices only clamping runs.
    pub fn snap(&self, point: &mut [f64], precision_bits: u32) {
        if precision_bits == 32 {
            for ((x, &lower), &upper) in point.iter_mut().zip(&self.lower).zip(&self.upper) {
                if lower.is_finite() && *x as f32 == lower as f32 {
                    *x = lower;
                } else if upper.is_finite() && *x as f32 == upper as f32 {
                    *x = upper;
                }
            }
        }
        self.clamp(point);
    }

    /// Whether the slope of the likelihood pushes parameter `k` against the end of its range where it is.
    pub fn is_pushed_out(&self, k: usize, x: f64, slope: f64) -> bool {
        (x <= self.lower[k] && slope > 0.0) || (x >= self.upper[k] && slope < 0.0)
    }
}

/// Lower-bound diagonal curvature per parameter: subtracts any asymmetric bifurcated-Gaussian stiffness jump
/// `(max_weight - min_weight)` so a toy on the loose side cannot pass gradient certification via the tight side's `H`.
fn conservative_curvatures(model: &Model, curvature: &Curvature) -> Vec<f64> {
    let parameters = model.names.len();
    let mut diag: Vec<f64> = (0..parameters)
        .map(|k| {
            let h_kk = curvature.diagonal(k);
            if h_kk > 0.0 && h_kk.is_finite() {
                h_kk
            } else {
                1.0
            }
        })
        .collect();
    for c in &model.constraints {
        if model.is_constraint_ignored(c.index) {
            continue;
        }
        let w_down = c.sigma_down.powi(-2);
        let w_up = c.sigma_up.powi(-2);
        let min_w = w_down.min(w_up);
        let max_w = w_down.max(w_up);
        if max_w > min_w && min_w.is_finite() && max_w.is_finite() {
            diag[c.index] = (diag[c.index] - (max_w - min_w)).max(min_w);
        }
    }
    diag
}

/// d(free) / d(k) along the minima: -H_FF^-1 H_Fk.
fn response_to(
    metric: &Metric,
    k: usize,
    free: &[usize],
    curvature: &Curvature,
) -> Option<DVector<f64>> {
    let with_k: Vec<usize> = free.iter().copied().chain([k]).collect();
    let hessian = metric.sub_hessian(&with_k)?;
    let mut mixed = vec![0.0; metric.point().len()];
    for (row, &i) in free.iter().enumerate() {
        mixed[i] = -hessian[(row, free.len())];
    }
    curvature.solve(free, &mixed)
}
