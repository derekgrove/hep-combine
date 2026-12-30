//! The fits of toy ensembles in batches on a GPU.
//!
//! The toys are drawn on the CPU, with the random numbers they always have. A device fits them all at once
//! (`hep-combine-gpu`), and [`mod@certify`] proves in double precision that each end point is a minimum. Every test
//! statistic is computed from the CPU's likelihood at these minima. The CPU's own fits decide about the rest:
//!
//! - toys whose end points are no minima even after a few steps, or contradict each other;
//! - toys whose test statistic is so close to the observed one, or whose best-fit signal strength is so close to where
//!   a one-sided statistic becomes 0, that the last digits decide on which side they are.
//!
//! So a tail count is the same as without a device.

pub mod certify;
pub mod flatten;
pub mod setup;
pub mod statistics;

use std::time::Instant;

use hep_combine_gpu::{
    DeviceInfo, DeviceKind, EnsembleFitter, Evaluations, FitBatch, FitEnd, FitSetting, NextFit,
    Probe, ToyData,
};
use rayon::prelude::*;

use crate::backend::{Backend, EnsembleMonitor, EnsembleStats};
use crate::model::{DataOverlay, Model, NllScratch};
use certify::{certify, Minimum};
use flatten::{flatten, FlattenedModel};
use setup::FitSetup;

/// The estimated vertical distance to the minimum at which a device ends a fit, before its last step. That step gets
/// it well below what a certificate needs.
const DEVICE_TOLERANCE: f64 = 1e-9;
/// The most evaluations of the likelihood per fit on a device. Fits need about twenty; one that needs so many is
/// better done by the CPU.
const DEVICE_EVALUATIONS: u32 = 60;

/// A model on a device, ready to fit toys.
pub struct Engine {
    model: Model,
    flattened: FlattenedModel,
    fitter: Box<dyn EnsembleFitter>,
    monitor: EnsembleMonitor,
}

/// Toys that were generated at the same point, what has to be fitted to each of them, and what is made of that.
pub struct Ensemble<'a, T> {
    pub toys: &'a [DataOverlay],
    /// One after the other: each starts from the end of the one before. If the curvature that a fit needs is not
    /// known, there are none, and the CPU does everything.
    pub fits: Vec<FitSetup>,
    /// A point near all the minima: where the toys were generated.
    pub start: &'a [f64],
    pub needs_all: NeedsAll<'a>,
    pub statistic: Statistic<'a, T>,
    pub on_cpu: OnCpu<'a, T>,
}

/// Whether a toy whose first fit ended at a point needs the other fits.
pub type NeedsAll<'a> = Box<dyn Fn(&[f64]) -> bool + Sync + 'a>;

/// The value of a toy, given its number and the minima.
pub type Statistic<'a, T> = Box<dyn Fn(usize, &[Minimum]) -> Verdict<T> + Sync + 'a>;

/// The value of a toy, given its number, from the CPU's own fits.
pub type OnCpu<'a, T> = Box<dyn Fn(usize) -> Result<T, String> + Sync + 'a>;

/// The values of the toys of an ensemble, or why one has none.
pub type Values<T> = Vec<Result<T, String>>;

/// What the minima of a toy say about its value.
pub enum Verdict<T> {
    Value(T),
    /// The last digits matter: the CPU decides.
    Contested,
    /// The minima cannot all be right.
    Inconsistent,
}

/// How the value of a toy was found.
enum Outcome {
    Direct,
    Polished,
    Contested,
    Failed,
}

impl Engine {
    /// The engine of `backend` for `model`, or `None` if the CPU does all the fits.
    pub fn unless_cpu(
        model: &Model,
        backend: Backend,
        monitor: &EnsembleMonitor,
    ) -> Result<Option<Self>, String> {
        if backend.is_cpu() {
            return Ok(None);
        }
        Self::new(model, backend, monitor).map(Some)
    }

    /// Put `model` on the device of `backend`. An error if there is no such device, if it does not compute the
    /// likelihood that the CPU computes, or if the model has something the device cannot do.
    pub fn new(model: &Model, backend: Backend, monitor: &EnsembleMonitor) -> Result<Self, String> {
        let kind = match backend {
            Backend::Cpu => return Err("the backend 'cpu' has no device".to_owned()),
            Backend::Gpu => DeviceKind::native_gpu(),
            Backend::Metal => DeviceKind::Metal,
            Backend::Cuda => DeviceKind::Cuda,
            Backend::Reference => DeviceKind::Reference,
        };
        let flattened = flatten(model)?;
        let in_context = |error| format!("backend '{backend}': {error}");
        let device = hep_combine_gpu::open(kind).map_err(in_context)?;
        let test_points = TestPoints::new(model, &flattened)?;
        let fitter = device
            .prepare(&flattened.flat, &test_points.probe())
            .map_err(in_context)?;
        Ok(Self {
            model: model.clone(),
            flattened,
            fitter,
            monitor: monitor.clone(),
        })
    }

    pub fn device(&self) -> &DeviceInfo {
        self.fitter.info()
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The likelihood of toy `i` at row `i` of `points`, as the device computes it: see [`deviance_and_gradient`].
    pub fn device_likelihood(
        &self,
        toys: &[DataOverlay],
        points: &[f64],
    ) -> Result<Evaluations, String> {
        let data = self.flattened.pack_toys(&toys.iter().collect::<Vec<_>>());
        self.fitter
            .evaluate(&data, points)
            .map_err(|error| error.to_string())
    }

    /// The value of every toy of each of the `ensembles`, which are fitted at the same time. The outer error is a
    /// failure of the device.
    pub fn evaluate<T: Send>(&self, ensembles: &[Ensemble<T>]) -> Result<Vec<Values<T>>, String> {
        let toys: Vec<Toy<T>> = toys_of(ensembles).collect();
        let mut stats = EnsembleStats {
            total_toys: toys.len(),
            ..EnsembleStats::default()
        };
        let ends = self.fit_on_device(ensembles, &toys, &mut stats)?;

        let start = Instant::now();
        let results: Vec<(Result<T, String>, Outcome, u64)> = (toys.par_iter().zip(ends))
            .map_init(
                || self.model.new_scratch(),
                |scratch, (toy, ends)| self.value_of(toy, ends, scratch),
            )
            .collect();
        stats.certify_ms = start.elapsed().as_secs_f64() * 1e3;
        for (_, outcome, evaluations) in &results {
            stats.cpu_evals += evaluations;
            *match outcome {
                Outcome::Direct => &mut stats.certified_direct,
                Outcome::Polished => &mut stats.polished,
                Outcome::Contested => &mut stats.contested_fallback,
                Outcome::Failed => &mut stats.failed_fallback,
            } += 1;
        }
        self.monitor.record(&stats);

        let mut values = results.into_iter().map(|(value, ..)| value);
        let of_ensemble =
            |ensemble: &Ensemble<T>| values.by_ref().take(ensemble.toys.len()).collect();
        Ok(ensembles.iter().map(of_ensemble).collect())
    }

    /// The value of a toy whose fits ended at `ends`, how it was found, and with how many evaluations.
    fn value_of<T>(
        &self,
        toy: &Toy<T>,
        ends: Vec<FitEnd>,
        scratch: &mut NllScratch,
    ) -> (Result<T, String>, Outcome, u64) {
        let ensemble = toy.ensemble;
        let mut evaluations = 0;
        let precision_bits = self.device().precision_bits;
        let mut likelihood = |point: &[f64]| {
            self.model
                .nll_and_grad_with_data_and_scratch(point, toy.data(), scratch)
        };
        let certified = ensemble.fits.iter().zip(ends).map(|(fit, end)| {
            certify(
                fit,
                precision_bits,
                &mut likelihood,
                end.point,
                &mut evaluations,
            )
        });
        // without its minima, a toy is for the CPU
        let minima: Vec<Minimum> = certified.collect::<Result<_, _>>().unwrap_or_default();
        let is_polished = minima.iter().any(|minimum| minimum.steps > 0);
        let verdict = if minima.is_empty() {
            Verdict::Inconsistent
        } else {
            (ensemble.statistic)(toy.number, &minima)
        };
        let (value, outcome) = match verdict {
            Verdict::Value(value) if is_polished => (Ok(value), Outcome::Polished),
            Verdict::Value(value) => (Ok(value), Outcome::Direct),
            Verdict::Contested => ((ensemble.on_cpu)(toy.number), Outcome::Contested),
            Verdict::Inconsistent => ((ensemble.on_cpu)(toy.number), Outcome::Failed),
        };
        (value, outcome, evaluations)
    }

    /// The value of `on_cpu` for all toys, where a test statistic has no fits.
    pub fn evaluate_unfitted<T: Send>(
        &self,
        toys: usize,
        on_cpu: impl Fn(usize) -> Result<T, String> + Sync,
    ) -> Vec<Result<T, String>> {
        (0..toys).into_par_iter().map(&on_cpu).collect()
    }

    /// The ends of the fits that every toy needs.
    fn fit_on_device<T>(
        &self,
        ensembles: &[Ensemble<T>],
        toys: &[Toy<T>],
        stats: &mut EnsembleStats,
    ) -> Result<Vec<Vec<FitEnd>>, String> {
        let settings: Vec<FitSetting> = (ensembles
            .iter()
            .flat_map(|e| &e.fits)
            .map(FitSetup::for_device))
        .collect();
        if toys.is_empty() || settings.is_empty() {
            return Ok(vec![Vec::new(); toys.len()]);
        }
        let first_start = |ensemble: &Ensemble<T>| {
            let first = ensemble.fits.first();
            // (the start point itself, as on the CPU: a guess for held values that are far from it can lead to
            // another minimum, if there are several)
            first.map(|fit| {
                let mut start = ensemble.start.to_vec();
                fit.clamp(&mut start);
                start
            })
        };
        let first_starts: Vec<Option<Vec<f64>>> = ensembles.iter().map(first_start).collect();
        let next_fit = |toy_idx: usize, prior_ends: &[FitEnd]| {
            let item = &toys[toy_idx];
            let fit = item.ensemble.fits.get(prior_ends.len())?;
            let start = match prior_ends {
                [] => first_starts[item.ensemble_index].clone()?,
                [best] if !(item.ensemble.needs_all)(&best.point) => return None,
                [.., last] if !last.converged => return None,
                [.., last] => fit.start_from(&last.point),
            };
            Some(NextFit {
                setting: item.first_setting + prior_ends.len(),
                start,
            })
        };
        let data: Vec<&DataOverlay> = toys.iter().map(Toy::data).collect();
        let batch = FitBatch {
            data: &self.flattened.pack_toys(&data),
            settings: &settings,
            next_fit: &next_fit,
            tolerance: DEVICE_TOLERANCE,
            max_evaluations: DEVICE_EVALUATIONS,
        };
        let end = self.fitter.fit(&batch).map_err(|error| error.to_string())?;
        stats.gpu_ms = end.device_ms;
        stats.gpu_evals = (end.toys.iter().flatten())
            .map(|fit| u64::from(fit.evaluations))
            .sum();
        Ok(end.toys)
    }
}

/// A toy of a batch.
struct Toy<'a, T> {
    ensemble: &'a Ensemble<'a, T>,
    ensemble_index: usize,
    /// The setting of the ensemble's first fit in the batch.
    first_setting: usize,
    /// The number of the toy in its ensemble.
    number: usize,
}

impl<'a, T> Toy<'a, T> {
    fn data(&self) -> &'a DataOverlay {
        &self.ensemble.toys[self.number]
    }
}

fn toys_of<'a, T>(ensembles: &'a [Ensemble<'a, T>]) -> impl Iterator<Item = Toy<'a, T>> {
    let mut settings = 0;
    ensembles
        .iter()
        .enumerate()
        .flat_map(move |(ensemble_index, ensemble)| {
            let first_setting = settings;
            settings += ensemble.fits.len();
            (0..ensemble.toys.len()).map(move |number| Toy {
                ensemble,
                ensemble_index,
                first_setting,
                number,
            })
        })
}

/// What a device should compute at `point`, in double precision: the negative logarithm of the likelihood, relative to
/// that of a perfect description of every count, and its gradient.
pub fn deviance_and_gradient(model: &Model, point: &[f64]) -> (f64, Vec<f64>) {
    let (nll, gradient) = model.nll_and_grad_saturated(point);
    let observed = model
        .poisson
        .iter()
        .filter(|&&k| !model.is_constraint_ignored(k));
    let observed = observed.map(|&k| model.gobs[k]);
    let saturated: f64 = observed
        .map(|n| if n > 0.0 { n - n * n.ln() } else { 0.0 })
        .sum();
    (nll - saturated, gradient)
}

/// Points at which the CPU's likelihood of a model is known, to test a device with.
struct TestPoints {
    data: ToyData,
    points: Vec<f64>,
    deviance: Vec<f64>,
    gradient: Vec<f64>,
    deviance_tolerance: Vec<f64>,
    gradient_tolerance: Vec<f64>,
}

impl TestPoints {
    /// The nominal point and perturbed points spanning both interior and exterior kink regions (`|theta| > 0.5`,
    /// `|x| > 1.0`, and `rateParam` shifts), for the data of the model.
    fn new(model: &Model, flattened: &FlattenedModel) -> Result<Self, String> {
        let parameters = model.names.len();
        let data = model.data_overlay();
        let mut points = Vec::new();
        let mut deviance = Vec::new();
        let mut gradient: Vec<f64> = Vec::new();
        let candidates = [
            (1.0, 0.0, 0.0),
            (0.5, 0.85, 0.15),
            (2.0, 0.3, -0.1),
            (10.0, 0.0, 0.0),
            (0.0, 0.2, 0.05),
        ];
        for (r, pull, rate_shift) in candidates {
            let mut point = model.nominal(r);
            for (k, x) in point.iter_mut().enumerate() {
                if model.pois.contains(&k) || model.constant.contains(&k) {
                    continue;
                }
                let direction = if k % 2 == 0 { 1.0 } else { -1.5 };
                let (lower, upper) = model.bounds[k];
                let delta = if k < model.n_lnn {
                    direction * pull
                } else {
                    direction * rate_shift * x.abs().max(1.0)
                };
                *x = (*x + delta).clamp(lower, upper);
            }
            let (value, slopes) = deviance_and_gradient(model, &point);
            if value.is_finite() && slopes.iter().all(|g| g.is_finite()) && deviance.len() < 3 {
                points.extend(point);
                deviance.push(value);
                gradient.extend(slopes);
            }
        }
        if deviance.is_empty() {
            return Err(
                "no finite likelihood near the nominal point to test the GPU with".to_owned(),
            );
        }
        let toys = deviance.len();
        let mut gradient_tolerance = vec![0.0; parameters];
        if parameters > 0 {
            for slopes in gradient.chunks_exact(parameters) {
                for (tolerance, slope) in gradient_tolerance.iter_mut().zip(slopes) {
                    *tolerance = f64::max(*tolerance, 1e-3 * (1.0 + slope.abs()));
                }
            }
        }
        Ok(Self {
            data: flattened.pack_toys(&vec![&data; toys]),
            points,
            deviance_tolerance: deviance
                .iter()
                .map(|value| 1e-4 * (1.0 + value.abs()))
                .collect(),
            deviance,
            gradient,
            gradient_tolerance,
        })
    }

    fn probe(&self) -> Probe<'_> {
        Probe {
            data: &self.data,
            points: &self.points,
            deviance: &self.deviance,
            gradient: &self.gradient,
            deviance_tolerance: &self.deviance_tolerance,
            gradient_tolerance: &self.gradient_tolerance,
        }
    }
}
