//! The state that toys are drawn from, and the drawing.

use std::sync::OnceLock;

use super::crn::CommonNumbers;
use super::test_stats::{conditional_point, WarmStart};
use super::{derive_toy_seed, OtherPoisPolicy, ToyDataset, ToyMode};
use crate::exotic_pdfs::ExoticConstraint;
use crate::fit::{Metric, Rng};
use crate::likelihood::observables_moved_to;
use crate::model::{sample_within, Constraint, Model};

/// The random numbers of a toy. A toy asks for them in a fixed order, which with a sequential generator is part of
/// what the toys of a seed are. Draws outside of a `(lo, hi)` range do not occur.
pub(super) trait Draws {
    /// The count of bin `bin`.
    fn count(&mut self, bin: usize, mean: f64) -> f64;
    /// The MC-statistical shift of bin `bin`, or its global observable, around `center`.
    fn shift(&mut self, bin: usize, center: f64, range: (f64, f64)) -> f64;
    /// Parameter `k` from its prior, if it has one.
    fn parameter(&mut self, model: &Model, k: usize) -> Option<f64>;
    /// The global observable of a Gaussian constraint, whose parameter is `at`.
    fn gaussian_observable(&mut self, c: &Constraint, at: f64, range: (f64, f64)) -> f64;
    /// The global observable of the Poisson constraint of parameter `k`.
    fn poisson_observable(&mut self, k: usize, mean: f64, range: (f64, f64)) -> f64;
    /// The global observable of another constraint, if it fluctuates.
    fn exotic_observable(
        &mut self,
        constraint: &ExoticConstraint,
        at: f64,
        range: (f64, f64),
    ) -> Option<f64>;
}

impl Draws for Rng {
    fn count(&mut self, _bin: usize, mean: f64) -> f64 {
        self.poisson(mean)
    }

    fn shift(&mut self, _bin: usize, center: f64, (lo, hi): (f64, f64)) -> f64 {
        sample_within(lo, hi, || self.normal(center, 1.0))
    }

    fn parameter(&mut self, model: &Model, k: usize) -> Option<f64> {
        model.sample_prior_param(k, self)
    }

    fn gaussian_observable(&mut self, c: &Constraint, at: f64, (lo, hi): (f64, f64)) -> f64 {
        sample_within(lo, hi, || c.sample_gobs(at, self))
    }

    fn poisson_observable(&mut self, _k: usize, mean: f64, (lo, hi): (f64, f64)) -> f64 {
        sample_within(lo, hi, || self.poisson(mean))
    }

    fn exotic_observable(
        &mut self,
        constraint: &ExoticConstraint,
        at: f64,
        range: (f64, f64),
    ) -> Option<f64> {
        constraint.sample_gobs(at, range, self)
    }
}

/// How the random numbers of the toys at different points are related.
pub(super) enum Streams {
    /// Independent, by a tag of the point.
    Independent { seed: u64 },
    /// The same at all points.
    Common(CommonNumbers),
}

/// Precomputed generating state for an ensemble of toys at fixed POI value(s).
#[derive(Debug, Clone)]
pub(crate) struct ToyGeneratorState {
    mode: ToyMode,
    /// Conditional MLE parameter vector (`Frequentist`) or nominal parameter vector (`PriorPredictive`/`NoSystematics`).
    base_params: Vec<f64>,
    /// Precomputed expected bin counts for `Frequentist` and `NoSystematics`.
    expected_counts: Vec<f64>,
    /// Precomputed profiled Barlow–Beeston-lite shifts `x_hat` at `base_params` (`Frequentist` mode).
    bb_x_hat: Vec<f64>,
    /// Parameter indices held fixed as POIs (never overwritten by prior sampling).
    fixed_poi_indices: Vec<usize>,
    /// Primary signal strength recorded in `ToyDataset::signal_strength`.
    signal_strength: f64,
    /// The curvature of the likelihood at `base_params`, once it is asked for (`PERF-02`, `TOY-14`).
    metric: OnceLock<Option<Metric>>,
}

impl ToyGeneratorState {
    pub(super) fn mode(&self) -> ToyMode {
        self.mode
    }

    pub(crate) fn base_params(&self) -> &[f64] {
        &self.base_params
    }

    pub(super) fn expected_counts(&self) -> &[f64] {
        &self.expected_counts
    }

    pub(super) fn bb_x_hat(&self) -> &[f64] {
        &self.bb_x_hat
    }

    /// Build a custom-proposal [`ToyGeneratorState`] (e.g., exponentially tilted bin expectations
    /// and shifted global-observable centers for deficit-regime importance sampling) sharing the
    /// exact same [`Self::sample_one`] draw semantics as the target distribution.
    pub(super) fn with_proposal(
        &self,
        base_params: Vec<f64>,
        expected_counts: Vec<f64>,
        bb_x_hat: Vec<f64>,
    ) -> Self {
        ToyGeneratorState {
            mode: self.mode,
            base_params,
            expected_counts,
            bb_x_hat,
            fixed_poi_indices: self.fixed_poi_indices.clone(),
            signal_strength: self.signal_strength,
            metric: OnceLock::new(),
        }
    }

    /// The curvature of the likelihood of the Asimov dataset of `base_params` there, which preconditions the fits to
    /// the toys (`PERF-02`, `TOY-14`).
    ///
    /// Computes `Metric::from_model` outside `OnceLock::get_or_init` so a nested rayon parallel
    /// iterator inside `Metric::from_model` can never deadlock on re-entrant `OnceLock`
    /// initialization if a worker steals another task calling `metric()` on the same state (`REV-03`).
    fn metric(&self, model: &Model) -> Option<&Metric> {
        if self.metric.get().is_none() {
            // another thread may have been faster, with the same result
            let _ = (self.metric).set(self.curvature(model));
        }
        self.metric.get().and_then(Option::as_ref)
    }

    /// The curvature of the likelihood of `model` for the Asimov dataset of `base_params`, there.
    pub(crate) fn curvature(&self, model: &Model) -> Option<Metric> {
        let bins = model.bins.len();
        let (n_obs, shifts) = if self.expected_counts.len() != bins {
            model.expected(&self.base_params)
        } else if self.bb_x_hat.len() != bins {
            (self.expected_counts.clone(), model.bb_gobs.clone())
        } else {
            (self.expected_counts.clone(), self.bb_x_hat.clone())
        };
        let gobs = observables_moved_to(model, &self.base_params);
        let asimov = model.with_data(Some(n_obs), Some(gobs), Some(shifts));
        Metric::from_model(&asimov, &self.base_params, &[])
    }

    /// What the fits to the toys start from; `with_metric` if they move many parameters.
    pub(super) fn warm_start(&self, model: &Model, with_metric: bool) -> WarmStart<'_> {
        WarmStart {
            point: Some(&self.base_params),
            metric: with_metric.then(|| self.metric(model)).flatten(),
        }
    }

    /// Prepare the generating state with an explicit [`OtherPoisPolicy`] (`TOY-12`).
    pub(crate) fn prepare_with_policy(
        model: &Model,
        poi_vals: &[(String, f64)],
        mode: ToyMode,
        other_pois: OtherPoisPolicy,
    ) -> Result<Self, String> {
        Self::prepare_with_options(model, poi_vals, mode, other_pois, None, false)
    }

    /// Prepare the generating state at `poi_vals`, with the other POIs profiled (for `HybridNew` / `FeldmanCousins`).
    /// The conditional fit starts from `start`, e.g. its result at the nearest `r` before (`TOY-14`).
    pub(super) fn prepare(
        model: &Model,
        poi_vals: &[(String, f64)],
        mode: ToyMode,
        start: Option<&[f64]>,
    ) -> Result<Self, String> {
        let other_pois = OtherPoisPolicy::FixExplicitOnly;
        Self::prepare_with_options(model, poi_vals, mode, other_pois, start, false)
    }

    /// Prepare the generating state with optional frequentist conditional-fit bypass
    /// (`--bypassFrequentistFit`).
    pub(super) fn prepare_with_options(
        model: &Model,
        poi_vals: &[(String, f64)],
        mode: ToyMode,
        other_pois: OtherPoisPolicy,
        start: Option<&[f64]>,
        bypass_frequentist_fit: bool,
    ) -> Result<Self, String> {
        let mut fixed = poi_vals.to_vec();
        let mut fixed_poi_indices = Vec::with_capacity(poi_vals.len().max(model.pois.len()));
        for (name, val) in poi_vals {
            if !val.is_finite() {
                return Err(format!(
                    "generate_toys: POI '{name}' value {val} is not finite"
                ));
            }
            let idx = model
                .index(name)
                .ok_or_else(|| format!("generate_toys: unknown POI '{name}'"))?;
            fixed_poi_indices.push(idx);
        }
        if other_pois == OtherPoisPolicy::FixAllPois {
            for &k in &model.pois {
                if !fixed_poi_indices.contains(&k) {
                    fixed_poi_indices.push(k);
                    fixed.push((model.names[k].clone(), model.initial[k]));
                }
            }
        }
        let primary_poi = model.primary_poi();
        let signal_strength = (fixed.iter())
            .find(|(name, _)| *name == model.names[primary_poi])
            .or(fixed.first())
            .map_or(model.initial[primary_poi], |(_, val)| *val);

        let is_frequentist = mode == ToyMode::Frequentist;
        let mut point = match start {
            _ if is_frequentist && bypass_frequentist_fit => model.initial.clone(),
            Some(start) if is_frequentist && start.len() == model.names.len() => start.to_vec(),
            _ => model.nominal(signal_strength),
        };
        for (&k, (_, val)) in fixed_poi_indices.iter().zip(&fixed) {
            point[k] = *val;
        }
        if is_frequentist && !bypass_frequentist_fit {
            point = conditional_point(model, &fixed, &point)?;
        }
        Ok(Self::from_fitted_point(
            model,
            mode,
            point,
            fixed_poi_indices,
            signal_strength,
        ))
    }

    /// Construct a [`ToyGeneratorState`] directly from an already-computed parameter vector
    /// `base_params` (avoiding redundant minimization when a caller already solved the conditional fit).
    pub(crate) fn from_fitted_point(
        model: &Model,
        mode: ToyMode,
        base_params: Vec<f64>,
        fixed_poi_indices: Vec<usize>,
        signal_strength: f64,
    ) -> Self {
        let (expected_counts, bb_x_hat) = match mode {
            ToyMode::Frequentist => model.expected(&base_params),
            // each toy has its own
            ToyMode::PriorPredictive => (Vec::new(), Vec::new()),
            ToyMode::NoSystematics => {
                let yields = ShiftedYields::new(model, &base_params);
                let count = |j| yields.count(model, j, || model.bb_gobs[j]);
                ((0..model.bins.len()).map(count).collect(), Vec::new())
            }
        };
        ToyGeneratorState {
            mode,
            base_params,
            expected_counts,
            bb_x_hat,
            fixed_poi_indices,
            signal_strength,
            metric: OnceLock::new(),
        }
    }

    /// Toy `index` of stream `tag`.
    pub(super) fn toy(
        &self,
        model: &Model,
        streams: &Streams,
        tag: u64,
        index: usize,
    ) -> ToyDataset {
        match streams {
            Streams::Independent { seed } => {
                self.sample_one(model, index, derive_toy_seed(*seed, tag, index))
            }
            Streams::Common(numbers) => {
                let mut draws = numbers.toy(index);
                self.sample(model, index, draws.seed, &mut draws)
            }
        }
    }

    /// Generate a single deterministic toy at `index` with derived seed `toy_seed`.
    pub(crate) fn sample_one(&self, model: &Model, index: usize, toy_seed: u64) -> ToyDataset {
        self.sample(model, index, toy_seed, &mut Rng::new(toy_seed))
    }

    fn sample(&self, model: &Model, index: usize, seed: u64, draws: &mut impl Draws) -> ToyDataset {
        let mut n_obs = model.n_obs.clone();
        let bins = (0..model.bins.len()).filter(|&j| !model.channel_mask[j]);
        if self.mode == ToyMode::PriorPredictive {
            let mut params = self.base_params.clone();
            for (k, val) in params.iter_mut().enumerate() {
                if !self.fixed_poi_indices.contains(&k) {
                    if let Some(drawn) = draws.parameter(model, k) {
                        *val = drawn;
                    }
                }
            }
            let yields = ShiftedYields::new(model, &params);
            for j in bins {
                let mean = yields.count(model, j, || {
                    draws.shift(j, model.bb_gobs[j], model.bb_effective_bounds(j))
                });
                n_obs[j] = draws.count(j, mean);
            }
        } else {
            for j in bins {
                n_obs[j] = draws.count(j, self.expected_counts[j].max(0.0));
            }
        }
        let (gobs, bb_gobs) = if self.mode == ToyMode::Frequentist {
            self.sample_observables(model, draws)
        } else {
            (model.gobs.clone(), model.bb_gobs.clone())
        };
        ToyDataset {
            seed,
            index,
            n_obs,
            gobs,
            bb_gobs,
            signal_strength: self.signal_strength,
        }
    }

    /// The global observables of a frequentist toy, those of the parameters and those of the bins: what
    /// [`Model::sample_gobs_for_toy`] draws, without profiling the bins again for each toy (`TOY-14`).
    fn sample_observables(&self, model: &Model, draws: &mut impl Draws) -> (Vec<f64>, Vec<f64>) {
        let fluctuates = |k: usize| !model.is_constraint_ignored(k) && !model.constant.contains(&k);
        let mut gobs = model.gobs.clone();
        for c in model.constraints.iter().filter(|c| fluctuates(c.index)) {
            let k = c.index;
            gobs[k] = draws.gaussian_observable(c, self.base_params[k], model.gobs_bounds[k]);
        }
        for &k in model.poisson.iter().filter(|&&k| fluctuates(k)) {
            let (lo, hi) = model.gobs_bounds[k];
            let mean = self.base_params[k].max(0.0);
            gobs[k] = if mean <= 0.0 {
                0.0_f64.clamp(lo, hi)
            } else {
                draws.poisson_observable(k, mean, (lo, hi))
            };
        }
        for ex in &model.exotic_constraints {
            let k = ex.param_idx();
            if fluctuates(k) {
                let drawn = draws.exotic_observable(ex, self.base_params[k], model.gobs_bounds[k]);
                gobs[k] = drawn.unwrap_or(gobs[k]);
            }
        }
        let mut bb_gobs = model.bb_gobs.clone();
        for (j, observable) in bb_gobs.iter_mut().enumerate() {
            if model.bb[j] && model.bb_frozen[j].is_none() {
                *observable = draws.shift(j, self.bb_x_hat[j], model.bb_effective_bounds(j));
            }
        }
        (gobs, bb_gobs)
    }
}

/// The conditional fits of the states at some values of the primary POI: the next one starts from the nearest (`TOY-14`).
#[derive(Default)]
pub(super) struct NearestStarts {
    fits: Vec<(f64, Vec<f64>)>,
}

impl NearestStarts {
    fn nearest_fit(&self, r: f64) -> Option<&(f64, Vec<f64>)> {
        let distance = |fit: &(f64, Vec<f64>)| (fit.0 - r).abs();
        (self.fits.iter()).min_by(|a, b| distance(a).total_cmp(&distance(b)))
    }

    pub(super) fn nearest(&self, r: f64) -> Option<&[f64]> {
        self.nearest_fit(r).map(|(_, point)| point.as_slice())
    }

    /// The distance of `r` to the nearest fit.
    pub(super) fn distance(&self, r: f64) -> Option<f64> {
        self.nearest_fit(r).map(|(known, _)| (known - r).abs())
    }

    /// Prepare the state at `r`, with the other POIs profiled.
    pub(super) fn prepare(
        &mut self,
        model: &Model,
        r: f64,
        mode: ToyMode,
    ) -> Result<ToyGeneratorState, String> {
        let at_r = [(model.names[model.primary_poi()].clone(), r)];
        let state = ToyGeneratorState::prepare(model, &at_r, mode, self.nearest(r))?;
        self.record(r, &state);
        Ok(state)
    }

    pub(super) fn record(&mut self, r: f64, state: &ToyGeneratorState) {
        if !self
            .fits
            .iter()
            .any(|(known, _)| (known - r).abs() <= 1e-12)
        {
            self.fits.push((r, state.base_params.clone()));
        }
    }
}

/// The yields of the bins, and the uncertainties that their MC-statistical shifts are in units of.
pub(super) struct ShiftedYields {
    nominal: Vec<f64>,
    mc_error: Vec<f64>,
}

impl ShiftedYields {
    pub(super) fn new(model: &Model, params: &[f64]) -> Self {
        ShiftedYields {
            nominal: model.bin_yields(params, true),
            mc_error: model.mc_error(&model.cell_coeffs(params)),
        }
    }

    /// The mean count of bin `j`, at the shift `shift` unless the bin has none or a fixed one.
    pub(super) fn count(&self, model: &Model, j: usize, shift: impl FnOnce() -> f64) -> f64 {
        let by = if model.bb[j] {
            self.mc_error[j] * model.bb_frozen[j].unwrap_or_else(shift)
        } else {
            0.0
        };
        (self.nominal[j] + by).max(0.0)
    }
}

#[cfg(test)]
mod rev03_reentrancy_tests {
    use rayon::prelude::*;

    use super::*;
    use crate::datacard::parse;

    /// Regression test for `REV-03`: calling `ToyGeneratorState::metric(model)` directly inside a
    /// `par_iter` on a 2-thread rayon pool 10,000 times must NEVER deadlock via nested `OnceLock`
    /// re-entrancy when `Metric::from_model` runs its own parallel Hessian pass.
    #[test]
    fn toy_generator_state_metric_reentrant_par_iter_never_deadlocks() {
        let card = "\
imax 2
jmax 1
kmax 2
bin          sr     cr
observation  215    400
bin          sr     sr     cr     cr
process      sig    bkg    sig    bkg
process      0      1      0      1
rate         20.0   100.0  0.0    400.0
bnorm lnN    -      1.25   -      -
xtrap lnN    -      1.10   -      1.02
";
        let dc = parse("rev03_metric.txt", card).expect("valid card");
        let model = Model::new(&dc, None).expect("valid model");
        let base_state = ToyGeneratorState::prepare(
            &model,
            &[(model.poi.clone(), 0.0)],
            ToyMode::Frequentist,
            None,
        )
        .expect("prepare");

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .expect("2-thread rayon pool");
        let (tx, rx) = std::sync::mpsc::channel::<usize>();
        let m_clone = model.clone();
        std::thread::spawn(move || {
            let count = pool.install(|| {
                // Exercise fresh uninitialized OnceLock states across 10,000 parallel waves
                // where multiple tasks race on `state.metric(&m_clone)` inside a 2-thread pool.
                let mut total = 0usize;
                for wave in 0..500usize {
                    let state = base_state.with_proposal(
                        base_state.base_params().to_vec(),
                        base_state.expected_counts().to_vec(),
                        base_state.bb_x_hat().to_vec(),
                    );
                    let hits: usize = (0..20usize)
                        .into_par_iter()
                        .map(|_| usize::from(state.metric(&m_clone).is_some()))
                        .sum();
                    assert_eq!(hits, 20, "wave {wave} metric init");
                    total += hits;
                }
                total
            });
            let _ = tx.send(count);
        });
        let total = rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("REV-03 deadlock: ToyGeneratorState::metric hung on 2-thread rayon pool");
        assert_eq!(total, 10_000);
    }
}
