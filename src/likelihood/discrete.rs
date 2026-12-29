//! The [`DiscreteModel`] as a [`ProfileableLikelihood`]: at every point the likelihood is that of the best combination
//! of discrete choices, with its penalty (the envelope).

use super::{append_fixed, Likelihood, ProfileFit, ProfileableLikelihood};
use crate::discrete::{fit_discrete_with, DiscreteFitResult, DiscreteModel, EnvelopeStrategy};
use crate::error::{EngineError, EngineResult};
use crate::parametric::{ParametricFitOptions, ParametricModel};
use crate::pyfmt::g;

/// Up to this many combinations, [`Envelope::best_combination`] evaluates them all.
const EXHAUSTIVE_COMBINATIONS: usize = 2048;
/// Sweeps over the slots before [`Envelope::best_combination`] stops improving a combination.
const MAX_SWEEPS: usize = 8;
/// Penalized NLLs closer than this are a tie, which the lowest index wins.
const TIE: f64 = 1e-12;

/// The penalized NLL of the combinations of a model at a point.
struct Envelope<'m> {
    model: &'m DiscreteModel,
    params: &'m [f64],
}

impl Envelope<'_> {
    /// NLL plus penalty of a combination, infinite where either is not finite.
    fn penalized_nll(&self, combination: &[usize]) -> f64 {
        let Ok((model, _, penalty)) = self.model.materialize(combination) else {
            return f64::INFINITY;
        };
        let penalized = model.nll(self.params) + penalty;
        if penalized.is_finite() {
            penalized
        } else {
            f64::INFINITY
        }
    }

    /// The combination with the lowest penalized NLL, if any has a finite one. With too many combinations to try them
    /// all, each slot in turn takes its best candidate, starting from the default combination, until none changes:
    /// exact when the slots are in different channels (`INF-10`).
    fn best_combination(&self) -> (f64, Option<Vec<usize>>) {
        let mut best = f64::INFINITY;
        let mut winner = None;
        if self.model.total_combinations() <= EXHAUSTIVE_COMBINATIONS {
            for combination in self.model.enumerate_combinations() {
                let penalized = self.penalized_nll(&combination);
                if penalized < best - TIE {
                    best = penalized;
                    winner = Some(combination);
                }
            }
            return (best, winner);
        }

        let mut current = self.model.default_combo();
        best = self.penalized_nll(&current);
        for _ in 0..MAX_SWEEPS {
            let mut changed = false;
            for (slot, choices) in self.model.slots.iter().enumerate() {
                let before = current[slot];
                for candidate in choices.active_indices() {
                    if candidate == before {
                        continue;
                    }
                    let mut trial = current.clone();
                    trial[slot] = candidate;
                    let penalized = self.penalized_nll(&trial);
                    let tie = (penalized - best).abs() <= TIE && candidate < current[slot];
                    if penalized < best - TIE || tie {
                        best = penalized;
                        current = trial;
                    }
                }
                changed |= current[slot] != before;
            }
            if !changed {
                break;
            }
        }
        (best, best.is_finite().then_some(current))
    }
}

impl Likelihood for DiscreteModel {
    fn param_names(&self) -> &[String] {
        self.base.param_names()
    }

    fn param_bounds(&self) -> &[(f64, f64)] {
        self.base.param_bounds()
    }

    fn param_initial(&self) -> &[f64] {
        self.base.param_initial()
    }

    fn primary_poi_index(&self) -> usize {
        self.base.primary_poi_index()
    }

    fn primary_poi_name(&self) -> &str {
        <ParametricModel as Likelihood>::primary_poi_name(&self.base)
    }

    fn poi_indices(&self) -> Vec<usize> {
        self.base.poi_indices()
    }

    fn nll(&self, params: &[f64]) -> f64 {
        if self.slots.is_empty() {
            return self.base.nll(params);
        }
        let envelope = Envelope {
            model: self,
            params,
        };
        envelope.best_combination().0
    }

    /// The gradient is that of the best combination.
    fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>) {
        if self.slots.is_empty() {
            return self.base.nll_and_grad(params);
        }
        let envelope = Envelope {
            model: self,
            params,
        };
        let (best, winner) = envelope.best_combination();
        if let Some(Ok((model, _, penalty))) = winner.map(|winner| self.materialize(&winner)) {
            let (nll, gradient) = model.nll_and_grad(params);
            if nll.is_finite() {
                return (nll + penalty, gradient);
            }
        }
        (best, vec![f64::NAN; params.len()])
    }

    fn validate_likelihood_typed(&self) -> EngineResult<()> {
        self.validate()
            .and_then(|()| self.base.primary_poi_name().map(|_| ()))
            .map_err(|e| EngineError::invalid_argument("discrete", e))
    }
}

impl DiscreteModel {
    fn fit_with(
        &self,
        strategy: EnvelopeStrategy,
        fixed: &[(String, f64)],
        start: Option<&[f64]>,
        log: &dyn Fn(&str),
    ) -> Result<DiscreteFitResult, String> {
        let options = ParametricFitOptions {
            compute_covariance: false,
            ..ParametricFitOptions::default()
        };
        fit_discrete_with(self, fixed, start, &options, strategy, log)
    }

    fn fit_profile(
        &self,
        strategy: EnvelopeStrategy,
        fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<ProfileFit, String> {
        let fitted = self.fit_with(strategy, fixed, start, &crate::quiet)?;
        let label = (!fitted.best_labels.is_empty()).then(|| fitted.best_labels.join(" / "));
        Ok(ProfileFit {
            nll: fitted.penalized_nll,
            point: fitted.best_fit.point.clone(),
            result: fitted.best_fit,
            label,
        })
    }

    fn asimov_with(
        &self,
        strategy: EnvelopeStrategy,
        mu0: f64,
        prefit: bool,
        log: &dyn Fn(&str),
    ) -> Result<Self, String> {
        if prefit {
            return self.with_asimov_from(&self.default_combo(), &self.base.nominal(mu0));
        }
        let fixed = [(self.base.primary_poi_name()?.to_string(), mu0)];
        let fitted = self.fit_with(strategy, &fixed, None, log)?;
        if !fitted.penalized_nll.is_finite() {
            return Err(format!(
                "discrete Asimov conditional fit at r = {} failed ({})",
                g(mu0, 6),
                fitted.best_fit.message
            ));
        }
        if mu0 == 0.0 {
            log(&format!(
                "  Asimov B-only generator: winner [{}] pen_nll={:.6}",
                fitted.best_labels.join(" / "),
                fitted.penalized_nll
            ));
        }
        self.with_asimov_from(&fitted.best_combo, &fitted.best_fit.point)
    }
}

impl ProfileableLikelihood for DiscreteModel {
    fn fit_free(
        &self,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<ProfileFit, String> {
        self.fit_profile(EnvelopeStrategy::Auto, extra_fixed, start)
    }

    fn fit_fixed_poi(
        &self,
        poi_name: &str,
        r: f64,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<ProfileFit, String> {
        self.fit_free(&append_fixed(extra_fixed, poi_name, r), start)
    }

    fn with_poi_bounds(&self, lower: f64, upper: f64) -> Result<Self, String> {
        let mut model = self.clone();
        let poi = model.base.primary_poi()?;
        model.base.bounds[poi] = (lower, upper);
        Ok(model)
    }

    fn generate_asimov_at(
        &self,
        mu0: f64,
        prefit: bool,
        log: &dyn Fn(&str),
    ) -> Result<Self, String> {
        self.asimov_with(EnvelopeStrategy::Auto, mu0, prefit, log)
    }

    fn widen_upper_bound_for_limits(&self) -> bool {
        true
    }
}

/// A [`DiscreteModel`] whose fits all find the best combination with a given [`EnvelopeStrategy`] (the model on its
/// own uses [`EnvelopeStrategy::Auto`]).
#[derive(Debug, Clone)]
pub struct DiscreteLikelihood {
    /// Underlying discrete-profiling model.
    pub model: DiscreteModel,
    /// Envelope optimization strategy used for every free and fixed-POI fit.
    pub strategy: EnvelopeStrategy,
}

impl DiscreteLikelihood {
    /// Construct a [`DiscreteLikelihood`] wrapping `model` with explicit `strategy`.
    pub fn new(model: DiscreteModel, strategy: EnvelopeStrategy) -> Self {
        Self { model, strategy }
    }
}

impl Likelihood for DiscreteLikelihood {
    fn param_names(&self) -> &[String] {
        self.model.param_names()
    }

    fn param_bounds(&self) -> &[(f64, f64)] {
        self.model.param_bounds()
    }

    fn param_initial(&self) -> &[f64] {
        self.model.param_initial()
    }

    fn primary_poi_index(&self) -> usize {
        self.model.primary_poi_index()
    }

    fn primary_poi_name(&self) -> &str {
        self.model.primary_poi_name()
    }

    fn poi_indices(&self) -> Vec<usize> {
        self.model.poi_indices()
    }

    fn nll(&self, params: &[f64]) -> f64 {
        self.model.nll(params)
    }

    fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>) {
        self.model.nll_and_grad(params)
    }

    fn validate_likelihood_typed(&self) -> EngineResult<()> {
        self.model.validate_likelihood_typed()
    }
}

impl ProfileableLikelihood for DiscreteLikelihood {
    fn fit_free(
        &self,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<ProfileFit, String> {
        self.model.fit_profile(self.strategy, extra_fixed, start)
    }

    fn fit_fixed_poi(
        &self,
        poi_name: &str,
        r: f64,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<ProfileFit, String> {
        self.fit_free(&append_fixed(extra_fixed, poi_name, r), start)
    }

    fn with_poi_bounds(&self, lower: f64, upper: f64) -> Result<Self, String> {
        let model = self.model.with_poi_bounds(lower, upper)?;
        Ok(Self::new(model, self.strategy))
    }

    fn generate_asimov_at(
        &self,
        mu0: f64,
        prefit: bool,
        log: &dyn Fn(&str),
    ) -> Result<Self, String> {
        let model = self.model.asimov_with(self.strategy, mu0, prefit, log)?;
        Ok(Self::new(model, self.strategy))
    }

    fn widen_upper_bound_for_limits(&self) -> bool {
        true
    }
}
