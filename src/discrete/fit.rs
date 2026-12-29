//! Fits that choose the candidate of every slot as well: the envelope over the discrete combinations.

use std::collections::HashMap;

use rayon::prelude::*;

use super::averaging::model_weights;
use super::{branch_and_bound, merge_fixed, DiscreteModel, DiscreteSlot, ModelAveragingMethod};
use crate::fit::FitResult;
use crate::parametric::{fit_parametric_with, ParametricFitOptions};

/// Discrete profiling envelope optimization strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EnvelopeStrategy {
    /// Exact enumeration over all $\prod_s K_s$ active candidate combinations.
    Exhaustive,
    /// CMS Combine's `CascadeMinimizer` discrete coordinate descent (cyclic single-slot sweeps
    /// to a fixed point with deterministic lowest-index tie-breaking).
    CoordDescent,
    /// Depth-first branch-and-bound pruning using per-channel uncoupled lower bounds
    /// (`min_{k_s} [NLL_channel_s + pen_s(k_s)]`), exact *conditional* on each non-convex
    /// per-channel relaxation sub-fit attaining its global minimum via multi-start 1D screening
    /// (with dual warm+cold leaf fits and automatic leaf bound-violation fallback to
    /// [`EnvelopeStrategy::Exhaustive`]; pruned subtrees are not exhaustively audited, `PAR-10`).
    /// Requires $\ge 2$ discrete slots and $> 1$ active combination; otherwise falls back to
    /// `Exhaustive` with an explicit warning.
    BranchAndBound,
    /// Automatic selection: `Exhaustive` when $\prod K_s \le 2048$ (guaranteeing exact envelope
    /// optima and full-space AIC/profile-NLL model-averaging weights), else `CoordDescent`
    /// (heuristic, explicitly flagged).
    #[default]
    Auto,
}

impl EnvelopeStrategy {
    /// Resolve [`EnvelopeStrategy::Auto`] into a concrete solver for `total_combos`.
    pub fn resolve(self, total_combos: usize) -> Self {
        match self {
            Self::Auto if total_combos <= 2048 => Self::Exhaustive,
            Self::Auto => Self::CoordDescent,
            other => other,
        }
    }

    /// Return `true` if this strategy is heuristic (not guaranteed to find the global optimum).
    pub fn is_heuristic(self) -> bool {
        self == Self::CoordDescent
    }
}

/// Result of a discrete-profiled fit ([`fit_discrete`]).
#[derive(Debug, Clone)]
pub struct DiscreteFitResult {
    /// Winning candidate index per discrete slot.
    pub best_combo: Vec<usize>,
    /// Winning candidate name per discrete slot.
    pub best_labels: Vec<String>,
    /// Full [`FitResult`] of the winning candidate combination (with covariance when requested).
    pub best_fit: FitResult,
    /// Minimum penalized NLL: `raw_nll + penalty`.
    pub penalized_nll: f64,
    /// Unpenalized NLL of the winning candidate combination.
    pub raw_nll: f64,
    /// Total discrete profiling penalty $\sum_s c_s N_{\text{param}, s, k_s}$ of the winning combo.
    pub penalty: f64,
    /// Number of full-model candidate combinations evaluated by the solver.
    pub candidates_evaluated: usize,
    /// Per-evaluated-combination record: `(combo, penalized_nll, raw_nll, converged)`.
    pub per_combo_nll: Vec<(Vec<usize>, f64, f64, bool)>,
    /// Normalized penalized profile-NLL model-averaging weights
    /// $w_{\vec k} \propto \exp(-\Delta\mathrm{NLL}_{\text{pen}}(\vec k))$ across all finite
    /// evaluated combinations (`sum == 1.0`), using each slot's configured `correction` factor
    /// (default $c = 0.5$, CMS Combine's `PVAL` scheme; or true Akaike weights when $c = 1.0$).
    /// Does NOT include a Laplace Hessian-determinant or prior-volume Occam factor (`PAR-08`, `REV-25`).
    ///
    /// Exact over the full discrete space iff [`Self::bma_is_exact`] is `true` (`EXT-10`).
    pub bma_weights: Vec<(Vec<usize>, f64)>,
    /// Model-averaging weighting scheme corresponding to [`Self::bma_weights`]:
    /// [`ModelAveragingMethod::PenalizedProfile`] for Combine's default $c = 0.5$ (`PVAL`), or
    /// [`ModelAveragingMethod::Aic`] when all discrete slots use $c = 1.0$ (`REV-25`).
    pub averaging_method: ModelAveragingMethod,
    /// Concrete [`EnvelopeStrategy`] actually executed (after resolving `Auto` and any safety
    /// fallback to `Exhaustive`).
    pub resolved_strategy: EnvelopeStrategy,
    /// `true` when the executed solver is heuristic (i.e. [`EnvelopeStrategy::CoordDescent`]),
    /// meaning the returned combination is a local optimum rather than a guaranteed global minimum.
    pub is_heuristic: bool,
    /// `true` iff `bma_weights` and [`Self::bma_free_energy`] were computed over all active
    /// combinations (`resolved_strategy == EnvelopeStrategy::Exhaustive`). When `false`, model
    /// averaging is restricted to the evaluated subset and depends on the solver strategy (`EXT-10`).
    pub bma_is_exact: bool,
    /// Diagnostic warnings emitted during discrete optimization (e.g., heuristic search,
    /// non-exact subset model averaging, single-slot BnB fallback, or Branch-and-Bound
    /// bound-violation fallback).
    pub warnings: Vec<String>,
}

impl DiscreteFitResult {
    /// Smooth penalized profile-NLL model-averaged effective NLL
    /// $-\ln \sum_{\vec k} \exp(-\mathrm{NLL}_{\text{pen}}(\vec k))$ (without a Laplace
    /// Hessian-determinant Occam factor, `PAR-08`, `REV-25`), evaluated overflow-free via
    /// log-sum-exp over all finite combinations in `per_combo_nll`.
    pub fn bma_free_energy(&self) -> f64 {
        let nlls: Vec<f64> = self.per_combo_nll.iter().map(|entry| entry.1).collect();
        model_weights(&nlls).1
    }

    /// Explicitly labelled alias for [`Self::bma_free_energy`], identifying it as penalized
    /// profile-NLL averaging (Combine's `PVAL` $c = 0.5$ by default, or `AIC` when $c = 1.0$,
    /// without Laplace Hessian-determinant Occam factor, `PAR-08`, `REV-25`).
    pub fn penalized_free_energy(&self) -> f64 {
        self.bma_free_energy()
    }

    /// Explicitly labelled alias for [`Self::bma_weights`], identifying them as penalized
    /// profile-NLL weights (`PAR-08`, `REV-25`).
    pub fn penalized_weights(&self) -> &[(Vec<usize>, f64)] {
        &self.bma_weights
    }

    /// Model-averaging method used to populate [`Self::bma_weights`]:
    /// [`ModelAveragingMethod::PenalizedProfile`] for Combine's default $c = 0.5$ (`PVAL`), or
    /// [`ModelAveragingMethod::Aic`] when all slots use $c = 1.0$. Call
    /// [`model_average_discrete`](super::model_average_discrete) with
    /// [`ModelAveragingMethod::LaplaceEvidence`] for box-integrated Laplace Bayesian evidence
    /// (`REV-25`).
    pub fn model_averaging_method(&self) -> ModelAveragingMethod {
        self.averaging_method
    }
}

/// The fit of one combination.
pub(super) struct ComboFit {
    pub combo: Vec<usize>,
    pub fit: FitResult,
    pub penalty: f64,
    /// NLL plus penalty; infinite if the fit failed.
    pub penalized_nll: f64,
}

impl ComboFit {
    fn new(combo: &[usize], fit: FitResult, penalty: f64) -> Self {
        Self {
            combo: combo.to_vec(),
            penalized_nll: if fit.nll.is_finite() {
                fit.nll + penalty
            } else {
                f64::INFINITY
            },
            fit,
            penalty,
        }
    }

    /// Whether its NLL is lower than that of `other`; if they are equal (to 1e-12), whether its indices come first.
    pub fn is_better_than(&self, other: &Self) -> bool {
        let (nll, best) = (self.penalized_nll, other.penalized_nll);
        if !nll.is_finite() || !best.is_finite() {
            return nll.is_finite();
        }
        nll < best - 1e-12 || ((nll - best).abs() <= 1e-12 && self.combo < other.combo)
    }

    /// Whether another fit can start from its point.
    pub fn is_usable(&self) -> bool {
        self.fit.converged && self.penalized_nll.is_finite()
    }
}

/// The position of the best fit.
pub(super) fn best_of(fits: &[ComboFit]) -> Option<usize> {
    (0..fits.len()).reduce(|best, i| {
        if fits[i].is_better_than(&fits[best]) {
            i
        } else {
            best
        }
    })
}

/// Points to start the fits of single combinations from.
pub(super) type Starts = HashMap<Vec<usize>, Vec<f64>>;

/// The fits of the combinations of a model: what the caller holds, where they start, and how they are made.
#[derive(Clone, Copy)]
pub(super) struct Fitter<'a> {
    pub model: &'a DiscreteModel,
    pub fixed: &'a [(String, f64)],
    pub start: Option<&'a [f64]>,
    pub options: ParametricFitOptions,
}

impl Fitter<'_> {
    /// Fit a combination from `start`, and from the initial values of the model if that does not converge.
    pub fn fit_from(&self, combo: &[usize], start: Option<&[f64]>) -> Result<ComboFit, String> {
        let (model, inactive, penalty) = self.model.materialize(combo)?;
        let fixed = merge_fixed(self.fixed, &inactive);
        let fit_from =
            |start| fit_parametric_with(&model, &fixed, start, &self.options, &crate::quiet);
        let mut fit = fit_from(start)?;
        if start.is_some() && !(fit.converged && fit.nll.is_finite()) {
            let retry = fit_from(None)?;
            if retry.nll.is_finite() && (!fit.nll.is_finite() || retry.nll < fit.nll) {
                fit = retry;
            }
        }
        Ok(ComboFit::new(combo, fit, penalty))
    }

    /// Fit some combinations in parallel, each from its own start if there is one.
    pub fn fit_all(&self, combos: &[Vec<usize>], starts: &Starts) -> Result<Vec<ComboFit>, String> {
        let start = |combo| starts.get(combo).map(Vec::as_slice).or(self.start);
        combos
            .par_iter()
            .map(|combo| self.fit_from(combo, start(combo)))
            .collect()
    }

    /// Fit every combination.
    pub fn exhaustive(&self, starts: &Starts) -> Result<Vec<ComboFit>, String> {
        self.fit_all(&self.model.enumerate_combinations(), starts)
    }

    /// The search of CMS Combine's `CascadeMinimizer`: take the best candidate of one slot after the other until none
    /// changes.
    fn coordinate_descent(&self) -> Result<Vec<ComboFit>, String> {
        let slots = &self.model.slots;
        let mut fits = vec![self.fit_from(&self.model.default_combo(), self.start)?];
        let mut position = HashMap::from([(fits[0].combo.clone(), 0)]);
        let mut best = 0;
        for _ in 0..slots.len().max(1) * 8 {
            let best_before = best;
            for (s, slot) in slots.iter().enumerate() {
                let current = &fits[best];
                let with_candidate = |i| {
                    let mut combo = current.combo.clone();
                    combo[s] = i;
                    combo
                };
                let combos = slot.active_indices().into_iter().map(with_candidate);
                let combos: Vec<Vec<usize>> = combos.collect();
                let is_new = |combo: &&Vec<usize>| !position.contains_key(*combo);
                let new: Vec<Vec<usize>> = combos.iter().filter(is_new).cloned().collect();
                let from_current = Fitter {
                    start: Some(&current.fit.point),
                    ..*self
                };
                for fit in from_current.fit_all(&new, &Starts::new())? {
                    position.insert(fit.combo.clone(), fits.len());
                    fits.push(fit);
                }
                for i in combos.iter().map(|combo| position[combo]) {
                    if fits[i].is_better_than(&fits[best]) {
                        best = i;
                    }
                }
            }
            if best == best_before {
                break;
            }
        }
        Ok(fits)
    }

    /// Find the best combination: it, and all fits on the way. All of them have a covariance with `covariance_of_all`,
    /// otherwise only the best, if the options ask for it.
    pub fn run(
        &self,
        strategy: EnvelopeStrategy,
        starts: &Starts,
        covariance_of_all: bool,
        log: &dyn Fn(&str),
    ) -> Result<(DiscreteFitResult, Vec<ComboFit>), String> {
        let model = self.model;
        model.validate()?;
        if model.slots.is_empty() {
            let fit = fit_parametric_with(&model.base, self.fixed, self.start, &self.options, log)?;
            let fits = vec![ComboFit::new(&[], fit, 0.0)];
            let used = EnvelopeStrategy::Exhaustive;
            return self.conclude(fits, true, used, Vec::new(), &crate::quiet);
        }
        let search = Fitter {
            options: ParametricFitOptions {
                compute_covariance: self.options.compute_covariance && covariance_of_all,
                ..self.options
            },
            ..*self
        };
        let total = model.total_combinations();
        let used = strategy.resolve(total);
        let (fits, used, warnings) = match used {
            EnvelopeStrategy::CoordDescent => {
                let warning = if strategy == EnvelopeStrategy::Auto {
                    format!(
                        "Auto strategy resolved to heuristic CoordDescent for {total} combinations (> 2048); returned winner is a local optimum rather than a guaranteed global minimum"
                    )
                } else {
                    "CoordDescent is a heuristic local search; returned winner is not guaranteed to be the global envelope minimum"
                        .to_string()
                };
                (search.coordinate_descent()?, used, vec![warning])
            }
            EnvelopeStrategy::BranchAndBound => {
                let outcome = branch_and_bound::solve(&search, None)?;
                let used = outcome.strategy();
                (outcome.fits, used, outcome.warnings)
            }
            EnvelopeStrategy::Exhaustive | EnvelopeStrategy::Auto => {
                (search.exhaustive(starts)?, used, Vec::new())
            }
        };
        self.conclude(fits, covariance_of_all, used, warnings, log)
    }

    /// The result of a search that made `fits`; the best is fitted again if the options ask for a covariance that it
    /// does not have yet.
    pub fn conclude(
        &self,
        mut fits: Vec<ComboFit>,
        have_covariance: bool,
        resolved_strategy: EnvelopeStrategy,
        mut warnings: Vec<String>,
        log: &dyn Fn(&str),
    ) -> Result<(DiscreteFitResult, Vec<ComboFit>), String> {
        let best = best_of(&fits).ok_or("no discrete combination was fitted")?;
        if self.options.compute_covariance && !have_covariance {
            fits[best] = self.fit_from(&fits[best].combo, Some(&fits[best].fit.point))?;
        }
        let total = self.model.total_combinations();
        let n_fits = fits.len();
        let is_exact = resolved_strategy == EnvelopeStrategy::Exhaustive;
        if !is_exact {
            warnings.push(format!(
                "BMA weights and free energy were computed over the {n_fits}/{total} combinations evaluated by {resolved_strategy:?} and are not exact over the full discrete space; use EnvelopeStrategy::Exhaustive for exact BMA"
            ));
        }

        let mut in_order: Vec<&ComboFit> = fits.iter().collect();
        in_order.sort_by(|a, b| a.combo.cmp(&b.combo));
        let nlls: Vec<f64> = in_order.iter().map(|fit| fit.penalized_nll).collect();
        let combos = in_order.iter().map(|fit| fit.combo.clone());
        let bma_weights = combos.zip(model_weights(&nlls).0).collect();
        let entry = |f: &&ComboFit| (f.combo.clone(), f.penalized_nll, f.fit.nll, f.fit.converged);
        let per_combo_nll = in_order.iter().map(entry).collect();
        let slots = &self.model.slots;
        let is_aic = |slot: &DiscreteSlot| (slot.correction - 1.0).abs() <= 1e-12;
        let averaging_method = if !slots.is_empty() && slots.iter().all(is_aic) {
            ModelAveragingMethod::Aic
        } else {
            ModelAveragingMethod::PenalizedProfile
        };

        let best = &fits[best];
        let best_labels = self.model.combo_names(&best.combo);
        log(&format!(
            "discrete fit ({resolved_strategy:?}): winner [{}] pen_nll={:.6} (raw={:.6} + pen={:.3}), evaluated {n_fits}/{total}",
            best_labels.join(" / "),
            best.penalized_nll,
            best.fit.nll,
            best.penalty
        ));
        for warning in &warnings {
            log(&format!("  warning: {warning}"));
        }
        let result = DiscreteFitResult {
            best_combo: best.combo.clone(),
            best_labels,
            best_fit: best.fit.clone(),
            penalized_nll: best.penalized_nll,
            raw_nll: best.fit.nll,
            penalty: best.penalty,
            candidates_evaluated: n_fits,
            per_combo_nll,
            bma_weights,
            averaging_method,
            resolved_strategy,
            is_heuristic: resolved_strategy.is_heuristic(),
            bma_is_exact: is_exact,
            warnings,
        };
        Ok((result, fits))
    }
}

/// Fit a [`DiscreteModel`] over all active discrete combinations using `strategy` with default
/// [`ParametricFitOptions`] (covariance computed on the winning combination).
pub fn fit_discrete(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    strategy: EnvelopeStrategy,
    log: &dyn Fn(&str),
) -> Result<DiscreteFitResult, String> {
    let options = ParametricFitOptions::default();
    fit_discrete_with(model, fixed, None, &options, strategy, log)
}

/// Fit a [`DiscreteModel`] with explicit start hint and [`ParametricFitOptions`].
pub fn fit_discrete_with(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    start_hint: Option<&[f64]>,
    fit_opts: &ParametricFitOptions,
    strategy: EnvelopeStrategy,
    log: &dyn Fn(&str),
) -> Result<DiscreteFitResult, String> {
    let fitter = Fitter {
        model,
        fixed,
        start: start_hint,
        options: *fit_opts,
    };
    let (result, _) = fitter.run(strategy, &Starts::new(), false, log)?;
    Ok(result)
}
