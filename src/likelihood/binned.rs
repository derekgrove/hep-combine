//! The binned [`Model`] as a [`ProfileableLikelihood`], and its post-fit Asimov datasets.

use std::sync::Arc;

use super::{append_fixed, Likelihood, ProfileFit, ProfileableLikelihood};
use crate::error::{EngineError, EngineResult};
use crate::fit::{fit, minimize_typed, Metric};
use crate::model::{Model, YieldScale};
use crate::pyfmt::g;

impl Likelihood for Model {
    fn param_names(&self) -> &[String] {
        &self.names
    }

    fn param_bounds(&self) -> &[(f64, f64)] {
        &self.bounds
    }

    fn param_initial(&self) -> &[f64] {
        &self.initial
    }

    fn primary_poi_index(&self) -> usize {
        self.primary_poi()
    }

    fn primary_poi_name(&self) -> &str {
        &self.poi
    }

    fn poi_indices(&self) -> Vec<usize> {
        if self.pois.is_empty() {
            vec![self.primary_poi()]
        } else {
            self.pois.clone()
        }
    }

    fn nll(&self, params: &[f64]) -> f64 {
        Model::nll(self, params)
    }

    fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>) {
        Model::nll_and_grad(self, params)
    }

    fn hvp(&self, params: &[f64], v: &[f64]) -> Option<Vec<f64>> {
        if self.exotic_constraints.is_empty() {
            Some(crate::krylov::hvp(self, params, v))
        } else {
            Some(self.eval_dual(params, v).2)
        }
    }

    fn low_count_regime_summary(&self, params: &[f64]) -> Option<(f64, usize, f64, f64)> {
        if self.bins.is_empty() || params.len() != self.names.len() {
            return None;
        }
        let poi = self.primary_poi();
        let mut signal_rate = vec![0.0_f64; self.bins.len()];
        for (cell, &rate) in self.rate.iter().enumerate() {
            let scales_with_signal = self.is_signal[cell]
                || matches!(self.cell_yield_scale[cell], YieldScale::Param(k) if k == poi)
                || matches!(self.cell_yield_scale[cell], YieldScale::Expr(_));
            if scales_with_signal && rate.abs() > 0.0 {
                signal_rate[self.cell_bin[cell]] += rate.abs();
            }
        }
        let (expected, _) = self.expected(params);
        let mut min_expected = f64::INFINITY;
        let mut total_expected = 0.0;
        let mut signal_weighted = 0.0;
        let mut total_signal = 0.0;
        let mut low_bins = 0;
        for (bin, &signal) in signal_rate.iter().enumerate() {
            if self.channel_mask[bin] || signal <= 0.0 {
                continue;
            }
            let mu = expected[bin].max(0.0);
            min_expected = min_expected.min(mu);
            total_expected += mu;
            signal_weighted += signal * mu;
            total_signal += signal;
            low_bins += usize::from(mu < 5.0);
        }
        (total_signal > 0.0 && min_expected.is_finite()).then(|| {
            (
                min_expected,
                low_bins,
                total_expected,
                signal_weighted / total_signal,
            )
        })
    }
}

impl ProfileableLikelihood for Model {
    fn fit_free(
        &self,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<ProfileFit, String> {
        self.fit_free_typed(extra_fixed, start)
            .map_err(String::from)
    }

    fn fit_fixed_poi(
        &self,
        poi_name: &str,
        r: f64,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<ProfileFit, String> {
        self.fit_fixed_poi_with_metric_typed(poi_name, r, extra_fixed, start, None)
            .map_err(String::from)
    }

    fn with_poi_bounds(&self, lower: f64, upper: f64) -> Result<Self, String> {
        let mut model = self.clone();
        let poi = model.primary_poi();
        model.bounds[poi] = (lower, upper);
        Ok(model)
    }

    fn generate_asimov_at(
        &self,
        mu0: f64,
        prefit: bool,
        log: &dyn Fn(&str),
    ) -> Result<Self, String> {
        self.generate_asimov_at_typed(mu0, prefit, log)
            .map_err(String::from)
    }

    fn build_metric(
        &self,
        best: &ProfileFit,
        extra_fixed: &[(String, f64)],
    ) -> Option<Arc<Metric>> {
        Metric::from_model(self, &best.point, extra_fixed).map(Arc::new)
    }

    fn nominal_start_at(&self, poi_name: &str, r: f64) -> Option<Vec<f64>> {
        let profiled = self.param_index(poi_name)?;
        let primary = self.primary_poi();
        let mut start = self.nominal(r);
        if profiled != primary {
            start[primary] = self.initial[primary];
            start[profiled] = r;
        }
        // Only a dataset whose global observables were moved has another start than the initial values.
        let differs = start
            .iter()
            .zip(&self.initial)
            .enumerate()
            .any(|(k, (&a, &b))| k != profiled && (a - b).abs() > 1e-12);
        differs.then_some(start)
    }

    fn fit_free_typed(
        &self,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> EngineResult<ProfileFit> {
        let result = fit(self, extra_fixed, start, &crate::quiet)?;
        Ok(ProfileFit::from_fit(result))
    }

    fn fit_free_fast_typed(
        &self,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
        metric: Option<&Metric>,
    ) -> EngineResult<ProfileFit> {
        let min = minimize_typed(self, extra_fixed, start, metric)?;
        Ok(ProfileFit::from_minimum(self, extra_fixed, min))
    }

    fn fit_fixed_poi_with_metric_typed(
        &self,
        poi_name: &str,
        r: f64,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
        metric: Option<&Metric>,
    ) -> EngineResult<ProfileFit> {
        let fixed = append_fixed(extra_fixed, poi_name, r);
        self.fit_free_fast_typed(&fixed, start, metric)
    }

    fn generate_asimov_at_typed(
        &self,
        mu0: f64,
        prefit: bool,
        log: &dyn Fn(&str),
    ) -> EngineResult<Self> {
        if !mu0.is_finite() {
            return Err(EngineError::invalid_argument(
                "asimov",
                format!("Asimov target signal strength must be finite, got {mu0}"),
            ));
        }
        if prefit {
            return Ok(crate::stats::asimov_signal(self, mu0));
        }
        let fitted = ConditionalFit::new(self, &[(self.poi.clone(), mu0)])?;
        if !fitted.nll.is_finite() {
            return Err(EngineError::non_finite(
                "",
                format!(
                    "cannot construct Asimov dataset at {} = {}: non-finite NLL",
                    self.poi,
                    g(mu0, 6)
                ),
            ));
        }
        let (counts, mc_stat) = self.expected(&fitted.point);
        let observables = observables_moved_to(self, &fitted.point);
        let which = if mu0 == 0.0 {
            "  Asimov dataset: background-only fit to the data".to_string()
        } else {
            format!(
                "  Asimov dataset (r = {}): conditional fit to the data",
                g(mu0, 4)
            )
        };
        log(&format!(
            "{which} (NLL {:.4}, {})",
            fitted.nll,
            fitted.status()
        ));
        Ok(self.with_data(Some(counts), Some(observables), Some(mc_stat)))
    }
}

/// Up to this many parameters, the nuisance values of an Asimov dataset come from a complete fit rather than from a
/// single minimization.
const FULL_FIT_PARAMETERS: usize = 400;

/// The fit of the data that gives a post-fit Asimov dataset its nuisance values.
pub(super) struct ConditionalFit {
    pub(super) point: Vec<f64>,
    pub(super) nll: f64,
    converged: bool,
}

impl ConditionalFit {
    pub(super) fn new(model: &Model, fixed: &[(String, f64)]) -> EngineResult<Self> {
        if model.names.len() <= FULL_FIT_PARAMETERS {
            if let Ok(full) = fit(model, fixed, None, &crate::quiet) {
                if full.nll.is_finite() {
                    return Ok(Self {
                        point: full.point,
                        nll: full.nll,
                        converged: full.converged,
                    });
                }
            }
        }
        let min = minimize_typed(model, fixed, None, None)?;
        Ok(Self {
            point: min.point,
            nll: min.nll,
            converged: min.converged,
        })
    }

    pub(super) fn status(&self) -> &'static str {
        if self.converged {
            "converged"
        } else {
            "did not converge"
        }
    }
}

/// The global observables of `model` moved to where the parameter values `point` are the most likely ones, each
/// within its range: what the dataset of a post-fit (`--toysFrequentist`) Asimov calculation has.
pub(crate) fn observables_moved_to(model: &Model, point: &[f64]) -> Vec<f64> {
    let mut observables = model.gobs.clone();
    let constrained = model.constraints.iter().map(|c| c.index);
    for k in constrained.chain(model.poisson.iter().copied()) {
        if !model.is_constraint_ignored(k) {
            observables[k] = point[k].clamp(model.gobs_bounds[k].0, model.gobs_bounds[k].1);
        }
    }
    for constraint in &model.exotic_constraints {
        let k = constraint.param_idx();
        if !model.is_constraint_ignored(k) {
            if let Some(moved) = constraint.asimov_gobs_for_param(point[k], model.gobs_bounds[k]) {
                observables[k] = moved;
            }
        }
    }
    observables
}
