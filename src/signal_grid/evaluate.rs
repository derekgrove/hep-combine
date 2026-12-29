//! All results of one signal point.

use std::time::Instant;

use super::background::{Asimov, AsimovBackground, Backgrounds, SharedBackgroundCache};
use super::best_fit::{fit_asimov, fit_signal, poi_error};
use super::points::SignalYields;
use super::{SignalGridOptions, SignalGridPointResult, SignalPointSpec};
use crate::error::{EngineError, EngineResult};
use crate::fit::{minimize_typed, Metric, MinimizeResult};
use crate::likelihood::{
    asimov_range, data_range, excess, expected_limits, improves, observed_limit,
    significance_range, validate_cl_typed, ProfileCache,
};
use crate::model::Model;
use crate::pyfmt::g;
use crate::stats::LimitsOptions;

/// The results for the signal yields `signal` of the point `spec`.
pub(super) fn evaluate_point(
    cache: &SharedBackgroundCache,
    spec: &SignalPointSpec,
    signal: &SignalYields<'_>,
    opts: &SignalGridOptions,
) -> SignalGridPointResult {
    let start = Instant::now();
    let mut result = SignalGridPointResult::new(spec);
    if signal.rates.iter().all(|&rate| rate == 0.0) {
        let none = opts.compute_significance.then_some(0.0);
        result.expected_significance_prefit = none;
        if !opts.blind {
            result.observed_significance = none;
            result.expected_significance_postfit = none;
        }
        result.converged = !opts.compute_limits;
        result.diagnostic =
            Some("zero signal yield across all signal cells; exclusion limits undefined".into());
    } else {
        let model = signal.applied_to(&cache.model, &cache.signal_cells);
        let of_this_point;
        let backgrounds = if cache.backgrounds.suffice_for(opts) {
            Ok(&cache.backgrounds)
        } else {
            of_this_point = Backgrounds::new(&model, opts);
            of_this_point.as_ref()
        };
        match backgrounds {
            Ok(backgrounds) => {
                let mut point = Point {
                    opts,
                    model: &model,
                    backgrounds,
                    has_formulas_of_r: cache.has_formulas_of_r,
                    one_sided: &cache.one_sided,
                    notes: backgrounds.warning.iter().cloned().collect(),
                    result,
                };
                point.evaluate();
                result = point.result;
                if !point.notes.is_empty() {
                    result.diagnostic = Some(point.notes.join("; "));
                }
            }
            Err(error) => {
                result.converged = false;
                result.diagnostic = Some(error.to_string());
            }
        }
    }
    result.elapsed_ms = start.elapsed().as_secs_f64() * 1e3;
    result
}

/// The best fit with r fixed, from a point near it.
///
/// The likelihood can have more minima: with the nuisance parameters `one_sided` on the other side of their nominal
/// values, and, of rateParams that can replace each other, with another one at its bound.
fn fit_at(
    model: &Model,
    r: f64,
    near: &[f64],
    metric: Option<&Metric>,
    one_sided: &[usize],
) -> EngineResult<MinimizeResult> {
    let fixed = [(model.poi.clone(), r)];
    let mut best = minimize_typed(model, &fixed, Some(near), metric)?;
    let mut mirrored = best.point.clone();
    for &k in one_sided {
        let (lo, hi) = model.bounds[k];
        mirrored[k] = (2.0 * model.initial[k] - mirrored[k]).max(lo).min(hi);
    }
    let mut starts = Vec::new();
    if !one_sided.is_empty() {
        starts.push((Some(mirrored.as_slice()), metric));
    }
    if !best.at_bound.is_empty() {
        starts.push((None, None));
    }
    for (start, metric) in starts {
        if let Ok(other) = minimize_typed(model, &fixed, start, metric) {
            let evaluations = best.evaluations + other.evaluations;
            if improves(other.nll, best.nll, 1e-7) {
                best = other;
            }
            best.evaluations = evaluations;
        }
    }
    if !best.nll.is_finite() {
        return Err(EngineError::non_finite(
            "signal_grid",
            format!("the fit at r = {} has no finite NLL", g(r, 6)),
        ));
    }
    Ok(best)
}

struct Point<'a> {
    opts: &'a SignalGridOptions,
    /// The base model with the signal of the point.
    model: &'a Model,
    backgrounds: &'a Backgrounds,
    has_formulas_of_r: bool,
    one_sided: &'a [usize],
    result: SignalGridPointResult,
    notes: Vec<String>,
}

type Profile<'m> = ProfileCache<'m, Model>;

impl<'a> Point<'a> {
    /// The value of a finite result; if there is none, a note on `what` failed.
    fn finite(&mut self, what: &str, result: EngineResult<f64>) -> Option<f64> {
        let value = self.done(what, result)?;
        if !value.is_finite() {
            self.fail(format!("{what} is not finite"));
        }
        Some(value).filter(|value| value.is_finite())
    }

    fn done<T>(&mut self, what: &str, result: EngineResult<T>) -> Option<T> {
        result
            .map_err(|error| self.fail(format!("{what}: {error}")))
            .ok()
    }

    fn fail(&mut self, note: String) {
        self.result.converged = false;
        self.notes.push(note);
    }

    fn evaluate(&mut self) {
        let opts = self.opts;
        let limits = &opts.limits_options;
        let blind_limits = opts.blind || limits.blind;
        let wants_observed_limit = opts.compute_limits && !blind_limits && !limits.expected_only;

        // The data are fitted once for all results that allow r the same range.
        let limit_model = wants_observed_limit
            .then(|| data_range(self.model, limits.qtilde))
            .and_then(|model| self.done("observed limit", model));
        let mut data = limit_model.as_ref().and_then(|model| self.fit_data(model));
        if opts.compute_limits {
            let limits = self.limits(blind_limits, data.as_mut());
            self.done("limits", limits);
        }
        if opts.compute_significance {
            self.significances(data.as_mut());
        } else if !opts.compute_limits {
            data = self.fit_data(self.model);
        }
        self.result.eval_count += data.map_or(0, |data| data.evaluations());
    }

    /// The profile of the data in the range that r has in `model`. The first one gives the best fit of the point.
    fn fit_data<'m>(&mut self, model: &'m Model) -> Option<Profile<'m>> {
        let (background, _) = self.backgrounds.data.as_ref()?;
        let nuisances = background.nuisances.as_ref();
        let second_start = self.has_formulas_of_r.then_some(model.initial.as_slice());
        let fitted = fit_signal(model, &background.point, nuisances, second_start);
        let (mut profile, note) = self.done("observed data fit", fitted)?;
        profile.remember(0.0, background.nll, &background.point);
        self.notes.extend(note);
        if self.result.r_hat.is_none() {
            self.result.r_hat = Some(profile.best_r());
            match poi_error(&profile) {
                Ok(error) => {
                    self.result.r_err = Some(error);
                    profile.set_width(error);
                }
                Err(note) => self.notes.extend(note),
            }
        }
        Some(profile)
    }

    /// The background-only Asimov dataset with nominal or fitted nuisance parameters.
    fn background(&self, prefit: bool) -> EngineResult<&'a AsimovBackground> {
        let backgrounds = self.backgrounds;
        let background = if prefit {
            backgrounds.prefit.as_ref()
        } else {
            backgrounds.data.as_ref().map(|(_, asimov)| asimov)
        };
        background.ok_or_else(|| EngineError::internal("signal_grid: no background-only dataset"))
    }

    /// The Asimov dataset with the signal `r`, and the parameters that it was made with.
    fn asimov(
        &self,
        r: f64,
        prefit: bool,
        data: Option<&Profile<'_>>,
    ) -> EngineResult<(Asimov, Vec<f64>)> {
        if prefit {
            let truth = self.model.nominal(r);
            return Ok((Asimov::nominal(self.model, &truth), truth));
        }
        let background = &self.background(prefit)?.fit.point;
        let truth = if r == 0.0 {
            background.clone()
        } else {
            let start = data.map_or(background.as_slice(), |data| data.solution_near(r));
            fit_at(
                self.model,
                r,
                start,
                data.and_then(ProfileCache::metric),
                self.one_sided,
            )?
            .point
        };
        Ok((Asimov::fitted(self.model, &truth), truth))
    }

    /// The expected limits, and the observed one if there is a profile of the `data`.
    fn limits(&mut self, prefit: bool, data: Option<&mut Profile<'_>>) -> EngineResult<()> {
        let opts = LimitsOptions {
            blind: prefit,
            ..self.opts.limits_options
        };
        let alpha = validate_cl_typed(opts.cl)?;
        let AsimovBackground { asimov, fit } = self.background(prefit)?;
        let model = asimov_range(&asimov.applied_to(self.model), 0.0, opts.qtilde)?;
        let mut without_signal =
            fit_asimov(&model, &fit.point, asimov.is_exact, fit.nuisances.as_ref())?;

        if !opts.observed_only {
            let expected = if opts.signal_for_expected == 0.0 {
                expected_limits(&mut without_signal, &opts, alpha, &crate::quiet)
            } else {
                self.expected_limits_with_signal(&opts, alpha, data.as_deref())
            };
            match self.done("expected limits", expected) {
                Some(limits) if limits.iter().all(|limit| limit.is_finite()) => {
                    self.result.expected_limits = Some(limits);
                }
                Some(_) => self.fail("expected limits are not finite".into()),
                None => {}
            }
        }
        if let Some(data) = data {
            let median = self
                .result
                .expected_limits
                .map_or(f64::NAN, |limits| limits[2]);
            let background = &mut without_signal;
            let limit = observed_limit(data, background, &opts, alpha, median, &crate::quiet);
            self.result.observed_limit = self.finite("observed limit", limit);
        }
        self.result.eval_count += without_signal.evaluations();
        Ok(())
    }

    fn expected_limits_with_signal(
        &mut self,
        opts: &LimitsOptions,
        alpha: f64,
        data: Option<&Profile<'_>>,
    ) -> EngineResult<[f64; 5]> {
        let r = opts.signal_for_expected;
        let (asimov, truth) = self.asimov(r, opts.blind, data)?;
        let model = asimov_range(&asimov.applied_to(self.model), r, opts.qtilde)?;
        let nuisances = self.background(opts.blind)?.fit.nuisances.as_ref();
        let mut profile = fit_asimov(&model, &truth, asimov.is_exact, nuisances)?;
        let limits = expected_limits(&mut profile, opts, alpha, &crate::quiet);
        self.result.eval_count += profile.evaluations();
        limits
    }

    /// The observed and expected significances. `limit_data` is the profile of the data for the limits.
    fn significances(&mut self, limit_data: Option<&mut Profile<'_>>) {
        let opts = &self.opts.significance_options;
        let prefit = self.expected_significance(true, None);
        self.result.expected_significance_prefit =
            self.finite("pre-fit expected significance", prefit);
        if self.opts.blind {
            return;
        }

        let model = significance_range(self.model, opts);
        let Some(model) = self.done("observed significance", model) else {
            return;
        };
        let poi = model.primary_poi();
        let has_range = |data: &&mut Profile<'_>| data.backend().bounds[poi] == model.bounds[poi];
        if let Some(data) = limit_data.filter(has_range) {
            self.significances_with(data);
        } else if let Some(mut data) = self.fit_data(&model) {
            self.significances_with(&mut data);
            self.result.eval_count += data.evaluations();
        }
    }

    /// The significances that need the data, from their profile.
    fn significances_with(&mut self, data: &mut Profile<'_>) {
        let z = self.significance(data, None);
        self.result.observed_significance = self.finite("observed significance", z);
        let postfit = self.expected_significance(false, Some(data));
        self.result.expected_significance_postfit =
            self.finite("post-fit expected significance", postfit);
    }

    fn expected_significance(
        &mut self,
        prefit: bool,
        data: Option<&Profile<'_>>,
    ) -> EngineResult<f64> {
        let opts = &self.opts.significance_options;
        let (asimov, truth) = self.asimov(opts.expect_signal, prefit, data)?;
        let model = significance_range(&asimov.applied_to(self.model), opts)?;
        let background = &self.background(prefit)?.fit;
        let nuisances = background.nuisances.as_ref();
        let mut profile = fit_asimov(&model, &truth, asimov.is_exact, nuisances)?;
        let z = self.significance(&mut profile, Some(&background.point));
        self.result.eval_count += profile.evaluations();
        z
    }

    /// The significance of the best fit of `profile`. The fit of the null hypothesis starts from the parameters of the
    /// `background` where the NLL is lower there than near that best fit.
    fn significance(
        &mut self,
        profile: &mut Profile<'_>,
        background: Option<&[f64]>,
    ) -> EngineResult<f64> {
        let opts = &self.opts.significance_options;
        let null = opts.signal_for_significance;
        let model = profile.backend();
        let nll_from = |start: &[f64]| {
            let mut point = start.to_vec();
            point[model.primary_poi()] = null;
            model.nll(&point)
        };
        let near = profile.solution_near(null);
        let start = background
            .filter(|background| improves(nll_from(background), nll_from(near), 0.0))
            .unwrap_or(near);
        if let Ok(fitted) = fit_at(model, null, start, profile.metric(), self.one_sided) {
            self.result.eval_count += fitted.evaluations;
            profile.remember(null, fitted.nll, &fitted.point);
        }
        excess(profile, opts).map(|(_, z)| z)
    }
}
