//! Bias study: how the envelope and every fixed combination recover a signal injected into toys (`G2.06`,
//! `REV-STAT-13`).

use std::collections::HashMap;

use rayon::prelude::*;

use super::envelope::twice_above;
use super::fit::{ComboFit, EnvelopeStrategy, Fitter, Starts};
use super::{
    derive_toy_seed, poi_and_error, BiasCellSummary, BiasStudyConfig, BiasStudyResult, BiasVerdict,
    DiscreteModel,
};
use crate::error::{EngineError, EngineResult};
use crate::fit::Rng;
use crate::multidim::{DELTA_NLL_1SIGMA, DELTA_NLL_95_1D};
use crate::parametric::ParametricFitOptions;
use crate::roots::brentq;

/// The largest number of steps, and of bisections, to find a bracket for an error.
const MAX_STEPS: usize = 16;

impl Default for BiasStudyConfig {
    fn default() -> Self {
        Self {
            truth_combos: Vec::new(),
            fit_fixed_combos: true,
            injected_signals: vec![0.0, 1.0],
            n_toys: 200,
            seed: 42,
            strategy: EnvelopeStrategy::Auto,
            pull_threshold: 0.14,
        }
    }
}

impl BiasStudyConfig {
    /// Set explicit truth discrete combinations to generate toys from.
    pub fn with_truth_combos(mut self, truth_combos: Vec<Vec<usize>>) -> Self {
        self.truth_combos = truth_combos;
        self
    }

    /// Enable or disable fitting every fixed candidate combination in addition to `"envelope"`.
    pub fn with_fit_fixed_combos(mut self, fit_fixed_combos: bool) -> Self {
        self.fit_fixed_combos = fit_fixed_combos;
        self
    }

    /// Set the injected signal strengths $\mu_{\text{inj}}$ to test.
    pub fn with_injected_signals(mut self, injected_signals: Vec<f64>) -> Self {
        self.injected_signals = injected_signals;
        self
    }

    /// Set the number of frequentist toys per `(truth_combo, injected_mu)` cell.
    pub fn with_n_toys(mut self, n_toys: usize) -> Self {
        self.n_toys = n_toys;
        self
    }

    /// Set the deterministic base seed for SplitMix64 per-toy streams.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set the envelope optimization strategy used when fitting `"envelope"`.
    pub fn with_strategy(mut self, strategy: EnvelopeStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// Set the pass criterion on $|\text{median pull}|$.
    pub fn with_pull_threshold(mut self, pull_threshold: f64) -> Self {
        self.pull_threshold = pull_threshold;
        self
    }
}

impl BiasVerdict {
    /// Compact status tag for ASCII tables.
    pub fn as_table_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Inconclusive => "INCONC",
            Self::Fail => "FAIL",
        }
    }

    /// Lower-case JSON string representation.
    pub fn as_json_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Inconclusive => "inconclusive",
            Self::Fail => "fail",
        }
    }
}

impl BiasStudyResult {
    /// Serialize the complete bias study (including per-cell pull arrays) to RFC 8259 JSON; numbers that are not
    /// finite are null.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_string())
    }

    /// Format a crisp human-readable ASCII summary table of all bias-study cells.
    pub fn summary_table(&self) -> String {
        let mut lines = Vec::with_capacity(self.cells.len() + self.warnings.len() + 4);
        lines.push(format!(
            "{:<18} {:<18} {:>7} {:>9} {:>10} {:>17} {:>8} {:>9} {:>7} {:>7}",
            "Truth",
            "Fit",
            "mu_inj",
            "Conv",
            "MeanPull",
            "MedPull +/- SE",
            "Width",
            "MeanBias",
            "Cov68",
            "Status"
        ));
        lines.push("-".repeat(120));
        for c in &self.cells {
            let med_str = if c.median_pull_se.is_finite() {
                format!("{:>+7.3} +/- {:<5.3}", c.median_pull, c.median_pull_se)
            } else {
                format!("{:>+17.4}", c.median_pull)
            };
            lines.push(format!(
                "{:<18} {:<18} {:>7.2} {:>4}/{:<4} {:>+10.4} {:>17} {:>8.3} {:>+9.4} {:>6.1}% {:>7}",
                truncate_label(&c.truth_label, 18),
                truncate_label(&c.fit_label, 18),
                c.injected_mu,
                c.n_converged,
                c.n_toys,
                c.mean_pull,
                med_str,
                c.pull_width,
                c.mean_bias_mu,
                c.coverage_68 * 100.0,
                c.verdict.as_table_str()
            ));
        }
        let overall_tag = match self.overall_verdict {
            BiasVerdict::Pass => "PASS",
            BiasVerdict::Inconclusive => "INCONCLUSIVE",
            BiasVerdict::Fail => "FAIL",
        };
        lines.push(format!(
            "Overall envelope bias check (|median pull| < {:.2}): {}",
            self.pull_threshold, overall_tag
        ));
        for w in &self.warnings {
            lines.push(format!("  warning: {w}"));
        }
        lines.join("\n")
    }
}

fn truncate_label(s: &str, max_len: usize) -> String {
    if s.chars().count() <= max_len {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_len.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

/// Per-toy sample for bias-study aggregation (`REV-12`).
///
/// Coverage (`covered_68`, `covered_95`) and `bias_mu` are recorded for EVERY toy with finite
/// envelope fits; `pull` is `Some` whenever a one-sided 1σ crossing toward `mu_inj` exists
/// (including toys whose `r_hat` sits on a POI bound, using the interior-side crossing!).
#[derive(Debug, Clone, Copy)]
struct BiasSample {
    bias_mu: f64,
    pull: Option<f64>,
    covered_68: bool,
    covered_95: bool,
    hesse_pull: Option<f64>,
    hesse_cov: Option<bool>,
    at_poi_bound: bool,
    no_crossing: bool,
}

/// The toys of a cell are fitted with the parameter of interest between its bounds; whether `estimate` is on one.
fn is_at_bound(estimate: f64, (lo, hi): (f64, f64)) -> bool {
    let tolerance = 1e-6 * width_or_one((lo, hi)).max(1.0);
    (estimate - lo).abs() <= tolerance || (hi - estimate).abs() <= tolerance
}

fn width_or_one((lo, hi): (f64, f64)) -> f64 {
    let width = hi - lo;
    if width.is_finite() && width > 0.0 {
        width
    } else {
        1.0
    }
}

/// The distance from `estimate`, where `f` is -1, to the zero of `f` in the direction of `injected`, where it is
/// `at_injected`; None if there is no zero up to the bound (`REV-12`). `f` is NaN where the model is not defined.
fn distance_to_zero(
    f: &impl Fn(f64) -> f64,
    estimate: f64,
    injected: f64,
    at_injected: f64,
    step: f64,
    bounds: (f64, f64),
) -> Option<f64> {
    let distance = |at: f64| Some((at - estimate).abs()).filter(|d| d.is_finite() && *d > 0.0);
    let x_tolerance = 1e-3 * step.max(1e-6);
    let mut known = vec![(estimate, -1.0), (injected, at_injected)];
    let (inner, outer) = if at_injected >= 0.0 {
        if at_injected <= 1e-4 {
            return distance(injected);
        }
        // the zero of a parabola through both points divides them better than half way
        let relative = (at_injected + 1.0).sqrt().max(1.0 + 1e-6);
        let guess = estimate + (injected - estimate) / relative;
        let is_apart = |other: f64| (guess - other).abs() > x_tolerance;
        let at_guess = if is_apart(estimate) && is_apart(injected) {
            f(guess)
        } else {
            f64::NAN
        };
        if at_guess.abs() <= 1e-4 {
            return distance(guess);
        }
        known.push((guess, at_guess));
        if at_guess < 0.0 {
            (guess, injected)
        } else if at_guess > 0.0 {
            (estimate, guess)
        } else {
            (estimate, injected)
        }
    } else {
        let step = step.max((estimate - injected).abs() * 1.25).max(1e-3);
        let (step, bound) = if injected < estimate {
            (-step, bounds.0)
        } else {
            (step, bounds.1)
        };
        bracket_beyond(f, estimate, injected, step, bound, x_tolerance, &mut known)?
    };
    let mut f = |at: f64| match known.iter().find(|(other, _)| *other == at) {
        Some((_, value)) => *value,
        None => f(at),
    };
    let (lo, hi) = (inner.min(outer), inner.max(outer));
    let zero = brentq(&mut f, lo, hi, x_tolerance, 1e-3, 16);
    distance(zero.unwrap_or(0.5 * (lo + hi)))
}

/// The last point where `f` is negative and the first where it is not, from `inner` on to `bound`, at distances from
/// `origin` that double. Where `f` is NaN the search goes back by bisection. All values go to `known`.
fn bracket_beyond(
    f: &impl Fn(f64) -> f64,
    origin: f64,
    mut inner: f64,
    mut step: f64,
    bound: f64,
    x_tolerance: f64,
    known: &mut Vec<(f64, f64)>,
) -> Option<(f64, f64)> {
    let mut undefined = None;
    for i in 0..MAX_STEPS {
        // the first step is a little longer, so that a parabola has its zero before it
        let mut at = origin + if i == 0 { 1.15 * step } else { step };
        if (at - bound) * step >= 0.0 {
            at = bound;
        }
        if (at - inner).abs() <= 1e-12 * (1.0 + inner.abs()) {
            return None;
        }
        let value = f(at);
        if value.is_nan() {
            undefined = Some(at);
            break;
        }
        known.push((at, value));
        if value >= 0.0 {
            return Some((inner, at));
        }
        if at == bound {
            return None;
        }
        inner = at;
        step *= 2.0;
    }
    let mut undefined = undefined?;
    for _ in 0..MAX_STEPS {
        let middle = 0.5 * (inner + undefined);
        if (middle - inner).abs() <= x_tolerance {
            return None;
        }
        let value = f(middle);
        if value.is_nan() {
            undefined = middle;
            continue;
        }
        known.push((middle, value));
        if value >= 0.0 {
            return Some((inner, middle));
        }
        inner = middle;
    }
    None
}

/// A toy, and what was put into it.
struct Toy<'a> {
    model: DiscreteModel,
    poi: usize,
    poi_name: &'a str,
    injected: f64,
}

impl Toy<'_> {
    fn estimate(&self, fit: &ComboFit) -> Option<f64> {
        let estimate = fit.fit.point[self.poi];
        (fit.penalized_nll.is_finite() && estimate.is_finite()).then_some(estimate)
    }

    /// The error of the estimate from the covariance.
    fn error(&self, fit: &ComboFit) -> Option<f64> {
        poi_and_error(&fit.fit, self.poi_name, self.poi).map(|(_, error)| error)
    }

    /// Call `f` with what fits the toy at a value of the parameter of interest, from the point of `best`.
    fn at<T>(&self, value: f64, best: &ComboFit, f: impl Fn(&Fitter) -> T) -> T {
        f(&Fitter {
            model: &self.model,
            fixed: &[(self.poi_name.to_string(), value)],
            start: Some(&best.fit.point),
            options: without_covariance(),
        })
    }

    /// The sample of the envelope with its best fit (`PAR-05`): coverage from the NLL at the injected value, and the
    /// pull with the distance to where the envelope is one standard deviation up, on that side.
    fn envelope_sample(&self, best: &ComboFit, strategy: EnvelopeStrategy) -> Option<BiasSample> {
        let run = |fitter: &Fitter| fitter.run(strategy, &Starts::new(), false, &crate::quiet);
        let nll_at = |value| match self.at(value, best, run) {
            Ok((fit, _)) => fit.penalized_nll,
            Err(_) => f64::NAN,
        };
        self.profile_sample(best, self.error(best), best.penalized_nll, nll_at)
    }

    /// The sample of a fixed combination: with the error from its covariance, or from the profile if it has none, as
    /// on a bound (`REV-12`).
    fn fixed_sample(&self, best: &ComboFit) -> Option<BiasSample> {
        let estimate = self.estimate(best)?;
        let Some(error) = self.error(best) else {
            let nll_at = |value| {
                let refit = |fitter: &Fitter| fitter.fit_from(&best.combo, fitter.start);
                self.at(value, best, refit)
                    .map_or(f64::NAN, |fit| fit.fit.nll)
            };
            return self.profile_sample(best, None, best.fit.nll, nll_at);
        };
        let bias_mu = estimate - self.injected;
        let pull = Some(bias_mu / error);
        let covered_68 = bias_mu.abs() <= error;
        Some(BiasSample {
            bias_mu,
            pull,
            covered_68,
            covered_95: bias_mu.abs() <= 1.959_963_984_540_054 * error,
            hesse_pull: pull,
            hesse_cov: Some(covered_68),
            at_poi_bound: is_at_bound(estimate, self.model.base.bounds[self.poi]),
            no_crossing: false,
        })
    }

    /// The sample from the NLL as a function of the parameter of interest, with the minimum `lowest` at `best`. None
    /// if there is no NLL at the injected value.
    fn profile_sample(
        &self,
        best: &ComboFit,
        error: Option<f64>,
        lowest: f64,
        nll_at: impl Fn(f64) -> f64,
    ) -> Option<BiasSample> {
        let estimate = self.estimate(best)?;
        let bounds = self.model.base.bounds[self.poi];
        let step = error.unwrap_or_else(|| (0.05 * width_or_one(bounds)).clamp(1e-3, 1.0));
        let bias_mu = estimate - self.injected;
        let mut sample = BiasSample {
            bias_mu,
            pull: Some(0.0),
            covered_68: true,
            covered_95: true,
            hesse_pull: error.map(|error| bias_mu / error),
            hesse_cov: error.map(|error| bias_mu.abs() <= error),
            at_poi_bound: is_at_bound(estimate, bounds),
            no_crossing: false,
        };
        if bias_mu.abs() <= 1e-12 * (1.0 + step) {
            return Some(sample);
        }
        let one_sigma = 2.0 * DELTA_NLL_1SIGMA;
        let above_one_sigma = |value| twice_above(nll_at(value), lowest) - one_sigma;
        let at_injected = above_one_sigma(self.injected);
        if at_injected.is_nan() {
            return None;
        }
        sample.covered_68 = at_injected + one_sigma <= one_sigma;
        sample.covered_95 = at_injected + one_sigma <= 2.0 * DELTA_NLL_95_1D;
        let f = &above_one_sigma;
        let sigma = distance_to_zero(f, estimate, self.injected, at_injected, step, bounds);
        sample.pull = sigma.map(|sigma| bias_mu / sigma);
        sample.no_crossing = sigma.is_none();
        Some(sample)
    }
}

fn without_covariance() -> ParametricFitOptions {
    ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    }
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    match n {
        0 => f64::NAN,
        _ if n % 2 == 1 => sorted[n / 2],
        _ => 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]),
    }
}

/// The variance of a sample with the given mean; NaN for fewer than two values.
fn variance(values: &[f64], mean: f64) -> f64 {
    if values.len() < 2 {
        return f64::NAN;
    }
    let squares = values.iter().map(|v| (v - mean).powi(2));
    squares.sum::<f64>() / (values.len() as f64 - 1.0)
}

/// The standard error of the standard deviation `width` of a sample, from its fourth moment if it has at least four
/// values (`PAR-06`).
fn width_error(values: &[f64], mean: f64, variance: f64) -> f64 {
    let n = values.len() as f64;
    let width = variance.sqrt();
    if values.len() >= 4 && width > 1e-15 {
        let fourth = values.iter().map(|v| (v - mean).powi(4)).sum::<f64>() / n;
        let of_variance = (fourth - ((n - 3.0) / (n - 1.0)) * variance * variance) / n;
        if of_variance > 0.0 && of_variance.is_finite() {
            return of_variance.sqrt() / (2.0 * width);
        }
    }
    width / (2.0 * (n - 1.0)).sqrt()
}

/// The fraction `k` of `n` toys and its binomial error; if there are none or all, half the width of the 68% interval
/// of Clopper and Pearson, which is not zero (`PAR-06`).
fn fraction(k: usize, n: usize) -> (f64, f64) {
    let (covered, all) = (k as f64, n as f64);
    let fraction = covered / all;
    let error = if n > 0 && (k == 0 || k == n) {
        1.0 - (1.0 - 0.682_689_492_137_086_f64).powf(1.0 / all)
    } else {
        (fraction * (1.0 - fraction) / all).sqrt()
    };
    (fraction, error)
}

/// Summarize the samples of a cell (`PAR-05`, `PAR-06`, `REV-12`, `REV-27`): coverage and bias of all toys with a fit,
/// pulls of those with an error.
fn summarize_bias_cell(
    truth_label: String,
    fit_label: String,
    injected_mu: f64,
    n_toys: usize,
    samples: Vec<BiasSample>,
    pull_threshold: f64,
) -> BiasCellSummary {
    let count = |is_counted: fn(&BiasSample) -> bool| {
        samples.iter().filter(|sample| is_counted(sample)).count()
    };
    let n_converged = samples.len();
    let coverage = |n_covered: usize, n: usize| match (n_converged, n) {
        (0, _) => (0.0, f64::NAN),
        (_, n) => fraction(n_covered, n),
    };
    let (coverage_68, coverage_68_err) = coverage(count(|s| s.covered_68), n_converged);
    let (coverage_95, coverage_95_err) = coverage(count(|s| s.covered_95), n_converged);
    let n_with_error = count(|s| s.hesse_cov.is_some());
    let (hesse_coverage_68, hesse_coverage_68_err) =
        coverage(count(|s| s.hesse_cov == Some(true)), n_with_error);

    let biases: Vec<f64> = samples.iter().map(|s| s.bias_mu).collect();
    let mean_bias_mu = biases.iter().sum::<f64>() / n_converged as f64;
    let pulls: Vec<f64> = samples.iter().filter_map(|s| s.pull).collect();
    let hesse_pulls: Vec<f64> = samples.iter().filter_map(|s| s.hesse_pull).collect();
    let n_pulls = pulls.len() as f64;
    let mean_pull = pulls.iter().sum::<f64>() / n_pulls;
    let pull_variance = variance(&pulls, mean_pull);
    let pull_width = if pulls.len() == 1 {
        0.0
    } else {
        pull_variance.sqrt()
    };
    let mean_pull_err = pull_variance.sqrt() / n_pulls.sqrt();
    let median_pull = median(&pulls);
    // for a normal distribution: sqrt(pi / 2) times that of the mean
    let median_pull_se = 1.253_314_137_315_500_1 * pull_variance.sqrt() / n_pulls.sqrt();

    // only Pass counts as passed, not Inconclusive (REV-27)
    let verdict = if median_pull.abs() < pull_threshold {
        BiasVerdict::Pass
    } else if median_pull.abs() <= pull_threshold + 2.0 * median_pull_se {
        BiasVerdict::Inconclusive
    } else {
        BiasVerdict::Fail
    };
    BiasCellSummary {
        truth_label,
        fit_label,
        injected_mu,
        n_converged,
        n_toys,
        n_at_poi_bound: count(|s| s.at_poi_bound),
        n_no_crossing: count(|s| s.no_crossing),
        mean_pull,
        mean_pull_err,
        median_pull,
        median_pull_se,
        median_pull_err: median_pull_se,
        pull_width,
        pull_width_err: width_error(&pulls, mean_pull, pull_variance),
        mean_bias_mu,
        bias_err: (variance(&biases, mean_bias_mu) / n_converged as f64).sqrt(),
        coverage_68,
        coverage_68_err,
        coverage_95,
        coverage_95_err,
        envelope_coverage_68: coverage_68,
        envelope_coverage_68_err: coverage_68_err,
        envelope_median_pull: median_pull,
        envelope_mean_pull: mean_pull,
        envelope_mean_pull_err: mean_pull_err,
        hesse_median_pull: median(&hesse_pulls),
        hesse_coverage_68,
        hesse_coverage_68_err,
        verdict,
        statistically_significant_bias: verdict == BiasVerdict::Fail && !median_pull.is_nan(),
        passed: verdict == BiasVerdict::Pass,
        pulls,
    }
}

/// Checks a study; the result is the parameter of interest.
fn check(model: &DiscreteModel, cfg: &BiasStudyConfig) -> Result<usize, String> {
    model.validate()?;
    if cfg.n_toys == 0 {
        return Err("n_toys must be >= 1".into());
    }
    if cfg.injected_signals.is_empty() {
        return Err("injected_signals must not be empty".into());
    }
    if cfg.injected_signals.iter().any(|v| !v.is_finite()) {
        return Err("all injected_signals must be finite".into());
    }
    let threshold = cfg.pull_threshold;
    if !threshold.is_finite() || threshold <= 0.0 {
        return Err(format!(
            "pull_threshold must be finite > 0, got {threshold}"
        ));
    }
    for combo in &cfg.truth_combos {
        model.penalty(combo)?;
    }
    model.base.primary_poi()
}

/// Typed variant of [`run_bias_study`] returning [`EngineResult`].
pub fn run_bias_study_typed(
    model: &DiscreteModel,
    cfg: &BiasStudyConfig,
    log: &dyn Fn(&str),
) -> EngineResult<BiasStudyResult> {
    check(model, cfg).map_err(|e| EngineError::invalid_argument("run_bias_study", e))?;
    run_bias_study(model, cfg, log).map_err(|e| EngineError::non_convergence("run_bias_study", e))
}

/// A study under way.
struct Study<'a> {
    model: &'a DiscreteModel,
    config: &'a BiasStudyConfig,
    poi: usize,
    poi_name: &'a str,
    /// The combinations that are fitted.
    combos: Vec<Vec<usize>>,
}

impl Study<'_> {
    fn fit(
        &self,
        model: &DiscreteModel,
        combo: &[usize],
        fixed: &[(String, f64)],
        start: Option<&[f64]>,
        options: ParametricFitOptions,
    ) -> Result<ComboFit, String> {
        let fitter = Fitter {
            model,
            fixed,
            start,
            options,
        };
        fitter.fit_from(combo, start)
    }

    /// The parameters that the toys of a combination are made with, except for the signal: its fit without signal to
    /// the data.
    fn truth(&self, combo: &[usize]) -> Result<Vec<f64>, String> {
        let no_signal = [(self.poi_name.to_string(), 0.0)];
        for fixed in [&no_signal[..], &[]] {
            let fit = self.fit(self.model, combo, fixed, None, without_covariance())?;
            if fit.penalized_nll.is_finite() {
                return Ok(fit.fit.point);
            }
        }
        Ok(self.model.base.nominal(0.0))
    }

    /// About the error of the signal strength in the toys of a combination; 0 if it is not known.
    fn expected_error(&self, combo: &[usize], truth: &[f64]) -> f64 {
        let mut model = self.model.clone();
        let (lo, hi) = &mut model.base.bounds[self.poi];
        if *lo >= -1.0 {
            *lo -= 10.0;
        }
        if *hi <= 1.0 {
            *hi += 10.0;
        }
        let options = ParametricFitOptions::default();
        let fit = self.fit(&model, combo, &[], Some(truth), options).ok();
        let estimate = fit.and_then(|fit| poi_and_error(&fit.fit, self.poi_name, self.poi));
        estimate.map_or(0.0, |(_, error)| error)
    }

    /// The model that toys with the signal `injected` are fitted with: a bound near that value would cut off the
    /// estimates on one side, and make the bias depend on it (`REV-12`).
    fn with_wide_bounds(&self, injected: f64, error: f64) -> DiscreteModel {
        let mut model = self.model.clone();
        let least = 5.0_f64.max(5.0 * injected.abs());
        let needed = (5.0 * error).max(least);
        let wide = (10.0 * error).max(2.0 * least);
        let (lo, hi) = &mut model.base.bounds[self.poi];
        if *lo > injected - needed {
            *lo = lo.min(injected - wide);
        }
        if *hi < injected + needed {
            *hi = hi.max(injected + wide);
        }
        model
    }

    /// Fit a toy: the sample of the envelope, and of every combination if these are fitted too. The fits start from
    /// the initial values of the model, not from those of the toy (`PAR-05`).
    fn samples(&self, toy: &Toy) -> Result<Vec<Option<BiasSample>>, String> {
        let config = self.config;
        let fitter = Fitter {
            model: &toy.model,
            fixed: &[],
            start: None,
            options: ParametricFitOptions::default(),
        };
        let all = config.fit_fixed_combos;
        let (envelope, fits) = fitter.run(config.strategy, &Starts::new(), all, &crate::quiet)?;
        let best = fits.iter().find(|fit| fit.combo == envelope.best_combo);
        let mut samples = vec![best.and_then(|best| toy.envelope_sample(best, config.strategy))];
        if all {
            let made: HashMap<&[usize], &ComboFit> =
                fits.iter().map(|fit| (&fit.combo[..], fit)).collect();
            for combo in &self.combos {
                samples.push(match made.get(&combo[..]) {
                    Some(fit) => toy.fixed_sample(fit),
                    None => toy.fixed_sample(&fitter.fit_from(combo, None)?),
                });
            }
        }
        Ok(samples)
    }
}

/// Run a single-command discrete-profiling bias study (`G2.06` + `REV-STAT-13`):
/// 1. Fits each truth PDF combination to data (at $r = 0$, falling back to best-fit if needed) to
///    obtain realistic background parameters;
/// 2. Injects each $\mu_{\text{inj}} \in \text{cfg.injected\_signals}$ and generates `cfg.n_toys`
///    bit-reproducible frequentist toys in parallel (`rayon`) via SplitMix64 per-toy seeds;
/// 3. Fits the discrete envelope (and, when `cfg.fit_fixed_combos` is `true`, every fixed candidate
///    combination) to each toy;
/// 4. Computes pull $(\hat\mu - \mu_{\text{inj}}) / \sigma_{\hat\mu}$, mean/median pull, pull
///    width, mean bias, empirical 68% coverage, and CMS pass/fail status against `cfg.pull_threshold`.
pub fn run_bias_study(
    model: &DiscreteModel,
    cfg: &BiasStudyConfig,
    log: &dyn Fn(&str),
) -> Result<BiasStudyResult, String> {
    let poi = check(model, cfg).map_err(|e| format!("run_bias_study: {e}"))?;
    let study = Study {
        model,
        config: cfg,
        poi,
        poi_name: &model.base.names[poi],
        combos: model.enumerate_combinations(),
    };
    let mut fit_labels = vec!["envelope".to_string()];
    if cfg.fit_fixed_combos {
        fit_labels.extend(study.combos.iter().map(|combo| model.combo_label(combo)));
    }
    let truths = if cfg.truth_combos.is_empty() {
        &study.combos
    } else {
        &cfg.truth_combos
    };

    let mut cells = Vec::new();
    for (t, combo) in truths.iter().enumerate() {
        let truth_label = model.combo_label(combo);
        let mut truth = study.truth(combo)?;
        let error = study.expected_error(combo, &truth);
        for (m, &injected) in cfg.injected_signals.iter().enumerate() {
            truth[poi] = injected;
            let fitted = study.with_wide_bounds(injected, error);
            let samples_of_toy = |i| {
                let mut rng = Rng::new(derive_toy_seed(cfg.seed, t, m, i));
                study.samples(&Toy {
                    model: fitted.with_toy_from(combo, &truth, &mut rng)?,
                    poi,
                    poi_name: study.poi_name,
                    injected,
                })
            };
            let toys = (0..cfg.n_toys).into_par_iter().map(samples_of_toy);
            let toys: Vec<Vec<Option<BiasSample>>> = toys.collect::<Result<_, String>>()?;
            for (i, fit_label) in fit_labels.iter().enumerate() {
                let cell = summarize_bias_cell(
                    truth_label.clone(),
                    fit_label.clone(),
                    injected,
                    cfg.n_toys,
                    toys.iter().filter_map(|samples| samples[i]).collect(),
                    cfg.pull_threshold,
                );
                if i == 0 {
                    log(&format!(
                        "  bias-study truth=[{truth_label}] mu={injected:.2} fit=[envelope]: med_pull={:+.4}+/-{:.4} width={:.3} cov68={:.1}% (hesse_cov68={:.1}%) ({}/{}) {}",
                        cell.median_pull,
                        cell.median_pull_se,
                        cell.pull_width,
                        cell.coverage_68 * 100.0,
                        cell.hesse_coverage_68 * 100.0,
                        cell.n_converged,
                        cell.n_toys,
                        cell.verdict.as_table_str()
                    ));
                }
                cells.push(cell);
            }
        }
    }

    let of_envelope = || cells.iter().filter(|cell| cell.fit_label == "envelope");
    let overall_verdict = if of_envelope().any(|cell| cell.verdict == BiasVerdict::Fail) {
        BiasVerdict::Fail
    } else if of_envelope().all(|cell| cell.verdict == BiasVerdict::Pass) {
        BiasVerdict::Pass
    } else {
        BiasVerdict::Inconclusive
    };
    let mut warnings = Vec::new();
    for c in of_envelope().filter(|c| c.n_at_poi_bound > 0 || c.n_no_crossing > 0) {
        warnings.push(format!(
            "cell ({} -> {}, mu={:.2}): {} toy(s) had r_hat on a POI bound and {} toy(s) lacked a 1sigma crossing inside the POI range (all {}/{} kept for coverage)",
            c.truth_label,
            c.fit_label,
            c.injected_mu,
            c.n_at_poi_bound,
            c.n_no_crossing,
            c.n_converged,
            c.n_toys
        ));
    }
    // too few toys to tell a pull at the threshold from none (PAR-06)
    let largest_error = of_envelope().map(|c| c.median_pull_se).fold(0.0, f64::max);
    let needed_error = cfg.pull_threshold / 3.0;
    if largest_error > needed_error {
        let n_needed = (1.2533_f64 * 3.0 / cfg.pull_threshold).powi(2).ceil() as usize;
        warnings.push(format!(
            "median-pull standard error (up to {largest_error:.4}) exceeds pull_threshold/3 ({needed_error:.4}) at n_toys={}; increase n_toys (e.g. >= {n_needed}) for a decisive bias verdict",
            cfg.n_toys
        ));
    }
    Ok(BiasStudyResult {
        poi: study.poi_name.to_string(),
        pull_threshold: cfg.pull_threshold,
        overall_verdict,
        all_passed: overall_verdict == BiasVerdict::Pass,
        warnings,
        cells,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rev12_rev27_summarize_bias_cell_bound_no_crossing_and_inconclusive() {
        // 1. Mix of normal, bound-with-pull, and no-crossing toys: coverage must use ALL 10 toys,
        //    while pulls use the 8 toys with defined sigma_env, and counts are reported exactly.
        let mut samples = Vec::new();
        for i in 0..6 {
            samples.push(BiasSample {
                bias_mu: 0.05 * (i as f64 - 2.5),
                pull: Some(0.1 * (i as f64 - 2.5)),
                covered_68: i < 4,
                covered_95: true,
                hesse_pull: Some(0.1 * (i as f64 - 2.5)),
                hesse_cov: Some(i < 4),
                at_poi_bound: false,
                no_crossing: false,
            });
        }
        // 2 toys sitting on a POI bound with valid interior-side pull (no Hesse error).
        for _ in 0..2 {
            samples.push(BiasSample {
                bias_mu: -0.25,
                pull: Some(-1.4),
                covered_68: false,
                covered_95: true,
                hesse_pull: None,
                hesse_cov: None,
                at_poi_bound: true,
                no_crossing: false,
            });
        }
        // 2 covered toys whose 1-sigma crossing toward mu_inj was cut off by the bound.
        for _ in 0..2 {
            samples.push(BiasSample {
                bias_mu: 0.05,
                pull: None,
                covered_68: true,
                covered_95: true,
                hesse_pull: Some(0.2),
                hesse_cov: Some(true),
                at_poi_bound: false,
                no_crossing: true,
            });
        }
        let cell = summarize_bias_cell("exp".into(), "envelope".into(), 0.25, 10, samples, 0.14);
        assert_eq!(cell.n_converged, 10);
        assert_eq!(cell.n_at_poi_bound, 2);
        assert_eq!(cell.n_no_crossing, 2);
        assert_eq!(cell.pulls.len(), 8);
        // 4 + 0 + 2 = 6 covered out of ALL 10 toys = 0.60 (NOT 4/6 = 0.667!)
        assert!((cell.coverage_68 - 0.60).abs() < 1e-12);
        assert!((cell.coverage_95 - 1.0).abs() < 1e-12);

        // 2. REV-27: median pull = 0.25 at N = 50 with SD ~ 1 => SE ~ 0.177, so
        //    0.14 <= 0.25 <= 0.14 + 2*0.177 => Inconclusive, and passed MUST be false!
        let n = 50usize;
        let inc_samples: Vec<BiasSample> = (0..n)
            .map(|i| {
                let z = (i as f64 - 24.5) / 14.5; // symmetric SD ~ 1.0
                let p = 0.25 + z;
                BiasSample {
                    bias_mu: p * 0.5,
                    pull: Some(p),
                    covered_68: p.abs() <= 1.0,
                    covered_95: p.abs() <= 1.96,
                    hesse_pull: Some(p),
                    hesse_cov: Some(p.abs() <= 1.0),
                    at_poi_bound: false,
                    no_crossing: false,
                }
            })
            .collect();
        let inc = summarize_bias_cell("exp".into(), "envelope".into(), 1.0, n, inc_samples, 0.14);
        assert!((inc.median_pull - 0.25).abs() < 1e-12);
        assert_eq!(inc.verdict, BiasVerdict::Inconclusive);
        assert!(!inc.statistically_significant_bias);
        assert!(
            !inc.passed,
            "REV-27: Inconclusive cell must NOT report passed=true"
        );
    }
}
