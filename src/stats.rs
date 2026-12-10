//! Upper limits and significances, as Combine's `AsymptoticLimits` and `Significance` compute them.
//!
//! Asymptotic limits (`AsymptoticLimits.cc`; Cowan, Cranmer, Gross, Vitells, arXiv:1007.1727):
//! - `--qtilde 1` (default, LHC `q_tilde_mu`): the signal strength `r` is kept >= 0 in the global fit,
//!   with the piecewise boundary branch when `q_mu > q_A`;
//! - `--qtilde 0` (ATLAS `q_mu`): `r` floats freely below 0 (`q_mu = 2 (NLL(r) - NLL(best))` for
//!   `best_r <= r`, `0` for `best_r > r`), using `p_mu = 1 - Phi(sqrt q_mu)` and
//!   `1 - p_b = Phi(sqrt q_A - sqrt q_mu)` everywhere;
//! - `--rule CLs` (default): `CLs = p_mu / (1 - p_b) <= 1 - CL`, with expected crossings at
//!   `Delta NLL_A = 0.5 * [Phi^-1(1 - (1 - CL) * p_b_exp) + Phi^-1(Q)]^2`;
//! - `--rule Pmu`: pure `p_mu <= 1 - CL`, with expected crossings at
//!   `Delta NLL_A = 0.5 * [Phi^-1(1 - (1 - CL)) + Phi^-1(Q)]^2`;
//! - `--signalStrengthForExpected mu0` (`v10.5.1+`): generates the expected-limit Asimov dataset at
//!   `r = mu0` while keeping the CLs denominator anchored at `r = 0`;
//! - `--singlePoint` / `--getLimitFromGrid`: evaluates CLs/CLs+b/CLb and expected quantiles at a single
//!   `r`, and log-linearly interpolates limit crossings across a grid of evaluated points.
//!
//! Combine stops each search at 0.5 % relative accuracy on `r`; here every crossing is solved to `1e-7`.
//!
//! Significance (`Significance.cc`):
//! - Standard capped (`uncapped = false`): `q_{mu0} = 2 (NLL(mu0) - NLL(best))` for `best_r >= mu0` else `0`,
//!   `Z = sqrt(q_{mu0})`, `p = Phi(-Z)`.
//! - Uncapped signed (`uncapped = true`): lifts the lower bound below `mu0`, allowing `best_r < mu0`, and
//!   computes `q_{mu0}^signed = sign(best_r - mu0) * 2 (NLL(mu0) - NLL(best))`,
//!   `Z = sign(best_r - mu0) * sqrt(|q_{mu0}^signed|)`, `p = Phi(-Z)` (so deficits yield `Z < 0` and `p > 0.5`).
//!
//! All core statistical inference procedures are implemented once in [`crate::likelihood`] over the
//! [`crate::likelihood::ProfileableLikelihood`] trait; this module retains the binned Asimov helpers,
//! public result/option types, and backward-compatible [`Model`] entry points.

use serde_json::{json, Map, Value};

use crate::error::{EngineError, EngineResult};
use crate::fit::{fit, FitResult};
use crate::likelihood::{
    asymptotic_limits_generic, asymptotic_limits_with_flags, cls_at_r, significance_generic,
    single_point_generic, ProfileCache,
};
use crate::model::Model;
use crate::pyfmt::g;

pub use crate::likelihood::{limit_from_grid, norm_cdf, norm_isf, norm_ppf, norm_sf};

/// The expected-limit quantiles, in the order Combine (and the JSON) lists them.
pub const QUANTILES: [(&str, f64); 5] = [
    ("exp-2", 0.025),
    ("exp-1", 0.16),
    ("exp0", 0.5),
    ("exp+1", 0.84),
    ("exp+2", 0.975),
];

/// The profile NLL of one dataset as a function of r. Each point is fitted twice, from the nearest earlier solution
/// and from the global best fit, and the lower NLL is kept: the profile is the deepest minimum at that r, whatever
/// the order in which points were visited.
#[derive(Debug, Clone)]
pub struct Profile<'a> {
    /// The model holding the dataset.
    pub model: &'a Model,
    /// The best fit, r free within its model bounds, the better of two starts.
    pub best: FitResult,
    /// Its r.
    pub best_r: f64,
    /// Its NLL.
    pub min_nll: f64,
    /// Shared memoized profile cache backing [`Self::nll`] and [`Self::q`].
    cache: ProfileCache<'a, Model>,
}

impl<'a> Profile<'a> {
    /// The best fit of `model`, from the initial point and from r = 0 (the likelihood can have several minima).
    pub fn new(model: &'a Model) -> EngineResult<Self> {
        let cache = ProfileCache::new(model)?;
        let best = cache.best_fit().result.clone();
        let best_r = cache.best_r();
        let min_nll = cache.min_nll();
        Ok(Profile {
            model,
            best,
            best_r,
            min_nll,
            cache,
        })
    }

    /// The NLL with r fixed at `r` and everything else profiled.
    pub fn nll(&mut self, r: f64) -> f64 {
        self.cache.nll(r)
    }

    /// q(r) = 2 (NLL(r) - NLL(best)), at least 0 (NaN if the fit failed, as Python's `max` keeps it).
    pub fn q(&mut self, r: f64) -> f64 {
        self.cache.q(r)
    }
}

/// Combine's Asimov dataset for limits: r = 0, the nuisances at a background-only fit to the data (or at their
/// nominal values with `prefit`), global observables moved to match. Returns a model holding that dataset.
pub fn asimov_background(
    model: &Model,
    prefit: bool,
    log: &dyn Fn(&str),
) -> EngineResult<Model> {
    if prefit {
        return Ok(model.with_data(
            Some(model.bin_yields(&model.nominal(0.0), true)),
            None,
            None,
        ));
    }
    let (asimov, b) = asimov_fitted(model, 0.0)?;
    log(&format!(
        "  Asimov dataset: background-only fit to the data (NLL {:.4}, {})",
        b.nll, b.message
    ));
    Ok(asimov)
}

/// The Asimov dataset of a fit to the data with r held at `r` (Combine's `asimovDatasetWithFit`, which makes the
/// dataset of `-t -1 --toysFrequentist --expectSignal r` and the one the expected limits are computed on): the
/// counts expected at the fitted nuisances, with the global observables moved to them. Returns the model holding
/// it, and the fit.
pub fn asimov_fitted(model: &Model, r: f64) -> EngineResult<(Model, FitResult)> {
    let fixed = [(model.poi.clone(), r)];
    let b = fit(model, &fixed, None, &crate::quiet)?;
    if !b.nll.is_finite() {
        return Err(EngineError::non_finite(
            "asimov_fitted",
            format!(
                "cannot construct Asimov dataset at {} = {}: non-finite NLL",
                model.poi,
                g(r, 6)
            ),
        ));
    }
    let (counts, x) = model.expected(&b.point);
    let mut gobs = model.gobs.clone();
    // In = theta-hat, as asimovDatasetWithFit, within the observable's range where it has one
    for k in model
        .constraints
        .iter()
        .map(|c| c.index)
        .chain(model.poisson.iter().copied())
    {
        if !model.is_constraint_ignored(k) {
            gobs[k] = b.point[k].clamp(model.gobs_bounds[k].0, model.gobs_bounds[k].1);
        }
    }
    for ex in &model.exotic_constraints {
        let k = ex.param_idx();
        if !model.is_constraint_ignored(k) {
            if let Some(g_val) = ex.asimov_gobs_for_param(b.point[k], model.gobs_bounds[k]) {
                gobs[k] = g_val;
            }
        }
    }
    Ok((model.with_data(Some(counts), Some(gobs), Some(x)), b))
}

/// CLs, CLs+b (`p_mu`), and CLb (`1 - p_b`) at `r` using either the bounded LHC test statistic
/// `q_tilde_mu` (`qtilde = true`) or the unbounded ATLAS `q_mu` (`qtilde = false`, Combine `--qtilde 0`).
///
/// One-sided upper-limit convention: `q_mu = 0` whenever `r < data.best_r` (`AsymptoticLimits.cc:300`).
pub fn cls_with(data: &mut Profile, asimov: &mut Profile, r: f64, qtilde: bool) -> (f64, f64, f64) {
    cls_at_r(&mut data.cache, &mut asimov.cache, r, qtilde)
}

/// CLs, CLs+b and CLb at r (Combine's getCLs with q-tilde), from the data's and the Asimov dataset's profiles.
pub fn cls(data: &mut Profile, asimov: &mut Profile, r: f64) -> (f64, f64, f64) {
    cls_with(data, asimov, r, true)
}

/// Exclusion rule for asymptotic limits (`AsymptoticLimits --rule`).
///
/// Matches Combine's valid `--rule` values: `CLs` and `Pmu` (`CLsplusb` is not valid in Combine).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LimitRule {
    /// Modified frequentist criterion: `CLs = p_mu / (1 - p_b) <= 1 - CL` (default).
    #[default]
    Cls,
    /// Pure frequentist signal-plus-background p-value: `p_mu <= 1 - CL`.
    Pmu,
}

/// Options for [`limits_with`] and [`single_point`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LimitsOptions {
    /// Confidence level in `(0, 1)` (default `0.95`).
    pub cl: f64,
    /// Use the pre-fit Asimov dataset (`--run blind` / `--noFitAsimov`) and omit the observed limit (default `false`).
    pub blind: bool,
    /// Use the bounded LHC test statistic `q_tilde_mu` (`true`, default) or the unbounded ATLAS `q_mu` (`false`, `--qtilde 0`).
    pub qtilde: bool,
    /// Exclusion criterion (`LimitRule::Cls` default, or `LimitRule::Pmu`).
    pub rule: LimitRule,
    /// Signal strength at which to generate the expected-limit Asimov dataset (`--signalStrengthForExpected`, default `0.0`).
    pub signal_for_expected: f64,
    /// Compute only expected limits (`--run expected`; `observed` is `None`, default `false`).
    pub expected_only: bool,
    /// Compute only the observed limit (`--run observed`; `expected` is `[NaN; 5]`, default `false`).
    pub observed_only: bool,
    /// When `true`, reproduce Combine's legacy `--rule Pmu` branch that squares negative `s_q`
    /// (`AsymptoticLimits.cc:467`); native commands default to `false` (strictly correct `0.0`).
    pub legacy_pmu_compat: bool,
}

impl Default for LimitsOptions {
    fn default() -> Self {
        Self {
            cl: 0.95,
            blind: false,
            qtilde: true,
            rule: LimitRule::Cls,
            signal_for_expected: 0.0,
            expected_only: false,
            observed_only: false,
            legacy_pmu_compat: false,
        }
    }
}

impl LimitsOptions {
    /// Set the confidence level in `(0, 1)`.
    pub fn with_cl(mut self, cl: f64) -> Self {
        self.cl = cl;
        self
    }

    /// Enable or disable blind pre-fit Asimov mode.
    pub fn with_blind(mut self, blind: bool) -> Self {
        self.blind = blind;
        self
    }

    /// Select bounded LHC `q_tilde_mu` (`true`) or unbounded ATLAS `q_mu` (`false`).
    pub fn with_qtilde(mut self, qtilde: bool) -> Self {
        self.qtilde = qtilde;
        self
    }

    /// Select the exclusion criterion (`LimitRule::Cls` or `LimitRule::Pmu`).
    pub fn with_rule(mut self, rule: LimitRule) -> Self {
        self.rule = rule;
        self
    }

    /// Set signal strength used to generate the expected-limit Asimov dataset.
    pub fn with_signal_for_expected(mut self, signal: f64) -> Self {
        self.signal_for_expected = signal;
        self
    }

    /// Compute only expected limits.
    pub fn with_expected_only(mut self, expected_only: bool) -> Self {
        self.expected_only = expected_only;
        self
    }

    /// Compute only the observed limit.
    pub fn with_observed_only(mut self, observed_only: bool) -> Self {
        self.observed_only = observed_only;
        self
    }

    /// Enable Combine's legacy `--rule Pmu` negative-`s_q` squaring compatibility quirk.
    pub fn with_legacy_pmu_compat(mut self, compat: bool) -> Self {
        self.legacy_pmu_compat = compat;
        self
    }
}

/// Observed and expected upper limits on r.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    /// The expected limits, in the order of [`QUANTILES`] (exp-2, exp-1, exp0, exp+1, exp+2).
    pub expected: [f64; 5],
    /// The observed limit (`None` when blind or `expected_only`).
    pub observed: Option<f64>,
}

impl Limits {
    /// The limit called `key` ("exp-2" .. "exp+2", "obs"), as in the JSON.
    pub fn get(&self, key: &str) -> Option<f64> {
        if key == "obs" {
            return self.observed;
        }
        QUANTILES
            .iter()
            .position(|(k, _)| *k == key)
            .map(|i| self.expected[i])
    }

    /// `{"exp-2": .., "exp-1": .., "exp0": .., "exp+1": .., "exp+2": .., "obs": ..}` (omits missing entries).
    pub fn to_json(&self) -> Value {
        let mut out = Map::new();
        for (i, (key, _)) in QUANTILES.iter().enumerate() {
            if self.expected[i].is_finite() {
                out.insert(key.to_string(), json!(self.expected[i]));
            }
        }
        if let Some(obs) = self.observed {
            out.insert("obs".into(), json!(obs));
        }
        Value::Object(out)
    }
}

/// Observed and expected CLs upper limits on r at confidence level `cl`. `prefit_asimov`: the expected limits from
/// the pre-fit Asimov dataset (Combine's `--run blind`); `observed`: also the observed limit.
pub fn limits(
    model: &Model,
    cl: f64,
    prefit_asimov: bool,
    observed: bool,
    log: &dyn Fn(&str),
) -> Result<Limits, String> {
    let opts = LimitsOptions {
        cl,
        blind: prefit_asimov && !observed,
        ..LimitsOptions::default()
    };
    asymptotic_limits_with_flags(model, &opts, prefit_asimov, true, observed, log)
}

/// Observed and expected asymptotic upper limits on the primary POI with full `AsymptoticLimits` options
/// (`--qtilde 0|1`, `--rule CLs|Pmu`, `--signalStrengthForExpected`, `--run blind|expected|observed|both`).
pub fn limits_with(
    model: &Model,
    opts: &LimitsOptions,
    log: &dyn Fn(&str),
) -> Result<Limits, String> {
    asymptotic_limits_generic(model, opts, log)
}

/// Asymptotic CLs / Pmu evaluation at a single fixed POI value `r` (`AsymptoticLimits --singlePoint`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SinglePointResult {
    /// Tested signal strength `r`.
    pub r: f64,
    /// Observed `CLs = clsb / clb` (or `0.0` if `clb == 0.0`; `NaN` when blind or `expected_only`).
    pub cls: f64,
    /// Observed exclusion metric for the active [`LimitRule`] (`cls` for `Cls`, `clsb` for `Pmu`;
    /// `NaN` when blind or `expected_only`).
    pub cls_obs: f64,
    /// Observed signal-plus-background p-value `p_mu = CLs+b` (`NaN` when blind or `expected_only`).
    pub clsb: f64,
    /// Observed background-only tail `1 - p_b = CLb` (`NaN` when blind or `expected_only`).
    pub clb: f64,
    /// Expected metric (`CLs` for `LimitRule::Cls`, `p_mu` for `LimitRule::Pmu`) at the 5 [`QUANTILES`]
    /// (`[exp-2, exp-1, exp0, exp+1, exp+2]`; `[NaN; 5]` when `observed_only`).
    pub expected: [f64; 5],
}

impl SinglePointResult {
    /// JSON summary matching the fields of `SinglePointResult`.
    pub fn to_json(&self) -> Value {
        let mut exp_map = Map::new();
        for (i, (key, _)) in QUANTILES.iter().enumerate() {
            if self.expected[i].is_finite() {
                exp_map.insert(key.to_string(), json!(self.expected[i]));
            }
        }
        let mut out = Map::new();
        out.insert("r".into(), json!(self.r));
        if self.cls.is_finite() {
            out.insert("cls".into(), json!(self.cls));
        }
        if self.cls_obs.is_finite() {
            out.insert("cls_obs".into(), json!(self.cls_obs));
        }
        if self.clsb.is_finite() {
            out.insert("clsb".into(), json!(self.clsb));
        }
        if self.clb.is_finite() {
            out.insert("clb".into(), json!(self.clb));
        }
        out.insert("expected".into(), Value::Object(exp_map));
        Value::Object(out)
    }
}

/// Evaluate asymptotic CLs, CLs+b (`p_mu`), CLb (`1 - p_b`), and the 5 expected quantile metrics at a single
/// signal strength `r` (`AsymptoticLimits --singlePoint`).
pub fn single_point(
    model: &Model,
    r: f64,
    opts: &LimitsOptions,
    log: &dyn Fn(&str),
) -> Result<SinglePointResult, String> {
    single_point_generic(model, r, opts, log)
}

/// Options for [`significance_with`] (`Significance` method).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignificanceOptions {
    /// Evaluate expected significance on a pre-fit Asimov dataset generated at `expect_signal` (`-t -1`).
    pub expected: bool,
    /// Signal strength for the expected Asimov dataset (`--expectSignal`, default `1.0`).
    pub expect_signal: f64,
    /// Allow signed negative significance for deficits below `signal_for_significance` (`--uncapped 1`, default `false`).
    pub uncapped: bool,
    /// Null-hypothesis signal strength `mu_0` (`--signalForSignificance`, default `0.0`).
    pub signal_for_significance: f64,
    /// Mirrors Combine's `--useMinos` flag (default `true`, `IR-08`; `hep-combine` always computes the
    /// exact profiled likelihood ratio without Combine's `ProfiledLikelihoodTestStatOpt` sign/zeroing bugs).
    pub use_minos: bool,
}

impl Default for SignificanceOptions {
    fn default() -> Self {
        Self {
            expected: false,
            expect_signal: 1.0,
            uncapped: false,
            signal_for_significance: 0.0,
            use_minos: true,
        }
    }
}

impl SignificanceOptions {
    /// Evaluate expected significance on a pre-fit Asimov dataset.
    pub fn with_expected(mut self, expected: bool) -> Self {
        self.expected = expected;
        self
    }

    /// Set signal strength for expected significance Asimov generation.
    pub fn with_expect_signal(mut self, expect_signal: f64) -> Self {
        self.expect_signal = expect_signal;
        self
    }

    /// Allow signed negative significance for deficits below `signal_for_significance`.
    pub fn with_uncapped(mut self, uncapped: bool) -> Self {
        self.uncapped = uncapped;
        self
    }

    /// Set the null-hypothesis signal strength `mu_0`.
    pub fn with_signal_for_significance(mut self, mu0: f64) -> Self {
        self.signal_for_significance = mu0;
        self
    }

    /// Set Combine's `--useMinos` flag.
    pub fn with_use_minos(mut self, use_minos: bool) -> Self {
        self.use_minos = use_minos;
        self
    }
}

/// A significance: Z, q0, best-fit r, one-sided p-value, uncapped mode, and null signal strength.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Significance {
    /// `Z = sqrt(q0)` when capped (`>= 0`), or `sign(best_r - null_signal) * sqrt(|q0|)` when uncapped.
    pub significance: f64,
    /// `q0 = 2 (NLL(r = null_signal) - NLL(best))` when capped (`>= 0`), or signed when uncapped.
    pub q0: f64,
    /// The best-fit POI value (`>= null_signal` when capped; allowed `< null_signal` when uncapped).
    pub best_r: f64,
    /// One-sided p-value `p0 = Phi(-Z) = norm_sf(Z)` (`0.5` at `Z = 0`; `> 0.5` for deficits when uncapped).
    pub pvalue: f64,
    /// Whether uncapped signed significance was computed (`--uncapped 1`).
    pub uncapped: bool,
    /// Null hypothesis signal strength `mu_0` (`--signalForSignificance`, default `0.0`).
    pub null_signal: f64,
}

impl Significance {
    /// `{"significance": .., "q0": .., "best_r": .., "pvalue": .., "uncapped": .., "null_signal": ..}`.
    pub fn to_json(&self) -> Value {
        json!({
            "significance": self.significance,
            "q0": self.q0,
            "best_r": self.best_r,
            "pvalue": self.pvalue,
            "uncapped": self.uncapped,
            "null_signal": self.null_signal,
        })
    }
}

/// The pre-fit Asimov dataset with r = `r` and nominal nuisances (Combine's `-t -1 --expectSignal r`), as a model.
pub fn asimov_signal(model: &Model, r: f64) -> Model {
    model.with_data(Some(model.bin_yields(&model.nominal(r), true)), None, None)
}

/// Profile-likelihood significance with full `Significance` options (`--uncapped`, `--pvalue`,
/// `--signalForSignificance`, `--expectSignal`, `--useMinos`).
pub fn significance_with(
    model: &Model,
    opts: &SignificanceOptions,
    log: &dyn Fn(&str),
) -> Result<Significance, String> {
    significance_generic(model, opts, log)
}

/// Fallible profile-likelihood significance of r > 0 (Z >= 0), returning `Err` on failure
/// instead of silently falling back to `Z = 0, p = 0.5` (`EXT-20`).
pub fn try_significance(
    model: &Model,
    expected: bool,
    expect_signal: f64,
    log: &dyn Fn(&str),
) -> Result<Significance, String> {
    let opts = SignificanceOptions {
        expected,
        expect_signal,
        ..SignificanceOptions::default()
    };
    significance_with(model, &opts, log)
}

/// Profile-likelihood significance of r > 0 (Z >= 0). `expected`: on the Asimov dataset with r = `expect_signal`
/// and nominal nuisances (Combine's `-t -1 --expectSignal`).
///
/// Backward-compatible wrapper around [`try_significance`] that returns a zero-significance
/// fallback on error; prefer [`try_significance`] or [`significance_with`] when error propagation is desired.
pub fn significance(
    model: &Model,
    expected: bool,
    expect_signal: f64,
    log: &dyn Fn(&str),
) -> Significance {
    try_significance(model, expected, expect_signal, log).unwrap_or(Significance {
        significance: 0.0,
        q0: 0.0,
        best_r: 0.0,
        pvalue: 0.5,
        uncapped: false,
        null_signal: 0.0,
    })
}
