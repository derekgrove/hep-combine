//! Asymptotic limits and single points (`Combine -M AsymptoticLimits`) for any [`ProfileableLikelihood`].

mod expected;
mod observed;

pub(crate) use expected::expected_limits;
use expected::expected_tails;
pub(crate) use observed::observed_limit;

use super::{
    cls_at_r, LimitRule, Limits, LimitsOptions, ProfileCache, ProfileableLikelihood,
    SinglePointResult,
};
use crate::error::{EngineError, EngineResult};
use crate::pyfmt::g;

/// Check that `cl` is in `(0, 1)` and return `alpha = 1 - cl`; anything else is an
/// [`EngineError::InvalidArgument`] (`ARCH-04`).
pub fn validate_cl_typed(cl: f64) -> EngineResult<f64> {
    let refused = |why: &str| {
        Err(EngineError::invalid_argument(
            "",
            format!("a confidence level of {}: {why}", g(cl, 6)),
        ))
    };
    if !(cl > 0.0 && cl < 1.0) {
        return refused("a limit has one above 0 and below 1");
    }
    let alpha = 1.0 - cl;
    if alpha >= 1.0 {
        return refused("too near 0 for a limit (one minus the level is 1)");
    }
    Ok(alpha)
}

/// `model` with the primary POI from `lower` up to its upper bound, or up to infinity where the kernel lets a limit
/// go above that bound (`reopen`: whatever the kernel).
fn with_limit_range<L: ProfileableLikelihood>(
    model: &L,
    lower: f64,
    reopen: bool,
    qtilde: bool,
) -> EngineResult<L> {
    let bound = model.param_bounds()[model.primary_poi_index()].1;
    let upper = if reopen || (model.widen_upper_bound_for_limits() && bound.is_finite()) {
        f64::INFINITY
    } else {
        bound
    };
    if lower > upper {
        return Err(EngineError::invalid_argument(
            "AsymptoticLimits",
            format!(
                "--rMax ({}) must be >= {} when qtilde={}",
                g(bound, 6),
                g(lower, 6),
                u8::from(qtilde)
            ),
        ));
    }
    model.with_poi_bounds_typed(lower, upper)
}

/// The Asimov dataset of `model` at `mu0`, with the range of the POI that limits need.
fn asimov_for_limits<L: ProfileableLikelihood>(
    model: &L,
    mu0: f64,
    prefit: bool,
    qtilde: bool,
    log: &dyn Fn(&str),
) -> EngineResult<L> {
    let asimov = model.generate_asimov_at_typed(mu0, prefit, log)?;
    asimov_range(&asimov, mu0, qtilde)
}

/// An Asimov dataset generated at `mu0`, with the range of the POI that limits need. The background-only one starts at
/// 0 also for the unbounded test statistic: Combine's `--qtilde 0` search can end on the negative side (`-19.9997`).
pub(crate) fn asimov_range<L: ProfileableLikelihood>(
    asimov: &L,
    mu0: f64,
    qtilde: bool,
) -> EngineResult<L> {
    let (lo, hi) = asimov.param_bounds()[asimov.primary_poi_index()];
    let floor = 0.0_f64.min(mu0);
    let lower = if mu0 == 0.0 {
        0.0
    } else if qtilde {
        floor
    } else if lo > floor {
        f64::NEG_INFINITY
    } else {
        lo
    };
    with_limit_range(asimov, lower, hi < mu0, qtilde)
}

/// `model` with the range of the POI that limits on its data need.
pub(crate) fn data_range<L: ProfileableLikelihood>(model: &L, qtilde: bool) -> EngineResult<L> {
    let lo = model.param_bounds()[model.primary_poi_index()].0;
    let lower = if qtilde {
        0.0
    } else if lo >= 0.0 {
        f64::NEG_INFINITY
    } else {
        lo
    };
    with_limit_range(model, lower, false, qtilde)
}

/// Which results a calculation makes.
#[derive(Clone, Copy)]
struct Wanted {
    expected: bool,
    observed: bool,
}

impl Wanted {
    /// What `opts` ask for; errors are about `context`.
    fn new(opts: &LimitsOptions, context: &str) -> EngineResult<Self> {
        for (flag, name) in [(opts.expected_only, "expected_only"), (opts.blind, "blind")] {
            if flag && opts.observed_only {
                return Err(EngineError::invalid_argument(
                    context,
                    format!("{name} and observed_only cannot both be true"),
                ));
            }
        }
        Ok(Self {
            expected: !opts.observed_only,
            observed: !opts.blind && !opts.expected_only,
        })
    }

    /// Whether the background-only Asimov dataset is needed: for expected results without signal, and for CLb.
    fn background_asimov(self, opts: &LimitsOptions) -> bool {
        (self.expected && opts.signal_for_expected == 0.0) || self.observed
    }
}

fn check_signal_for_expected(opts: &LimitsOptions, context: &str) -> EngineResult<()> {
    if opts.signal_for_expected.is_finite() {
        return Ok(());
    }
    Err(EngineError::invalid_argument(
        context,
        format!(
            "signal_for_expected must be finite, got {}",
            opts.signal_for_expected
        ),
    ))
}

/// The five results of `measure` on the Asimov dataset with the signal `opts.signal_for_expected`: that of
/// `background` where there is none, and one made here otherwise.
fn on_expected_dataset<L: ProfileableLikelihood>(
    model: &L,
    background: Option<&mut ProfileCache<'_, L>>,
    opts: &LimitsOptions,
    prefit: bool,
    log: &dyn Fn(&str),
    measure: impl FnOnce(&mut ProfileCache<'_, L>) -> EngineResult<[f64; 5]>,
) -> EngineResult<[f64; 5]> {
    let mu0 = opts.signal_for_expected;
    if let Some(profile) = background.filter(|_| mu0 == 0.0) {
        return measure(profile);
    }
    let asimov = asimov_for_limits(model, mu0, prefit, opts.qtilde, log)?;
    let name = model.primary_poi_name();
    measure(&mut ProfileCache::new_with_hint(
        &asimov,
        name,
        Vec::new(),
        Some(mu0),
    )?)
}

/// Asymptotic limits with explicit choices of the Asimov dataset (`prefit_asimov`: nominal nuisances instead of
/// fitted ones) and of the results.
fn limits_of<L: ProfileableLikelihood>(
    model: &L,
    opts: &LimitsOptions,
    prefit_asimov: bool,
    wanted: Wanted,
    log: &dyn Fn(&str),
) -> EngineResult<Limits> {
    model.validate_likelihood_typed()?;
    let alpha = validate_cl_typed(opts.cl)?;
    check_signal_for_expected(opts, "asymptotic_limits")?;

    let poi = model.primary_poi_name();
    let log_best_fit = |what: &str, profile: &ProfileCache<'_, L>, note: &str| {
        let note = match &profile.best_fit().label {
            Some(label) => format!(" (winner [{label}])"),
            None => note.to_string(),
        };
        log(&format!(
            "  {what} best fit {poi} = {}{note}",
            g(profile.best_r(), 4)
        ));
    };

    let asimov = if wanted.background_asimov(opts) {
        Some(asimov_for_limits(
            model,
            0.0,
            prefit_asimov,
            opts.qtilde,
            log,
        )?)
    } else {
        None
    };
    let mut background = asimov.as_ref().map(ProfileCache::new).transpose()?;
    if let Some(profile) = &background {
        log_best_fit("Asimov", profile, " (should be ~0)");
    }

    let expected = if wanted.expected {
        on_expected_dataset(
            model,
            background.as_mut(),
            opts,
            prefit_asimov,
            log,
            |profile| expected_limits(profile, opts, alpha, log),
        )?
    } else {
        [f64::NAN; 5]
    };

    let observed = match &mut background {
        Some(background) if wanted.observed => {
            let with_data = data_range(model, opts.qtilde)?;
            let mut data = ProfileCache::new(&with_data)?;
            log_best_fit("data", &data, "");
            let median = expected[2];
            Some(observed_limit(
                &mut data, background, opts, alpha, median, log,
            )?)
        }
        _ => None,
    };
    Ok(Limits { expected, observed })
}

/// Asymptotic limits with explicit choices of the Asimov dataset (`prefit_asimov`: nominal nuisances instead of
/// fitted ones) and of the results, for [`crate::stats::limits`] and the commands with choices of their own.
pub fn asymptotic_limits_with_flags<L: ProfileableLikelihood>(
    model: &L,
    opts: &LimitsOptions,
    prefit_asimov: bool,
    compute_expected: bool,
    compute_observed: bool,
    log: &dyn Fn(&str),
) -> Result<Limits, String> {
    let wanted = Wanted {
        expected: compute_expected,
        observed: compute_observed,
    };
    limits_of(model, opts, prefit_asimov, wanted, log).map_err(String::from)
}

/// Asymptotic upper limits (`Combine -M AsymptoticLimits`) for any [`ProfileableLikelihood`], with all of
/// [`LimitsOptions`].
pub fn asymptotic_limits_generic<L: ProfileableLikelihood>(
    model: &L,
    opts: &LimitsOptions,
    log: &dyn Fn(&str),
) -> Result<Limits, String> {
    asymptotic_limits_generic_typed(model, opts, log).map_err(String::from)
}

/// [`asymptotic_limits_generic`] with a typed error (`ARCH-04`).
pub fn asymptotic_limits_generic_typed<L: ProfileableLikelihood>(
    model: &L,
    opts: &LimitsOptions,
    log: &dyn Fn(&str),
) -> EngineResult<Limits> {
    let wanted = Wanted::new(opts, "asymptotic_limits")?;
    limits_of(model, opts, opts.blind, wanted, log)
}

/// Asymptotic CLs, CLs+b (`p_mu`), CLb (`1 - p_b`) and the five expected values at a single signal strength `r`
/// (`Combine -M AsymptoticLimits --singlePoint`) for any [`ProfileableLikelihood`].
pub fn single_point_generic<L: ProfileableLikelihood>(
    model: &L,
    r: f64,
    opts: &LimitsOptions,
    log: &dyn Fn(&str),
) -> Result<SinglePointResult, String> {
    single_point(model, r, opts, log).map_err(String::from)
}

fn single_point<L: ProfileableLikelihood>(
    model: &L,
    r: f64,
    opts: &LimitsOptions,
    log: &dyn Fn(&str),
) -> EngineResult<SinglePointResult> {
    const CONTEXT: &str = "single_point";
    model.validate_likelihood_typed()?;
    if !r.is_finite() {
        return Err(EngineError::invalid_argument(
            CONTEXT,
            format!("r must be finite, got {r}"),
        ));
    }
    let wanted = Wanted::new(opts, CONTEXT)?;
    check_signal_for_expected(opts, CONTEXT)?;

    let asimov = if wanted.background_asimov(opts) {
        Some(asimov_for_limits(model, 0.0, opts.blind, opts.qtilde, log)?)
    } else {
        None
    };
    let mut background = asimov.as_ref().map(ProfileCache::new).transpose()?;

    let expected = if wanted.expected {
        on_expected_dataset(
            model,
            background.as_mut(),
            opts,
            opts.blind,
            log,
            |profile| expected_tails(profile, r, opts),
        )?
    } else {
        [f64::NAN; 5]
    };

    let (cls, clsb, clb) = match &mut background {
        Some(background) if wanted.observed => {
            let with_data = data_range(model, opts.qtilde)?;
            let mut data = ProfileCache::new(&with_data)?;
            let tails = cls_at_r(&mut data, background, r, opts.qtilde);
            let (cls, clsb, clb) = tails;
            if !cls.is_finite() || !clsb.is_finite() || !clb.is_finite() {
                return Err(EngineError::non_finite(
                    CONTEXT,
                    format!("non-finite data profile at r = {}", g(r, 6)),
                ));
            }
            log(&format!(
                "  singlePoint r = {}: CLs = {}, CLs+b = {}, CLb = {}",
                g(r, 5),
                g(cls, 5),
                g(clsb, 5),
                g(clb, 5)
            ));
            tails
        }
        _ => (f64::NAN, f64::NAN, f64::NAN),
    };
    Ok(SinglePointResult {
        r,
        cls,
        cls_obs: match opts.rule {
            LimitRule::Cls => cls,
            LimitRule::Pmu => clsb,
        },
        clsb,
        clb,
        expected,
    })
}
