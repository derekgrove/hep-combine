//! Discovery significance (`Combine -M Significance`) for any [`ProfileableLikelihood`].

use super::binned::{observables_moved_to, ConditionalFit};
use super::{
    norm_sf, Likelihood, ProfileCache, ProfileableLikelihood, Significance, SignificanceOptions,
};
use crate::error::{EngineError, EngineResult};
use crate::model::Model;
use crate::pyfmt::g;

/// The fit of the data that gives the nuisance parameters of a post-fit Asimov dataset their values (`INF-14`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PostfitAsimovFit {
    /// Fit observed data with the primary POI fixed at `opts.expect_signal` (exact CMS Combine
    /// `-t -1 --toysFrequentist --expectSignal <mu> -M Significance` convention).
    #[default]
    ExpectSignal,
    /// Fit observed data under the background-only hypothesis (`POI = 0`), shift global
    /// observables to those B-only post-fit nuisances $\hat{\hat\theta}(0)$, and generate the
    /// Asimov dataset with `POI = opts.expect_signal` on top of $\hat{\hat\theta}(0)$.
    BackgroundOnly,
}

/// Discovery significance (`Combine -M Significance`) for any [`ProfileableLikelihood`], with all of
/// [`SignificanceOptions`]: capped at 0 or signed (`--uncapped 1`), observed or expected on a pre-fit Asimov dataset
/// (`-t -1 --expectSignal`), against any signal (`--signalForSignificance`).
pub fn significance_generic<L: ProfileableLikelihood>(
    model: &L,
    opts: &SignificanceOptions,
    log: &dyn Fn(&str),
) -> Result<Significance, String> {
    significance_generic_typed(model, opts, log).map_err(String::from)
}

/// [`significance_generic`] with a typed error (`ARCH-04`).
pub fn significance_generic_typed<L: ProfileableLikelihood>(
    model: &L,
    opts: &SignificanceOptions,
    log: &dyn Fn(&str),
) -> EngineResult<Significance> {
    significance_generic_with_asimov_typed(model, opts, true, log)
}

/// [`significance_generic`] with the choice of the Asimov dataset for `opts.expected`: pre-fit (`-t -1`) or, with
/// `prefit_asimov = false`, post-fit (`-t -1 --toysFrequentist`, `INF-14`).
pub fn significance_generic_with_asimov<L: ProfileableLikelihood>(
    model: &L,
    opts: &SignificanceOptions,
    prefit_asimov: bool,
    log: &dyn Fn(&str),
) -> Result<Significance, String> {
    significance_generic_with_asimov_typed(model, opts, prefit_asimov, log).map_err(String::from)
}

/// The expected significance on the post-fit Asimov dataset of a fit to the data at `opts.expect_signal`, as Combine's
/// `-M Significance -t -1 --toysFrequentist --expectSignal <mu>` (`INF-14`).
pub fn expected_significance_postfit_asimov<L: ProfileableLikelihood>(
    model: &L,
    opts: &SignificanceOptions,
    log: &dyn Fn(&str),
) -> Result<Significance, String> {
    significance_generic_with_asimov(model, &opts.with_expected(true), false, log)
}

/// [`expected_significance_postfit_asimov`] of a binned [`Model`], with the choice of the fit that gives the nuisance
/// parameters their values (`INF-14`).
pub fn expected_significance_postfit_asimov_with_mode(
    model: &Model,
    opts: &SignificanceOptions,
    mode: PostfitAsimovFit,
    log: &dyn Fn(&str),
) -> Result<Significance, String> {
    match mode {
        PostfitAsimovFit::ExpectSignal => expected_significance_postfit_asimov(model, opts, log),
        PostfitAsimovFit::BackgroundOnly => {
            let asimov = signal_on_fitted_background(model, opts.expect_signal, log)
                .map_err(String::from)?;
            significance_generic(&asimov, &opts.with_expected(false), log)
        }
    }
}

/// The dataset expected with the signal `signal` and the nuisance parameters (with the MC statistics) at their values
/// in a background-only fit to the data.
fn signal_on_fitted_background(
    model: &Model,
    signal: f64,
    log: &dyn Fn(&str),
) -> EngineResult<Model> {
    model.validate_likelihood_typed()?;
    check_finite("expect_signal", signal)?;
    let fitted = ConditionalFit::new(model, &crate::diagnostics::background_only_fixed(model))?;
    if !fitted.nll.is_finite() {
        return Err(EngineError::non_finite(
            "asimov",
            "cannot construct B-only post-fit Asimov dataset: non-finite NLL",
        ));
    }
    let (_, mc_stat) = model.expected(&fitted.point);
    let observables = observables_moved_to(model, &fitted.point);
    log(&format!(
        "  Asimov dataset (B-only post-fit nuisances, injected {} = {}): B-only fit NLL {:.4} ({})",
        model.poi,
        g(signal, 4),
        fitted.nll,
        fitted.status()
    ));

    let mut with_signal = fitted.point;
    with_signal[model.primary_poi()] = signal;
    let yields = model.sum_by_bin(model.cell_yields(&with_signal).into_iter());
    let mc_error = model.mc_error(&model.cell_coeffs(&with_signal));
    let counts = yields
        .iter()
        .zip(&mc_error)
        .zip(&mc_stat)
        .map(|((yields, error), shift)| {
            let mu = yields + error * shift;
            // (`max` would turn a NaN into 0)
            if mu < 0.0 {
                0.0
            } else {
                mu
            }
        })
        .collect();
    Ok(model.with_data(Some(counts), Some(observables), Some(mc_stat)))
}

fn check_finite(option: &str, value: f64) -> EngineResult<()> {
    if value.is_finite() {
        return Ok(());
    }
    Err(EngineError::invalid_argument(
        "significance",
        format!("{option} must be finite, got {value}"),
    ))
}

/// `dataset` with the range that the POI may have in the best fit of a significance: from the null signal on, or with
/// `opts.uncapped` also below it.
pub(crate) fn significance_range<L: ProfileableLikelihood>(
    dataset: &L,
    opts: &SignificanceOptions,
) -> EngineResult<L> {
    let mu0 = opts.signal_for_significance;
    let (lo, hi) = dataset.param_bounds()[dataset.primary_poi_index()];
    if hi < mu0 {
        return Err(EngineError::out_of_domain(
            "significance",
            format!(
                "null signal {} exceeds upper bound {} of '{}'",
                g(mu0, 6),
                g(hi, 6),
                dataset.primary_poi_name()
            ),
        ));
    }
    // The best fit may go below mu0 only where a deficit counts, down to a lower bound that was chosen (`--rMin -5`)
    // rather than the default of 0.
    let lower = if !opts.uncapped {
        mu0
    } else if lo >= mu0 || lo == 0.0 {
        f64::NEG_INFINITY
    } else {
        lo
    };
    dataset.with_poi_bounds_typed(lower, hi)
}

/// The excess over the null signal as `(q0, Z)`, both negative for a deficit (which `opts.uncapped` lets count).
pub(crate) fn excess<L: ProfileableLikelihood>(
    profile: &mut ProfileCache<'_, L>,
    opts: &SignificanceOptions,
) -> EngineResult<(f64, f64)> {
    let mu0 = opts.signal_for_significance;
    let null = profile.nll(mu0);
    let (best_r, min_nll) = (profile.best_r(), profile.min_nll());
    if !null.is_finite() || !min_nll.is_finite() {
        return Err(EngineError::non_finite(
            "significance",
            format!(
                "non-finite NLL (min = {min_nll}, null at {} = {null})",
                g(mu0, 6)
            ),
        ));
    }
    // A difference within the rounding of the two NLLs is none: a dataset without an excess has Z = 0 and p = 0.5.
    let rounding = 8.0 * f64::EPSILON * null.abs().max(min_nll.abs()).max(1.0);
    let rise = null - min_nll;
    Ok(if rise <= rounding || (!opts.uncapped && best_r <= mu0) {
        (0.0, 0.0)
    } else if best_r < mu0 {
        (-2.0 * rise, -(2.0 * rise).sqrt())
    } else {
        (2.0 * rise, (2.0 * rise).sqrt())
    })
}

/// [`significance_generic_with_asimov`] with a typed error (`ARCH-04`).
pub fn significance_generic_with_asimov_typed<L: ProfileableLikelihood>(
    model: &L,
    opts: &SignificanceOptions,
    prefit_asimov: bool,
    log: &dyn Fn(&str),
) -> EngineResult<Significance> {
    model.validate_likelihood_typed()?;
    let mu0 = opts.signal_for_significance;
    check_finite("signal_for_significance", mu0)?;
    let asimov = if opts.expected {
        check_finite("expect_signal", opts.expect_signal)?;
        Some(model.generate_asimov_at_typed(opts.expect_signal, prefit_asimov, log)?)
    } else {
        None
    };
    let dataset = asimov.as_ref().unwrap_or(model);

    let ranged = significance_range(dataset, opts)?;

    let hint = if opts.expected {
        Some(opts.expect_signal)
    } else {
        Some(mu0).filter(|&mu0| mu0 != 0.0)
    };
    let poi = ranged.primary_poi_name();
    let mut profile = ProfileCache::new_with_hint(&ranged, poi, Vec::new(), hint)?;
    let (q0, z) = excess(&mut profile, opts)?;
    let best_r = profile.best_r();
    let pvalue = norm_sf(z);

    let winner = match &profile.best_fit().label {
        Some(label) => format!(" (winner {label})"),
        None => String::new(),
    };
    log(&format!(
        "  significance: best fit {poi} = {}{winner}, q0 = {}, Z = {}, p = {}",
        g(best_r, 4),
        g(q0, 5),
        g(z, 5),
        g(pvalue, 5)
    ));
    Ok(Significance {
        significance: z,
        q0,
        best_r,
        pvalue,
        uncapped: opts.uncapped,
        null_signal: mu0,
    })
}
