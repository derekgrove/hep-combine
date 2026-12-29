//! The expected limits and tail probabilities of an Asimov dataset, at the five quantiles.

use super::super::bracket::{bracket_from, crossing};
use super::super::{
    bracket_above_typed, bracket_below_typed, norm_cdf, norm_isf, norm_ppf, norm_sf, LimitRule,
    LimitsOptions, ProfileCache, ProfileableLikelihood, QUANTILES,
};
use crate::error::{EngineError, EngineResult};
use crate::pyfmt::g;

const CONTEXT: &str = "expected_limits";

/// By how many standard deviations a dataset generated at `mu0` is away from the background-only expectation:
/// $\operatorname{sign}(\mu_0)\sqrt{q_{0,A}}$ on its Asimov profile.
fn signal_shift<B: ProfileableLikelihood>(
    profile: &mut ProfileCache<'_, B>,
    mu0: f64,
) -> EngineResult<f64> {
    if mu0 == 0.0 {
        return Ok(0.0);
    }
    let q0 = profile.q(0.0);
    if !q0.is_finite() {
        return Err(EngineError::non_finite(
            "",
            format!(
                "cannot evaluate background-only NLL on Asimov dataset generated at r = {}",
                g(mu0, 6)
            ),
        ));
    }
    Ok(q0.sqrt().copysign(mu0))
}

/// The background-only tail probability $1 - p_b$ of the quantile `p` of datasets generated with a signal that is
/// `shift` standard deviations away from none.
fn expected_clb(p: f64, shift: f64, mu0: f64) -> f64 {
    if mu0 == 0.0 {
        p
    } else {
        norm_cdf(norm_ppf(p) + shift)
    }
}

/// The five expected limits at the confidence level 1 - `alpha`, from the profile of the Asimov dataset with the signal
/// `opts.signal_for_expected`.
///
/// The limit of the quantile $p$ is where the profile reaches $q_A = s_p^2$, with
/// $s_p = \Phi^{-1}(p) + \Phi^{-1}(1 - \alpha\,w)$ and $w$ the quantile's CLb (CLs) or 1 (Pmu). Where $s_p$ is negative
/// the limit is below the best fit, on the other branch of the profile (`REV-STAT-03`); Combine squares it onto the
/// upper branch all the same, which `opts.legacy_pmu_compat` reproduces.
pub(crate) fn expected_limits<B: ProfileableLikelihood>(
    profile: &mut ProfileCache<'_, B>,
    opts: &LimitsOptions,
    alpha: f64,
    log: &dyn Fn(&str),
) -> EngineResult<[f64; 5]> {
    let mu0 = opts.signal_for_expected;
    let shift = signal_shift(profile, mu0)?;
    let mut expected = [f64::NAN; 5];
    for (i, &(_, p)) in QUANTILES.iter().enumerate() {
        let weight = match opts.rule {
            LimitRule::Cls => expected_clb(p, shift, mu0),
            LimitRule::Pmu => 1.0,
        };
        let s = norm_ppf(p) + norm_isf(alpha * weight);
        let mut quantile = Quantile {
            target: s * s,
            profile: &mut *profile,
            opts,
        };
        // The median, once known, is the scale of the searches for the upper quantiles.
        let median = Some(expected[2]).filter(|median| i > 2 && median.is_finite());
        expected[i] = if s <= 0.0 && !opts.legacy_pmu_compat {
            quantile.below_best_fit(s)?
        } else if mu0 == 0.0 {
            let previous = if i > 0 { expected[i - 1] } else { f64::NAN };
            quantile.above_zero(previous, median)?
        } else {
            let left = if s < 0.0 {
                quantile.legacy_below_best_fit()?
            } else {
                None
            };
            match left {
                Some(limit) => limit,
                None => quantile.above_best_fit(median)?,
            }
        };
    }

    let text: Vec<String> = QUANTILES
        .iter()
        .zip(&expected)
        .map(|((name, _), limit)| format!("{name} {}", g(*limit, 5)))
        .collect();
    log(&format!("  expected: {}", text.join(", ")));
    Ok(expected)
}

/// The search for the limit of one quantile: where the Asimov profile reaches `target`.
struct Quantile<'p, 'm, B: ProfileableLikelihood> {
    target: f64,
    profile: &'p mut ProfileCache<'m, B>,
    opts: &'p LimitsOptions,
}

impl<B: ProfileableLikelihood> Quantile<'_, '_, B> {
    /// What the searches find the zero of: positive around the best fit, negative beyond the limit.
    fn missing(&mut self, r: f64) -> f64 {
        self.target - self.profile.q(r)
    }

    fn crossing(&mut self, lo: f64, hi: f64) -> EngineResult<f64> {
        crossing(CONTEXT, &mut |r| self.missing(r), lo, hi)
    }

    fn poi_lower_bound(&self) -> f64 {
        self.profile.backend().param_bounds()[self.profile.poi_index()].0
    }

    /// Where a parabola with the uncertainty of the profile has the crossing above the best fit.
    fn estimate(&self) -> Option<f64> {
        let distance = self.target.sqrt() * self.profile.width()?;
        Some(self.profile.best_r().max(0.0) + distance)
    }

    /// The lowest value a limit below the best fit can have.
    fn left_end(&self) -> f64 {
        if self.opts.qtilde {
            0.0_f64.min(self.profile.best_r())
        } else {
            self.poi_lower_bound()
        }
    }

    /// Somewhere below the best fit where the profile is above the target, or the last point where it is known.
    fn bracket_below(&mut self, step: f64, end: f64) -> EngineResult<f64> {
        let best = self.profile.best_r();
        bracket_below_typed(&mut |r| self.missing(r), best, step, end)
    }

    /// The limit for an $s_p$ that is not positive: the crossing below the best fit, or the end of the range.
    fn below_best_fit(&mut self, s: f64) -> EngineResult<f64> {
        let best = self.profile.best_r();
        let end = self.left_end();
        if self.opts.signal_for_expected == 0.0 && end >= 0.0 {
            // Without signal the best fit is 0, also where a change of discrete choice puts it just above.
            return Ok(0.0);
        }
        if s == 0.0 || best <= end {
            return Ok(best.max(end));
        }
        let (step, fallback) = if end.is_finite() {
            let at_end = self.missing(end);
            if at_end.is_finite() {
                return if at_end <= 0.0 {
                    self.crossing(end, best)
                } else {
                    Ok(end)
                };
            }
            (0.5 * (best - end).abs().max(1e-6), end)
        } else {
            (0.5 * best.abs().max(1.0), 0.0_f64.min(best))
        };
        let Ok(lo) = self.bracket_below(step, end) else {
            return Ok(fallback);
        };
        if self.missing(lo) <= 0.0 {
            self.crossing(lo, best)
        } else {
            Ok(lo)
        }
    }

    /// The crossing below the best fit as Combine finds it for a negative $s_p$, if it does.
    fn legacy_below_best_fit(&mut self) -> EngineResult<Option<f64>> {
        let best = self.profile.best_r();
        let end = self.left_end();
        if best > end && end.is_finite() && self.missing(end) < 0.0 {
            return self.crossing(end, best).map(Some);
        }
        if !self.opts.qtilde {
            let step = 0.5 * best.abs().max(1.0);
            if let Ok(lo) = self.bracket_below(step, end) {
                if self.missing(lo) <= 0.0 {
                    return self.crossing(lo, best).map(Some);
                }
            }
        }
        Ok(None)
    }

    /// The limit on a dataset without signal, whose best fit is 0. `previous` is the limit of the quantile before.
    fn above_zero(&mut self, previous: f64, median: Option<f64>) -> EngineResult<f64> {
        // Combine starts each search at the limit of the quantile before (`AsymptoticLimits.cc:436-437`, quirk Q003).
        // With `--rule Pmu`, where a negative s_p was squared onto this branch (at `--cl 0.9`, 0.5662 for exp-2), the
        // next limit (0.2277 for exp-1) can lie below that start, and Combine gives the start.
        let legacy_pmu = self.opts.legacy_pmu_compat && self.opts.rule == LimitRule::Pmu;
        let lo = if legacy_pmu && previous.is_finite() && previous > 0.0 {
            previous
        } else {
            0.0
        };
        if lo > 0.0 {
            let at_lo = self.missing(lo);
            if !at_lo.is_finite() {
                return Err(EngineError::non_finite(
                    "",
                    format!(
                        "profile fit failed / non-finite Asimov profile at r = {}",
                        g(lo, 6)
                    ),
                ));
            }
            if at_lo <= 0.0 {
                return Ok(lo);
            }
        }
        let estimate = self.estimate();
        let step = median.or(estimate).unwrap_or(1.0).max(1e-3);
        let (inner, hi) = bracket_from(&mut |r| self.missing(r), lo, estimate, step)?;
        self.crossing(inner, hi).or_else(|error| {
            // The best fit of the dataset can be above `lo`, with the profile at `lo` past the target already
            // (constrained global observables, a change of discrete choice). The limit is then above the best fit.
            let best = self.profile.best_r();
            if !(best > lo && self.missing(lo) <= 0.0) {
                return Err(error);
            }
            let hi = if hi > best {
                hi
            } else {
                bracket_above_typed(&mut |r| self.missing(r), best, best.max(1e-3))?
            };
            self.crossing(best, hi)
        })
    }

    /// The limit on a dataset with signal: the crossing above its best fit.
    fn above_best_fit(&mut self, median: Option<f64>) -> EngineResult<f64> {
        let best = self.profile.best_r();
        let step = median
            .filter(|&median| median > best)
            .map_or(best.abs().max(1.0), |median| median - best);
        let estimate = self.estimate();
        let (lo, hi) = bracket_from(&mut |r| self.missing(r), best, estimate, step.max(1e-3))?;
        self.crossing(lo, hi)
    }
}

/// The five expected values of CLs (or `p_mu`, by the rule) at `r`, from the profile of the Asimov dataset with the
/// signal `opts.signal_for_expected`.
pub(super) fn expected_tails<B: ProfileableLikelihood>(
    profile: &mut ProfileCache<'_, B>,
    r: f64,
    opts: &LimitsOptions,
) -> EngineResult<[f64; 5]> {
    let mu0 = opts.signal_for_expected;
    let shift = signal_shift(profile, mu0)?;
    let q = profile.q(r);
    if !q.is_finite() {
        return Err(EngineError::non_finite(
            "single_point",
            format!("non-finite Asimov profile at r = {}", g(r, 6)),
        ));
    }
    let distance = if r < profile.best_r() && mu0 != 0.0 {
        -q.sqrt()
    } else {
        q.sqrt()
    };
    Ok(QUANTILES.map(|(_, p)| {
        let pmu = norm_sf(distance - norm_ppf(p));
        let clb = expected_clb(p, shift, mu0);
        match opts.rule {
            LimitRule::Pmu => pmu,
            LimitRule::Cls if clb > 0.0 => pmu / clb,
            LimitRule::Cls => 0.0,
        }
    }))
}
