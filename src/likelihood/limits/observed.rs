//! The observed limit.

use super::super::bracket::{bracket_from, crossing};
use super::super::{
    cls_at_r, pmu_at_r, LimitRule, LimitsOptions, ProfileCache, ProfileableLikelihood,
};
use crate::error::{EngineError, EngineResult};
use crate::pyfmt::g;

const CONTEXT: &str = "observed_limit";

/// CLs, or `p_mu` with the rule Pmu, as a function of r.
struct TailCurve<'p, 'd, 'a, D: ProfileableLikelihood, A: ProfileableLikelihood> {
    data: &'p mut ProfileCache<'d, D>,
    background: &'p mut ProfileCache<'a, A>,
    opts: &'p LimitsOptions,
}

impl<D: ProfileableLikelihood, A: ProfileableLikelihood> TailCurve<'_, '_, '_, D, A> {
    fn name(&self) -> &'static str {
        match self.opts.rule {
            LimitRule::Cls => "CLs",
            LimitRule::Pmu => "Pmu",
        }
    }

    /// The curve at `r`, and CLb there (1 where the curve does not depend on it).
    fn at(&mut self, r: f64) -> (f64, f64) {
        let qtilde = self.opts.qtilde;
        match self.opts.rule {
            LimitRule::Pmu if !qtilde => (pmu_at_r::<D, A>(self.data, None, r, false), 1.0),
            LimitRule::Pmu => (cls_at_r(self.data, self.background, r, qtilde).1, 1.0),
            LimitRule::Cls => {
                let (cls, _, clb) = cls_at_r(self.data, self.background, r, qtilde);
                (cls, clb)
            }
        }
    }

    /// [`Self::at`] for a point where the curve has to exist.
    fn finite_at(&mut self, r: f64) -> EngineResult<(f64, f64)> {
        let (value, clb) = self.at(r);
        if value.is_finite() && clb.is_finite() {
            return Ok((value, clb));
        }
        Err(EngineError::non_finite(
            "",
            format!(
                "profile fit failed / non-finite {} at r = {}",
                self.name(),
                g(r, 6)
            ),
        ))
    }
}

/// The observed limit at the confidence level 1 - `alpha`: where CLs (or `p_mu`) falls to `alpha`, above the best fit
/// of the `data`. `median` is the expected limit, for the scale of the search; without one it is the best fit's
/// uncertainty.
pub(crate) fn observed_limit<D: ProfileableLikelihood, A: ProfileableLikelihood>(
    data: &mut ProfileCache<'_, D>,
    background: &mut ProfileCache<'_, A>,
    opts: &LimitsOptions,
    alpha: f64,
    median: f64,
    log: &dyn Fn(&str),
) -> EngineResult<f64> {
    let best = data.best_r();
    let usable = |scale: &f64| scale.is_finite() && *scale > 0.0;
    let median = Some(median).filter(usable);
    let scale = median
        .or(Some(data.uncertainty()).filter(usable))
        .unwrap_or(1.0);
    let estimate = median.filter(|_| data.width().is_some());
    let mut curve = TailCurve {
        data,
        background,
        opts,
    };
    let found = |limit: f64| {
        log(&format!("  observed: {}", g(limit, 5)));
        Ok(limit)
    };

    let mut lo = best.max(0.0) + 1e-4 * scale;
    let (mut at_lo, mut clb) = curve.finite_at(lo)?;
    // With the unbounded test statistic, data far below the expectation can have p_mu(0) <= alpha already: the limit is
    // then between the best fit and 0.
    if !opts.qtilde && opts.rule == LimitRule::Pmu && best < 0.0 && at_lo <= alpha {
        let above_best = best + 1e-4 * scale.min(best.abs().max(1e-6));
        let (value, _) = curve.at(above_best);
        if !value.is_finite() {
            return Err(EngineError::non_finite(
                "",
                format!(
                    "profile fit failed / non-finite {} in [{}, {}]",
                    curve.name(),
                    g(above_best, 6),
                    g(lo, 6)
                ),
            ));
        }
        if value > alpha {
            return found(crossing(
                CONTEXT,
                &mut |r| curve.at(r).0 - alpha,
                above_best,
                lo,
            )?);
        }
        (lo, at_lo, clb) = (above_best, value, 1.0);
    }

    if clb == 0.0 {
        return Err(EngineError::out_of_domain(
            "",
            format!(
                "no observed limit: the data are so far below the expectation that the tail probabilities CLs is the ratio of are both 0 to machine precision just above the best fit, {}",
                g(best, 6)
            ),
        ));
    }
    if at_lo < alpha {
        let mut below = g(alpha, 6);
        if below == "1" {
            below = format!("1 - {}", g(opts.cl, 6));
        }
        return Err(EngineError::out_of_domain(
            "",
            format!(
                "no observed limit at a confidence level of {}: every r above the best fit, {}, has a {} below {below}",
                g(opts.cl, 6),
                g(best, 6),
                curve.name()
            ),
        ));
    }
    if at_lo == alpha {
        return found(lo);
    }

    let mut excess = |r: f64| curve.at(r).0 - alpha;
    let estimate = estimate.map(|median| (best.max(0.0) + median).max(1.05 * lo));
    let step = scale.max(lo.abs()).max(1e-3);
    let (lo, hi) = bracket_from(&mut excess, lo, estimate, step)?;
    found(crossing(CONTEXT, &mut excess, lo, hi)?)
}
