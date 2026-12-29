//! Tail probabilities: the standard normal distribution, and CLs, CLs+b and CLb from profile test statistics.

use statrs::distribution::{ContinuousCDF, Normal};

use super::{ProfileCache, ProfileableLikelihood};

/// $\Phi(x)$, the standard normal CDF.
pub fn norm_cdf(x: f64) -> f64 {
    Normal::standard().cdf(x)
}

/// $1 - \Phi(x)$, accurate in the upper tail.
pub fn norm_sf(x: f64) -> f64 {
    Normal::standard().sf(x)
}

/// $\Phi^{-1}(p)$, the standard normal quantile function.
pub fn norm_ppf(p: f64) -> f64 {
    Normal::standard().inverse_cdf(p)
}

/// $\Phi^{-1}(1 - p)$, accurate for small $p$.
pub fn norm_isf(p: f64) -> f64 {
    -norm_ppf(p)
}

/// Whether `q` can be a test statistic: finite, and negative by no more than rounding.
fn is_test_statistic(q: f64) -> bool {
    q.is_finite() && q >= -1e-12
}

/// The asymptotic `(CLs, p_mu, 1 - p_b)` for the test statistics `q_mu` of the data and `q_A` of the background-only
/// Asimov dataset.
///
/// A test statistic that is not finite (a failed fit, a wall where the likelihood is infinite) or negative beyond
/// rounding gives `(NaN, NaN, NaN)`, so that it can never look like `CLs = 0`, "excluded" (`INF-07`, `ARCH-05`).
pub fn cls_from_q(qmu: f64, qa: f64, qtilde: bool) -> (f64, f64, f64) {
    if !is_test_statistic(qmu) || !is_test_statistic(qa) {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let qmu = qmu.max(0.0);
    let qa = qa.max(0.0);
    let (pmu, one_minus_pb) = if qtilde && qmu > qa && qa > 0.0 {
        let two_sigma = 2.0 * qa.sqrt();
        (
            norm_sf((qmu + qa) / two_sigma),
            norm_sf((qmu - qa) / two_sigma),
        )
    } else {
        (norm_sf(qmu.sqrt()), norm_cdf(qa.sqrt() - qmu.sqrt()))
    };
    if !pmu.is_finite() || !one_minus_pb.is_finite() {
        return (f64::NAN, pmu, one_minus_pb);
    }
    let cls = if one_minus_pb > 0.0 {
        pmu / one_minus_pb
    } else {
        0.0
    };
    (cls, pmu, one_minus_pb)
}

/// `(CLs, p_mu, 1 - p_b)` at `r` from the profiles of the data and of the background-only Asimov dataset, with the
/// bounded LHC test statistic $\tilde{q}_\mu$ (`qtilde = true`) or the unbounded ATLAS $q_\mu$ (Combine
/// `--qtilde 0`). In both, $q_\mu = 0$ for $r < \hat{r}_{\text{data}}$ (`AsymptoticLimits.cc:300`).
pub fn cls_at_r<D: ProfileableLikelihood, A: ProfileableLikelihood>(
    data: &mut ProfileCache<'_, D>,
    asimov: &mut ProfileCache<'_, A>,
    r: f64,
    qtilde: bool,
) -> (f64, f64, f64) {
    let qmu = data.q_tilde(r);
    let qa = asimov.q(r);
    cls_from_q(qmu, qa, qtilde)
}

/// The signal-plus-background p-value $p_\mu(r)$.
///
/// The bounded $\tilde{q}_\mu$ (`qtilde = true`) needs the `asimov` profile for its branch above $q_A$. The unbounded
/// $q_\mu$ needs only the data, also at $r < 0$, where a background-only Asimov dataset may have no likelihood.
pub fn pmu_at_r<D: ProfileableLikelihood, A: ProfileableLikelihood>(
    data: &mut ProfileCache<'_, D>,
    asimov: Option<&mut ProfileCache<'_, A>>,
    r: f64,
    qtilde: bool,
) -> f64 {
    match asimov {
        Some(asimov) if qtilde => cls_at_r(data, asimov, r, true).1,
        _ => {
            let qmu = data.q_tilde(r);
            if !is_test_statistic(qmu) {
                f64::NAN
            } else if qmu > 0.0 {
                norm_sf(qmu.sqrt())
            } else {
                0.5 // below 0 only by rounding
            }
        }
    }
}
