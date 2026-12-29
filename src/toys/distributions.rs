//! Cumulative distributions, their inverses and likelihood ratios of what fluctuates in a toy, exact in the tails.

use statrs::function::gamma::{gamma_lr, gamma_ur, ln_gamma};

use crate::likelihood::{norm_cdf, norm_isf, norm_ppf, norm_sf};

/// The one-sided significance of a p-value, not below 0.
pub(super) fn p_to_z(p: f64) -> f64 {
    if p <= 0.0 {
        f64::INFINITY
    } else if p >= 0.5 {
        0.0
    } else {
        norm_isf(p)
    }
}

/// The smallest probability of an interval whose logarithm is taken.
const SMALLEST_MASS: f64 = 1e-300;

/// A probability inside (0, 1), where all inverse CDFs are finite.
fn open_unit(u: f64) -> f64 {
    u.clamp(1e-16, 1.0 - 1e-16)
}

/// Draw `u` from the part of a distribution between the cumulative probabilities `p_lo` and `p_hi`, as cumulative
/// probability; `None` if hardly anything is there.
fn between(p_lo: f64, p_hi: f64, u: f64) -> Option<f64> {
    if p_hi - p_lo <= 1e-15 {
        None
    } else {
        Some(p_lo + open_unit(u) * (p_hi - p_lo))
    }
}

/// Exact Poisson CDF $F_{\mathrm{Pois}(\lambda)}(k) = P(X \le k)$ for integer $k \ge 0$.
fn poisson_cdf(lambda: f64, k: u64) -> f64 {
    if lambda <= 0.0 || !lambda.is_finite() {
        return 1.0;
    }
    gamma_ur((k as f64) + 1.0, lambda).clamp(0.0, 1.0)
}

/// P(X < k)
fn poisson_below(lambda: f64, k: u64) -> f64 {
    k.checked_sub(1).map_or(0.0, |k| poisson_cdf(lambda, k))
}

/// Exact Poisson inverse CDF $F^{-1}_{\mathrm{Pois}(\lambda)}(u)$ for $u \in (0, 1)$, guaranteed
/// monotonically non-decreasing in both $\lambda$ and $u$ (essential for CRN coupling).
pub(super) fn poisson_icdf(lambda: f64, u: f64) -> f64 {
    if lambda <= 0.0 || !lambda.is_finite() || u <= 0.0 {
        return 0.0;
    }
    let u = open_unit(u);
    if lambda < 30.0 {
        let mut p = (-lambda).exp();
        let mut cdf = p;
        let mut k = 0u64;
        while cdf < u {
            k += 1;
            p *= lambda / (k as f64);
            if p == 0.0 {
                break;
            }
            cdf += p;
        }
        return k as f64;
    }

    // The smallest k with F(k) >= u is within 1 or 2 of the Cornish–Fisher estimate.
    let z = norm_ppf(u);
    let s = lambda.sqrt();
    let estimate = (lambda + z * s + (z * z - 1.0) / 6.0 + (z * z * z - 7.0 * z) / (72.0 * s))
        .floor()
        .max(0.0);
    let estimate = estimate.min((u64::MAX / 4) as f64) as u64;
    let is_enough = |k: u64| poisson_cdf(lambda, k) >= u;
    let (mut lo, mut hi) = (estimate, estimate);
    let mut step = 1u64;
    if is_enough(estimate) {
        loop {
            lo = hi.saturating_sub(step);
            if !is_enough(lo) {
                break;
            }
            if lo == 0 {
                return 0.0;
            }
            hi = lo;
            step *= 2;
        }
    } else {
        loop {
            hi = lo.saturating_add(step);
            if is_enough(hi) || step >= (1 << 50) {
                break;
            }
            lo = hi;
            step *= 2;
        }
    }
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if is_enough(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi as f64
}

/// Exact inverse-CDF sampler for $\mathrm{Poisson}(\lambda)$ truncated to `[lo, hi]`.
pub(super) fn poisson_icdf_truncated(lambda: f64, lo: f64, hi: f64, u: f64) -> f64 {
    if lo >= hi || lo.is_nan() || hi.is_nan() {
        return poisson_icdf(lambda, u).clamp(lo, hi);
    }
    if lo <= 0.0 && hi.is_infinite() {
        return poisson_icdf(lambda, u);
    }
    if hi < 0.0 {
        return 0.0_f64.clamp(lo, hi);
    }
    let first = lo.max(0.0).ceil();
    let last = hi.floor();
    let p_hi = if hi.is_infinite() {
        1.0
    } else {
        poisson_cdf(lambda, last as u64)
    };
    match between(poisson_below(lambda, first as u64), p_hi, u) {
        Some(p) => poisson_icdf(lambda, p).max(first).min(last),
        None => lambda.round().clamp(lo, hi),
    }
}

/// Whether a bifurcated Gaussian is a Gaussian.
fn is_symmetric(sigma_l: f64, sigma_r: f64) -> bool {
    (sigma_l - sigma_r).abs() <= 1e-12 * sigma_l.max(sigma_r).max(1.0)
}

/// Exact CDF of a bifurcated Gaussian (`RooBifurGauss`) with mode `mode`, left width `sigma_l`,
/// and right width `sigma_r`.
pub(crate) fn bifur_gauss_cdf(x: f64, mode: f64, sigma_l: f64, sigma_r: f64) -> f64 {
    if x.is_infinite() {
        return if x > 0.0 { 1.0 } else { 0.0 };
    }
    if is_symmetric(sigma_l, sigma_r) {
        return norm_cdf((x - mode) / sigma_r);
    }
    let w_l = sigma_l / (sigma_l + sigma_r);
    let w_r = 1.0 - w_l;
    if x <= mode {
        (2.0 * w_l * norm_cdf((x - mode) / sigma_l)).clamp(0.0, 1.0)
    } else {
        (1.0 - 2.0 * w_r * norm_sf((x - mode) / sigma_r)).clamp(0.0, 1.0)
    }
}

/// $1 - F_{\mathrm{BifurGauss}}(x)$ without the cancellation of `1 - CDF` far in the right tail: the CDF of the
/// mirrored distribution.
fn bifur_gauss_sf(x: f64, mode: f64, sigma_l: f64, sigma_r: f64) -> f64 {
    if x.is_infinite() {
        return if x > 0.0 { 0.0 } else { 1.0 };
    }
    if is_symmetric(sigma_l, sigma_r) {
        return norm_sf((x - mode) / sigma_r);
    }
    let w_l = sigma_l / (sigma_l + sigma_r);
    let w_r = 1.0 - w_l;
    if x >= mode {
        (2.0 * w_r * norm_sf((x - mode) / sigma_r)).clamp(0.0, 1.0)
    } else {
        (1.0 - 2.0 * w_l * norm_cdf((x - mode) / sigma_l)).clamp(0.0, 1.0)
    }
}

/// $P(X \in [\mathrm{lo}, \mathrm{hi}])$ for a bifurcated Gaussian, from the tail that both ends are in.
fn bifur_gauss_interval_prob(lo: f64, hi: f64, mode: f64, sigma_l: f64, sigma_r: f64) -> f64 {
    let below = |x: f64| bifur_gauss_cdf(x, mode, sigma_l, sigma_r);
    let above = |x: f64| bifur_gauss_sf(x, mode, sigma_l, sigma_r);
    let mass = if hi <= lo {
        0.0
    } else if lo >= mode {
        above(lo) - above(hi)
    } else if hi <= mode {
        below(hi) - below(lo)
    } else {
        1.0 - below(lo) - above(hi)
    };
    mass.max(0.0)
}

/// Exact inverse CDF of a bifurcated Gaussian (`RooBifurGauss`).
fn bifur_gauss_icdf(p: f64, mode: f64, sigma_l: f64, sigma_r: f64) -> f64 {
    let p = open_unit(p);
    if is_symmetric(sigma_l, sigma_r) {
        return mode + sigma_r * norm_ppf(p);
    }
    let w_l = sigma_l / (sigma_l + sigma_r);
    let w_r = 1.0 - w_l;
    if p <= w_l {
        mode + sigma_l * norm_ppf((p / (2.0 * w_l)).clamp(1e-16, 0.5))
    } else {
        mode + sigma_r * norm_isf(((1.0 - p) / (2.0 * w_r)).clamp(1e-16, 0.5))
    }
}

/// Exact inverse-CDF sampler for a bifurcated Gaussian truncated to `[lo, hi]`.
pub(super) fn bifur_gauss_icdf_truncated(
    mode: f64,
    sigma_l: f64,
    sigma_r: f64,
    lo: f64,
    hi: f64,
    u: f64,
) -> f64 {
    if lo >= hi || lo.is_nan() || hi.is_nan() {
        return mode.clamp(lo, hi);
    }
    if lo.is_infinite() && hi.is_infinite() {
        return bifur_gauss_icdf(u, mode, sigma_l, sigma_r);
    }
    let below = |x: f64| bifur_gauss_cdf(x, mode, sigma_l, sigma_r);
    match between(below(lo), below(hi), u) {
        Some(p) => bifur_gauss_icdf(p, mode, sigma_l, sigma_r).clamp(lo, hi),
        None => mode.clamp(lo, hi),
    }
}

/// Exact inverse-CDF sampler for $\mathcal{N}(\mathrm{mean}, \sigma^2)$ truncated to `[lo, hi]`.
pub(super) fn normal_icdf_truncated(mean: f64, sigma: f64, lo: f64, hi: f64, u: f64) -> f64 {
    bifur_gauss_icdf_truncated(mean, sigma, sigma, lo, hi, u)
}

/// Exact inverse CDF for $\mathrm{Gamma}(\mathrm{shape}, 1)$ via safeguarded Newton–Raphson on
/// `gamma_lr(shape, x) = u`.
fn gamma_icdf(shape: f64, u: f64) -> f64 {
    if shape <= 0.0 || !shape.is_finite() || u <= 0.0 {
        return 0.0;
    }
    let u = open_unit(u);
    let ln_g = ln_gamma(shape);
    // the leading term of the CDF at small x, and for larger shapes the Wilson–Hilferty approximation
    let small_x = || (u * (ln_g + shape.ln()).exp()).powf(1.0 / shape);
    let mut x = if shape >= 1.0 {
        let z = norm_ppf(u);
        let t = 1.0 - 1.0 / (9.0 * shape) + z / (3.0 * shape.sqrt());
        if t > 0.1 {
            shape * t * t * t
        } else {
            small_x().max(1e-12)
        }
    } else {
        small_x().clamp(1e-12, 10.0)
    };

    let mut lo = 0.0;
    let mut hi = x.max(1e-6);
    if gamma_lr(shape, hi) < u {
        while gamma_lr(shape, hi) < u && hi < 1e12 {
            lo = hi;
            hi *= 2.0;
        }
        x = 0.5 * (lo + hi);
    } else {
        lo = 0.5 * hi;
        while lo > 1e-15 && gamma_lr(shape, lo) > u {
            hi = lo;
            lo *= 0.5;
        }
        if gamma_lr(shape, lo) > u {
            lo = 0.0;
        }
    }

    for _ in 0..64 {
        let f = gamma_lr(shape, x) - u;
        if f.abs() <= 1e-14 {
            break;
        }
        if f < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        if hi - lo <= 1e-13 * (1.0 + x) {
            break;
        }
        let pdf = if x > 0.0 {
            ((shape - 1.0) * x.ln() - x - ln_g).exp()
        } else {
            0.0
        };
        let newton = x - f / pdf;
        x = if pdf > 1e-300 && newton > lo && newton < hi {
            newton
        } else {
            0.5 * (lo + hi)
        };
    }
    x.max(0.0)
}

/// Exact inverse-CDF sampler for $\mathrm{Gamma}(\mathrm{shape}, 1)$ truncated to `[lo, hi]`.
pub(super) fn gamma_icdf_truncated(shape: f64, lo: f64, hi: f64, u: f64) -> f64 {
    if lo >= hi || lo.is_nan() || hi.is_nan() {
        return gamma_icdf(shape, u).clamp(lo, hi);
    }
    if lo <= 0.0 && hi.is_infinite() {
        return gamma_icdf(shape, u);
    }
    if hi <= 0.0 {
        return 0.0_f64.clamp(lo, hi);
    }
    let below = |x: f64| match x {
        x if x <= 0.0 => 0.0,
        x if x.is_infinite() => 1.0,
        x => gamma_lr(shape, x).clamp(0.0, 1.0),
    };
    match between(below(lo), below(hi), u) {
        Some(p) => gamma_icdf(shape, p).clamp(lo, hi),
        None => shape.clamp(lo, hi),
    }
}

/// Exact log-PMF ratio $\ln P_{\mathrm{Pois}(\mu_0)}(n) - \ln P_{\mathrm{Pois}(\mu_q)}(n)$
/// computed strictly in log-space (avoiding ratio underflow/overflow and right-tail truncation
/// cancellation across optional bounds `[lo, hi]`).
pub(super) fn poisson_log_pmf_ratio(n: f64, mu_0: f64, mu_q: f64, lo: f64, hi: f64) -> f64 {
    let mu_0 = mu_0.max(0.0);
    let mu_q = mu_q.max(0.0);
    if (mu_0 - mu_q).abs() <= 1e-15 * mu_0.max(mu_q).max(1.0) {
        return 0.0;
    }
    let log_mass = |mu: f64| poisson_interval_prob(mu, lo, hi).max(SMALLEST_MASS).ln();
    let ratio = if mu_0 <= 0.0 || mu_q <= 0.0 {
        // A Poisson with mean 0 is a point mass, at the end of the interval if 0 is not in it.
        let mu = mu_0.max(mu_q);
        let is_there = (n - 0.0_f64.clamp(lo, hi)).abs() <= 1e-12;
        let log_pmf = if !is_there {
            f64::INFINITY
        } else if lo > 0.0 {
            let k = n.round().max(0.0);
            -mu + k * mu.ln() - ln_gamma(k + 1.0) - log_mass(mu)
        } else {
            -mu
        };
        let ratio = if mu_q <= 0.0 { log_pmf } else { -log_pmf };
        if lo > 0.0 {
            // `log_pmf` is that inside of the interval already
            return ratio;
        }
        ratio
    } else if n == 0.0 {
        mu_q - mu_0
    } else {
        (mu_q - mu_0) + n * (mu_0.ln() - mu_q.ln())
    };
    if lo > 0.0 || hi.is_finite() {
        ratio - (log_mass(mu_0) - log_mass(mu_q))
    } else {
        ratio
    }
}

/// $P(X \in [\mathrm{lo}, \mathrm{hi}])$ for $X \sim \mathrm{Pois}(\mu)$, in the right tail from $P(X \ge k)$, the
/// regularized lower gamma function, to avoid the cancellation of `1 - 1`.
fn poisson_interval_prob(mu: f64, lo: f64, hi: f64) -> f64 {
    if hi < 0.0 || hi < lo {
        return 0.0;
    }
    let first = lo.max(0.0).ceil() as u64;
    let last = hi.floor() as u64;
    let p_below = poisson_below(mu, first);
    let mass = if p_below > 0.5 && mu > 0.0 && mu.is_finite() {
        let from = |k: f64| gamma_lr(k, mu).clamp(0.0, 1.0);
        let p_above = if hi.is_infinite() {
            0.0
        } else {
            from((last + 1) as f64)
        };
        from(first as f64) - p_above
    } else if hi.is_infinite() {
        1.0 - p_below
    } else {
        poisson_cdf(mu, last) - p_below
    };
    mass.max(0.0)
}

/// Exact log-PDF ratio $\ln p_{\mathrm{BifurGauss}}(x \mid \mathrm{mode}_0) - \ln p_{\mathrm{BifurGauss}}(x \mid \mathrm{mode}_q)$
/// (accounting for optional truncation bounds `[lo, hi]` without right-tail cancellation).
pub(super) fn bifur_gauss_log_pdf_ratio(
    x: f64,
    mode_0: f64,
    mode_q: f64,
    (sigma_l, sigma_r): (f64, f64),
    (lo, hi): (f64, f64),
) -> f64 {
    if (mode_0 - mode_q).abs() <= 1e-15 * sigma_l.max(sigma_r).max(1.0) {
        return 0.0;
    }
    let pull = |mode: f64| {
        let distance = x - mode;
        distance / if distance >= 0.0 { sigma_r } else { sigma_l }
    };
    let ratio = -0.5 * pull(mode_0).powi(2) + 0.5 * pull(mode_q).powi(2);
    if lo.is_infinite() && hi.is_infinite() {
        return ratio;
    }
    let log_mass = |mode: f64| {
        let mass = bifur_gauss_interval_prob(lo, hi, mode, sigma_l, sigma_r);
        mass.max(SMALLEST_MASS).ln()
    };
    ratio - (log_mass(mode_0) - log_mass(mode_q))
}
