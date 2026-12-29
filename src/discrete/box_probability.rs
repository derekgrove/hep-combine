//! The probability of a normal distribution within a box, for the Laplace evidence (`REV-13`).

use std::f64::consts::{FRAC_1_SQRT_2, LN_2, PI, SQRT_2};

use nalgebra::DMatrix;
use rayon::prelude::*;
use statrs::function::erf::erfc_inv;

use super::splitmix64;
use crate::pdfs::special::{erf, erfc, erfcx};

/// Interior clearance (in marginal posterior standard deviations) above which all finite box bounds
/// lie deep in the Gaussian tail ($2\Phi(-8) < 1.3\times 10^{-15}$), so $\ln P_{\mathrm{box}} = 0$
/// is exact to IEEE 754 double precision.
const INTERIOR_SIGMA: f64 = 8.0;
/// Points of the Halton sequence for a box in more than one dimension.
const HALTON_POINTS: usize = 16_384;

/// P(Z > x) of a standard normal Z, exact in the tail; x >= 0.
fn upper_tail(x: f64) -> f64 {
    0.5 * erfc(x * FRAC_1_SQRT_2)
}

/// P(0 < Z < x) of a standard normal Z.
fn central(x: f64) -> f64 {
    0.5 * erf(x * FRAC_1_SQRT_2)
}

/// ln P(lo < Z < hi) of a standard normal Z, without underflow or cancellation. The ends may be infinite.
pub(super) fn log_interval_probability((lo, hi): (f64, f64)) -> f64 {
    if lo.is_nan() || hi.is_nan() || lo >= hi {
        return f64::NEG_INFINITY;
    }
    if (lo, hi) == (f64::NEG_INFINITY, f64::INFINITY) {
        return 0.0;
    }
    // an interval above 0 is mirrored
    let (a, b) = if lo > 0.0 { (-hi, -lo) } else { (lo, hi) };
    if b > 0.0 {
        return if a < -1.0 && b > 1.0 {
            (-(upper_tail(-a) + upper_tail(b))).ln_1p()
        } else {
            (central(b) + central(-a)).ln()
        };
    }

    // P(u < Z < v) = exp(-u^2 / 2) / 2 (erfcx(u / sqrt 2) - exp(-(v^2 - u^2) / 2) erfcx(v / sqrt 2))
    let (u, v) = (-b, -a);
    if v - u < 1e-4 / (1.0 + u) {
        return log_narrow_interval_probability(u, v);
    }
    let at_u = erfcx(u * FRAC_1_SQRT_2);
    let decrease = 0.5 * (v - u) * (v + u);
    let difference = at_u - (-decrease).exp() * erfcx(v * FRAC_1_SQRT_2);
    if difference > 1e-12 * at_u && difference.is_finite() {
        -0.5 * u * u - LN_2 + difference.ln()
    } else {
        log_narrow_interval_probability(u, v)
    }
}

/// [`log_interval_probability`] by 4-point Gauss-Legendre quadrature, for 0 <= u < v that nearly cancel.
fn log_narrow_interval_probability(u: f64, v: f64) -> f64 {
    const NODES: [(f64, f64); 4] = [
        (-0.861_136_311_594_052_6, 0.347_854_845_137_453_85),
        (-0.339_981_043_584_856_26, 0.652_145_154_862_546_1),
        (0.339_981_043_584_856_26, 0.652_145_154_862_546_1),
        (0.861_136_311_594_052_6, 0.347_854_845_137_453_85),
    ];
    let (middle, half) = (0.5 * (u + v), 0.5 * (v - u));
    let density = |t: f64| (-0.5 * (t - u) * (t + u)).exp();
    let sum = NODES.iter().fold(0.0, |sum, &(node, weight)| {
        sum + weight * density(middle + half * node)
    });
    let integral = half * sum;
    if integral > 0.0 && integral.is_finite() {
        -0.5 * u * u - 0.5 * (2.0 * PI).ln() + integral.ln()
    } else {
        f64::NEG_INFINITY
    }
}

/// The quantile `u` of the standard normal distribution between a < b, from the nearer tail, so that it is accurate
/// far beyond 35 sigma.
fn truncated_normal_quantile((a, b): (f64, f64), u: f64) -> f64 {
    let u = u.clamp(1e-12, 1.0 - 1e-12);
    if a > 0.0 {
        return -truncated_normal_quantile((-b, -a), 1.0 - u);
    }
    let below = upper_tail(-a);
    if b > 0.0 {
        let above = upper_tail(b);
        let mass = if a < -1.0 && b > 1.0 {
            (1.0 - below - above).max(0.0)
        } else {
            central(b) + central(-a)
        };
        let z = if u * mass <= 0.5 - below {
            let p = (below + u * mass).clamp(1e-300, 0.5);
            -SQRT_2 * erfc_inv(2.0 * p)
        } else {
            let q = (above + (1.0 - u) * mass).clamp(1e-300, 0.5);
            SQRT_2 * erfc_inv(2.0 * q)
        };
        return z.clamp(a, b);
    }
    if b >= -35.0 {
        let p = below + u * (upper_tail(-b) - below);
        if p > 1e-300 && p <= 0.5 {
            return (-SQRT_2 * erfc_inv(2.0 * p)).clamp(a, b);
        }
    }
    // farther out z^2 / 2 is exponentially distributed
    let (near, far) = (-b, -a);
    let decrease = 0.5 * (far - near) * (far + near);
    let mass = -(-decrease).exp_m1();
    let inner = (1.0 - (1.0 - u) * mass).clamp(1e-300, 1.0);
    (-(near * near - 2.0 * inner.ln()).sqrt()).clamp(a, b)
}

/// The `index`th point of the Halton sequence for a prime `base`, in (0, 1).
fn halton(mut index: usize, base: usize) -> f64 {
    let mut place = 1.0;
    let mut value = 0.0;
    while index > 0 {
        place /= base as f64;
        value += place * ((index % base) as f64);
        index /= base;
    }
    value
}

fn first_primes(n: usize) -> Vec<usize> {
    let mut primes: Vec<usize> = Vec::with_capacity(n);
    let mut candidate = 2_usize;
    while primes.len() < n {
        if primes.iter().all(|&p| !candidate.is_multiple_of(p)) {
            primes.push(candidate);
        }
        candidate += 1;
    }
    primes
}

/// ln of the mean of the exponentials of `logs`, and how many equal ones would vary as much. Those that are not finite
/// count as 0; `None` if all are.
pub(super) fn log_mean_exp(logs: &[f64]) -> Option<(f64, f64)> {
    let finite = || logs.iter().copied().filter(|v| v.is_finite());
    let largest = finite().fold(f64::NEG_INFINITY, f64::max);
    if !largest.is_finite() {
        return None;
    }
    let (mut sum, mut sum_of_squares) = (0.0, 0.0);
    for log in finite() {
        let relative = (log - largest).exp();
        sum += relative;
        sum_of_squares += relative * relative;
    }
    let log_mean = largest + sum.ln() - (logs.len() as f64).ln();
    Some((log_mean, sum * sum / sum_of_squares))
}

/// A normal distribution in a box, taken one coordinate after the other given those before (Geweke, Hajivassiliou
/// and Keane).
pub(super) struct Conditionals {
    /// The coordinates, the one with the tightest bounds first (Genz and Bretz).
    order: Vec<usize>,
    mean: Vec<f64>,
    bounds: Vec<(f64, f64)>,
    /// The lower Cholesky factor of the covariance.
    pub factor: DMatrix<f64>,
}

impl Conditionals {
    /// `None` if the covariance is not positive definite. Unbounded coordinates are left out on request.
    pub fn new(
        mean: &[f64],
        covariance: &DMatrix<f64>,
        bounds: &[(f64, f64)],
        keep_unbounded: bool,
    ) -> Option<Self> {
        let width = |k: usize| {
            let (lo, hi) = bounds[k];
            match (lo.is_finite(), hi.is_finite()) {
                (true, true) => (hi - lo) / covariance[(k, k)].sqrt(),
                (false, false) => f64::INFINITY,
                _ => 1e100,
            }
        };
        let mut order: Vec<usize> = (0..mean.len()).collect();
        order.retain(|&k| keep_unbounded || width(k) < f64::INFINITY);
        order.sort_by(|&i, &k| width(i).total_cmp(&width(k)));
        let ordered = DMatrix::from_fn(order.len(), order.len(), |r, c| {
            0.5 * (covariance[(order[r], order[c])] + covariance[(order[c], order[r])])
        });
        Some(Self {
            mean: order.iter().map(|&k| mean[k]).collect(),
            bounds: order.iter().map(|&k| bounds[k]).collect(),
            factor: ordered.cholesky()?.l(),
            order,
        })
    }

    /// How far the coordinates before `i` move the mean of the `i`th.
    fn shift(&self, i: usize, z: &[f64]) -> f64 {
        (0..i).fold(0.0, |sum, k| sum + self.factor[(i, k)] * z[k])
    }

    /// Put a point of the box into `z`, in units of the conditional widths, at the quantiles `uniform` of its
    /// coordinates (`None` if a coordinate is not needed). Returns ln of the point's weight.
    pub fn draw(&self, uniform: impl Fn(usize) -> Option<f64>, z: &mut [f64]) -> f64 {
        let mut log_weight = 0.0;
        for i in 0..self.order.len() {
            let shift = self.shift(i, z);
            let in_widths = |bound: f64| (bound - self.mean[i] - shift) / self.factor[(i, i)];
            let interval = (in_widths(self.bounds[i].0), in_widths(self.bounds[i].1));
            let log_probability = log_interval_probability(interval);
            if !log_probability.is_finite() {
                return f64::NEG_INFINITY;
            }
            log_weight += log_probability;
            if let Some(u) = uniform(i) {
                z[i] = truncated_normal_quantile(interval, u);
            }
        }
        log_weight
    }

    /// The coordinates of a point `z`, in their original order.
    pub fn point(&self, z: &[f64]) -> Vec<f64> {
        let mut x = vec![0.0; z.len()];
        for (i, &k) in self.order.iter().enumerate() {
            x[k] = self.mean[i] + self.shift(i, z) + self.factor[(i, i)] * z[i];
        }
        x
    }
}

/// ln of the probability of a normal distribution within a box: exact in one dimension, for independent coordinates,
/// and 0 for bounds beyond 8 sigma; otherwise the mean over a Halton sequence. NaN if the covariance is not positive
/// definite.
pub(super) fn log_box_probability(
    mean: &[f64],
    covariance: &DMatrix<f64>,
    bounds: &[(f64, f64)],
) -> f64 {
    let n = mean.len();
    let variances = covariance.diagonal();
    if variances.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return f64::NAN;
    }
    let widths = variances.map(f64::sqrt);
    let interval = |k: usize| {
        let in_widths = |bound: f64| (bound - mean[k]) / widths[k];
        (in_widths(bounds[k].0), in_widths(bounds[k].1))
    };
    let is_interior = |k: usize| {
        let (lo, hi) = interval(k);
        lo < -INTERIOR_SIGMA && hi > INTERIOR_SIGMA
    };
    if n > 1 && (0..n).all(is_interior) {
        return 0.0;
    }
    let is_independent = |i: usize, k: usize| {
        let correlation = covariance[(i, k)].abs() / (widths[i] * widths[k]);
        correlation <= 1e-13
    };
    if (0..n).all(|i| (i + 1..n).all(|k| is_independent(i, k))) {
        let probabilities = (0..n).map(|k| log_interval_probability(interval(k)));
        return probabilities.fold(0.0, |sum, p| sum + p).min(0.0);
    }

    let Some(conditionals) = Conditionals::new(mean, covariance, bounds, false) else {
        return f64::NAN;
    };
    let n = conditionals.order.len();
    let primes = first_primes(n);
    let shifts: Vec<f64> = (0..n as u64)
        .map(|i| {
            let bits = splitmix64(0x1A91_ACE0_0001 ^ i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            (bits >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
        })
        .collect();
    let log_weights: Vec<f64> = (1..=HALTON_POINTS)
        .into_par_iter()
        .map_init(
            || vec![0.0; n],
            |z, s| {
                let uniform = |i: usize| {
                    let u = halton(s, primes[i]) + shifts[i];
                    (i + 1 < n).then(|| u - u.floor())
                };
                conditionals.draw(uniform, z)
            },
        )
        .collect();
    log_mean_exp(&log_weights).map_or(f64::NEG_INFINITY, |(log_mean, _)| log_mean.min(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rev13_log_norm_interval_prob_and_ghk_accuracy() {
        use std::f64::consts::LN_2;
        // Exact half-line and symmetric intervals
        assert!((log_interval_probability((f64::NEG_INFINITY, 0.0)) + LN_2).abs() < 1e-15);
        assert!((log_interval_probability((0.0, f64::INFINITY)) + LN_2).abs() < 1e-15);
        assert_eq!(
            log_interval_probability((f64::NEG_INFINITY, f64::INFINITY)),
            0.0
        );
        // Deep 10-sigma tail stays finite and accurate (no underflow!)
        let lp10 = log_interval_probability((10.0, 20.0));
        assert!(lp10.is_finite() && lp10 < -50.0);
        let lp10_sym = log_interval_probability((-20.0, -10.0));
        assert!((lp10 - lp10_sym).abs() < 1e-14);
        // Tiny interval at 5-sigma (tests quadrature guard)
        let lp_tiny = log_interval_probability((5.0, 5.0 + 1e-7));
        let expected_tiny = -0.5 * 25.0 - 0.5 * (2.0 * std::f64::consts::PI).ln() + (1e-7_f64).ln();
        assert!((lp_tiny - expected_tiny).abs() < 1e-5);

        // Correlated 2D MVN box probability vs midpoint quadrature:
        // rho = 0.6, mu = (0.3, -0.4), box = [-1.0, 0.5] x [-0.5, 1.5]
        let rho = 0.6_f64;
        let sigma = DMatrix::from_row_slice(2, 2, &[1.0, rho, rho, 1.0]);
        let mu = [0.3, -0.4];
        let bounds = [(-1.0, 0.5), (-0.5, 1.5)];
        let ghk_lp = log_box_probability(&mu, &sigma, &bounds);
        // Reference 2D quadrature
        let n = 400usize;
        let dx = (bounds[0].1 - bounds[0].0) / n as f64;
        let dy = (bounds[1].1 - bounds[1].0) / n as f64;
        let det = 1.0 - rho * rho;
        let norm = 1.0 / (2.0 * std::f64::consts::PI * det.sqrt());
        let mut area = 0.0;
        for i in 0..n {
            let x = bounds[0].0 + (i as f64 + 0.5) * dx - mu[0];
            for j in 0..n {
                let y = bounds[1].0 + (j as f64 + 0.5) * dy - mu[1];
                let q = (x * x - 2.0 * rho * x * y + y * y) / det;
                area += norm * (-0.5 * q).exp();
            }
        }
        let quad_lp = (area * dx * dy).ln();
        assert!(
            (ghk_lp - quad_lp).abs() < 5e-4,
            "2D correlated GHK ln P_box = {ghk_lp:.6} vs quadrature = {quad_lp:.6}"
        );
    }
}
