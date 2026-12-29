//! Exotic constraint PDFs (`gmM`, `trG`, `unif`, `dFD`, `dFD2`) and semantic `--X-rtd` controls
//! (`G4.03`, `G3.07`).
//!
//! # Exotic Constraint PDFs
//! Implements normalized negative log-likelihoods, exact analytic first derivatives, exact
//! independent samplers, linear yield scaling helpers $1 + v_{cp}\theta$, and joint
//! evaluation/fitting on top of [`Model`]:
//! - [`ExoticConstraint::GammaMult`] (`gmM`): multiplicative Gamma prior
//!   $p(x) = x^{k-1} e^{-x/\theta} / (\Gamma(k)\theta^k)$ on $(0, \infty)$.
//! - [`ExoticConstraint::TruncatedGauss`] (`trG`): truncated Gaussian on $[a, b]$ with exact
//!   `erf`/`erfc`-stabilized normalization.
//! - [`ExoticConstraint::Uniform`] (`unif`): bounded uniform prior on $[a, b]$.
//! - [`ExoticConstraint::FermiDirac`] (`dFD`): Combine's two-sided double-Fermi–Dirac flat-top
//!   window centered on global observable `center` spanning `[center - 1, center + 1]` on
//!   $(-\infty, \infty)$ with edge width $w = 1/k$, exact normalization
//!   $Z = 2/(1 - e^{-2/w})$, and exact inverse-CDF sampler (`ModelTools.py`).
//! - [`ExoticConstraint::DoubleFermiDirac`] (`dFD2`): general two-sided Fermi–Dirac flat-top
//!   window on `[lo, hi]` with edge width $w$, exact closed-form normalization
//!   $Z = (hi - lo)/(1 - e^{-(hi - lo)/w})$, and exact inverse-CDF sampler.
//!
//! # Semantic `--X-rtd` Runtime Controls (`G3.07`)
//! [`SemanticRtdConfig`] parses and applies Combine's semantic `--X-rtd` defines:
//! `OPTIMIZE_BOUNDS`, `UNBOUND_GAUSSIANS`, `REMOVE_CONSTANT_ZERO_POINT`, `GENTLE_LEE` (fixing
//! Combine's sign-inverted `-= 25` bug in `CachingAddNLL.cc:675`), and `longName`.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use serde_json::{json, Value};
use statrs::function::erf::erf;
use statrs::function::gamma::{digamma, ln_gamma};

use crate::fit::{fit, FitResult, Rng};
use crate::model::{Formula, Model};
use crate::stats::{norm_cdf, norm_ppf, norm_sf};

// ---------------------------------------------------------------------------
// Overflow-free elementary helpers
// ---------------------------------------------------------------------------

/// Numerically stable `softplus(t) = ln(1 + exp(t))` without overflow for large `t > 0`.
#[inline]
fn softplus(t: f64) -> f64 {
    if t > 0.0 {
        t + (-t).exp().ln_1p()
    } else {
        t.exp().ln_1p()
    }
}

/// Numerically stable logistic sigmoid `1 / (1 + exp(-t))`.
#[inline]
fn sigmoid(t: f64) -> f64 {
    if t >= 0.0 {
        1.0 / (1.0 + (-t).exp())
    } else {
        let e = t.exp();
        e / (1.0 + e)
    }
}

/// Overflow- and cancellation-free logistic derivative `sigmoid(t) * (1 - sigmoid(t)) = exp(-|t|) / (1 + exp(-|t|))^2`.
#[inline]
fn sigmoid_deriv(t: f64) -> f64 {
    let e = (-t.abs()).exp();
    let d = 1.0 + e;
    e / (d * d)
}

/// Numerically stable `ln(exp(s) - 1)` for `s > 0` without overflow for large `s`.
#[inline]
fn log_expm1(s: f64) -> f64 {
    if s > 30.0 {
        s + (-(-s).exp()).ln_1p()
    } else {
        s.exp_m1().max(f64::MIN_POSITIVE).ln()
    }
}

/// Exact probability mass `Phi(b) - Phi(a)` for `a < b`, avoiding catastrophic cancellation in tails.
fn normal_interval_mass(a: f64, b: f64) -> f64 {
    if a > 0.0 {
        (norm_sf(a) - norm_sf(b)).max(0.0)
    } else if b < 0.0 {
        (norm_cdf(b) - norm_cdf(a)).max(0.0)
    } else {
        (0.5 * (erf(b * FRAC_1_SQRT_2) - erf(a * FRAC_1_SQRT_2))).max(0.0)
    }
}

/// Positive half of the 16-point Gauss–Legendre rule on `[-1, 1]` for overflow/cancellation-free
/// truncated-Gaussian and sharp-edge double-Fermi–Dirac moments & normalization.
#[allow(clippy::excessive_precision)]
const GL16_HALF: [(f64, f64); 8] = [
    (0.095_012_509_837_637_44, 0.189_450_610_455_068_50),
    (0.281_603_550_779_258_91, 0.182_603_415_044_923_59),
    (0.458_016_777_657_227_39, 0.169_156_519_395_002_54),
    (0.617_876_244_402_643_75, 0.149_595_988_816_576_73),
    (0.755_404_408_355_003_03, 0.124_628_971_255_533_87),
    (0.865_631_202_387_831_74, 0.095_158_511_682_492_78),
    (0.944_575_023_073_232_58, 0.062_253_523_938_647_89),
    (0.989_400_934_991_649_93, 0.027_152_459_411_754_09),
];

/// Standard-normal Mills ratio $M(z) = (1 - \Phi(z)) / \phi(z) = \sqrt{\pi/2}\,\mathrm{erfcx}(z/\sqrt{2})$
/// for $z > 0$, evaluated without underflow for arbitrarily large $z$ via Laplace's continued fraction.
fn mills_ratio(z: f64) -> f64 {
    if z < 6.0 {
        let phi = (-0.5 * z * z).exp() / (2.0 * PI).sqrt();
        return norm_sf(z) / phi;
    }
    let mut cf = 0.0_f64;
    for k in (1..=40).rev() {
        cf = (k as f64) / (z + cf);
    }
    1.0 / (z + cf)
}

/// Integrate `f` on `[a, b]` using `n_panels` composite 16-point Gauss–Legendre panels.
fn gl16_integrate(a: f64, b: f64, n_panels: usize, f: impl Fn(f64) -> f64) -> f64 {
    if n_panels == 0 || b <= a {
        return 0.0;
    }
    let h = (b - a) / n_panels as f64;
    let mut total = 0.0_f64;
    for p in 0..n_panels {
        let x0 = a + p as f64 * h;
        let mid = x0 + 0.5 * h;
        let half = 0.5 * h;
        let mut s = 0.0_f64;
        for &(xi, wi) in &GL16_HALF {
            s += wi * (f(mid - half * xi) + f(mid + half * xi));
        }
        total += s * half;
    }
    total
}

/// Where the standard normal density peaks on `[a, b]`.
fn std_normal_mode(a: f64, b: f64) -> f64 {
    0.0_f64.max(a).min(b)
}

/// Standard normal density at `z` relative to that at `z0`, without underflow far from 0 and
/// without cancellation close to `z0`.
fn std_normal_ratio(z: f64, z0: f64) -> f64 {
    (-0.5 * (z - z0) * (z + z0)).exp()
}

/// Overflow- and underflow-free normalized NLL $-\ln p_{\text{trG}}(x)$ for `TruncatedGauss`
/// inside its valid support `lo <= val <= hi`, using the exact Mills-ratio log form in the far
/// tails (`a >= 5` or `b <= -5`) and mode-shifted GL16 for ultra-narrow windows (`EXT-41`).
fn trunc_gauss_nll(mean: f64, sigma: f64, lo: f64, hi: f64, val: f64) -> f64 {
    let mut a = (lo - mean) / sigma;
    let mut b = (hi - mean) / sigma;
    let mut d = (val - mean) / sigma;
    if b <= -5.0 {
        // Reflect the left tail `z -> -z` into the right one.
        (a, b, d) = (-b, -a, -d);
    }
    // Central region: the exact mass from `erf`.
    let narrow = b - a < 1e-3;
    if a < 5.0 && !narrow {
        let z_mass = normal_interval_mass(a, b);
        if !(z_mass > 0.0 && z_mass.is_finite()) {
            return f64::INFINITY;
        }
        return 0.5 * d * d + 0.5 * (2.0 * PI).ln() + sigma.ln() + z_mass.ln();
    }
    // Factor out the density at the mode `z0`, so that `-0.5*z0^2` cancels with `0.5*d^2` exactly.
    let z0 = std_normal_mode(a, b);
    let delta = 0.5 * (b - a) * (b + a);
    let log_z_rel = if a >= 5.0 && delta >= 1e-4 {
        let mass = mills_ratio(a) - (-delta).exp() * mills_ratio(b);
        mass.max(f64::MIN_POSITIVE).ln()
    } else {
        // Ultra-narrow window (e.g. `sigma = 1e8` on `[-1, 1]`): avoid the cancellation.
        gl16_integrate(a, b, 2, |z| std_normal_ratio(z, z0)).ln()
    };
    0.5 * (d - z0) * (d + z0) + sigma.ln() + log_z_rel
}

/// Exact overflow- and cancellation-free `(mean, variance)` of standard normal truncated to `[a, b]`.
fn std_trunc_gauss_mean_var(a: f64, b: f64) -> (f64, f64) {
    // Shift by the mode so the integrand peaks at 1.0 and never underflows even at `a = 1000`,
    // while avoiding catastrophic cancellation when `b - a << 1`.
    let z0 = std_normal_mode(a, b);
    // Beyond this distance from an edge in the tail the density is negligible.
    let tail_span = |edge: f64| 84.0 / (edge + (edge * edge + 84.0).sqrt());
    let (eff_lo, eff_hi) = if a > 0.0 {
        (a, b.min(a + tail_span(a)))
    } else if b < 0.0 {
        (a.max(b - tail_span(-b)), b)
    } else {
        (a.max(-10.0), b.min(10.0))
    };
    let moment = |power: &dyn Fn(f64) -> f64| {
        gl16_integrate(eff_lo, eff_hi, 4, |z| {
            power(z - z0) * std_normal_ratio(z, z0)
        })
    };
    let m0 = moment(&|_| 1.0);
    let dz_mean = moment(&|dz| dz) / m0;
    let m2 = moment(&|dz| {
        let t = dz - dz_mean;
        t * t
    });
    (z0 + dz_mean, (m2 / m0).max(0.0))
}

/// NLL with its derivatives outside the support, and for invalid parameters.
const OUTSIDE: (f64, f64, f64) = (f64::INFINITY, 0.0, 0.0);

/// Combine's two-sided double-Fermi–Dirac windows (`dFD` and `dFD2`): flat between `lo` and `hi`,
/// with edges of the given width.
#[derive(Clone, Copy)]
struct FermiWindow {
    lo: f64,
    hi: f64,
    width: f64,
}

impl FermiWindow {
    /// The window of `dFD`, one unit to each side of `center`.
    fn around(center: f64, width: f64) -> Self {
        Self {
            lo: center - 1.0,
            hi: center + 1.0,
            width,
        }
    }

    fn is_valid(&self) -> bool {
        let Self { lo, hi, width } = *self;
        lo.is_finite() && hi.is_finite() && hi >= lo && width > 0.0 && width.is_finite()
    }

    fn center(&self) -> f64 {
        0.5 * (self.lo + self.hi)
    }

    /// Length of the window in units of the edge width. Below [`Self::LOGISTIC`] the density is
    /// a logistic distribution to the last digits.
    fn delta(&self) -> f64 {
        (self.hi - self.lo) / self.width
    }

    const LOGISTIC: f64 = 1e-8;

    /// Exact normalized NLL, analytic gradient and exact second derivative.
    fn nll_grad_hess(&self, val: f64) -> (f64, f64, f64) {
        if !self.is_valid() {
            return OUTSIDE;
        }
        let Self { lo, hi, width } = *self;
        let delta = self.delta();
        let log_z = if delta < Self::LOGISTIC {
            width.ln() + (1.0 + 0.5 * delta + delta * delta / 12.0).ln()
        } else {
            (hi - lo).ln() - (-(-delta).exp_m1()).ln()
        };
        let t_lo = (lo - val) / width;
        let t_hi = (val - hi) / width;
        let nll = softplus(t_lo) + softplus(t_hi) + log_z;
        let grad = (sigmoid(t_hi) - sigmoid(t_lo)) / width;
        let hess = (sigmoid_deriv(t_hi) + sigmoid_deriv(t_lo)) / (width * width);
        (nll, grad, hess)
    }

    fn cdf(&self, x: f64) -> f64 {
        if !x.is_finite() {
            return if x.is_sign_negative() { 0.0 } else { 1.0 };
        }
        let delta = self.delta();
        if delta < Self::LOGISTIC {
            return sigmoid((x - self.center()) / self.width);
        }
        let below = softplus((x - self.lo) / self.width);
        let above = softplus((x - self.hi) / self.width);
        ((below - above) / delta).clamp(0.0, 1.0)
    }

    fn inverse_cdf(&self, u: f64) -> f64 {
        let u = u.clamp(1e-15, 1.0 - 1e-15);
        let delta = self.delta();
        if delta < Self::LOGISTIC {
            return self.center() + self.width * (u / (1.0 - u)).ln();
        }
        let log_num = log_expm1(u * delta);
        let log_den = (-(-((1.0 - u) * delta)).exp_m1())
            .max(f64::MIN_POSITIVE)
            .ln();
        self.lo + self.width * (log_num - log_den)
    }

    fn sample(&self, rng: &mut Rng) -> f64 {
        if !self.is_valid() {
            return f64::NAN;
        }
        self.inverse_cdf(rng.uniform())
    }

    /// Exact sample from the density truncated to `[clip_lo, clip_hi]` (used for Combine's `dFD`
    /// frequentist global observable `n_In`).
    fn sample_within(&self, clip_lo: f64, clip_hi: f64, rng: &mut Rng) -> f64 {
        if !self.is_valid() {
            return f64::NAN;
        }
        if clip_lo >= clip_hi {
            return clip_lo;
        }
        let u_lo = self.cdf(clip_lo);
        let span = self.cdf(clip_hi) - u_lo;
        if span > 1e-12 {
            let x = self.inverse_cdf(u_lo + span * rng.uniform());
            return x.clamp(clip_lo, clip_hi);
        }
        // Extreme tail where the entire `[clip_lo, clip_hi]` window sits far outside `[lo, hi]`:
        // the density falls exponentially with rate `1/width` from the closer end.
        let mut depth = || {
            let u = rng.uniform().clamp(1e-15, 1.0 - 1e-15);
            let d = (clip_hi - clip_lo) / self.width;
            if d.is_finite() {
                -(self.width * (-u * (-(-d).exp_m1())).ln_1p())
            } else {
                -(self.width * (1.0 - u).ln())
            }
        };
        if clip_lo >= self.hi && clip_lo.is_finite() {
            return (clip_lo + depth()).clamp(clip_lo, clip_hi);
        }
        if clip_hi <= self.lo && clip_hi.is_finite() {
            return (clip_hi - depth()).clamp(clip_lo, clip_hi);
        }
        if clip_lo.is_finite() && clip_hi.is_finite() {
            clip_lo + (clip_hi - clip_lo) * rng.uniform()
        } else {
            clamp_into(self.sample(rng), (clip_lo, clip_hi))
        }
    }

    fn variance(&self) -> f64 {
        let width = self.width;
        let half_w = 0.5 * (self.hi - self.lo);
        if half_w <= 1e-12 * width {
            // Pure logistic limit: Var = (pi^2 / 3) * width^2
            return (PI * PI / 3.0) * width * width;
        }
        // Split `[0, half_w + 40*width]` around the sharp transition `y = half_w` so even ultra-sharp
        // windows (`width = 1e-6`, `half_w = 1.0`) achieve 15-digit exact variance (exact 1/3).
        let edge_span = 40.0 * width;
        let inner = (half_w - edge_span).max(0.0);
        let outer = half_w + edge_span;
        let integrand = |y: f64| {
            let (nll, _, _) = self.nll_grad_hess(self.center() + y);
            y * y * density_from_nll(nll)
        };
        let mut half_var = gl16_integrate(0.0, inner, 2, integrand);
        half_var += gl16_integrate(inner, half_w, 4, integrand);
        half_var += gl16_integrate(half_w, outer, 4, integrand);
        2.0 * half_var
    }
}

fn density_from_nll(nll: f64) -> f64 {
    if nll.is_finite() {
        (-nll).exp()
    } else {
        0.0
    }
}

/// Combine's `gmM` `RooGamma(x, g, theta, 0)` as the density of the global observable
/// $g \in [\mathrm{lo}, \mathrm{hi}]$, proportional to $\lambda^{g - 1} / \Gamma(g)$ with
/// $\lambda = x / \theta > 0$.
struct GammaObservable {
    log_lam: f64,
    lo: f64,
    hi: f64,
    mode: f64,
    /// [`Self::log_density`] at the mode.
    max: f64,
    /// Rough width of the peak.
    sigma: f64,
}

impl GammaObservable {
    fn new(lambda: f64, lo: f64, hi: f64) -> Self {
        let mut density = Self {
            log_lam: lambda.ln(),
            lo,
            hi,
            mode: lo,
            max: 0.0,
            sigma: 0.0,
        };
        density.mode = density.find_mode();
        density.max = density.log_density(density.mode);
        density.sigma = density.mode.max(1.0).sqrt();
        density
    }

    /// Logarithm of the unnormalized density.
    fn log_density(&self, g: f64) -> f64 {
        (g - 1.0) * self.log_lam - ln_gamma(g)
    }

    fn slope(&self, g: f64) -> f64 {
        self.log_lam - digamma(g)
    }

    fn find_mode(&self) -> f64 {
        if self.slope(self.lo) <= 0.0 {
            return self.lo;
        }
        if self.slope(self.hi) >= 0.0 {
            return self.hi;
        }
        let (mut a, mut b) = (self.lo, self.hi);
        for _ in 0..60 {
            let mid = 0.5 * (a + b);
            if self.slope(mid) > 0.0 {
                a = mid;
            } else {
                b = mid;
            }
        }
        0.5 * (a + b)
    }

    /// Exact log-normalization $\ln \int_{\mathrm{lo}}^{\mathrm{hi}} \frac{\lambda^{g - 1}}{\Gamma(g)}\,\mathrm{d}g$.
    fn log_norm(&self) -> f64 {
        let eff_lo = self.lo.max(self.mode - 12.0 * self.sigma);
        let eff_hi = self.hi.min(self.mode + 12.0 * self.sigma);
        let relative = |g: f64| (self.log_density(g) - self.max).exp();
        let integral = gl16_integrate(eff_lo, eff_hi, 8, relative);
        self.max + integral.max(f64::MIN_POSITIVE).ln()
    }
}

/// The tangent at `at` to a log density, the lowest one on `[lo, hi]`.
struct Tangent {
    at: f64,
    height: f64,
    slope: f64,
    lo: f64,
    hi: f64,
}

impl Tangent {
    fn value(&self, g: f64) -> f64 {
        self.height + self.slope * (g - self.at)
    }

    /// Integral of `exp(value - shift)` over `[lo, hi]`.
    fn integral(&self, shift: f64) -> f64 {
        let len = self.hi - self.lo;
        if len <= 0.0 {
            return 0.0;
        }
        let at_lo = self.value(self.lo) - shift;
        let at_hi = self.value(self.hi) - shift;
        let rise = self.slope * len;
        if rise.abs() < 1e-7 {
            (0.5 * (at_lo + at_hi)).exp() * len * (1.0 + rise * rise / 24.0)
        } else {
            at_lo.max(at_hi).exp() * (-(-rise.abs()).exp_m1()) / self.slope.abs()
        }
    }

    /// The point of `[lo, hi]` with the fraction `u` of that integral below it.
    fn quantile(&self, u: f64) -> f64 {
        let Self { lo, hi, slope, .. } = *self;
        let len = hi - lo;
        let rise = slope * len;
        let g = if rise.abs() < 1e-7 {
            lo + len * (u + 0.5 * rise * u * (u - 1.0))
        } else if rise > 0.0 {
            hi + (-(1.0 - u) * (-(-rise).exp_m1())).ln_1p() / slope
        } else {
            lo - (-u * (-rise.exp_m1())).ln_1p() / (-slope)
        };
        g.clamp(lo, hi)
    }
}

/// `v` moved into `[lo, hi]`. A range with `lo > hi` or a NaN end, such as the overlap of a constraint's support with a
/// user range outside it, gives `hi`, `lo` or `v` where [`f64::clamp`] would panic.
fn clamp_into(v: f64, (lo, hi): (f64, f64)) -> f64 {
    let raised = if v < lo { lo } else { v };
    if raised > hi {
        hi
    } else {
        raised
    }
}

/// Exact log-concave piecewise-exponential tangent-envelope rejection sampler for Combine's `gmM`
/// frequentist global observable $g = \text{gm\_In} \in [\mathrm{lo}, \mathrm{hi}]$ with exact
/// RooGamma density $f(g \mid x, \theta) \propto \lambda^{g - 1} / \Gamma(g)$, $\lambda = x / \theta$.
///
/// Since $\frac{\mathrm{d}^2}{\mathrm{d}g^2}\ln f(g) = -\psi_1(g) < 0$ everywhere on $(0, \infty)$,
/// every tangent line is a mathematically guaranteed global upper envelope on $[\mathrm{lo}, \mathrm{hi}]$.
fn sample_gmm_gobs(lambda: f64, lo: f64, hi: f64, rng: &mut Rng) -> f64 {
    if !(lo.is_finite() && hi.is_finite() && hi > lo && lo > 0.0) {
        return clamp_into(lambda + 1.0, (lo, hi));
    }
    if !(lambda > 0.0 && lambda.is_finite()) {
        return lo;
    }
    let density = GammaObservable::new(lambda, lo, hi);
    let mode = density.mode;
    let sigma = density.sigma;

    let mut knots = vec![
        lo,
        mode - 2.5 * sigma,
        mode - 1.0 * sigma,
        mode,
        mode + 1.0 * sigma,
        mode + 2.5 * sigma,
        hi,
    ];
    knots.retain(|&t| t >= lo && t <= hi);
    knots.sort_by(f64::total_cmp);
    // Keep strictly increasing knots with strictly decreasing slopes so tangent intersections exist.
    let min_gap = 1e-9 * (hi - lo).max(1.0);
    let mut hull: Vec<Tangent> = Vec::with_capacity(knots.len());
    for at in knots {
        let slope = density.slope(at);
        let is_new = |last: &Tangent| at - last.at > min_gap && last.slope - slope > 1e-12;
        if hull.last().is_none_or(is_new) {
            hull.push(Tangent {
                at,
                height: density.log_density(at) - density.max,
                slope,
                lo,
                hi,
            });
        }
    }
    // Each tangent is the lowest one between its intersections with its neighbours.
    for k in 1..hull.len() {
        let (t0, t1) = (&hull[k - 1], &hull[k]);
        let crossing = ((t1.height - t1.slope * t1.at) - (t0.height - t0.slope * t0.at))
            / (t0.slope - t1.slope);
        let crossing = crossing.clamp(t0.at, t1.at);
        hull[k - 1].hi = crossing;
        hull[k].lo = crossing;
    }

    // Exact segment weights, without overflow by subtracting the highest point of the hull.
    let ends = hull.iter().flat_map(|t| [t.value(t.lo), t.value(t.hi)]);
    let top = ends.fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = hull.iter().map(|t| t.integral(top)).collect();
    let total_w: f64 = weights.iter().sum();
    if !(total_w > 0.0 && total_w.is_finite()) {
        return mode;
    }

    for _ in 0..10_000 {
        let u_seg = rng.uniform() * total_w;
        let mut acc = 0.0_f64;
        let chosen = weights.iter().position(|&w| {
            acc += w;
            acc >= u_seg
        });
        let tangent = &hull[chosen.unwrap_or(hull.len() - 1)];
        if tangent.hi <= tangent.lo {
            continue;
        }
        let g = tangent.quantile(rng.uniform().clamp(1e-15, 1.0 - 1e-15));
        let log_acc = density.log_density(g) - density.max - tangent.value(g);
        let v = rng.uniform().max(1e-300);
        if v.ln() <= log_acc {
            return g;
        }
    }
    mode
}

/// Exact standard-normal tail sampler on `[a, b]` using Robert (1995) exponential rejection
/// when `normal_interval_mass(a, b)` is too tiny for direct inverse-CDF accuracy.
fn sample_std_trunc_normal(a: f64, b: f64, rng: &mut Rng) -> f64 {
    let mass = normal_interval_mass(a, b);
    if mass > 1e-8 {
        let u = rng.uniform().clamp(1e-15, 1.0 - 1e-15);
        let z = if a > 0.0 {
            let sf_target = norm_sf(a) - u * mass;
            -norm_ppf(sf_target.clamp(1e-300, 1.0 - 1e-16))
        } else {
            let cdf_target = norm_cdf(a) + u * mass;
            norm_ppf(cdf_target.clamp(1e-300, 1.0 - 1e-16))
        };
        if z.is_finite() {
            return z.clamp(a, b);
        }
    }
    // Extreme tail fallback (Robert 1995): shift to positive tail if b <= 0.
    let (lo, hi, flip) = if b <= 0.0 {
        (-b, -a, true)
    } else {
        (a, b, false)
    };
    let alpha = 0.5 * (lo + (lo * lo + 4.0).sqrt());
    for _ in 0..10_000 {
        let u1 = (1.0 - rng.uniform()).max(1e-300);
        let z = lo - u1.ln() / alpha;
        if z > hi {
            continue;
        }
        let rho = (-0.5 * (z - alpha).powi(2)).exp();
        if rng.uniform() <= rho {
            return if flip { -z } else { z };
        }
    }
    0.5 * (a + b)
}

// ---------------------------------------------------------------------------
// ExoticConstraint PDFs
// ---------------------------------------------------------------------------

/// Exotic 1D auxiliary constraint PDFs supported by CMS Combine (`G4.03`).
#[derive(Debug, Clone, PartialEq)]
pub enum ExoticConstraint {
    /// Multiplicative Gamma constraint (`gmM`):
    /// $p(x) = \frac{1}{\Gamma(k)\theta^k} x^{k-1} e^{-x/\theta}$ for $x > 0$
    /// (Combine `gmM <delta>` uses `shape_k = 1 / delta^2`, `scale_theta = delta^2`).
    GammaMult {
        name: String,
        param_idx: usize,
        shape_k: f64,
        scale_theta: f64,
    },
    /// Truncated Gaussian constraint (`trG`) on `[lo, hi]` with exact `erf` normalization.
    TruncatedGauss {
        name: String,
        param_idx: usize,
        mean: f64,
        sigma: f64,
        lo: f64,
        hi: f64,
    },
    /// Bounded uniform prior (`unif`) on `[lo, hi]`.
    Uniform {
        name: String,
        param_idx: usize,
        lo: f64,
        hi: f64,
    },
    /// Combine's two-sided double-Fermi–Dirac window (`dFD`) centered on global observable
    /// `center` ($\theta_{\text{In}}$) spanning `[center - 1, center + 1]` on $(-\infty, \infty)$
    /// with edge width $w = 1/k$:
    /// $p(x) = \frac{1 - e^{-2/w}}{2} \cdot \frac{1}{(1 + e^{(x - c - 1)/w})(1 + e^{((c - 1) - x)/w})}$
    /// (matching CMS Combine `ModelTools.py`'s `dFD` specification).
    FermiDirac {
        name: String,
        param_idx: usize,
        center: f64,
        width: f64,
    },
    /// General two-sided double-Fermi–Dirac flat-top window (`dFD2`) on $(-\infty, \infty)$:
    /// $p(x) = \frac{1 - e^{-(hi - lo)/w}}{hi - lo} \cdot \frac{1}{(1 + e^{(lo - x)/w})(1 + e^{(x - hi)/w})}$.
    DoubleFermiDirac {
        name: String,
        param_idx: usize,
        lo: f64,
        hi: f64,
        width: f64,
    },
}

impl ExoticConstraint {
    /// Construct Combine's `gmM <delta>` multiplicative Gamma constraint
    /// (`shape_k = 1 / delta^2`, `scale_theta = delta^2`, mean `1.0`, variance `delta^2`).
    pub fn from_gmm_delta(
        name: impl Into<String>,
        param_idx: usize,
        delta: f64,
    ) -> Result<Self, String> {
        if !(delta > 0.0 && delta.is_finite()) {
            return Err(format!("gmM delta must be finite and > 0, got {delta}"));
        }
        let d2 = delta * delta;
        Ok(ExoticConstraint::GammaMult {
            name: name.into(),
            param_idx,
            shape_k: 1.0 / d2,
            scale_theta: d2,
        })
    }

    /// Construct Combine's `dFD <k>` two-sided double-Fermi–Dirac window centered at global
    /// observable `gobs` spanning `[gobs - 1, gobs + 1]` with edge width `1 / k`.
    pub fn from_combine_dfd(
        name: impl Into<String>,
        param_idx: usize,
        gobs: f64,
        steepness_k: f64,
    ) -> Result<Self, String> {
        if !gobs.is_finite() {
            return Err(format!("dFD gobs must be finite, got {gobs}"));
        }
        if !(steepness_k > 0.0 && steepness_k.is_finite()) {
            return Err(format!(
                "dFD steepness k must be finite and > 0, got {steepness_k}"
            ));
        }
        Ok(ExoticConstraint::FermiDirac {
            name: name.into(),
            param_idx,
            center: gobs,
            width: 1.0 / steepness_k,
        })
    }

    /// Construct Combine's `dFD2 <k>` two-sided double-Fermi–Dirac window on `[-1, 1]` with edge
    /// width `1 / k`.
    pub fn from_combine_dfd2(
        name: impl Into<String>,
        param_idx: usize,
        steepness_k: f64,
    ) -> Result<Self, String> {
        if !(steepness_k > 0.0 && steepness_k.is_finite()) {
            return Err(format!(
                "dFD2 steepness k must be finite and > 0, got {steepness_k}"
            ));
        }
        Ok(ExoticConstraint::DoubleFermiDirac {
            name: name.into(),
            param_idx,
            lo: -1.0,
            hi: 1.0,
            width: 1.0 / steepness_k,
        })
    }

    fn header(&self) -> (&str, usize) {
        match self {
            ExoticConstraint::GammaMult {
                name, param_idx, ..
            }
            | ExoticConstraint::TruncatedGauss {
                name, param_idx, ..
            }
            | ExoticConstraint::Uniform {
                name, param_idx, ..
            }
            | ExoticConstraint::FermiDirac {
                name, param_idx, ..
            }
            | ExoticConstraint::DoubleFermiDirac {
                name, param_idx, ..
            } => (name, *param_idx),
        }
    }

    /// Constraint name.
    pub fn name(&self) -> &str {
        self.header().0
    }

    /// Index of the constrained parameter in `Model::names`.
    pub fn param_idx(&self) -> usize {
        self.header().1
    }

    /// Short Combine directive identifier (`"gmM"`, `"trG"`, `"unif"`, `"dFD"`, `"dFD2"`).
    pub fn kind_str(&self) -> &'static str {
        match self {
            ExoticConstraint::GammaMult { .. } => "gmM",
            ExoticConstraint::TruncatedGauss { .. } => "trG",
            ExoticConstraint::Uniform { .. } => "unif",
            ExoticConstraint::FermiDirac { .. } => "dFD",
            ExoticConstraint::DoubleFermiDirac { .. } => "dFD2",
        }
    }

    /// Support domain `(lo, hi)` of this constraint PDF.
    pub fn support(&self) -> (f64, f64) {
        match *self {
            ExoticConstraint::GammaMult { .. } => (0.0, f64::INFINITY),
            ExoticConstraint::TruncatedGauss { lo, hi, .. }
            | ExoticConstraint::Uniform { lo, hi, .. } => (lo, hi),
            ExoticConstraint::FermiDirac { .. } | ExoticConstraint::DoubleFermiDirac { .. } => {
                (f64::NEG_INFINITY, f64::INFINITY)
            }
        }
    }

    /// Validate that all hyperparameters are finite and well-defined.
    pub fn validate(&self) -> Result<(), String> {
        let require = |ok: bool, problem: String| {
            if ok {
                Ok(())
            } else {
                let (name, kind) = (self.name(), self.kind_str());
                Err(format!("exotic constraint '{name}' ({kind}): {problem}"))
            }
        };
        let finite =
            |what: &str, v: f64| require(v.is_finite(), format!("{what} must be finite, got {v}"));
        let positive = |what: &str, v: f64| {
            let ok = v > 0.0 && v.is_finite();
            require(ok, format!("{what} must be finite and > 0, got {v}"))
        };
        let range = |relation: &str, ok: bool, lo: f64, hi: f64| {
            let problem = format!("require finite lo {relation} hi, got [{lo}, {hi}]");
            require(lo.is_finite() && hi.is_finite() && ok, problem)
        };
        match *self {
            ExoticConstraint::GammaMult {
                shape_k,
                scale_theta,
                ..
            } => {
                positive("shape_k", shape_k)?;
                positive("scale_theta", scale_theta)
            }
            ExoticConstraint::TruncatedGauss {
                mean,
                sigma,
                lo,
                hi,
                ..
            } => {
                finite("mean", mean)?;
                positive("sigma", sigma)?;
                range("<", lo < hi, lo, hi)
            }
            ExoticConstraint::Uniform { lo, hi, .. } => range("<", lo < hi, lo, hi),
            ExoticConstraint::FermiDirac { center, width, .. } => {
                finite("center", center)?;
                positive("width", width)
            }
            ExoticConstraint::DoubleFermiDirac { lo, hi, width, .. } => {
                range("<=", lo <= hi, lo, hi)?;
                positive("width", width)
            }
        }
    }

    /// Whether this exotic constraint carries a fluctuating Combine global observable `<name>_In`
    /// (`true` for `gmM`, `trG`, `dFD`; `false` for `unif` and `dFD2`, matching `ModelTools.py`).
    pub fn has_global_observable(&self) -> bool {
        matches!(
            self,
            ExoticConstraint::GammaMult { .. }
                | ExoticConstraint::TruncatedGauss { .. }
                | ExoticConstraint::FermiDirac { .. }
        )
    }

    /// Nominal global-observable value `<name>_In` matching Combine's `ModelTools.py`:
    /// - `gmM`: shape parameter $\kappa = 1/\delta^2$,
    /// - `trG`: Gaussian mean (nominal `0.0`),
    /// - `dFD`: window center (nominal `0.0`),
    /// - `unif` / `dFD2`: `0.0` (unused).
    pub fn nominal_gobs(&self) -> f64 {
        match *self {
            ExoticConstraint::GammaMult { shape_k, .. } => shape_k,
            ExoticConstraint::TruncatedGauss { mean, .. } => mean,
            ExoticConstraint::FermiDirac { center, .. } => center,
            ExoticConstraint::Uniform { .. } | ExoticConstraint::DoubleFermiDirac { .. } => 0.0,
        }
    }

    /// Combine's default global-observable bounds `[gobs_min, gobs_max]` for `<name>_In`
    /// (`ModelTools.py:472, 526, 559-574`):
    /// - `gmM`: `[1.0, 2*kappa + 4.0]`
    /// - `trG`: `[lo, hi]`
    /// - `dFD`: `[max(param_lo, -(1 + 8/k)), min(param_hi, +(1 + 8/k))]`
    /// - `unif` / `dFD2`: `(-inf, +inf)`
    pub fn default_gobs_bounds(&self, param_bounds: (f64, f64)) -> (f64, f64) {
        match *self {
            ExoticConstraint::GammaMult { shape_k, .. } => (1.0, 2.0 * shape_k + 4.0),
            ExoticConstraint::TruncatedGauss { lo, hi, .. } => (lo, hi),
            ExoticConstraint::FermiDirac { width, .. } => {
                let span = 1.0 + 8.0 * width; // = 1 + 8 / k
                let lo = if param_bounds.0.is_finite() {
                    param_bounds.0.max(-span)
                } else {
                    -span
                };
                let hi = if param_bounds.1.is_finite() {
                    param_bounds.1.min(span)
                } else {
                    span
                };
                if hi > lo {
                    (lo, hi)
                } else {
                    (-span, span)
                }
            }
            ExoticConstraint::Uniform { .. } | ExoticConstraint::DoubleFermiDirac { .. } => {
                (f64::NEG_INFINITY, f64::INFINITY)
            }
        }
    }

    /// Post-fit Asimov global-observable value `<name>_In` that makes the constraint NLL stationary
    /// at `param_val` (Combine's `asimovDatasetWithFit`, `REV-05`):
    /// - `gmM`: `param_val / scale_theta + 1.0` clamped to `gobs_bounds` (since
    ///   $\frac{\mathrm{d}}{\mathrm{d}x}[-(g-1)\ln x + x/\theta] = 0 \iff g = x/\theta + 1$),
    /// - `trG` / `dFD`: `param_val` clamped to `gobs_bounds`,
    /// - `unif` / `dFD2`: `None` (no fluctuating global observable).
    pub fn asimov_gobs_for_param(&self, param_val: f64, gobs_bounds: (f64, f64)) -> Option<f64> {
        match *self {
            ExoticConstraint::GammaMult { scale_theta, .. } => {
                if !(scale_theta > 0.0 && scale_theta.is_finite() && param_val.is_finite()) {
                    return None;
                }
                Some(clamp_into(param_val / scale_theta + 1.0, gobs_bounds))
            }
            ExoticConstraint::TruncatedGauss { .. } | ExoticConstraint::FermiDirac { .. } => {
                if !param_val.is_finite() {
                    return None;
                }
                Some(clamp_into(param_val, gobs_bounds))
            }
            ExoticConstraint::Uniform { .. } | ExoticConstraint::DoubleFermiDirac { .. } => None,
        }
    }

    /// Parameter value minimizing this constraint NLL at a fixed global observable `gobs`
    /// (used by the saturated Goodness-of-Fit reference model).
    pub fn saturated_param_for_gobs(&self, gobs: f64, param_bounds: (f64, f64)) -> f64 {
        match *self {
            ExoticConstraint::GammaMult { scale_theta, .. } => {
                let mode = ((gobs - 1.0) * scale_theta).max(1e-12);
                clamp_into(mode, (param_bounds.0.max(1e-12), param_bounds.1))
            }
            ExoticConstraint::TruncatedGauss { lo, hi, .. } => {
                clamp_into(gobs, (lo.max(param_bounds.0), hi.min(param_bounds.1)))
            }
            ExoticConstraint::FermiDirac { .. } => clamp_into(gobs, param_bounds),
            ExoticConstraint::Uniform { lo, hi, .. } => clamp_into(
                0.5 * (lo + hi),
                (lo.max(param_bounds.0), hi.min(param_bounds.1)),
            ),
            ExoticConstraint::DoubleFermiDirac { lo, hi, .. } => {
                clamp_into(0.5 * (lo + hi), param_bounds)
            }
        }
    }

    /// Exact normalized negative log-likelihood $-\ln p(\text{val} \mid \text{gobs})$, exact
    /// analytic first derivative $\frac{\mathrm{d}}{\mathrm{d}\text{val}}(-\ln p)$, and exact
    /// analytic second derivative $\frac{\mathrm{d}^2}{\mathrm{d}\text{val}^2}(-\ln p)$ using
    /// global observable `gobs` (`REV-05`, `PDF-09`, `ARCH-06`).
    ///
    /// Matches Combine's `RooGaussian(n, n_In, 1)`, `RooGamma(n, n_In, theta, 0)`, and
    /// `RooGenericPdf` `dFD` normalization over the nuisance parameter `val`.
    pub fn nll_grad_hess_with_gobs(&self, val: f64, gobs: f64) -> (f64, f64, f64) {
        if !val.is_finite() {
            return OUTSIDE;
        }
        match *self {
            ExoticConstraint::GammaMult { scale_theta, .. } => {
                if !(gobs > 0.0 && gobs.is_finite() && scale_theta > 0.0 && scale_theta.is_finite())
                    || val <= 0.0
                {
                    return OUTSIDE;
                }
                let nll = -(gobs - 1.0) * val.ln()
                    + val / scale_theta
                    + ln_gamma(gobs)
                    + gobs * scale_theta.ln();
                let grad = -(gobs - 1.0) / val + 1.0 / scale_theta;
                let hess = (gobs - 1.0) / (val * val);
                (nll, grad, hess)
            }
            ExoticConstraint::TruncatedGauss { sigma, lo, hi, .. } => {
                if !(gobs.is_finite()
                    && sigma > 0.0
                    && sigma.is_finite()
                    && lo.is_finite()
                    && hi.is_finite()
                    && hi > lo)
                    || val < lo
                    || val > hi
                {
                    return OUTSIDE;
                }
                let nll = trunc_gauss_nll(gobs, sigma, lo, hi, val);
                if !nll.is_finite() {
                    return OUTSIDE;
                }
                let inv_s2 = 1.0 / (sigma * sigma);
                let grad = (val - gobs) * inv_s2;
                (nll, grad, inv_s2)
            }
            ExoticConstraint::Uniform { lo, hi, .. } => {
                if !(lo.is_finite() && hi.is_finite() && hi > lo) || val < lo || val > hi {
                    return OUTSIDE;
                }
                ((hi - lo).ln(), 0.0, 0.0)
            }
            ExoticConstraint::FermiDirac { width, .. } => {
                FermiWindow::around(gobs, width).nll_grad_hess(val)
            }
            ExoticConstraint::DoubleFermiDirac { lo, hi, width, .. } => {
                FermiWindow { lo, hi, width }.nll_grad_hess(val)
            }
        }
    }

    /// Exact normalized negative log-likelihood $-\ln p(\text{val})$ and exact analytic derivative
    /// $\frac{\mathrm{d}}{\mathrm{d}\text{val}}(-\ln p)$ at global observable `gobs` (`REV-05`).
    pub fn nll_and_grad_with_gobs(&self, val: f64, gobs: f64) -> (f64, f64) {
        let (nll, grad, _) = self.nll_grad_hess_with_gobs(val, gobs);
        (nll, grad)
    }

    /// Exact normalized negative log-likelihood $-\ln p(\text{val})$, exact analytic first
    /// derivative $\frac{\mathrm{d}}{\mathrm{d}\text{val}}(-\ln p(\text{val}))$, and exact
    /// analytic second derivative $\frac{\mathrm{d}^2}{\mathrm{d}\text{val}^2}(-\ln p(\text{val}))$
    /// at the constraint's nominal global observable (`PDF-09`, `ARCH-06`).
    ///
    /// Returns `(f64::INFINITY, 0.0, 0.0)` outside the PDF's support or on invalid parameters.
    pub fn nll_grad_hess(&self, val: f64) -> (f64, f64, f64) {
        self.nll_grad_hess_with_gobs(val, self.nominal_gobs())
    }

    /// Exact normalized negative log-likelihood $-\ln p(\text{val})$ and exact analytic derivative
    /// $\frac{\mathrm{d}}{\mathrm{d}\text{val}}(-\ln p(\text{val}))$ at the nominal global observable.
    ///
    /// Returns `(f64::INFINITY, 0.0)` outside the PDF's support or on invalid parameters.
    pub fn nll_and_grad(&self, val: f64) -> (f64, f64) {
        let (nll, grad, _) = self.nll_grad_hess(val);
        (nll, grad)
    }

    /// Normalized probability density $p(\text{val}) = \exp(-\mathrm{NLL}(\text{val}))$.
    pub fn pdf(&self, val: f64) -> f64 {
        density_from_nll(self.nll_and_grad(val).0)
    }

    /// Draw an exact independent sample of the nuisance parameter from $p(\theta \mid \text{gobs})$
    /// using `rng` (for prior-predictive toys, `REV-05`).
    pub fn sample_with_gobs(&self, gobs: f64, rng: &mut Rng) -> f64 {
        match *self {
            ExoticConstraint::GammaMult { scale_theta, .. } => {
                if !(gobs > 0.0 && gobs.is_finite() && scale_theta > 0.0) {
                    return f64::NAN;
                }
                (rng.gamma(gobs) * scale_theta).max(f64::MIN_POSITIVE)
            }
            ExoticConstraint::TruncatedGauss { sigma, lo, hi, .. } => {
                if !(sigma > 0.0 && hi > lo && gobs.is_finite()) {
                    return f64::NAN;
                }
                let a = (lo - gobs) / sigma;
                let b = (hi - gobs) / sigma;
                (gobs + sigma * sample_std_trunc_normal(a, b, rng)).clamp(lo, hi)
            }
            ExoticConstraint::Uniform { lo, hi, .. } => {
                if hi <= lo || !lo.is_finite() || !hi.is_finite() {
                    return f64::NAN;
                }
                lo + (hi - lo) * rng.uniform()
            }
            ExoticConstraint::FermiDirac { width, .. } => {
                FermiWindow::around(gobs, width).sample(rng)
            }
            ExoticConstraint::DoubleFermiDirac { lo, hi, width, .. } => {
                FermiWindow { lo, hi, width }.sample(rng)
            }
        }
    }

    /// Draw an exact independent sample from this constraint PDF at its nominal global observable.
    pub fn sample(&self, rng: &mut Rng) -> f64 {
        self.sample_with_gobs(self.nominal_gobs(), rng)
    }

    /// Draw a frequentist toy global observable `<name>_In` within `gobs_bounds` at fixed nuisance
    /// parameter `param_val` (matching Combine's `ToyMCSampler` / `RooAbsPdf::generate`, `REV-05`).
    ///
    /// Returns `None` for constraints with no fluctuating global observable (`unif`, `dFD2`).
    pub fn sample_gobs(
        &self,
        param_val: f64,
        gobs_bounds: (f64, f64),
        rng: &mut Rng,
    ) -> Option<f64> {
        let (g_lo, g_hi) = gobs_bounds;
        match *self {
            ExoticConstraint::GammaMult { scale_theta, .. } => {
                if !(scale_theta > 0.0 && scale_theta.is_finite()) {
                    return None;
                }
                let lambda = param_val / scale_theta;
                Some(sample_gmm_gobs(lambda, g_lo, g_hi, rng))
            }
            ExoticConstraint::TruncatedGauss { sigma, lo, hi, .. } => {
                if !(sigma > 0.0 && sigma.is_finite()) {
                    return None;
                }
                let eff_lo = if g_lo.is_finite() { g_lo } else { lo };
                let eff_hi = if g_hi.is_finite() { g_hi } else { hi };
                if !eff_lo.is_finite() || !eff_hi.is_finite() || eff_hi <= eff_lo {
                    return Some(clamp_into(param_val, (eff_lo, eff_hi)));
                }
                let a = (eff_lo - param_val) / sigma;
                let b = (eff_hi - param_val) / sigma;
                Some((param_val + sigma * sample_std_trunc_normal(a, b, rng)).clamp(eff_lo, eff_hi))
            }
            ExoticConstraint::FermiDirac { width, .. } => {
                if !(width > 0.0 && width.is_finite() && param_val.is_finite()) {
                    return None;
                }
                Some(FermiWindow::around(param_val, width).sample_within(g_lo, g_hi, rng))
            }
            ExoticConstraint::Uniform { .. } | ExoticConstraint::DoubleFermiDirac { .. } => None,
        }
    }

    /// Exact log-PDF ratio $\ln p(g \mid \theta_0) - \ln p(g \mid \theta_q)$ for the frequentist
    /// global observable distribution `sample_gobs` on `gobs_bounds` (used by importance sampling).
    pub(crate) fn gobs_log_pdf_ratio(
        &self,
        gobs: f64,
        param_0: f64,
        param_q: f64,
        gobs_bounds: (f64, f64),
    ) -> f64 {
        if (param_0 - param_q).abs() <= 1e-15 * param_0.abs().max(param_q.abs()).max(1.0) {
            return 0.0;
        }
        let (g_lo, g_hi) = gobs_bounds;
        match *self {
            ExoticConstraint::GammaMult { scale_theta, .. } => {
                let lam0 = param_0 / scale_theta;
                let lamq = param_q / scale_theta;
                if !(lam0 > 0.0
                    && lamq > 0.0
                    && g_lo.is_finite()
                    && g_hi.is_finite()
                    && g_hi > g_lo)
                {
                    return 0.0;
                }
                let log_z0 = GammaObservable::new(lam0, g_lo, g_hi).log_norm();
                let log_zq = GammaObservable::new(lamq, g_lo, g_hi).log_norm();
                (gobs - 1.0) * (lam0.ln() - lamq.ln()) - (log_z0 - log_zq)
            }
            ExoticConstraint::TruncatedGauss { sigma, lo, hi, .. } => {
                let eff_lo = if g_lo.is_finite() { g_lo } else { lo };
                let eff_hi = if g_hi.is_finite() { g_hi } else { hi };
                let nll0 = trunc_gauss_nll(param_0, sigma, eff_lo, eff_hi, gobs);
                let nllq = trunc_gauss_nll(param_q, sigma, eff_lo, eff_hi, gobs);
                nllq - nll0
            }
            ExoticConstraint::FermiDirac { width, .. } => {
                let window_0 = FermiWindow::around(param_0, width);
                let window_q = FermiWindow::around(param_q, width);
                let mut delta = window_q.nll_grad_hess(gobs).0 - window_0.nll_grad_hess(gobs).0;
                if g_lo.is_finite() || g_hi.is_finite() {
                    let ln_mass = |w: &FermiWindow| (w.cdf(g_hi) - w.cdf(g_lo)).max(1e-300).ln();
                    delta -= ln_mass(&window_0) - ln_mass(&window_q);
                }
                delta
            }
            ExoticConstraint::Uniform { .. } | ExoticConstraint::DoubleFermiDirac { .. } => 0.0,
        }
    }

    /// Exact theoretical mean $\mathbb{E}[X]$ (analytic where closed-form; overflow- and
    /// cancellation-free GL16 quadrature for `TruncatedGauss`).
    pub fn theoretical_mean(&self) -> f64 {
        match *self {
            ExoticConstraint::GammaMult {
                shape_k,
                scale_theta,
                ..
            } => shape_k * scale_theta,
            ExoticConstraint::TruncatedGauss {
                mean,
                sigma,
                lo,
                hi,
                ..
            } => {
                let (zm, _) = std_trunc_gauss_mean_var((lo - mean) / sigma, (hi - mean) / sigma);
                mean + sigma * zm
            }
            ExoticConstraint::Uniform { lo, hi, .. }
            | ExoticConstraint::DoubleFermiDirac { lo, hi, .. } => 0.5 * (lo + hi),
            ExoticConstraint::FermiDirac { center, .. } => center,
        }
    }

    /// Exact theoretical variance $\mathrm{Var}[X]$.
    pub fn theoretical_variance(&self) -> f64 {
        match *self {
            ExoticConstraint::GammaMult {
                shape_k,
                scale_theta,
                ..
            } => shape_k * scale_theta * scale_theta,
            ExoticConstraint::TruncatedGauss {
                mean,
                sigma,
                lo,
                hi,
                ..
            } => {
                let (_, zv) = std_trunc_gauss_mean_var((lo - mean) / sigma, (hi - mean) / sigma);
                sigma * sigma * zv
            }
            ExoticConstraint::Uniform { lo, hi, .. } => (hi - lo).powi(2) / 12.0,
            ExoticConstraint::FermiDirac { center, width, .. } => {
                FermiWindow::around(center, width).variance()
            }
            ExoticConstraint::DoubleFermiDirac { lo, hi, width, .. } => {
                FermiWindow { lo, hi, width }.variance()
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Linear yield scaling helper (1 + v_cp * theta)
// ---------------------------------------------------------------------------

/// Combine's linear yield scaling factor $f(\theta) = 1 + v_{cp}\theta$ and its exact derivative
/// $\mathrm{d}f/\mathrm{d}\theta = v_{cp}$ (used by `trG`, `unif`, `dFD`, and `dFD2`).
#[inline]
pub fn linear_yield_scale(v_cp: f64, theta: f64) -> (f64, f64) {
    (1.0 + v_cp * theta, v_cp)
}

/// Attach a differentiable linear yield-scaling factor $1 + v_{cp}\theta$ on parameter `param_idx`
/// to one or more `(cell_idx, v_cp)` targets of `model` via `ModelStructure::formulas`.
///
/// Multiple cells sharing the same slope `v_cp` are grouped into one formula entry; cells with
/// distinct slopes each receive a dedicated formula entry. Also clips `model.bounds[param_idx]`
/// only when requested via `clip_non_negative = true` so that $1 + v_{cp}\theta \ge 0$ everywhere
/// (matching Combine's `trG`/`dFD` range clipping in `ModelTools.py`).
pub fn attach_linear_yield_scaling(
    model: &mut Model,
    name_prefix: &str,
    param_idx: usize,
    cell_slopes: &[(usize, f64)],
    clip_non_negative: bool,
) -> Result<(), String> {
    if param_idx >= model.names.len() {
        return Err(format!(
            "attach_linear_yield_scaling: param_idx {param_idx} out of range (model has {} parameters)",
            model.names.len()
        ));
    }
    for (idx, &(cell, v)) in cell_slopes.iter().enumerate() {
        if cell >= model.cells.len() {
            return Err(format!(
                "attach_linear_yield_scaling: cell index {cell} out of range (model has {} cells)",
                model.cells.len()
            ));
        }
        if !v.is_finite() {
            return Err(format!(
                "attach_linear_yield_scaling: slope for cell {cell} must be finite, got {v}"
            ));
        }
        let expr_str = format!("1.0 + ({v:.17e}) * @0");
        let expr = crate::formula::parse(&expr_str)
            .map_err(|e| format!("attach_linear_yield_scaling: formula parse error: {e}"))?;
        model.structure_mut().formulas.push(Formula {
            name: format!("{name_prefix}_lin_{idx}"),
            expr,
            args: vec![param_idx],
            cells: vec![cell],
        });
        if clip_non_negative && v != 0.0 {
            let (lo, hi) = model.bounds[param_idx];
            let (new_lo, new_hi) = if v > 0.0 {
                (lo.max(-1.0 / v), hi)
            } else {
                (lo, hi.min(-1.0 / v))
            };
            if new_lo > new_hi {
                return Err(format!(
                    "attach_linear_yield_scaling: non-negativity clipping produced empty range [{new_lo}, {new_hi}]"
                ));
            }
            model.bounds[param_idx] = (new_lo, new_hi);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Joint model evaluation & ML fitting with exotic constraints
// ---------------------------------------------------------------------------

/// Validate `exotics`, whose parameters have to be among the `n_params` of the model.
fn check_exotics(exotics: &[ExoticConstraint], n_params: usize, ctx: &str) -> Result<(), String> {
    for ex in exotics {
        ex.validate()?;
        let (name, param_idx) = ex.header();
        if param_idx >= n_params {
            return Err(format!(
                "{ctx}: constraint '{name}' targets param_idx {param_idx}, but model has {n_params} parameters"
            ));
        }
    }
    Ok(())
}

/// Evaluate `model.nll_and_grad(params)` augmented by all exotic constraints in `exotics`.
///
/// Validates parameter vector length, constraint parameters, and indices before evaluation.
pub fn evaluate_with_exotics(
    model: &Model,
    exotics: &[ExoticConstraint],
    params: &[f64],
) -> Result<(f64, Vec<f64>), String> {
    if params.len() != model.names.len() {
        return Err(format!(
            "evaluate_with_exotics: expected {} parameters, got {}",
            model.names.len(),
            params.len()
        ));
    }
    check_exotics(exotics, params.len(), "evaluate_with_exotics")?;
    let (mut nll, mut grad) = model.nll_and_grad(params);
    if !nll.is_finite() {
        return Ok((f64::INFINITY, vec![0.0; params.len()]));
    }
    for ex in exotics {
        let idx = ex.param_idx();
        let (enll, egrad) = ex.nll_and_grad(params[idx]);
        if !enll.is_finite() || !egrad.is_finite() {
            return Ok((f64::INFINITY, vec![0.0; params.len()]));
        }
        nll += enll;
        grad[idx] += egrad;
    }
    if !nll.is_finite() || grad.iter().any(|v| !v.is_finite()) {
        return Ok((f64::INFINITY, vec![0.0; params.len()]));
    }
    Ok((nll, grad))
}

/// Minimize `model` augmented with `exotics`, holding `fixed` parameters constant, by attaching
/// `exotics` onto a cloned [`Model`] (intersecting parameter bounds with constraint support domains)
/// and delegating directly to the unified [`crate::fit::fit`] engine (`PDF-09`, `ARCH-06`).
pub fn fit_with_exotics(
    model: &Model,
    exotics: &[ExoticConstraint],
    fixed: &[(String, f64)],
    log: &dyn Fn(&str),
) -> Result<FitResult, String> {
    check_exotics(exotics, model.names.len(), "fit_with_exotics")?;
    for (name, _) in fixed {
        if !model.names.contains(name) {
            return Err(format!(
                "fit_with_exotics: cannot fix unknown parameter '{name}'"
            ));
        }
    }

    let mut augmented = model.clone();
    // Intersect model parameter bounds with exotic constraint support domains and attach constraints.
    for ex in exotics {
        let idx = ex.param_idx();
        let (sup_lo, sup_hi) = ex.support();
        let safe_lo = match ex {
            ExoticConstraint::GammaMult { .. } => sup_lo.max(1e-12),
            _ => sup_lo,
        };
        let lo = augmented.bounds[idx].0.max(safe_lo);
        let hi = augmented.bounds[idx].1.min(sup_hi);
        if lo > hi {
            return Err(format!(
                "fit_with_exotics: empty feasible interval [{lo}, {hi}] for '{}'",
                augmented.names[idx]
            ));
        }
        augmented.bounds[idx] = (lo, hi);
        augmented.initial[idx] = augmented.initial[idx].clamp(lo, hi);
        augmented.add_exotic_constraint(ex.clone())?;
    }

    fit(&augmented, fixed, None, log).map_err(String::from)
}

// ---------------------------------------------------------------------------
// Semantic --X-rtd Runtime Controls (G3.07)
// ---------------------------------------------------------------------------

/// Semantic subset of CMS Combine `--X-rtd` runtime defines (`G3.07`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SemanticRtdConfig {
    /// Strip `optimizeBounds` ranges (`[-7, 7]` / `[-4, 4]`) on Gaussian systematic nuisances
    /// (`lnN`, `shape`, Gaussian MC-stats) during fits while keeping `param` bounds intact
    /// (`OPTIMIZE_BOUNDS=1`, Combine's default in `FitterAlgoBase`).
    pub optimize_bounds: bool,
    /// Strip bounds from ALL Gaussian-constrained parameters (including `param` lines) and
    /// merged Barlow–Beeston-lite bins (`UNBOUND_GAUSSIANS=1`).
    pub unbound_gaussians: bool,
    /// Disable subtracting the construction-time constant NLL zero-point offset so absolute
    /// NLL values are directly comparable across separate fits/workspaces (`REMOVE_CONSTANT_ZERO_POINT=1`).
    pub remove_constant_zero_point: bool,
    /// Add a positive `+25.0` soft NLL penalty per unmasked empty/underflow bin (`mu_b <= 0` and
    /// `n_obs < 1e-2`), explicitly fixing Combine's sign-inverted `-= 25` bug in `CachingAddNLL.cc:675`
    /// (`GENTLE_LEE=1`).
    pub gentle_lee: bool,
    /// Include full parameter/method/mass tags in generated output identifiers (`--X-rtd longName`).
    pub long_name: bool,
}

impl Default for SemanticRtdConfig {
    fn default() -> Self {
        Self {
            optimize_bounds: true,
            unbound_gaussians: false,
            remove_constant_zero_point: false,
            gentle_lee: false,
            long_name: false,
        }
    }
}

fn parse_rtd_bool(key: &str, raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => Err(format!(
            "--X-rtd {key}: expected boolean value (0/1/true/false), got '{other}'"
        )),
    }
}

impl SemanticRtdConfig {
    /// Parse a slice of `--X-rtd` flag specifications (e.g. `["OPTIMIZE_BOUNDS=0",
    /// "UNBOUND_GAUSSIANS=1", "REMOVE_CONSTANT_ZERO_POINT", "GENTLE_LEE=1", "longName"]`).
    ///
    /// Supports comma-separated entries within each string, bare keys (interpreted as `=1`),
    /// and case-insensitive key names.
    pub fn parse_rtd_flags(flags: &[String]) -> Result<Self, String> {
        let mut cfg = SemanticRtdConfig::default();
        for item in flags {
            for token in item.split(',') {
                let tok = token.trim();
                if tok.is_empty() {
                    continue;
                }
                let (key_raw, val_opt) = match tok.split_once('=') {
                    Some((k, v)) => (k.trim(), Some(v.trim())),
                    None => (tok, None),
                };
                let val = match val_opt {
                    Some(v) => parse_rtd_bool(key_raw, v)?,
                    None => true,
                };
                let key_norm = key_raw.to_ascii_uppercase().replace('-', "_");
                match key_norm.as_str() {
                    "OPTIMIZE_BOUNDS" => cfg.optimize_bounds = val,
                    "UNBOUND_GAUSSIANS" => cfg.unbound_gaussians = val,
                    "REMOVE_CONSTANT_ZERO_POINT" => cfg.remove_constant_zero_point = val,
                    "GENTLE_LEE" => cfg.gentle_lee = val,
                    "LONGNAME" | "LONG_NAME" => cfg.long_name = val,
                    _ => {
                        return Err(format!(
                            "unknown --X-rtd flag '{key_raw}': expected one of OPTIMIZE_BOUNDS, UNBOUND_GAUSSIANS, REMOVE_CONSTANT_ZERO_POINT, GENTLE_LEE, longName"
                        ));
                    }
                }
            }
        }
        Ok(cfg)
    }

    /// Apply bound-stripping runtime semantics (`unbound_gaussians`, `optimize_bounds`) in place
    /// to `model`.
    ///
    /// - When `unbound_gaussians` is `true`: strips bounds to `(-inf, +inf)` on EVERY active
    ///   Gaussian-constrained parameter (both `lnN`/`shape`/MC-stat AND `param` lines) and clears
    ///   merged BB-lite ranges (`bb_range`, `bb_bounds`).
    /// - Otherwise, when `optimize_bounds` is `true`: strips bounds ONLY on Combine's
    ///   `optimizeBounds` Gaussian systematic nuisances (`model.is_gaussian_nuisance(k)`) and
    ///   clears `bb_range`, leaving `param` bounds intact.
    /// - When both are `false`: leaves all bounds in `model` untouched.
    pub fn apply_to_model(&self, model: &mut Model) {
        let unbounded = (f64::NEG_INFINITY, f64::INFINITY);
        if self.unbound_gaussians {
            for c in &model.constraints {
                if !model.is_constraint_ignored(c.index) {
                    model.bounds[c.index] = unbounded;
                }
            }
            model.bb_bounds.fill(None);
        }
        if self.unbound_gaussians || self.optimize_bounds {
            for k in 0..model.names.len() {
                if model.is_gaussian_nuisance(k) {
                    model.bounds[k] = unbounded;
                }
            }
            model.bb_range = None;
        }
    }

    /// Constant NLL zero-point offset subtracted from raw NLL values (`0.0` when
    /// `remove_constant_zero_point` is `true`, otherwise `model.nll_prefit(&model.initial)`).
    pub fn nll_zero_point(&self, model: &Model) -> f64 {
        if self.remove_constant_zero_point {
            0.0
        } else {
            let z = model.nll_prefit(&model.initial);
            if z.is_finite() {
                z
            } else {
                0.0
            }
        }
    }

    /// Soft positive NLL penalty (`+25.0` per unmasked bin with expected yield `<= 0` and
    /// `|n_obs| < 1e-2`) when `gentle_lee` is enabled, fixing Combine's sign-inverted `-= 25` bug
    /// in `CachingAddNLL.cc:675`.
    pub fn gentle_lee_penalty(&self, model: &Model, params: &[f64]) -> f64 {
        if !self.gentle_lee || params.len() != model.names.len() {
            return 0.0;
        }
        let nu = model.bin_yields(params, true);
        let t = model.mc_error(&model.cell_coeffs(params));
        let (x, _) = model.bb_profile(&model.cell_coeffs(params), &nu);
        let mut penalty = 0.0;
        for j in 0..model.bins.len() {
            if model.channel_mask[j] {
                continue;
            }
            let mu_j = nu[j] + t[j] * x[j];
            if mu_j <= 0.0 && model.n_obs[j].abs() < 1e-2 {
                penalty += 25.0;
            }
        }
        penalty
    }

    /// Format a `hep-combine` output tag respecting `self.long_name`.
    pub fn format_output_tag(
        &self,
        method: &str,
        name: &str,
        mass: f64,
        extras: &[(&str, &str)],
    ) -> String {
        let base = if name.is_empty() {
            format!("hepCombineTest.{method}.mH{mass}")
        } else {
            format!("hepCombine{name}.{method}.mH{mass}")
        };
        if !self.long_name || extras.is_empty() {
            return base;
        }
        extras
            .iter()
            .fold(base, |tag, (k, v)| format!("{tag}.{k}_{v}"))
    }

    /// Serialize this configuration to JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "optimize_bounds": self.optimize_bounds,
            "unbound_gaussians": self.unbound_gaussians,
            "remove_constant_zero_point": self.remove_constant_zero_point,
            "gentle_lee": self.gentle_lee,
            "long_name": self.long_name,
        })
    }
}
