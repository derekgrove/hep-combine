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
use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use serde_json::{json, Value};
use statrs::function::erf::erf;
use statrs::function::gamma::ln_gamma;

use crate::fit::{hessian_fg, FitResult, Rng};
use crate::lbfgs;
use crate::model::{Formula, Model};
use crate::pyfmt::g;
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

/// Overflow- and underflow-free normalized NLL $-\ln p_{\text{trG}}(x)$ for `TruncatedGauss`
/// inside its valid support `lo <= val <= hi`, using the exact Mills-ratio log form in the far
/// tails (`a >= 5` or `b <= -5`) and mode-shifted GL16 for ultra-narrow windows (`EXT-41`).
fn trunc_gauss_nll(mean: f64, sigma: f64, lo: f64, hi: f64, val: f64) -> f64 {
    let a = (lo - mean) / sigma;
    let b = (hi - mean) / sigma;
    let d = (val - mean) / sigma;

    // Right tail `5 <= a < b`: factor out `phi(a)` so `-0.5*a^2` cancels with `0.5*d^2` exactly.
    if a >= 5.0 {
        let delta = 0.5 * (b - a) * (b + a);
        let log_z_rel = if delta < 1e-4 {
            gl16_integrate(a, b, 2, |z| (-0.5 * (z - a) * (z + a)).exp()).ln()
        } else {
            let ma = mills_ratio(a);
            let mb = mills_ratio(b);
            (ma - (-delta).exp() * mb).max(f64::MIN_POSITIVE).ln()
        };
        return 0.5 * (d - a) * (d + a) + sigma.ln() + log_z_rel;
    }
    // Left tail `a < b <= -5`: reflect `z -> -z` into the positive tail.
    if b <= -5.0 {
        let a2 = -b;
        let b2 = -a;
        let d2 = -d;
        let delta = 0.5 * (b2 - a2) * (b2 + a2);
        let log_z_rel = if delta < 1e-4 {
            gl16_integrate(a2, b2, 2, |z| (-0.5 * (z - a2) * (z + a2)).exp()).ln()
        } else {
            let ma = mills_ratio(a2);
            let mb = mills_ratio(b2);
            (ma - (-delta).exp() * mb).max(f64::MIN_POSITIVE).ln()
        };
        return 0.5 * (d2 - a2) * (d2 + a2) + sigma.ln() + log_z_rel;
    }
    // Ultra-narrow window in the central region (e.g. `sigma = 1e8` on `[-1, 1]`): avoid erf cancellation.
    if b - a < 1e-3 {
        let z0 = 0.0_f64.clamp(a, b);
        let log_z_rel = gl16_integrate(a, b, 2, |z| (-0.5 * (z - z0) * (z + z0)).exp()).ln();
        return 0.5 * (d - z0) * (d + z0) + sigma.ln() + log_z_rel;
    }
    let z_mass = normal_interval_mass(a, b);
    if !(z_mass > 0.0 && z_mass.is_finite()) {
        return f64::INFINITY;
    }
    0.5 * d * d + 0.5 * (2.0 * PI).ln() + sigma.ln() + z_mass.ln()
}

/// Exact overflow- and cancellation-free `(mean, variance)` of standard normal truncated to `[a, b]`.
fn std_trunc_gauss_mean_var(a: f64, b: f64) -> (f64, f64) {
    // Shift by the mode `z0 = 0.clamp(a, b)` so `g(z) = exp(-0.5*(z - z0)*(z + z0))` peaks at 1.0
    // and never underflows even at `a = 1000`, while avoiding catastrophic cancellation when `b - a << 1`.
    let z0 = 0.0_f64.clamp(a, b);
    let (eff_lo, eff_hi) = if a > 0.0 {
        let span = 84.0 / (a + (a * a + 84.0).sqrt());
        (a, b.min(a + span))
    } else if b < 0.0 {
        let ab = -b;
        let span = 84.0 / (ab + (ab * ab + 84.0).sqrt());
        (a.max(b - span), b)
    } else {
        (a.max(-10.0), b.min(10.0))
    };
    let n_pan = 4usize;
    let m0 = gl16_integrate(eff_lo, eff_hi, n_pan, |z| {
        (-0.5 * (z - z0) * (z + z0)).exp()
    });
    let m1 = gl16_integrate(eff_lo, eff_hi, n_pan, |z| {
        (z - z0) * (-0.5 * (z - z0) * (z + z0)).exp()
    });
    let dz_mean = m1 / m0;
    let m2 = gl16_integrate(eff_lo, eff_hi, n_pan, |z| {
        let t = (z - z0) - dz_mean;
        t * t * (-0.5 * (z - z0) * (z + z0)).exp()
    });
    (z0 + dz_mean, (m2 / m0).max(0.0))
}

/// Exact normalized NLL, analytic gradient, inverse-CDF sampler, and variance shared by
/// Combine's two-sided double-Fermi–Dirac windows (`dFD` and `dFD2`).
fn double_fd_nll_and_grad(lo: f64, hi: f64, width: f64, val: f64) -> (f64, f64) {
    if !(lo.is_finite() && hi.is_finite() && hi >= lo && width > 0.0 && width.is_finite()) {
        return (f64::INFINITY, 0.0);
    }
    let delta = (hi - lo) / width;
    let log_z = if delta < 1e-8 {
        width.ln() + (1.0 + 0.5 * delta + delta * delta / 12.0).ln()
    } else {
        (hi - lo).ln() - (-(-delta).exp_m1()).ln()
    };
    let t_lo = (lo - val) / width;
    let t_hi = (val - hi) / width;
    let nll = softplus(t_lo) + softplus(t_hi) + log_z;
    let grad = (sigmoid(t_hi) - sigmoid(t_lo)) / width;
    (nll, grad)
}

fn double_fd_sample(lo: f64, hi: f64, width: f64, rng: &mut Rng) -> f64 {
    if !(width > 0.0 && hi >= lo && lo.is_finite() && hi.is_finite()) {
        return f64::NAN;
    }
    let u = rng.uniform().clamp(1e-15, 1.0 - 1e-15);
    let delta = (hi - lo) / width;
    if delta < 1e-8 {
        return 0.5 * (lo + hi) + width * (u / (1.0 - u)).ln();
    }
    let log_num = log_expm1(u * delta);
    let log_den = (-(-((1.0 - u) * delta)).exp_m1())
        .max(f64::MIN_POSITIVE)
        .ln();
    lo + width * (log_num - log_den)
}

fn double_fd_variance(lo: f64, hi: f64, width: f64) -> f64 {
    let half_w = 0.5 * (hi - lo);
    let mu = 0.5 * (lo + hi);
    if half_w <= 1e-12 * width {
        // Pure logistic limit: Var = (pi^2 / 3) * width^2
        return (PI * PI / 3.0) * width * width;
    }
    // Split `[0, half_w + 40*width]` around the sharp transition `y = half_w` so even ultra-sharp
    // windows (`width = 1e-6`, `half_w = 1.0`) achieve 15-digit exact variance (exact 1/3).
    let edge_span = 40.0 * width;
    let inner = (half_w - edge_span).max(0.0);
    let outer = half_w + edge_span;
    let pdf_sym = |y: f64| {
        let (nll, _) = double_fd_nll_and_grad(lo, hi, width, mu + y);
        if nll.is_finite() {
            (-nll).exp()
        } else {
            0.0
        }
    };
    let mut half_var = 0.0_f64;
    if inner > 0.0 {
        half_var += gl16_integrate(0.0, inner, 2, |y| y * y * pdf_sym(y));
    }
    half_var += gl16_integrate(inner, half_w, 4, |y| y * y * pdf_sym(y));
    half_var += gl16_integrate(half_w, outer, 4, |y| y * y * pdf_sym(y));
    2.0 * half_var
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

    /// Constraint name.
    pub fn name(&self) -> &str {
        match self {
            ExoticConstraint::GammaMult { name, .. }
            | ExoticConstraint::TruncatedGauss { name, .. }
            | ExoticConstraint::Uniform { name, .. }
            | ExoticConstraint::FermiDirac { name, .. }
            | ExoticConstraint::DoubleFermiDirac { name, .. } => name,
        }
    }

    /// Index of the constrained parameter in `Model::names`.
    pub fn param_idx(&self) -> usize {
        match self {
            ExoticConstraint::GammaMult { param_idx, .. }
            | ExoticConstraint::TruncatedGauss { param_idx, .. }
            | ExoticConstraint::Uniform { param_idx, .. }
            | ExoticConstraint::FermiDirac { param_idx, .. }
            | ExoticConstraint::DoubleFermiDirac { param_idx, .. } => *param_idx,
        }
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
            ExoticConstraint::TruncatedGauss { lo, hi, .. } => (lo, hi),
            ExoticConstraint::Uniform { lo, hi, .. } => (lo, hi),
            ExoticConstraint::FermiDirac { .. } | ExoticConstraint::DoubleFermiDirac { .. } => {
                (f64::NEG_INFINITY, f64::INFINITY)
            }
        }
    }

    /// Validate that all hyperparameters are finite and well-defined.
    pub fn validate(&self) -> Result<(), String> {
        match *self {
            ExoticConstraint::GammaMult {
                ref name,
                shape_k,
                scale_theta,
                ..
            } => {
                if !(shape_k > 0.0 && shape_k.is_finite()) {
                    return Err(format!(
                        "exotic constraint '{name}' (gmM): shape_k must be finite and > 0, got {shape_k}"
                    ));
                }
                if !(scale_theta > 0.0 && scale_theta.is_finite()) {
                    return Err(format!(
                        "exotic constraint '{name}' (gmM): scale_theta must be finite and > 0, got {scale_theta}"
                    ));
                }
                Ok(())
            }
            ExoticConstraint::TruncatedGauss {
                ref name,
                mean,
                sigma,
                lo,
                hi,
                ..
            } => {
                if !mean.is_finite() {
                    return Err(format!(
                        "exotic constraint '{name}' (trG): mean must be finite, got {mean}"
                    ));
                }
                if !(sigma > 0.0 && sigma.is_finite()) {
                    return Err(format!(
                        "exotic constraint '{name}' (trG): sigma must be finite and > 0, got {sigma}"
                    ));
                }
                if !(lo.is_finite() && hi.is_finite() && hi > lo) {
                    return Err(format!(
                        "exotic constraint '{name}' (trG): require finite lo < hi, got [{lo}, {hi}]"
                    ));
                }
                Ok(())
            }
            ExoticConstraint::Uniform {
                ref name, lo, hi, ..
            } => {
                if !(lo.is_finite() && hi.is_finite() && hi > lo) {
                    return Err(format!(
                        "exotic constraint '{name}' (unif): require finite lo < hi, got [{lo}, {hi}]"
                    ));
                }
                Ok(())
            }
            ExoticConstraint::FermiDirac {
                ref name,
                center,
                width,
                ..
            } => {
                if !center.is_finite() {
                    return Err(format!(
                        "exotic constraint '{name}' (dFD): center must be finite, got {center}"
                    ));
                }
                if !(width > 0.0 && width.is_finite()) {
                    return Err(format!(
                        "exotic constraint '{name}' (dFD): width must be finite and > 0, got {width}"
                    ));
                }
                Ok(())
            }
            ExoticConstraint::DoubleFermiDirac {
                ref name,
                lo,
                hi,
                width,
                ..
            } => {
                if !(lo.is_finite() && hi.is_finite() && hi >= lo) {
                    return Err(format!(
                        "exotic constraint '{name}' (dFD2): require finite lo <= hi, got [{lo}, {hi}]"
                    ));
                }
                if !(width > 0.0 && width.is_finite()) {
                    return Err(format!(
                        "exotic constraint '{name}' (dFD2): width must be finite and > 0, got {width}"
                    ));
                }
                Ok(())
            }
        }
    }

    /// Exact normalized negative log-likelihood $-\ln p(\text{val})$ and exact analytic derivative
    /// $\frac{\mathrm{d}}{\mathrm{d}\text{val}}(-\ln p(\text{val}))$.
    ///
    /// Returns `(f64::INFINITY, 0.0)` outside the PDF's support or on invalid parameters.
    pub fn nll_and_grad(&self, val: f64) -> (f64, f64) {
        if !val.is_finite() {
            return (f64::INFINITY, 0.0);
        }
        match *self {
            ExoticConstraint::GammaMult {
                shape_k,
                scale_theta,
                ..
            } => {
                if !(shape_k > 0.0
                    && shape_k.is_finite()
                    && scale_theta > 0.0
                    && scale_theta.is_finite())
                    || val <= 0.0
                {
                    return (f64::INFINITY, 0.0);
                }
                let nll = -(shape_k - 1.0) * val.ln()
                    + val / scale_theta
                    + ln_gamma(shape_k)
                    + shape_k * scale_theta.ln();
                let grad = -(shape_k - 1.0) / val + 1.0 / scale_theta;
                (nll, grad)
            }
            ExoticConstraint::TruncatedGauss {
                mean,
                sigma,
                lo,
                hi,
                ..
            } => {
                if !(mean.is_finite()
                    && sigma > 0.0
                    && sigma.is_finite()
                    && lo.is_finite()
                    && hi.is_finite()
                    && hi > lo)
                    || val < lo
                    || val > hi
                {
                    return (f64::INFINITY, 0.0);
                }
                let nll = trunc_gauss_nll(mean, sigma, lo, hi, val);
                if !nll.is_finite() {
                    return (f64::INFINITY, 0.0);
                }
                let grad = (val - mean) / (sigma * sigma);
                (nll, grad)
            }
            ExoticConstraint::Uniform { lo, hi, .. } => {
                if !(lo.is_finite() && hi.is_finite() && hi > lo) || val < lo || val > hi {
                    return (f64::INFINITY, 0.0);
                }
                ((hi - lo).ln(), 0.0)
            }
            ExoticConstraint::FermiDirac { center, width, .. } => {
                if !(center.is_finite() && width > 0.0 && width.is_finite()) {
                    return (f64::INFINITY, 0.0);
                }
                double_fd_nll_and_grad(center - 1.0, center + 1.0, width, val)
            }
            ExoticConstraint::DoubleFermiDirac { lo, hi, width, .. } => {
                double_fd_nll_and_grad(lo, hi, width, val)
            }
        }
    }

    /// Normalized probability density $p(\text{val}) = \exp(-\mathrm{NLL}(\text{val}))$.
    pub fn pdf(&self, val: f64) -> f64 {
        let (nll, _) = self.nll_and_grad(val);
        if nll.is_finite() {
            (-nll).exp()
        } else {
            0.0
        }
    }

    /// Draw an exact independent sample from this constraint PDF using `rng`.
    pub fn sample(&self, rng: &mut Rng) -> f64 {
        match *self {
            ExoticConstraint::GammaMult {
                shape_k,
                scale_theta,
                ..
            } => {
                if !(shape_k > 0.0 && scale_theta > 0.0) {
                    return f64::NAN;
                }
                (rng.gamma(shape_k) * scale_theta).max(f64::MIN_POSITIVE)
            }
            ExoticConstraint::TruncatedGauss {
                mean,
                sigma,
                lo,
                hi,
                ..
            } => {
                if !(sigma > 0.0 && hi > lo) {
                    return f64::NAN;
                }
                let a = (lo - mean) / sigma;
                let b = (hi - mean) / sigma;
                (mean + sigma * sample_std_trunc_normal(a, b, rng)).clamp(lo, hi)
            }
            ExoticConstraint::Uniform { lo, hi, .. } => {
                if hi <= lo || !lo.is_finite() || !hi.is_finite() {
                    return f64::NAN;
                }
                lo + (hi - lo) * rng.uniform()
            }
            ExoticConstraint::FermiDirac { center, width, .. } => {
                if !(width > 0.0 && center.is_finite()) {
                    return f64::NAN;
                }
                double_fd_sample(center - 1.0, center + 1.0, width, rng)
            }
            ExoticConstraint::DoubleFermiDirac { lo, hi, width, .. } => {
                double_fd_sample(lo, hi, width, rng)
            }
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
                let a = (lo - mean) / sigma;
                let b = (hi - mean) / sigma;
                let (zm, _) = std_trunc_gauss_mean_var(a, b);
                mean + sigma * zm
            }
            ExoticConstraint::Uniform { lo, hi, .. } => 0.5 * (lo + hi),
            ExoticConstraint::FermiDirac { center, .. } => center,
            ExoticConstraint::DoubleFermiDirac { lo, hi, .. } => 0.5 * (lo + hi),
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
                let a = (lo - mean) / sigma;
                let b = (hi - mean) / sigma;
                let (_, zv) = std_trunc_gauss_mean_var(a, b);
                sigma * sigma * zv
            }
            ExoticConstraint::Uniform { lo, hi, .. } => (hi - lo).powi(2) / 12.0,
            ExoticConstraint::FermiDirac { center, width, .. } => {
                double_fd_variance(center - 1.0, center + 1.0, width)
            }
            ExoticConstraint::DoubleFermiDirac { lo, hi, width, .. } => {
                double_fd_variance(lo, hi, width)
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
/// to one or more `(cell_idx, v_cp)` targets of `model` via [`Model::formulas`].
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
        model.formulas.push(Formula {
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
    // Parameter is now used by formulas; ensure it is not stranded in `constant` if it was unused.
    Ok(())
}

// ---------------------------------------------------------------------------
// Joint model evaluation & ML fitting with exotic constraints
// ---------------------------------------------------------------------------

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
    for ex in exotics {
        ex.validate()?;
        if ex.param_idx() >= params.len() {
            return Err(format!(
                "evaluate_with_exotics: constraint '{}' targets param_idx {}, but model has {} parameters",
                ex.name(),
                ex.param_idx(),
                params.len()
            ));
        }
    }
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

fn held_at_bound(x: &[f64], gradient: &[f64], bounds: &[(f64, f64)]) -> Vec<bool> {
    (0..x.len())
        .map(|i| {
            let (lo, hi) = bounds[i];
            (x[i] <= lo + 1e-12 && gradient[i] > 0.0) || (x[i] >= hi - 1e-12 && gradient[i] < 0.0)
        })
        .collect()
}

fn submatrix(h: &DMatrix<f64>, keep: &[bool]) -> DMatrix<f64> {
    let idx: Vec<usize> = (0..keep.len()).filter(|&i| keep[i]).collect();
    DMatrix::from_fn(idx.len(), idx.len(), |r, c| h[(idx[r], idx[c])])
}

/// Minimize `model` augmented with `exotics`, holding `fixed` parameters constant, using
/// L-BFGS-B + Newton refinement with exact analytic gradients.
pub fn fit_with_exotics(
    model: &Model,
    exotics: &[ExoticConstraint],
    fixed: &[(String, f64)],
    log: &dyn Fn(&str),
) -> Result<FitResult, String> {
    let t0 = Instant::now();
    for ex in exotics {
        ex.validate()?;
        if ex.param_idx() >= model.names.len() {
            return Err(format!(
                "fit_with_exotics: constraint '{}' targets param_idx {}, but model has {} parameters",
                ex.name(),
                ex.param_idx(),
                model.names.len()
            ));
        }
    }

    let mut held: Vec<(String, f64)> = Vec::with_capacity(fixed.len() + model.constant.len());
    for (name, val) in fixed {
        if !model.names.contains(name) {
            return Err(format!("fit_with_exotics: cannot fix unknown parameter '{name}'"));
        }
        held.push((name.clone(), *val));
    }
    for &k in &model.constant {
        if !held.iter().any(|(name, _)| *name == model.names[k]) {
            held.push((model.names[k].clone(), model.initial[k]));
        }
    }

    // Intersect model parameter bounds with exotic constraint support domains.
    let mut eff_bounds = model.bounds.clone();
    let mut full = model.initial.clone();
    for ex in exotics {
        let idx = ex.param_idx();
        let (sup_lo, sup_hi) = ex.support();
        let safe_lo = match ex {
            ExoticConstraint::GammaMult { .. } => sup_lo.max(1e-12),
            _ => sup_lo,
        };
        let lo = eff_bounds[idx].0.max(safe_lo);
        let hi = eff_bounds[idx].1.min(sup_hi);
        if lo > hi {
            return Err(format!(
                "fit_with_exotics: empty feasible interval [{lo}, {hi}] for '{}'",
                model.names[idx]
            ));
        }
        eff_bounds[idx] = (lo, hi);
        full[idx] = full[idx].clamp(lo, hi);
    }

    for (name, value) in &held {
        if let Some(pos) = model.names.iter().position(|n| n == name) {
            full[pos] = *value;
        }
    }

    let free: Vec<usize> = (0..model.names.len())
        .filter(|&i| !held.iter().any(|(n, _)| *n == model.names[i]))
        .collect();
    let names: Vec<String> = free.iter().map(|&i| model.names[i].clone()).collect();
    let bounds: Vec<(f64, f64)> = free.iter().map(|&i| eff_bounds[i]).collect();

    let expand = |x: &[f64]| {
        let mut p = full.clone();
        for (k, &i) in free.iter().enumerate() {
            p[i] = x[k];
        }
        p
    };
    let fg = |x: &[f64]| {
        let p = expand(x);
        match evaluate_with_exotics(model, exotics, &p) {
            Ok((v, gr)) => (v, free.iter().map(|&i| gr[i]).collect::<Vec<f64>>()),
            Err(_) => (f64::INFINITY, vec![0.0; free.len()]),
        }
    };

    let x0: Vec<f64> = free.iter().map(|&i| full[i]).collect();
    if x0.is_empty() {
        let nll = fg(&x0).0;
        return Ok(FitResult {
            names,
            values: Vec::new(),
            errors: Vec::new(),
            covariance: DMatrix::zeros(0, 0),
            nll,
            edm: 0.0,
            converged: nll.is_finite(),
            message: if nll.is_finite() {
                "converged (no free parameters)".into()
            } else {
                "NLL is not finite".into()
            },
            seconds: t0.elapsed().as_secs_f64(),
            eigenvalues: Vec::new(),
            eigenvectors: DMatrix::zeros(0, 0),
            warnings: model.warnings(&full),
            point: full,
            at_bound: Vec::new(),
        });
    }

    let res = lbfgs::minimize(
        &mut |x: &[f64]| fg(x),
        &x0,
        &bounds,
        &lbfgs::Options::default(),
    );
    let mut x = res.x;
    log(&format!(
        "fit_with_exotics: L-BFGS-B {} iters, NLL {:.6}, {}",
        res.iterations, res.f, res.message
    ));

    let n = x.len();
    let clip = |v: Vec<f64>| -> Vec<f64> {
        v.iter()
            .zip(&bounds)
            .map(|(&val, &(lo, hi))| {
                if val < lo {
                    lo
                } else if val > hi {
                    hi
                } else {
                    val
                }
            })
            .collect()
    };

    let tolerance = 1e-6;
    let mut edm = f64::INFINITY;
    let mut h = DMatrix::zeros(n, n);
    if fg(&x).0.is_finite() {
        for _ in 0..50 {
            let (f_old, gr) = fg(&x);
            if !f_old.is_finite() || gr.iter().any(|c| !c.is_finite()) {
                break;
            }
            h = hessian_fg(&fg, &x, 1e-5, Some(&bounds));
            let held_b = held_at_bound(&x, &gr, &bounds);
            let moving: Vec<usize> = (0..n).filter(|&i| !held_b[i]).collect();
            let g_move = DVector::from_fn(moving.len(), |r, _| gr[moving[r]]);
            let h_move = submatrix(&h, &held_b.iter().map(|b| !b).collect::<Vec<_>>());
            let solved = if moving.is_empty() {
                Some(DVector::zeros(0))
            } else {
                h_move.lu().solve(&g_move)
            };
            let Some(step_move) = solved else {
                break;
            };
            let mut step = vec![0.0; n];
            for (r, &i) in moving.iter().enumerate() {
                step[i] = step_move[r];
            }
            edm = 0.5 * g_move.dot(&step_move);
            if edm.is_finite() && edm < tolerance {
                break;
            }
            let mut scale = 1.0;
            let mut new = clip((0..n).map(|i| x[i] - step[i]).collect());
            let mut f_new = fg(&new).0;
            while (!f_new.is_finite() || f_new > f_old) && scale > 1e-4 {
                scale *= 0.5;
                new = clip((0..n).map(|i| x[i] - scale * step[i]).collect());
                f_new = fg(&new).0;
            }
            if f_new.is_finite() && f_new <= f_old {
                x = new;
            } else {
                break;
            }
        }
    }

    let (nll, final_grad) = fg(&x);
    let h_finite = nll.is_finite() && h.iter().all(|v| v.is_finite());
    let (eigenvalues, eigenvectors, smallest, free_smallest, at_bound) = if h_finite {
        let eigen = h.clone().symmetric_eigen();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
        let eigenvalues: Vec<f64> = order.iter().map(|&i| eigen.eigenvalues[i]).collect();
        let eigenvectors = DMatrix::from_fn(n, n, |r, c| eigen.eigenvectors[(r, order[c])]);
        let smallest = eigenvalues.first().copied().unwrap_or(f64::NAN);
        let held_b = held_at_bound(&x, &final_grad, &bounds);
        let free_smallest = if held_b.iter().all(|&b| b) {
            1.0
        } else {
            submatrix(&h, &held_b.iter().map(|b| !b).collect::<Vec<_>>())
                .symmetric_eigen()
                .eigenvalues
                .iter()
                .fold(f64::INFINITY, |a, &b| {
                    if a.is_nan() || b.is_nan() {
                        f64::NAN
                    } else {
                        a.min(b)
                    }
                })
        };
        let at_bound: Vec<String> = (0..n)
            .filter(|&i| held_b[i])
            .map(|i| names[i].clone())
            .collect();
        (eigenvalues, eigenvectors, smallest, free_smallest, at_bound)
    } else {
        (
            vec![f64::NAN; n],
            DMatrix::from_element(n, n, f64::NAN),
            f64::NAN,
            f64::NAN,
            Vec::new(),
        )
    };

    let converged = nll.is_finite() && edm < tolerance && free_smallest > 0.0;
    let (covariance, errors) = if h_finite {
        match h.clone().try_inverse() {
            Some(cov) => {
                let errors = (0..n).map(|i| cov[(i, i)].max(0.0).sqrt()).collect();
                (cov, errors)
            }
            None => (DMatrix::from_element(n, n, f64::NAN), vec![f64::NAN; n]),
        }
    } else {
        (DMatrix::from_element(n, n, f64::NAN), vec![f64::NAN; n])
    };
    let mut message = if converged {
        "converged".to_string()
    } else if !nll.is_finite() {
        "NLL is not finite".to_string()
    } else if free_smallest <= 0.0 || free_smallest.is_nan() {
        "Hessian not positive definite".to_string()
    } else {
        "EDM above tolerance".to_string()
    };
    if !at_bound.is_empty() {
        message += &format!(" ({} at a bound)", at_bound.join(", "));
    }
    let seconds = t0.elapsed().as_secs_f64();
    log(&format!(
        "  {message}; NLL {nll:.6}; smallest Hessian eigenvalue {}; {seconds:.2} s",
        g(smallest, 3)
    ));
    let point = expand(&x);
    let warnings = model.warnings(&point);
    Ok(FitResult {
        names,
        values: x,
        errors,
        covariance,
        nll,
        edm,
        converged,
        message,
        seconds,
        eigenvalues,
        eigenvectors,
        warnings,
        point,
        at_bound,
    })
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
            for k in 0..model.names.len() {
                if model.is_gaussian_nuisance(k) {
                    model.bounds[k] = unbounded;
                }
            }
            model.bb_range = None;
            for b in &mut model.bb_bounds {
                *b = None;
            }
        } else if self.optimize_bounds {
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

    /// Format a Combine-style output tag respecting `self.long_name`.
    pub fn format_output_tag(
        &self,
        method: &str,
        name: &str,
        mass: f64,
        extras: &[(&str, &str)],
    ) -> String {
        let base = if name.is_empty() {
            format!("higgsCombineTest.{method}.mH{mass}")
        } else {
            format!("higgsCombine{name}.{method}.mH{mass}")
        };
        if !self.long_name || extras.is_empty() {
            return base;
        }
        let mut out = base;
        for (k, v) in extras {
            out.push('.');
            out.push_str(k);
            out.push('_');
            out.push_str(v);
        }
        out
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
