//! 1D analytic densities with a fixed number of parameters, matching CMS Combine / RooFit
//! conventions, with exact analytic (or high-accuracy adaptive Gauss–Kronrod) normalization
//! integrals and exact parameter derivatives.
//!
//! Each is a [`ShapePdf`]: plain functions of the parameter values.

use std::f64::consts::PI;

use statrs::function::gamma::{digamma, gamma_lr, gamma_ur, ln_gamma};

use super::leaf::{
    chain_partials, domain_1d, with_partials, Draws, LeafPdf, ShapePdf, WithPartials,
};
use super::params::ParamFields;
use super::special::{
    adaptive_integrate_vec, erf, erf_diff, erf_inv, erfc, exp_integral_and_deriv,
    faddeeva_and_deriv, graded_mesh_edges_params, landau_pdf_and_deriv, landau_pdf_deriv_cdf,
    QuadConfig, GL32_HALF, INV_SQRT_2, SQRT_2PI, SQRT_PI, SQRT_PI_OVER_2,
};
use super::{normalized_value_and_grad, value_or_nan, with_small_buf, ParamRef};
use crate::fit::Rng;

// ============================================================================
// Parameter checks and samplers shared by the shapes
// ============================================================================

/// Tolerance of the integrals on a [`graded_mesh_edges_params`] mesh.
const GRADED_QUAD: QuadConfig = QuadConfig {
    rtol: 1e-10,
    atol: 1e-14,
    max_depth: 16,
};

/// `what` names the parameter in the error.
fn check_positive(what: &str, value: f64) -> Result<(), String> {
    if value > 0.0 && value.is_finite() {
        Ok(())
    } else {
        Err(format!("{what} must be > 0, got {value}"))
    }
}

fn check_positive_pair(what: &str, left: f64, right: f64) -> Result<(), String> {
    if left > 0.0 && left.is_finite() && right > 0.0 && right.is_finite() {
        Ok(())
    } else {
        Err(format!("{what} must be > 0, got ({left}, {right})"))
    }
}

fn check_finite(what: &str, value: f64) -> Result<(), String> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(format!("{what} is non-finite: {value}"))
    }
}

#[inline]
fn sign(value: f64) -> f64 {
    if value >= 0.0 {
        1.0
    } else {
        -1.0
    }
}

/// `to_x(z)` for `n` draws of a standard normal variable `z` truncated to `[za, zb]`.
fn sample_truncated_std_normal(
    za: f64,
    zb: f64,
    to_x: impl Fn(f64) -> f64,
    n: usize,
    rng: &mut Rng,
) -> Result<Vec<f64>, String> {
    let ea = erf(za * INV_SQRT_2);
    let diff = erf(zb * INV_SQRT_2) - ea;
    let mut out = Vec::with_capacity(n);
    if diff > 1e-10 {
        for _ in 0..n {
            let u = rng.uniform();
            let target = (ea + u * diff).clamp(-1.0 + 1e-15, 1.0 - 1e-15);
            out.push(to_x(std::f64::consts::SQRT_2 * erf_inv(target)));
        }
        return Ok(out);
    }
    // Extreme far-tail fallback: exponential-envelope rejection, starting from the edge closest to
    // the peak and going outwards.
    let (edge, outwards) = if za >= 0.0 { (za, 1.0) } else { (zb, -1.0) };
    if zb < za || !edge.is_finite() {
        return Err(format!(
            "truncated normal sampler could not cover interval [{za}, {zb}]"
        ));
    }
    let rate = (outwards * edge).max(1e-6);
    let max_tries = n.saturating_mul(10_000).max(100_000);
    let mut tries = 0usize;
    while out.len() < n {
        tries += 1;
        if tries > max_tries {
            return Err("truncated normal tail sampler exceeded iteration limit".into());
        }
        let u = rng.uniform();
        let s = -(1.0 + u * (-rate * (zb - za)).exp_m1()).ln() / rate;
        if rng.uniform() <= (-0.5 * s * s).exp() {
            out.push(to_x(edge + outwards * s));
        }
    }
    Ok(out)
}

/// Exact inverse-CDF sampler for $p(x) \propto e^{\lambda x}$ on $[a, b]$, smooth as $\lambda \to 0$.
fn sample_exponential_1d(lam: f64, lo: f64, hi: f64, n: usize, rng: &mut Rng) -> Vec<f64> {
    let h = hi - lo;
    let w = lam * h;
    let mut out = Vec::with_capacity(n);
    if w.abs() < 1e-6 {
        // Exact Taylor inverse of (e^{w t} - 1)/(e^w - 1) = u:
        // t = u - (w/2)*u*(1-u) + (w^2/12)*u*(1-u)*(1-2u) + O(w^3)
        for _ in 0..n {
            let u = rng.uniform();
            let u1 = u * (1.0 - u);
            let t = u - 0.5 * w * u1 + (w * w / 12.0) * u1 * (1.0 - 2.0 * u);
            out.push((lo + h * t).clamp(lo, hi));
        }
    } else if w > 0.0 {
        let ew = (-w).exp();
        for _ in 0..n {
            let u = rng.uniform();
            let x = hi + (u + (1.0 - u) * ew).ln() / lam;
            out.push(x.clamp(lo, hi));
        }
    } else {
        let em1 = w.exp_m1(); // negative in (-1, 0)
        for _ in 0..n {
            let u = rng.uniform();
            let x = lo + (u * em1).ln_1p() / lam;
            out.push(x.clamp(lo, hi));
        }
    }
    out
}

/// `n` draws from the first component with probability `p_first` and otherwise from the second,
/// in random order. `draw(component, count, rng)` is only called for a non-zero count.
fn sample_two_components(
    p_first: f64,
    n: usize,
    rng: &mut Rng,
    mut draw: impl FnMut(usize, usize, &mut Rng) -> Result<Vec<f64>, String>,
) -> Result<Vec<f64>, String> {
    let n_first = (0..n).filter(|_| rng.uniform() < p_first).count();
    let mut out = Vec::with_capacity(n);
    for (component, count) in [n_first, n - n_first].into_iter().enumerate() {
        if count > 0 {
            out.append(&mut draw(component, count, rng)?);
        }
    }
    // Fisher-Yates shuffle.
    for i in (1..out.len()).rev() {
        let j = (rng.uniform() * ((i + 1) as f64)) as usize;
        out.swap(i, j.min(i));
    }
    Ok(out)
}

// ============================================================================
// Gaussian (RooGaussian)
// ============================================================================

/// Gaussian PDF (`RooGaussian`): $g(x; \mu, \sigma) = \exp\bigl(-\frac{1}{2}((x-\mu)/\sigma)^2\bigr)$.
#[derive(Debug, Clone, PartialEq)]
pub struct Gaussian {
    pub obs_idx: usize,
    pub mean: ParamRef,
    pub sigma: ParamRef,
}

/// `exp(-t²/2)` with `t = (x - mean) / sigma`, and its derivatives in `mean` and `sigma`.
#[inline]
fn gauss_core(t: f64, inv_sigma: f64, want_grad: bool) -> WithPartials<2> {
    let val = (-0.5 * t * t).exp();
    with_partials(val, want_grad, || {
        [val * t * inv_sigma, val * t * t * inv_sigma]
    })
}

/// Integral of [`gauss_core`] over `[lo, hi]`.
#[inline]
fn gauss_area(lo: f64, hi: f64, mu: f64, sigma: f64, want_grad: bool) -> WithPartials<2> {
    let inv_s = 1.0 / sigma;
    let ta = (lo - mu) * inv_s;
    let tb = (hi - mu) * inv_s;
    let z = sigma * SQRT_PI_OVER_2 * erf_diff(ta * INV_SQRT_2, tb * INV_SQRT_2);
    if !want_grad {
        return (z, [0.0; 2]);
    }
    let ga = (-0.5 * ta * ta).exp();
    let gb = (-0.5 * tb * tb).exp();
    (z, [ga - gb, z * inv_s + ta * ga - tb * gb])
}

/// `centre + k * scale` for every `k`.
fn around<const K: usize>(centre: f64, scale: f64, ks: [f64; K]) -> Vec<f64> {
    ks.map(|k| centre + k * scale).to_vec()
}

impl ShapePdf<2> for Gaussian {
    #[inline]
    fn density(&self, x: f64, [mu, sigma]: [f64; 2], want_grad: bool) -> WithPartials<2> {
        if sigma <= 0.0 {
            return (0.0, [0.0; 2]);
        }
        let inv_s = 1.0 / sigma;
        gauss_core((x - mu) * inv_s, inv_s, want_grad)
    }

    fn area(
        &self,
        lo: f64,
        hi: f64,
        [mu, sigma]: [f64; 2],
        want_grad: bool,
    ) -> Result<WithPartials<2>, String> {
        check_positive("Gaussian sigma", sigma)?;
        check_finite("Gaussian mean", mu)?;
        Ok(gauss_area(lo, hi, mu, sigma, want_grad))
    }

    fn hints_for(&self, [mu, sigma]: [f64; 2]) -> Vec<f64> {
        around(mu, sigma.abs(), [-3.0, -1.0, 0.0, 1.0, 3.0])
    }

    fn features_for(&self, [mu, sigma]: [f64; 2], _: Option<(f64, f64)>) -> Vec<(f64, f64)> {
        vec![(mu, sigma.abs())]
    }

    fn draws(&self, lo: f64, hi: f64, [mu, sigma]: [f64; 2], n: usize, rng: &mut Rng) -> Draws {
        if !sigma.is_finite() || sigma <= 0.0 || !mu.is_finite() {
            return Err(format!(
                "invalid Gaussian parameters mu={mu}, sigma={sigma}"
            ));
        }
        sample_gaussian(lo, hi, mu, sigma, n, rng).map(Some)
    }
}

fn sample_gaussian(
    lo: f64,
    hi: f64,
    mu: f64,
    sigma: f64,
    n: usize,
    rng: &mut Rng,
) -> Result<Vec<f64>, String> {
    let to_x = |t: f64| (mu + sigma * t).clamp(lo, hi);
    sample_truncated_std_normal((lo - mu) / sigma, (hi - mu) / sigma, to_x, n, rng)
}

// ============================================================================
// CrystalBall (RooCBShape) and DoubleCrystalBall (RooDoubleCBFast / RooCrystalBall)
// ============================================================================

/// Evaluate a single power-law Crystal Ball tail in dimensionless coordinate $s \le -a$ ($a > 0, n > 0$).
///
/// Returns `(val, dval/ds, dval/da, dval/dn)` where
/// $$g(s; a, n) = e^{-a^2 / 2} \left(1 + \frac{a}{n}(-a - s)\right)^{-n}.$$
#[inline]
fn cb_tail_eval_and_derivs(s: f64, a: f64, n: f64) -> (f64, f64, f64, f64) {
    let d = -a - s; // >= 0
    let ad_over_n = (a / n) * d;
    let w = 1.0 + ad_over_n;
    if w <= 0.0 || !w.is_finite() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let ln_w = ad_over_n.ln_1p();
    let val = (-0.5 * a * a - n * ln_w).exp();
    if val == 0.0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let inv_w = 1.0 / w;
    let ds = val * (a * inv_w);
    let da = val * (-a + (a - d) * inv_w);
    let dn = val * (ad_over_n * inv_w - ln_w);
    (val, ds, da, dn)
}

/// Exact integral of [`cb_tail_eval_and_derivs`] over the part $s \le -a$ of
/// $[s_{\text{lo}}, s_{\text{hi}}]$ ($a > 0$, $n > 0$).
///
/// Smooth ($C^\infty$) at $n = 1$ via [`exp_integral_and_deriv`].
/// Returns `(I, dI/ds_lo, dI/ds_hi, dI/da, dI/dn)`.
fn cb_tail_integral_and_derivs(s_lo: f64, s_hi: f64, a: f64, n: f64) -> (f64, f64, f64, f64, f64) {
    let ends_at_junction = s_hi > -a;
    let s_hi = s_hi.min(-a);
    if s_hi <= s_lo {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let d1 = (-a - s_hi).max(0.0);
    let d2 = (-a - s_lo).max(0.0);
    let t1 = (a / n) * d1;
    let t2 = (a / n) * d2;
    let u1 = t1.ln_1p();
    let u2 = t2.ln_1p();
    let e_a = (-0.5 * a * a).exp();
    let (f_val, f_delta) = exp_integral_and_deriv(1.0 - n, u1, u2);
    let n_over_a = n / a;
    let integral = e_a * n_over_a * f_val;

    let g1 = e_a * (-n * u1).exp(); // g(s_hi)
    let g2 = e_a * (-n * u2).exp(); // g(s_lo)
    let da = -(a + 1.0 / a) * integral + (g2 * (d2 - a) - g1 * (d1 - a)) / a;
    let dn = integral / n - e_a * n_over_a * f_delta - (g2 * t2 - g1 * t1) / a;
    if ends_at_junction {
        // The junction moves with a: d(-a)/da = -1.
        (integral, -g2, 0.0, da - g1, dn)
    } else {
        (integral, -g2, g1, da, dn)
    }
}

/// Integral over `[t_lo, t_hi]` in `t = (x - mean) / sigma` of the Gaussian core between a left and
/// a right power-law tail, given as `(alpha, n)` (`alpha` infinite: no tail).
///
/// The derivatives are those of `sigma * integral` in `mean` and `sigma`, and of the integral in
/// `[alpha_l, n_l, alpha_r, n_r]`.
fn crystal_ball_area(
    t_lo: f64,
    t_hi: f64,
    (al, nl): (f64, f64),
    (ar, nr): (f64, f64),
) -> WithPartials<6> {
    let (left, left_lo, left_hi, mut d_al, d_nl) = cb_tail_integral_and_derivs(t_lo, t_hi, al, nl);
    // The right tail is the mirror image of a left one under s = -t.
    let (right, right_hi, right_lo, d_ar, d_nr) = cb_tail_integral_and_derivs(-t_hi, -t_lo, ar, nr);

    let mut core = 0.0;
    let (mut d_lo, mut d_hi) = (left_lo, left_hi);
    let mut d_ar_core = 0.0;
    let c_lo = t_lo.max(-al);
    let c_hi = t_hi.min(ar);
    if c_lo < c_hi {
        core = SQRT_PI_OVER_2 * erf_diff(c_lo * INV_SQRT_2, c_hi * INV_SQRT_2);
        let g_lo = (-0.5 * c_lo * c_lo).exp();
        let g_hi = (-0.5 * c_hi * c_hi).exp();
        if t_lo < -al {
            d_al += g_lo;
        } else {
            d_lo -= g_lo;
        }
        if t_hi > ar {
            d_ar_core = g_hi;
        } else {
            d_hi += g_hi;
        }
    }
    d_hi -= right_hi;
    d_lo -= right_lo;

    let integral = left + core + right;
    let d_mean = -(d_lo + d_hi);
    let d_sigma = integral - (d_lo * t_lo + d_hi * t_hi);
    (
        integral,
        [d_mean, d_sigma, d_al, d_nl, d_ar_core + d_ar, d_nr],
    )
}

/// One-sided Crystal Ball PDF (`RooCBShape`).
///
/// Matches RooFit's exact sign convention:
/// - $\alpha > 0$: power-law tail on the left ($x < \mu - \alpha\sigma$), Gaussian core on the right.
/// - $\alpha < 0$: power-law tail on the right ($x > \mu + |\alpha|\sigma$), Gaussian core on the left.
#[derive(Debug, Clone, PartialEq)]
pub struct CrystalBall {
    pub obs_idx: usize,
    pub mean: ParamRef,
    pub sigma: ParamRef,
    pub alpha: ParamRef,
    pub n: ParamRef,
}

impl ShapePdf<4> for CrystalBall {
    fn density(&self, x: f64, [mu, sigma, alpha, n]: [f64; 4], want_grad: bool) -> WithPartials<4> {
        if sigma == 0.0 || alpha == 0.0 || n <= 0.0 {
            return (0.0, [0.0; 4]);
        }
        // RooCBShape mirrors the tail when sigma < 0 via signed t = (x - mu) / sigma.
        let sgn = sign(alpha);
        let a = alpha.abs();
        let inv_s = 1.0 / sigma;
        let t = (x - mu) * inv_s;
        let s = sgn * t;
        if s >= -a {
            let (val, [dmu, dsigma]) = gauss_core(t, inv_s, want_grad);
            (val, [dmu, dsigma, 0.0, 0.0])
        } else {
            let (val, ds, da, dn) = cb_tail_eval_and_derivs(s, a, n);
            // s = sgn * (x - mu) / sigma => ds/dmu = -sgn/sigma, ds/dsigma = -s/sigma
            with_partials(val, want_grad, || {
                [ds * (-sgn * inv_s), ds * (-s * inv_s), da * sgn, dn]
            })
        }
    }

    fn area(
        &self,
        lo: f64,
        hi: f64,
        [mu, sigma, alpha, n]: [f64; 4],
        _want_grad: bool,
    ) -> Result<WithPartials<4>, String> {
        if !sigma.is_finite() || sigma == 0.0 {
            return Err(format!("CrystalBall sigma must be non-zero, got {sigma}"));
        }
        if !alpha.is_finite() || alpha == 0.0 {
            return Err(format!("CrystalBall alpha must be non-zero, got {alpha}"));
        }
        check_positive("CrystalBall n", n)?;
        check_finite("CrystalBall mean", mu)?;

        // Mirror RooCBShape: signed sigma flips the tail side identically to flipping alpha.
        let tail_side = sign(alpha) * sign(sigma);
        let abs_sigma = sigma.abs();
        let inv_s = 1.0 / abs_sigma;
        let (s_lo, s_hi) = if tail_side > 0.0 {
            ((lo - mu) * inv_s, (hi - mu) * inv_s)
        } else {
            (-(hi - mu) * inv_s, -(lo - mu) * inv_s)
        };
        let no_tail = (f64::INFINITY, 1.0);
        let (z, [dmu, dsigma, da, dn, ..]) =
            crystal_ball_area(s_lo, s_hi, (alpha.abs(), n), no_tail);
        let dalpha = abs_sigma * sign(alpha) * da;
        Ok((
            abs_sigma * z,
            [
                tail_side * dmu,
                sign(sigma) * dsigma,
                dalpha,
                abs_sigma * dn,
            ],
        ))
    }

    fn hints_for(&self, [mu, sigma, a, _]: [f64; 4]) -> Vec<f64> {
        around(mu, sigma.abs(), [-3.0, -a, 0.0, a, 3.0])
    }

    fn features_for(&self, [mu, sigma, ..]: [f64; 4], _: Option<(f64, f64)>) -> Vec<(f64, f64)> {
        vec![(mu, sigma.abs())]
    }

    fn breakpoints_for(&self, [mu, sigma, a, _]: [f64; 4], _: Option<(f64, f64)>) -> Vec<f64> {
        vec![mu - a * sigma.abs(), mu]
    }
}

/// Two-sided Crystal Ball PDF (`RooDoubleCBFast` / `RooCrystalBall`), the CMS standard
/// $H \to \gamma\gamma$ and $H \to 4\ell$ signal line-shape.
///
/// With $t = (x - \mu)/\sigma$ and $\alpha_L > 0, n_L > 0, \alpha_R > 0, n_R > 0$:
/// - Left tail ($t \le -\alpha_L$): $e^{-\alpha_L^2/2}\bigl(1 - \frac{\alpha_L}{n_L}(\alpha_L + t)\bigr)^{-n_L}$
/// - Gaussian core ($-\alpha_L < t < \alpha_R$): $e^{-t^2/2}$
/// - Right tail ($t \ge \alpha_R$): $e^{-\alpha_R^2/2}\bigl(1 - \frac{\alpha_R}{n_R}(\alpha_R - t)\bigr)^{-n_R}$
#[derive(Debug, Clone, PartialEq)]
pub struct DoubleCrystalBall {
    pub obs_idx: usize,
    pub mean: ParamRef,
    pub sigma: ParamRef,
    pub alpha_l: ParamRef,
    pub n_l: ParamRef,
    pub alpha_r: ParamRef,
    pub n_r: ParamRef,
}

impl ShapePdf<6> for DoubleCrystalBall {
    fn density(
        &self,
        x: f64,
        [mu, sigma, al, nl, ar, nr]: [f64; 6],
        want_grad: bool,
    ) -> WithPartials<6> {
        if sigma <= 0.0 || al <= 0.0 || nl <= 0.0 || ar <= 0.0 || nr <= 0.0 {
            return (0.0, [0.0; 6]);
        }
        let inv_s = 1.0 / sigma;
        let t = (x - mu) * inv_s;
        if t <= -al {
            let (val, dt, dal, dnl) = cb_tail_eval_and_derivs(t, al, nl);
            with_partials(val, want_grad, || {
                [-dt * inv_s, -dt * t * inv_s, dal, dnl, 0.0, 0.0]
            })
        } else if t >= ar {
            // Right tail is mirror image s = -t <= -ar
            // s = -(x - mu)/sigma => ds/dmu = +1/sigma, ds/dsigma = +t/sigma
            let (val, ds, dar, dnr) = cb_tail_eval_and_derivs(-t, ar, nr);
            with_partials(val, want_grad, || {
                [ds * inv_s, ds * t * inv_s, 0.0, 0.0, dar, dnr]
            })
        } else {
            let (val, [dmu, dsigma]) = gauss_core(t, inv_s, want_grad);
            (val, [dmu, dsigma, 0.0, 0.0, 0.0, 0.0])
        }
    }

    fn area(
        &self,
        lo: f64,
        hi: f64,
        [mu, sigma, al, nl, ar, nr]: [f64; 6],
        _want_grad: bool,
    ) -> Result<WithPartials<6>, String> {
        check_positive("DoubleCrystalBall sigma", sigma)?;
        check_positive_pair("DoubleCrystalBall alpha_l/alpha_r", al, ar)?;
        check_positive_pair("DoubleCrystalBall n_l/n_r", nl, nr)?;
        check_finite("DoubleCrystalBall mean", mu)?;

        let inv_s = 1.0 / sigma;
        let (t_lo, t_hi) = ((lo - mu) * inv_s, (hi - mu) * inv_s);
        let (z, [dmu, dsigma, tails @ ..]) = crystal_ball_area(t_lo, t_hi, (al, nl), (ar, nr));
        let [dal, dnl, dar, dnr] = tails.map(|d| sigma * d);
        Ok((sigma * z, [dmu, dsigma, dal, dnl, dar, dnr]))
    }

    fn hints_for(&self, [mu, sigma, al, _, ar, _]: [f64; 6]) -> Vec<f64> {
        let (al, ar) = (al.abs(), ar.abs());
        around(mu, sigma.abs(), [-(al + 2.0), -al, 0.0, ar, ar + 2.0])
    }

    fn features_for(&self, [mu, sigma, ..]: [f64; 6], _: Option<(f64, f64)>) -> Vec<(f64, f64)> {
        vec![(mu, sigma.abs())]
    }

    fn breakpoints_for(
        &self,
        [mu, sigma, al, _, ar, _]: [f64; 6],
        _: Option<(f64, f64)>,
    ) -> Vec<f64> {
        around(mu, sigma.abs(), [-al.abs(), 0.0, ar.abs()])
    }
}

// ============================================================================
// Voigtian (RooVoigtian)
// ============================================================================

/// Voigt profile (`RooVoigtian`): convolution of a Gaussian ($\sigma$) and a Breit–Wigner
/// (Lorentzian FWHM $\Gamma = \text{width}$):
/// $$V(x; \mu, \sigma, \Gamma) = \frac{\operatorname{Re}[w(z)]}{\sigma \sqrt{2\pi}},
///   \qquad z = \frac{(x - \mu) + i\,\Gamma/2}{\sigma \sqrt{2}}.$$
///
/// Smoothly reduces to the normalized Cauchy/Breit–Wigner limit as $\sigma \to 0^+$ and the
/// normalized Gaussian limit as $\Gamma \to 0^+$.
#[derive(Debug, Clone, PartialEq)]
pub struct Voigtian {
    pub obs_idx: usize,
    pub mean: ParamRef,
    /// Lorentzian full width at half maximum $\Gamma \ge 0$.
    pub width: ParamRef,
    /// Gaussian resolution $\sigma \ge 0$.
    pub sigma: ParamRef,
}

/// Whether the Gaussian resolution is negligible next to the (non-negative) `width`.
fn voigt_is_cauchy(width: f64, sigma: f64) -> bool {
    sigma == 0.0 || (width > 0.0 && sigma <= 1e-8 * width)
}

/// Evaluate $V(x; \mu, \sigma, \Gamma)$ and its exact partials `[d/dmu, d/dwidth, d/dsigma]`.
/// Matches RooFit `RooVoigtian` by using `|width|` and `|sigma|` with exact chain-rule signs.
#[inline]
fn voigt_eval_partials(x: f64, mu: f64, width: f64, sigma: f64) -> WithPartials<3> {
    let (sgn_w, sgn_s) = (sign(width), sign(sigma));
    let (width, sigma) = (width.abs(), sigma.abs());

    if voigt_is_cauchy(width, sigma) {
        let d = x - mu;
        let h = 0.5 * width;
        let denom = d * d + h * h;
        let inv_d = 1.0 / denom;
        let val = (h / PI) * inv_d;
        let dmu = 2.0 * d * val * inv_d;
        // d/dwidth [ (width / (2*pi)) / (d^2 + width^2/4) ] = (d^2 - h^2) / (2*pi * denom^2)
        let dwidth = sgn_w * (d * d - h * h) / (2.0 * PI * denom * denom);
        return (val, [dmu, dwidth, 0.0]);
    }

    let s2 = sigma * std::f64::consts::SQRT_2;
    let inv_s2 = 1.0 / s2;
    let u = (x - mu) * inv_s2;
    let v = 0.5 * width * inv_s2;
    let ((wr, _wi), (dwr, dwi)) = faddeeva_and_deriv(u, v);

    let norm = 1.0 / (s2 * SQRT_PI); // 1 / (sigma * sqrt(2*pi))
    let val = (wr * norm).max(0.0);
    let dmu = -dwr * inv_s2 * norm;
    let dwidth = sgn_w * (-0.5 * dwi * inv_s2 * norm);
    // Use cancellation-free asymptotic expansion of Re[w''(z)] = -2 Re[w(z) + z w'(z)] when
    // |z| > 100 in the upper half-plane (eliminates O(|z|^2) cancellation in wr + u*dwr - v*dwi
    // when sigma / width << 1).
    let r2 = u * u + v * v;
    let dsigma_abs = if r2 > 10_000.0 && v > 0.0 {
        // w''(z) ~ (i / (sqrt(pi) * z^3)) * sum_{k=0..=6} c_k / z^{2k}
        // with c_k = (2k+1)!! * (2k+2) / 2^k.
        const COEFFS: [f64; 7] = [2.0, 6.0, 22.5, 105.0, 590.625, 3898.125, 29560.78125];
        let inv_r2 = 1.0 / r2;
        let inv_z_re = u * inv_r2;
        let inv_z_im = -v * inv_r2;
        // inv_z2 = 1 / z^2
        let iz2_re = inv_z_re * inv_z_re - inv_z_im * inv_z_im;
        let iz2_im = 2.0 * inv_z_re * inv_z_im;
        // inv_z3 = 1 / z^3
        let iz3_re = iz2_re * inv_z_re - iz2_im * inv_z_im;
        let iz3_im = iz2_re * inv_z_im + iz2_im * inv_z_re;

        // Horner evaluation of sum c_k * (1/z^2)^k
        let mut s_re = COEFFS[6];
        let mut s_im = 0.0_f64;
        for &ck in COEFFS[..6].iter().rev() {
            let nr = s_re * iz2_re - s_im * iz2_im + ck;
            let ni = s_re * iz2_im + s_im * iz2_re;
            s_re = nr;
            s_im = ni;
        }
        // (i / sqrt(pi)) * (iz3 * s): Re[i * (p + i q)] = -q
        let prod_im = iz3_re * s_im + iz3_im * s_re;
        let re_w2 = -prod_im / SQRT_PI;
        0.5 * re_w2 * (norm / sigma)
    } else {
        -(wr + u * dwr - v * dwi) * (norm / sigma)
    };
    (val, [dmu, dwidth, sgn_s * dsigma_abs])
}

impl ShapePdf<3> for Voigtian {
    fn density(&self, x: f64, [mu, width, sigma]: [f64; 3], _want_grad: bool) -> WithPartials<3> {
        if width == 0.0 && sigma == 0.0 {
            return (0.0, [0.0; 3]);
        }
        voigt_eval_partials(x, mu, width, sigma)
    }

    fn area(
        &self,
        lo: f64,
        hi: f64,
        [mu, width, sigma]: [f64; 3],
        want_grad: bool,
    ) -> Result<WithPartials<3>, String> {
        if !mu.is_finite() || !width.is_finite() || !sigma.is_finite() {
            return Err(format!(
                "non-finite Voigtian parameters mu={mu}, width={width}, sigma={sigma}"
            ));
        }
        if width == 0.0 && sigma == 0.0 {
            return Err(format!(
                "Voigtian requires width and sigma not both 0; got width={width}, sigma={sigma}"
            ));
        }
        let (sgn_w, sgn_s) = (sign(width), sign(sigma));
        let (width, sigma) = (width.abs(), sigma.abs());

        // Exact Cauchy limit when sigma == 0 (or negligible).
        if voigt_is_cauchy(width, sigma) {
            let h = 0.5 * width;
            let z = atan_diff((lo - mu) / h, (hi - mu) / h) / PI;
            let (va, _) = voigt_eval_partials(lo, mu, width, 0.0);
            let (vb, _) = voigt_eval_partials(hi, mu, width, 0.0);
            let dwidth = sgn_w * ((lo - mu) * va - (hi - mu) * vb) / width;
            return Ok((z, [va - vb, dwidth, 0.0]));
        }

        // Exact Gaussian limit when width == 0 (all 3 derivatives closed-form via FTC!).
        if width == 0.0 {
            let inv_s = 1.0 / sigma;
            let ta = (lo - mu) * inv_s;
            let tb = (hi - mu) * inv_s;
            let z = 0.5 * erf_diff(ta * INV_SQRT_2, tb * INV_SQRT_2);
            if !want_grad {
                return Ok((z, [0.0; 3]));
            }
            let va = (-0.5 * ta * ta).exp() / (sigma * SQRT_2PI);
            let vb = (-0.5 * tb * tb).exp() / (sigma * SQRT_2PI);
            let dsigma = sgn_s * ((lo - mu) * va - (hi - mu) * vb) * inv_s;
            // Exact FTC from Cauchy–Riemann on w(z):
            // dV/dGamma = -1/2 * d/dx [ Im[w(z)] / (sigma * sqrt(2*pi)) ]
            let ((_, wi_lo), _) = faddeeva_and_deriv(ta * INV_SQRT_2, 0.0);
            let ((_, wi_hi), _) = faddeeva_and_deriv(tb * INV_SQRT_2, 0.0);
            let dwidth = sgn_w * (wi_lo - wi_hi) / (2.0 * sigma * SQRT_2PI);
            return Ok((z, [va - vb, dwidth, dsigma]));
        }

        // General Voigtian: scalar adaptive Gauss-Kronrod G7/K15 for Z, plus exact closed-form
        // Fundamental Theorem of Calculus boundary expressions for ALL THREE derivatives:
        //   dZ/dmu    = V(lo) - V(hi)
        //   dZ/dGamma = (Im[w(z_lo)] - Im[w(z_hi)]) / (2 * sigma * sqrt(2*pi))   (Cauchy–Riemann)
        //   dZ/dsigma = sigma * (dV/dmu(lo) - dV/dmu(hi))                        (heat equation)
        // This avoids adaptive quadrature of oscillatory derivative integrands when sigma / Gamma << 1.
        let scale = (sigma * sigma + 0.25 * width * width).sqrt();
        let breakpoints = around(mu, scale, [-12.0, -4.0, -1.0, 0.0, 1.0, 4.0, 12.0]);
        let (z, _) =
            adaptive_integrate_vec(lo, hi, 0, QuadConfig::default(), &breakpoints, |x, _| {
                voigt_eval_partials(x, mu, width, sigma).0
            })?;
        if !want_grad {
            return Ok((z, [0.0; 3]));
        }
        let s2 = sigma * std::f64::consts::SQRT_2;
        let inv_s2 = 1.0 / s2;
        let norm = 1.0 / (s2 * SQRT_PI);
        // V, dV/dmu and Im[w] at an edge.
        let edge = |x: f64| {
            let ((wr, wi), (dwr, _)) = faddeeva_and_deriv((x - mu) * inv_s2, 0.5 * width * inv_s2);
            ((wr * norm).max(0.0), -dwr * inv_s2 * norm, wi)
        };
        let (va, dmu_a, wi_a) = edge(lo);
        let (vb, dmu_b, wi_b) = edge(hi);
        let dwidth = sgn_w * 0.5 * (wi_a - wi_b) * norm;
        let dsigma = sgn_s * sigma * (dmu_a - dmu_b);
        Ok((z, [va - vb, dwidth, dsigma]))
    }

    fn hints_for(&self, [mu, w, s]: [f64; 3]) -> Vec<f64> {
        let scale = (s * s + 0.25 * w * w).sqrt().max(1e-6);
        around(mu, scale, [-6.0, -2.0, -0.5, 0.0, 0.5, 2.0, 6.0])
    }

    fn features_for(&self, [mu, w, s]: [f64; 3], _: Option<(f64, f64)>) -> Vec<(f64, f64)> {
        vec![(mu, (s * s + 0.25 * w * w).sqrt())]
    }
}

// ============================================================================
// BreitWigner (RooBreitWigner)
// ============================================================================

/// Cancellation-free $\arctan(b) - \arctan(a)$ for $b \ge a$.
#[inline]
fn atan_diff(a: f64, b: f64) -> f64 {
    let prod = a * b;
    if prod > -0.5 {
        (b - a).atan2(1.0 + prod)
    } else {
        b.atan() - a.atan()
    }
}

/// Non-relativistic Breit–Wigner (Cauchy) PDF (`RooBreitWigner`):
/// $$g(x; \mu, \Gamma) = \frac{1}{(x - \mu)^2 + \Gamma^2 / 4}.$$
#[derive(Debug, Clone, PartialEq)]
pub struct BreitWigner {
    pub obs_idx: usize,
    pub mean: ParamRef,
    pub width: ParamRef,
}

impl ShapePdf<2> for BreitWigner {
    fn density(&self, x: f64, [mu, width]: [f64; 2], _want_grad: bool) -> WithPartials<2> {
        if width <= 0.0 {
            return (0.0, [0.0; 2]);
        }
        let d = x - mu;
        let h = 0.5 * width;
        let val = 1.0 / (d * d + h * h);
        let v2 = val * val;
        (val, [2.0 * d * v2, -h * v2])
    }

    fn area(
        &self,
        lo: f64,
        hi: f64,
        [mu, width]: [f64; 2],
        _want_grad: bool,
    ) -> Result<WithPartials<2>, String> {
        check_positive("BreitWigner width", width)?;
        check_finite("BreitWigner mean", mu)?;
        let h = 0.5 * width;
        let da = lo - mu;
        let db = hi - mu;
        let z = atan_diff(da / h, db / h) / h;
        let ga = 1.0 / (da * da + h * h);
        let gb = 1.0 / (db * db + h * h);
        Ok((z, [ga - gb, (-z + da * ga - db * gb) / width]))
    }

    fn hints_for(&self, [mu, width]: [f64; 2]) -> Vec<f64> {
        around(mu, width.abs(), [-4.0, -1.0, 0.0, 1.0, 4.0])
    }

    fn features_for(&self, [mu, width]: [f64; 2], _: Option<(f64, f64)>) -> Vec<(f64, f64)> {
        vec![(mu, 0.5 * width.abs())]
    }

    fn draws(&self, lo: f64, hi: f64, [mu, width]: [f64; 2], n: usize, rng: &mut Rng) -> Draws {
        if !width.is_finite() || width <= 0.0 || !mu.is_finite() {
            return Err(format!(
                "invalid BreitWigner parameters mu={mu}, width={width}"
            ));
        }
        let h = 0.5 * width;
        let ta = ((lo - mu) / h).atan();
        let span = ((hi - mu) / h).atan() - ta;
        let draw = |_| (mu + h * (ta + rng.uniform() * span).tan()).clamp(lo, hi);
        Ok(Some((0..n).map(draw).collect()))
    }
}

// ============================================================================
// Landau (RooLandau)
// ============================================================================

/// Landau PDF (`RooLandau`): $g(x; \mu, \sigma) = \phi_L\bigl((x - \mu)/\sigma\bigr)$,
/// matching `TMath::Landau(x, mpv, sigma, false)` with exact steepest-descent density, derivative,
/// and closed-form CDF integral.
#[derive(Debug, Clone, PartialEq)]
pub struct Landau {
    pub obs_idx: usize,
    pub mpv: ParamRef,
    pub sigma: ParamRef,
}

impl ShapePdf<2> for Landau {
    fn density(&self, x: f64, [mpv, sigma]: [f64; 2], _want_grad: bool) -> WithPartials<2> {
        if sigma <= 0.0 {
            return (0.0, [0.0; 2]);
        }
        let inv_s = 1.0 / sigma;
        let u = (x - mpv) * inv_s;
        let (val, dval_du) = landau_pdf_and_deriv(u);
        (val, [-dval_du * inv_s, -dval_du * u * inv_s])
    }

    fn area(
        &self,
        lo: f64,
        hi: f64,
        [mpv, sigma]: [f64; 2],
        _want_grad: bool,
    ) -> Result<WithPartials<2>, String> {
        check_positive("Landau sigma", sigma)?;
        check_finite("Landau mpv", mpv)?;
        let inv_s = 1.0 / sigma;
        let ua = (lo - mpv) * inv_s;
        let ub = (hi - mpv) * inv_s;
        let (pa, _, ca) = landau_pdf_deriv_cdf(ua);
        let (pb, _, cb) = landau_pdf_deriv_cdf(ub);
        let z = sigma * (cb - ca).max(0.0);
        Ok((z, [pa - pb, (cb - ca) + ua * pa - ub * pb]))
    }

    fn hints_for(&self, [mpv, sigma]: [f64; 2]) -> Vec<f64> {
        around(mpv, sigma.abs(), [-2.0, -0.22, 1.0, 4.0, 12.0])
    }

    fn features_for(&self, [mpv, sigma]: [f64; 2], _: Option<(f64, f64)>) -> Vec<(f64, f64)> {
        vec![(mpv, sigma.abs())]
    }
}

// ============================================================================
// Argus (RooArgusBG)
// ============================================================================

/// ARGUS threshold background PDF (`RooArgusBG`):
/// $$g(x; m_0, c, p) = x \left(1 - (x/m_0)^2\right)^p \exp\bigl(c (1 - (x/m_0)^2)\bigr) \quad (0 \le x < m_0)$$
/// and $0$ for $x \le 0$ or $x \ge m_0$. Standard RooFit default sets $p = 0.5$.
#[derive(Debug, Clone, PartialEq)]
pub struct Argus {
    pub obs_idx: usize,
    pub m0: ParamRef,
    pub c: ParamRef,
    pub p: ParamRef,
}

impl Argus {
    /// Standard ARGUS background with $p = 0.5$.
    pub fn standard(obs_idx: usize, m0: ParamRef, c: ParamRef) -> Self {
        Self {
            obs_idx,
            m0,
            c,
            p: ParamRef::Const(0.5),
        }
    }

    /// $\int_{u_b}^{u_a} u^p e^{c u}\,du / 2$ and its derivatives in `c` and `p`, for `-1 < p < 0`
    /// (`EXT-43.15`), where the integrand has an integrable singularity at `u = 0` (`x = m0`).
    ///
    /// Machine precision comes from splitting at `u_cut` where `|c| * u <= 1e-3`:
    /// - on `[u_b, u_cut]`: integrate the 10-term Taylor expansion of `exp(c u)` analytically
    ///   (exact for all `p > -1`, even `p = -0.999999`, with exact `d/dc` and `d/dp`);
    /// - on `[u_cut, u_a]`: integrate smoothly in log space `u = u_a * exp(-y)`,
    ///   `y` in `[0, ln(u_a / u_cut)]`.
    fn singular_integral(
        ub: f64,
        ua: f64,
        c: f64,
        p: f64,
        want_grad: bool,
    ) -> Result<WithPartials<2>, String> {
        let alpha = p + 1.0; // > 0
        let u_cut = ua.min(ub.max(1e-3 / c.abs().max(1.0)));

        // `u^a` and its derivative-in-`a` counterpart `d(u^a / a)/da`.
        let power = |(u, ln_u): (f64, f64), a: f64| {
            if u > 0.0 {
                let pow = u.powf(a);
                (pow, pow * (a * ln_u - 1.0) / (a * a))
            } else {
                (0.0, 0.0)
            }
        };
        let (upper, lower) = ((u_cut, u_cut.ln()), (ub, ub.ln()));
        let mut tail_i = 0.0_f64;
        let mut tail_c = 0.0_f64;
        let mut tail_p = 0.0_f64;
        // c^k / k! for the current and the previous k; the latter gives d/dc without dividing by c.
        let mut coeff = 1.0_f64;
        let mut prev_coeff = 0.0_f64;
        for k in 0..10usize {
            let a = alpha + k as f64;
            let (hi, d_hi) = power(upper, a);
            let (lo, d_lo) = power(lower, a);
            tail_i += coeff * ((hi - lo) / a);
            tail_p += coeff * (d_hi - d_lo);
            tail_c += prev_coeff * (hi - lo) / a;
            prev_coeff = coeff;
            coeff *= c / ((k + 1) as f64);
        }

        let mut bulk = [0.0_f64; 3];
        if ua > u_cut && u_cut > 0.0 {
            let ln_ua = ua.ln();
            let n_extra = if want_grad { 2 } else { 0 };
            let y_max = (ua / u_cut).ln();
            let cfg = QuadConfig::default();
            let (integral, extra) =
                adaptive_integrate_vec(0.0, y_max, n_extra, cfg, &[], |y, out| {
                    let u = ua * (-y).exp();
                    let val = (-alpha * y + c * u).exp();
                    if want_grad {
                        out[0] = val * u;
                        out[1] = val * (ln_ua - y);
                    }
                    val
                })?;
            let ua_alpha = ua.powf(alpha);
            bulk[0] = ua_alpha * integral;
            for (slot, d) in bulk[1..].iter_mut().zip(extra) {
                *slot = ua_alpha * d;
            }
        }
        Ok((
            0.5 * (tail_i + bulk[0]),
            [0.5 * (tail_c + bulk[1]), 0.5 * (tail_p + bulk[2])],
        ))
    }

    /// The same integral for `p >= 0` as $\int_{s_b}^{s_a} s^{2p + 1} e^{c s^2}\,ds$, `s = sqrt(u)`.
    fn smooth_integral(
        ub: f64,
        ua: f64,
        c: f64,
        p: f64,
        want_grad: bool,
    ) -> Result<WithPartials<2>, String> {
        let sa = ua.sqrt();
        let sb = ub.sqrt();
        // Integrand times `weight`, and its derivatives in `c` and `p`.
        let integrand = |s: f64, weight: f64| {
            if s <= 0.0 {
                return [0.0; 3];
            }
            let s2 = s * s;
            let ln_s = s.ln();
            let term = weight * ((2.0 * p + 1.0) * ln_s + c * s2).exp();
            [term, term * s2, term * 2.0 * ln_s]
        };

        // Smooth polynomial-in-s only when 2*p is an integer (e.g. standard p = 0.5) or bounded away from s = 0.
        let smooth_gl32 =
            c.abs() <= 50.0 && (sb > 0.0 || (2.0 * p - (2.0 * p).round()).abs() < 1e-12);
        if smooth_gl32 {
            // Smooth integrand on [sb, sa]: single 32-pt Gauss-Legendre achieves full double precision!
            let mut sums = [0.0_f64; 3];
            let mid = 0.5 * (sb + sa);
            let half = 0.5 * (sa - sb);
            for &(xi, wi) in &GL32_HALF {
                let d = half * xi;
                for s in [mid - d, mid + d] {
                    for (sum, term) in sums.iter_mut().zip(integrand(s, wi)) {
                        *sum += term;
                    }
                }
            }
            let [integral, dc, dp] = sums.map(|sum| half * sum);
            return Ok((integral, [dc, dp]));
        }
        let n_extra = if want_grad { 2 } else { 0 };
        let cfg = QuadConfig::default();
        let (integral, extra) = adaptive_integrate_vec(sb, sa, n_extra, cfg, &[], |s, out| {
            let [value, partials @ ..] = integrand(s, 1.0);
            out.copy_from_slice(&partials[..n_extra]);
            value
        })?;
        let mut partials = [0.0_f64; 2];
        partials[..n_extra].copy_from_slice(&extra);
        Ok((integral, partials))
    }
}

impl ShapePdf<3> for Argus {
    fn density(&self, x: f64, [m0, c, p]: [f64; 3], want_grad: bool) -> WithPartials<3> {
        if m0 <= 0.0 || x <= 0.0 || x >= m0 {
            return (0.0, [0.0; 3]);
        }
        let t = x / m0;
        // Cancellation-free 1 - (x/m0)^2 = ((m0 - x) / m0) * (1 + x/m0) near the endpoint m0.
        let u = ((m0 - x) / m0) * (1.0 + t);
        if u <= 0.0 {
            return (0.0, [0.0; 3]);
        }
        let ln_u = u.ln();
        let val = x * (p * ln_u + c * u).exp();
        if !want_grad || val <= 0.0 {
            return (val, [0.0; 3]);
        }
        // du/dm0 = 2 * t^2 / m0; d(ln val)/du = p/u + c
        let dm0 = val * (p / u + c) * (2.0 * (t * t) / m0);
        (val, [dm0, val * u, val * ln_u])
    }

    fn area(
        &self,
        lo: f64,
        hi: f64,
        [m0, c, p]: [f64; 3],
        want_grad: bool,
    ) -> Result<WithPartials<3>, String> {
        check_positive("Argus m0", m0)?;
        if !c.is_finite() || !p.is_finite() || p <= -1.0 {
            return Err(format!("invalid Argus parameters c={c}, p={p}"));
        }
        let a = lo.max(0.0);
        let b = hi.min(m0);
        if a >= b {
            return Ok((0.0, [0.0; 3]));
        }
        // Substitution u = 1 - (x/m0)^2 in [u_b, u_a]:
        // Z = (m0^2 / 2) * int_{u_b}^{u_a} u^p exp(c u) du
        let u_at = |x: f64| (((m0 - x) / m0) * (1.0 + x / m0)).max(0.0);
        let (int_val, [d_c, d_p]) = if p < 0.0 {
            Self::singular_integral(u_at(b), u_at(a), c, p, want_grad)?
        } else {
            Self::smooth_integral(u_at(b), u_at(a), c, p, want_grad)?
        };
        let m02 = m0 * m0;
        let z = m02 * int_val;
        let ga = self.density(a, [m0, c, p], false).0;
        let gb = self.density(b, [m0, c, p], false).0;
        let dm0 = (2.0 * z + a * ga - b * gb) / m0;
        Ok((z, [dm0, m02 * d_c, m02 * d_p]))
    }

    fn hints_for(&self, [m0, ..]: [f64; 3]) -> Vec<f64> {
        vec![m0 * 0.99, m0 * 0.999, m0]
    }

    fn features_for(&self, [m0, c, _]: [f64; 3], _: Option<(f64, f64)>) -> Vec<(f64, f64)> {
        if !c.is_finite() {
            return Vec::new();
        }
        vec![(m0, (m0 / (2.0 * c.abs().max(10.0))).min(0.05 * m0))]
    }

    fn breakpoints_for(&self, [m0, ..]: [f64; 3], _: Option<(f64, f64)>) -> Vec<f64> {
        vec![0.0, m0]
    }
}

// ============================================================================
// Exponentials: Exponential (RooExponential) and ExpPdf (CMS Combine `HMuMuRooPdfs::RooExpPdf`)
// ============================================================================

/// `(edge, 1 / |slope|)` if `exp(slope * x)` falls steeply from an edge of the range.
pub(super) fn steep_exponential(slope: f64, range: Option<(f64, f64)>) -> Option<(f64, f64)> {
    let (lo, hi) = range?;
    let scale = 1.0 / slope.abs();
    let edge = if slope < 0.0 { lo } else { hi };
    (slope.is_finite() && slope != 0.0 && scale < 0.05 * (hi - lo)).then_some((edge, scale))
}

/// Exponential PDF (`RooExponential`): $g(x; \lambda) = e^{\lambda x}$.
///
/// Closed-form integral is $C^\infty$-smooth through $\lambda = 0$.
#[derive(Debug, Clone, PartialEq)]
pub struct Exponential {
    pub obs_idx: usize,
    pub lambda: ParamRef,
}

impl ShapePdf<1> for Exponential {
    #[inline]
    fn density(&self, x: f64, [lam]: [f64; 1], want_grad: bool) -> WithPartials<1> {
        let val = (lam * x).exp();
        with_partials(val, want_grad, || [x * val])
    }

    fn area(
        &self,
        lo: f64,
        hi: f64,
        [lam]: [f64; 1],
        _want_grad: bool,
    ) -> Result<WithPartials<1>, String> {
        check_finite("Exponential lambda", lam)?;
        let (z, dlam) = exp_integral_and_deriv(lam, lo, hi);
        if !z.is_finite() {
            return Err(format!(
                "Exponential integral overflowed for lambda={lam} on [{lo}, {hi}]"
            ));
        }
        Ok((z, [dlam]))
    }

    fn features_for(&self, [lam]: [f64; 1], range: Option<(f64, f64)>) -> Vec<(f64, f64)> {
        steep_exponential(lam, range).into_iter().collect()
    }

    fn draws(&self, lo: f64, hi: f64, [lam]: [f64; 1], n: usize, rng: &mut Rng) -> Draws {
        check_finite("Exponential lambda", lam)?;
        Ok(Some(sample_exponential_1d(lam, lo, hi, n, rng)))
    }
}

/// Shifted exponential PDF matching CMS Combine's `RooExpPdf(x; a1, offset)`:
/// $$g(x; a_1, x_0) = e^{a_1 (x - x_0)}.$$
///
/// Closed-form integral is $C^\infty$-smooth through $a_1 = 0$, with exact analytic gradients
/// with respect to both `a1` and `offset`.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpPdf {
    pub obs_idx: usize,
    pub a1: ParamRef,
    pub offset: ParamRef,
}

impl ExpPdf {
    pub fn new(obs_idx: usize, a1: ParamRef, offset: ParamRef) -> Self {
        Self {
            obs_idx,
            a1,
            offset,
        }
    }
}

impl ShapePdf<2> for ExpPdf {
    fn density(&self, x: f64, [a1, x0]: [f64; 2], want_grad: bool) -> WithPartials<2> {
        let dx = x - x0;
        let val = (a1 * dx).exp();
        with_partials(val, want_grad, || [dx * val, -a1 * val])
    }

    fn area(
        &self,
        lo: f64,
        hi: f64,
        [a1, x0]: [f64; 2],
        want_grad: bool,
    ) -> Result<WithPartials<2>, String> {
        if !a1.is_finite() || !x0.is_finite() {
            return Err(format!("ExpPdf non-finite parameters a1={a1}, offset={x0}"));
        }
        let u_lo = lo - x0;
        let u_hi = hi - x0;
        let (z, da1) = exp_integral_and_deriv(a1, u_lo, u_hi);
        if !z.is_finite() {
            return Err(format!(
                "ExpPdf integral overflowed for a1={a1}, offset={x0} on [{lo}, {hi}]"
            ));
        }
        let dx0 = if want_grad {
            (a1 * u_lo).exp() - (a1 * u_hi).exp()
        } else {
            0.0
        };
        Ok((z, [da1, dx0]))
    }

    fn features_for(&self, [a1, _]: [f64; 2], range: Option<(f64, f64)>) -> Vec<(f64, f64)> {
        steep_exponential(a1, range).into_iter().collect()
    }

    fn draws(&self, lo: f64, hi: f64, [a1, _]: [f64; 2], n: usize, rng: &mut Rng) -> Draws {
        if !a1.is_finite() {
            return Err(format!("ExpPdf non-finite slope a1={a1}"));
        }
        Ok(Some(sample_exponential_1d(a1, lo, hi, n, rng)))
    }
}

// ============================================================================
// Power laws: PowerLaw (RooPower) and PowerLawPdf (CMS Combine `HMuMuRooPdfs::RooPowerLawPdf`)
// ============================================================================

/// Lower and upper edge of a power law with `scale = |edge - offset| / |power|`, if `x^power`
/// varies steeply there.
fn steep_power(power: f64, offset: f64, range: Option<(f64, f64)>) -> Option<(f64, f64)> {
    let (lo, hi) = range?;
    let width = hi - lo;
    let edge = if power < 0.0 { lo } else { hi };
    let scale = (edge - offset).abs().max(1e-3 * width) / power.abs();
    (power.abs() > 1.0 && offset.is_finite() && scale < 0.05 * width).then_some((edge, scale))
}

/// Power-law PDF (`RooPower`): $g(x; \alpha) = x^\alpha$ ($x > 0$).
///
/// Closed-form integral is $C^\infty$-smooth through $\alpha = -1$.
#[derive(Debug, Clone, PartialEq)]
pub struct PowerLaw {
    pub obs_idx: usize,
    pub alpha: ParamRef,
}

impl ShapePdf<1> for PowerLaw {
    fn density(&self, x: f64, [alpha]: [f64; 1], want_grad: bool) -> WithPartials<1> {
        if x <= 0.0 {
            return (0.0, [0.0]);
        }
        let ln_x = x.ln();
        let val = (alpha * ln_x).exp();
        with_partials(val, want_grad, || [val * ln_x])
    }

    fn area(
        &self,
        lo: f64,
        hi: f64,
        [alpha]: [f64; 1],
        _want_grad: bool,
    ) -> Result<WithPartials<1>, String> {
        if lo <= 0.0 {
            return Err(format!("PowerLaw requires domain lo > 0, got [{lo}, {hi}]"));
        }
        check_finite("PowerLaw alpha", alpha)?;
        let (z, dalpha) = exp_integral_and_deriv(alpha + 1.0, lo.ln(), hi.ln());
        Ok((z, [dalpha]))
    }

    fn features_for(&self, [alpha]: [f64; 1], range: Option<(f64, f64)>) -> Vec<(f64, f64)> {
        steep_power(alpha, 0.0, range).into_iter().collect()
    }

    fn draws(&self, lo: f64, hi: f64, [alpha]: [f64; 1], n: usize, rng: &mut Rng) -> Draws {
        if lo <= 0.0 {
            return Err(format!(
                "PowerLaw sampling requires lo > 0, got [{lo}, {hi}]"
            ));
        }
        check_finite("PowerLaw alpha", alpha)?;
        let mut out = sample_exponential_1d(alpha + 1.0, lo.ln(), hi.ln(), n, rng);
        for v in &mut out {
            *v = v.exp().clamp(lo, hi);
        }
        Ok(Some(out))
    }
}

/// Shifted power-law PDF matching CMS Combine's `RooPowerLawPdf(x; exponent, offset)`:
/// $$g(x; p, x_0) = (x - x_0)^p, \qquad x > x_0.$$
///
/// Covers unshifted `x^p` (`offset = 0`), Z-mass shifted `(x - 91.2)^p` (`offset = 91.2`),
/// and floating shift `(x - m)^p` with exact closed-form integral that is $C^\infty$-smooth
/// through $p = -1$ and exact analytic gradients with respect to both `exponent` and `offset`.
#[derive(Debug, Clone, PartialEq)]
pub struct PowerLawPdf {
    pub obs_idx: usize,
    pub exponent: ParamRef,
    pub offset: ParamRef,
}

impl PowerLawPdf {
    pub fn new(obs_idx: usize, exponent: ParamRef, offset: ParamRef) -> Self {
        Self {
            obs_idx,
            exponent,
            offset,
        }
    }

    fn check([p, x0]: [f64; 2]) -> Result<(), String> {
        if !p.is_finite() || !x0.is_finite() {
            return Err(format!(
                "PowerLawPdf non-finite parameters exponent={p}, offset={x0}"
            ));
        }
        Ok(())
    }
}

impl ShapePdf<2> for PowerLawPdf {
    fn density(&self, x: f64, [p, x0]: [f64; 2], want_grad: bool) -> WithPartials<2> {
        let u = x - x0;
        if u <= 0.0 {
            return (0.0, [0.0; 2]);
        }
        let ln_u = u.ln();
        let val = (p * ln_u).exp();
        with_partials(val, want_grad, || [val * ln_u, -val * p / u])
    }

    fn area(
        &self,
        lo: f64,
        hi: f64,
        [p, x0]: [f64; 2],
        want_grad: bool,
    ) -> Result<WithPartials<2>, String> {
        Self::check([p, x0])?;
        let u_lo = lo - x0;
        let u_hi = hi - x0;
        if u_lo <= 0.0 || u_hi <= 0.0 {
            return Err(format!(
                "PowerLawPdf requires domain [{lo}, {hi}] strictly above offset {x0}"
            ));
        }
        let ln_lo = u_lo.ln();
        let ln_hi = u_hi.ln();
        let (z, dp) = exp_integral_and_deriv(p + 1.0, ln_lo, ln_hi);
        if !z.is_finite() {
            return Err(format!(
                "PowerLawPdf integral overflowed for exponent={p}, offset={x0} on [{lo}, {hi}]"
            ));
        }
        // By Leibniz rule on int_{lo-x0}^{hi-x0} u^p du: dZ/dx0 = u_lo^p - u_hi^p.
        let dx0 = if want_grad {
            (p * ln_lo).exp() - (p * ln_hi).exp()
        } else {
            0.0
        };
        Ok((z, [dp, dx0]))
    }

    fn features_for(&self, [p, x0]: [f64; 2], range: Option<(f64, f64)>) -> Vec<(f64, f64)> {
        steep_power(p, x0, range).into_iter().collect()
    }

    fn draws(&self, lo: f64, hi: f64, [p, x0]: [f64; 2], n: usize, rng: &mut Rng) -> Draws {
        Self::check([p, x0])?;
        let u_lo = lo - x0;
        let u_hi = hi - x0;
        if u_lo <= 0.0 || u_hi <= 0.0 {
            return Err(format!(
                "PowerLawPdf sampling requires [{lo}, {hi}] > offset {x0}"
            ));
        }
        let mut out = sample_exponential_1d(p + 1.0, u_lo.ln(), u_hi.ln(), n, rng);
        for v in &mut out {
            *v = (x0 + v.exp()).clamp(lo, hi);
        }
        Ok(Some(out))
    }
}

// ============================================================================
// BifurGauss (RooBifurGauss)
// ============================================================================

/// Asymmetric bifurcated Gaussian PDF (`RooBifurGauss`):
/// $$g(x; \mu, \sigma_L, \sigma_R) = \begin{cases}
///   \exp\!\bigl(-\tfrac{1}{2}((x - \mu)/\sigma_L)^2\bigr), & x < \mu, \\
///   \exp\!\bigl(-\tfrac{1}{2}((x - \mu)/\sigma_R)^2\bigr), & x \ge \mu.
/// \end{cases}$$
#[derive(Debug, Clone, PartialEq)]
pub struct BifurGauss {
    pub obs_idx: usize,
    pub mean: ParamRef,
    pub sigma_l: ParamRef,
    pub sigma_r: ParamRef,
}

impl BifurGauss {
    /// Integrals of the left and the right half over `[lo, hi]`, with their derivatives in
    /// `(mean, sigma)`.
    fn half_areas(
        lo: f64,
        hi: f64,
        [mu, sigma_l, sigma_r]: [f64; 3],
        want_grad: bool,
    ) -> [WithPartials<2>; 2] {
        let none = (0.0, [0.0; 2]);
        let left = if lo < mu {
            gauss_area(lo, hi.min(mu), mu, sigma_l, want_grad)
        } else {
            none
        };
        let right = if hi > mu {
            gauss_area(lo.max(mu), hi, mu, sigma_r, want_grad)
        } else {
            none
        };
        [left, right]
    }
}

impl ShapePdf<3> for BifurGauss {
    fn density(&self, x: f64, [mu, sl, sr]: [f64; 3], want_grad: bool) -> WithPartials<3> {
        if sl <= 0.0 || sr <= 0.0 {
            return (0.0, [0.0; 3]);
        }
        let inv_s = 1.0 / if x < mu { sl } else { sr };
        let (val, [dmu, dsigma]) = gauss_core((x - mu) * inv_s, inv_s, want_grad);
        let (dsl, dsr) = if x < mu { (dsigma, 0.0) } else { (0.0, dsigma) };
        (val, [dmu, dsl, dsr])
    }

    fn area(
        &self,
        lo: f64,
        hi: f64,
        p: [f64; 3],
        want_grad: bool,
    ) -> Result<WithPartials<3>, String> {
        let [mu, sl, sr] = p;
        check_positive_pair("BifurGauss sigma_l/sigma_r", sl, sr)?;
        check_finite("BifurGauss mean", mu)?;
        let [(left, [_, dsl]), (right, [_, dsr])] = Self::half_areas(lo, hi, p, want_grad);
        if !want_grad {
            return Ok((left + right, [0.0; 3]));
        }
        let density = |x: f64| {
            let t = (x - mu) / if x < mu { sl } else { sr };
            (-0.5 * t * t).exp()
        };
        // Leibniz boundary terms at x = mu cancel identically since g_L(mu) = g_R(mu) = 1.
        Ok((left + right, [density(lo) - density(hi), dsl, dsr]))
    }

    fn hints_for(&self, [mu, sl, sr]: [f64; 3]) -> Vec<f64> {
        let (sl, sr) = (sl.abs(), sr.abs());
        vec![mu - 3.0 * sl, mu - sl, mu, mu + sr, mu + 3.0 * sr]
    }

    fn features_for(&self, [mu, sl, sr]: [f64; 3], _: Option<(f64, f64)>) -> Vec<(f64, f64)> {
        vec![(mu, sl.abs().min(sr.abs()))]
    }

    fn breakpoints_for(&self, [mu, ..]: [f64; 3], _: Option<(f64, f64)>) -> Vec<f64> {
        vec![mu]
    }

    fn draws(&self, lo: f64, hi: f64, p: [f64; 3], n: usize, rng: &mut Rng) -> Draws {
        let [mu, sl, sr] = p;
        if !mu.is_finite() || !sl.is_finite() || sl <= 0.0 || !sr.is_finite() || sr <= 0.0 {
            return Err(format!(
                "invalid BifurGauss parameters mu={mu}, sigma_l={sl}, sigma_r={sr}"
            ));
        }
        let [(left, _), (right, _)] = Self::half_areas(lo, hi, p, false);
        let total = left + right;
        if !(total > 0.0 && total.is_finite()) {
            return Err(format!(
                "BifurGauss has zero probability mass on [{lo}, {hi}]"
            ));
        }
        let halves = [(lo, hi.min(mu), sl), (lo.max(mu), hi, sr)];
        sample_two_components(left / total, n, rng, |side, count, rng| {
            let (a, b, sigma) = halves[side];
            sample_gaussian(a, b, mu, sigma, count, rng)
        })
        .map(Some)
    }
}

// ============================================================================
// Gamma (RooGamma)
// ============================================================================

/// Shifted Gamma PDF (`RooGamma`, matching `TMath::GammaDist(x, gamma, mu, beta)`):
/// $$g(x; \gamma, \beta, \mu) = \frac{(x - \mu)^{\gamma - 1} \exp\!\bigl(-(x - \mu)/\beta\bigr)}{\beta^{\gamma}\,\Gamma(\gamma)},
///   \qquad x > \mu,\; \gamma > 0,\; \beta > 0.$$
#[derive(Debug, Clone, PartialEq)]
pub struct Gamma {
    pub obs_idx: usize,
    /// Shape parameter $\gamma > 0$.
    pub gamma: ParamRef,
    /// Scale parameter $\beta > 0$.
    pub beta: ParamRef,
    /// Location / shift parameter $\mu$.
    pub mu: ParamRef,
}

impl Gamma {
    /// Derivative in `gamma` of the integral over `u = (x - mu) / beta` in `[ua, ub]`.
    fn area_shape_derivative(gamma: f64, ua: f64, ub: f64) -> Result<f64, String> {
        let ub = ub.min(gamma + 40.0 * gamma.sqrt().max(1.0) + 60.0);
        if ub <= ua {
            return Ok(0.0);
        }
        // Use power substitution u = t^p near 0 when gamma < 1.5 so integrand is smooth.
        let p = if ua < 1e-3 && gamma < 1.5 {
            (2.0 / gamma).max(1.0)
        } else {
            1.0
        };
        let ta = ua.powf(1.0 / p);
        let tb = ub.powf(1.0 / p);
        let u_mode = (gamma - 1.0).max(0.0);
        let t_mode = u_mode.powf(1.0 / p);
        let t_scale = (gamma.sqrt().max(0.25) / (p * u_mode.max(1e-2).powf(1.0 - 1.0 / p)))
            .max(1e-6 * (tb - ta));
        let peak = [(t_mode, t_scale)];
        let edges = graded_mesh_edges_params(ta, tb, 16, &peak, &[], 0.5, 10.0, 1.5);
        let psi_g = digamma(gamma);
        let lg_g = ln_gamma(gamma);
        let (integral, _) = adaptive_integrate_vec(ta, tb, 0, GRADED_QUAD, &edges, |t, _| {
            if t <= 0.0 {
                return 0.0;
            }
            let u = if p == 1.0 { t } else { t.powf(p) };
            let ln_u = p * t.ln();
            let jac = if p == 1.0 { 1.0 } else { p * t.powf(p - 1.0) };
            let log_pdf = (gamma - 1.0) * ln_u - u - lg_g;
            if log_pdf < -740.0 {
                0.0
            } else {
                log_pdf.exp() * (ln_u - psi_g) * jac
            }
        })?;
        Ok(integral)
    }
}

impl ShapePdf<3> for Gamma {
    const REVERSE_AREA_CHAIN: bool = true;

    fn density(&self, x: f64, [gamma, beta, mu]: [f64; 3], want_grad: bool) -> WithPartials<3> {
        if gamma <= 0.0 || beta <= 0.0 {
            return (0.0, [0.0; 3]);
        }
        let y = x - mu;
        if y == 0.0 && gamma == 1.0 {
            let val = 1.0 / beta;
            return (val, [0.0, -val / beta, 0.0]);
        }
        if y <= 0.0 {
            return (0.0, [0.0; 3]);
        }
        let u = y / beta;
        let ln_u = u.ln();
        let val = ((gamma - 1.0) * ln_u - u - ln_gamma(gamma)).exp() / beta;
        if !val.is_finite() {
            return (0.0, [0.0; 3]);
        }
        with_partials(val, want_grad, || {
            [
                val * (ln_u - digamma(gamma)),
                val * (u - gamma) / beta,
                val * (1.0 / beta - (gamma - 1.0) / y),
            ]
        })
    }

    fn area(
        &self,
        lo: f64,
        hi: f64,
        [gamma, beta, mu]: [f64; 3],
        want_grad: bool,
    ) -> Result<WithPartials<3>, String> {
        check_positive("Gamma shape gamma", gamma)?;
        check_positive("Gamma scale beta", beta)?;
        check_finite("Gamma shift mu", mu)?;

        let a = lo.max(mu);
        if hi <= a {
            return Ok((0.0, [0.0; 3]));
        }
        let ua = ((a - mu) / beta).max(0.0);
        let ub = (hi - mu) / beta;
        let z = if ub <= 0.0 {
            0.0
        } else if ua <= 0.0 {
            gamma_lr(gamma, ub).max(0.0)
        } else if ua > gamma {
            (gamma_ur(gamma, ua) - gamma_ur(gamma, ub)).max(0.0)
        } else {
            (gamma_lr(gamma, ub) - gamma_lr(gamma, ua)).max(0.0)
        };
        if !want_grad {
            return Ok((z, [0.0; 3]));
        }

        let density = |x: f64| self.density(x, [gamma, beta, mu], false).0;
        let ga = if lo > mu { density(a) } else { 0.0 };
        let gb = density(hi);
        let d_beta = (a - mu) * ga / beta - (hi - mu) * gb / beta;
        let d_gamma = if matches!(self.gamma, ParamRef::Const(_) | ParamRef::Obs(_)) {
            0.0
        } else {
            Self::area_shape_derivative(gamma, ua, ub)?
        };
        Ok((z, [d_gamma, d_beta, ga - gb]))
    }

    fn hints_for(&self, [gamma, beta, mu]: [f64; 3]) -> Vec<f64> {
        let beta = beta.abs();
        let mode = mu + (gamma - 1.0).max(0.0) * beta;
        let sd = beta * gamma.max(1e-6).sqrt();
        vec![mu, mode, mode + sd, mode + 3.0 * sd]
    }

    fn features_for(&self, [gamma, beta, mu]: [f64; 3], _: Option<(f64, f64)>) -> Vec<(f64, f64)> {
        let beta = beta.abs();
        vec![(mu + (gamma - 1.0).max(0.0) * beta, beta * gamma.sqrt())]
    }

    fn breakpoints_for(&self, [_, _, mu]: [f64; 3], _: Option<(f64, f64)>) -> Vec<f64> {
        vec![mu]
    }
}

// ============================================================================
// Poisson (RooPoisson / SimplePoissonConstraint)
// ============================================================================

/// Poisson PDF (`RooPoisson`):
/// $$g(x; \mu) = \frac{\mu^k e^{-\mu}}{\Gamma(k + 1)}, \qquad k = \begin{cases}
///   x & \text{if } \text{no\_rounding}, \\
///   \lfloor x \rfloor & \text{otherwise.}
/// \end{cases}$$
#[derive(Debug, Clone, PartialEq)]
pub struct Poisson {
    pub obs_idx: usize,
    pub mean: ParamRef,
    pub no_rounding: bool,
    pub protect_negative: bool,
}

#[inline]
fn poisson_pmf_and_dmu(k: f64, mu: f64) -> (f64, f64) {
    if !k.is_finite() || !mu.is_finite() || k < 0.0 || mu < 0.0 {
        return (0.0, 0.0);
    }
    if mu == 0.0 {
        return if k == 0.0 {
            (1.0, -1.0)
        } else if (k - 1.0).abs() == 0.0 {
            (0.0, 1.0)
        } else {
            (0.0, 0.0)
        };
    }
    let log_p = k * mu.ln() - mu - ln_gamma(k + 1.0);
    if log_p < -740.0 {
        return (0.0, 0.0);
    }
    let val = log_p.exp();
    (val, val * (k / mu - 1.0))
}

impl Poisson {
    /// The integers in `[a, b]` as `(first, last)`.
    fn counts_within(a: f64, b: f64) -> Option<(f64, f64)> {
        let (first, last) = (a.ceil(), b.floor());
        (last >= first).then_some((first, last))
    }
}

impl ShapePdf<1> for Poisson {
    fn density(&self, x: f64, [mu]: [f64; 1], _want_grad: bool) -> WithPartials<1> {
        if mu < 0.0 && self.protect_negative {
            // Matches RooFit `RooPoisson::evaluate()`: return 1e-3 under protectNegative.
            return (1e-3, [0.0]);
        }
        let k = if self.no_rounding { x } else { x.floor() };
        let (val, dmu) = poisson_pmf_and_dmu(k, mu);
        (val, [if dmu.is_finite() { dmu } else { 0.0 }])
    }

    fn area(
        &self,
        lo: f64,
        hi: f64,
        [mu]: [f64; 1],
        want_grad: bool,
    ) -> Result<WithPartials<1>, String> {
        if !mu.is_finite() || (mu < 0.0 && !self.protect_negative) {
            return Err(format!("Poisson mean must be finite >= 0, got {mu}"));
        }
        let zero = (0.0, [0.0]);
        let a = lo.max(0.0);
        let b = hi;
        if b < a {
            return Ok(zero);
        }

        if !self.no_rounding {
            // Exact discrete sum over integers k in ceil(lo.max(0))..=floor(hi),
            // matching RooFit `RooPoisson::analyticalIntegral` (including the upper endpoint k = floor(hi)).
            let Some((k_lo, k_hi)) = Self::counts_within(a, b) else {
                return Ok(zero);
            };
            if mu < 0.0 {
                return Ok(((k_hi - k_lo + 1.0) * 1e-3, [0.0]));
            }
            let z = if mu == 0.0 {
                if k_lo == 0.0 {
                    1.0
                } else {
                    0.0
                }
            } else if k_lo == 0.0 {
                gamma_ur(k_hi + 1.0, mu)
            } else if k_lo > mu {
                (gamma_lr(k_lo, mu) - gamma_lr(k_hi + 1.0, mu)).max(0.0)
            } else {
                (gamma_ur(k_hi + 1.0, mu) - gamma_ur(k_lo, mu)).max(0.0)
            };
            // Exact telescoping derivative: d/dmu sum_{k=k_lo}^{k_hi} P(k; mu) = P(k_lo - 1; mu) - P(k_hi; mu).
            let dmu = poisson_pmf_and_dmu(k_lo - 1.0, mu).0 - poisson_pmf_and_dmu(k_hi, mu).0;
            return Ok((z, [if dmu.is_finite() { dmu } else { 0.0 }]));
        }

        if mu < 0.0 {
            return Ok(((b - a).max(0.0) * 1e-3, [0.0]));
        }
        // Continuous (no_rounding = true) integral via graded adaptive Gauss-Kronrod quadrature.
        let scale = mu.sqrt().max(1.0);
        let b = b.min(mu + 40.0 * scale + 60.0);
        if mu == 0.0 || b <= a {
            return Ok(zero);
        }
        let edges = graded_mesh_edges_params(a, b, 16, &[(mu, scale)], &[], 0.5, 10.0, 1.5);
        let n_extra = usize::from(want_grad);
        let (z, extra) = adaptive_integrate_vec(a, b, n_extra, GRADED_QUAD, &edges, |x, out| {
            let (value, dmu) = poisson_pmf_and_dmu(x, mu);
            if want_grad {
                out[0] = dmu;
            }
            value
        })?;
        Ok((z, [extra.first().copied().unwrap_or(0.0)]))
    }

    fn hints_for(&self, [mu]: [f64; 1]) -> Vec<f64> {
        let mu = mu.max(0.0);
        let s = mu.sqrt().max(1.0);
        vec![
            (mu - 3.0 * s).max(0.0),
            (mu - s).max(0.0),
            mu,
            mu + s,
            mu + 3.0 * s,
        ]
    }

    fn features_for(&self, [mu]: [f64; 1], _: Option<(f64, f64)>) -> Vec<(f64, f64)> {
        if mu < 0.0 {
            return Vec::new();
        }
        vec![(mu, mu.sqrt().max(1.0))]
    }

    fn breakpoints_for(&self, _: [f64; 1], range: Option<(f64, f64)>) -> Vec<f64> {
        let Some((lo, hi)) = range.filter(|_| !self.no_rounding) else {
            return Vec::new();
        };
        let first = lo.max(0.0).ceil() as i64;
        let last = hi.floor() as i64;
        if last.saturating_sub(first) > 256 {
            return Vec::new();
        }
        (first..=last).map(|k| k as f64).collect()
    }
}

// ============================================================================
// Lognormal (RooLognormal)
// ============================================================================

/// Cancellation-free $\operatorname{erf}(b) - \operatorname{erf}(a)$ supporting infinite endpoints.
#[inline]
fn erf_diff_ext(a: f64, b: f64) -> f64 {
    if a == b {
        0.0
    } else if a.is_finite() && b.is_finite() {
        erf_diff(a, b)
    } else if a == f64::NEG_INFINITY {
        // erf(b) - (-1) = erfc(-b)
        erfc(-b)
    } else if b == f64::INFINITY {
        // 1 - erf(a) = erfc(a)
        erfc(a)
    } else if a == f64::INFINITY {
        -erfc(b)
    } else {
        // -1 - erf(a) = -erfc(-a)
        -erfc(-a)
    }
}

/// Log-normal PDF matching ROOT's `RooLognormal`:
/// - Default RooFit parameterization (`use_standard_parametrization == false`):
///   $$g(x; m_0, k) = \frac{1}{\sqrt{2\pi}\,|\ln k|\,x} \exp\!\left(-\frac{(\ln(x / m_0))^2}{2 (\ln k)^2}\right), \quad x > 0,\; m_0 > 0,\; k > 0,\; k \ne 1.$$
/// - Standard parameterization (`use_standard_parametrization == true`, ROOT 6.26+):
///   `m0` is $\mu = \mathbb{E}[\ln x]$ and `k` is $\sigma = \mathrm{SD}[\ln x] > 0$.
///
/// Closed-form normalization integral via `erf` and exact analytic gradients.
#[derive(Debug, Clone, PartialEq)]
pub struct Lognormal {
    pub obs_idx: usize,
    pub m0: ParamRef,
    pub k: ParamRef,
    pub use_standard_parametrization: bool,
}

impl Lognormal {
    pub fn new(obs_idx: usize, m0: ParamRef, k: ParamRef) -> Self {
        Self {
            obs_idx,
            m0,
            k,
            use_standard_parametrization: false,
        }
    }

    pub fn with_standard_parametrization(mut self, standard: bool) -> Self {
        self.use_standard_parametrization = standard;
        self
    }

    /// `(mu, sigma, dmu/dm0, dsigma/dk)` of the normal distribution of `ln x`.
    #[inline]
    fn resolve_mu_sigma(&self, [m0, k]: [f64; 2]) -> Result<(f64, f64, f64, f64), String> {
        if !m0.is_finite() || !k.is_finite() {
            return Err(format!("Lognormal non-finite parameters m0={m0}, k={k}"));
        }
        if self.use_standard_parametrization {
            check_positive("Lognormal standard sigma k", k)?;
            return Ok((m0, k, 1.0, 1.0));
        }
        check_positive("Lognormal median m0", m0)?;
        check_positive("Lognormal shape k", k)?;
        let ln_k = k.ln();
        if ln_k == 0.0 {
            return Err(format!("Lognormal shape k must not equal 1.0, got {k}"));
        }
        Ok((m0.ln(), ln_k.abs(), 1.0 / m0, sign(ln_k) / k))
    }
}

impl ShapePdf<2> for Lognormal {
    fn density(&self, x: f64, p: [f64; 2], want_grad: bool) -> WithPartials<2> {
        if x <= 0.0 {
            return (0.0, [0.0; 2]);
        }
        let Ok((mu, sigma, dmu_dm0, dsig_dk)) = self.resolve_mu_sigma(p) else {
            return (0.0, [0.0; 2]);
        };
        let inv_s = 1.0 / sigma;
        let z = (x.ln() - mu) * inv_s;
        let val = (-0.5 * z * z).exp() / (SQRT_2PI * sigma * x);
        with_partials(val, want_grad, || {
            let d_mu = val * z * inv_s;
            let d_sigma = val * (z * z - 1.0) * inv_s;
            [d_mu * dmu_dm0, d_sigma * dsig_dk]
        })
    }

    fn area(
        &self,
        lo: f64,
        hi: f64,
        p: [f64; 2],
        want_grad: bool,
    ) -> Result<WithPartials<2>, String> {
        let (mu, sigma, dmu_dm0, dsig_dk) = self.resolve_mu_sigma(p)?;
        if hi <= 0.0 {
            return Ok((0.0, [0.0; 2]));
        }
        let inv_s = 1.0 / sigma;
        let z_at = |x: f64| (x.max(0.0).ln() - mu) * inv_s;
        let (z_lo, z_hi) = (z_at(lo), z_at(hi));
        let integral = 0.5 * erf_diff_ext(z_lo * INV_SQRT_2, z_hi * INV_SQRT_2);
        if !want_grad {
            return Ok((integral, [0.0; 2]));
        }
        // phi(z) and z * phi(z) at an edge.
        let edge = |z: f64| {
            let phi = (-0.5 * z * z).exp() / SQRT_2PI;
            (phi, if z.is_finite() { z * phi } else { 0.0 })
        };
        let (phi_lo, z_phi_lo) = edge(z_lo);
        let (phi_hi, z_phi_hi) = edge(z_hi);
        let d_mu = (phi_lo - phi_hi) * inv_s;
        let d_sigma = (z_phi_lo - z_phi_hi) * inv_s;
        Ok((integral, [d_mu * dmu_dm0, d_sigma * dsig_dk]))
    }

    fn hints_for(&self, p: [f64; 2]) -> Vec<f64> {
        let Ok((mu, sigma, _, _)) = self.resolve_mu_sigma(p) else {
            return Vec::new();
        };
        let mode = (mu - sigma * sigma).exp();
        vec![
            (mu - 3.0 * sigma).exp(),
            mode,
            mu.exp(),
            (mu + sigma).exp(),
            (mu + 3.0 * sigma).exp(),
        ]
    }

    fn features_for(&self, p: [f64; 2], _: Option<(f64, f64)>) -> Vec<(f64, f64)> {
        let Ok((mu, sigma, _, _)) = self.resolve_mu_sigma(p) else {
            return Vec::new();
        };
        let mode = (mu - sigma * sigma).exp();
        vec![(mode, (mode * sigma).max(1e-9))]
    }

    fn draws(&self, lo: f64, hi: f64, p: [f64; 2], n: usize, rng: &mut Rng) -> Draws {
        if hi <= 0.0 {
            return Err(format!(
                "Lognormal sampling requires hi > 0, got [{lo}, {hi}]"
            ));
        }
        let (mu, sigma, _, _) = self.resolve_mu_sigma(p)?;
        let a = lo.max(0.0);
        let z = |x: f64| (x.ln() - mu) / sigma;
        let to_x = |z: f64| (mu + sigma * z).exp().clamp(a, hi);
        sample_truncated_std_normal(z(a), z(hi), to_x, n, rng).map(Some)
    }
}

// ============================================================================
// Novosibirsk (RooNovosibirsk)
// ============================================================================

/// $\ln 4$ and $\sqrt{\ln 4}$ matching RooFit `RooNovosibirsk` ($\xi = 2\sqrt{\ln 4}$).
const NOVO_LN4: f64 = 1.386_294_361_119_890_6;
const NOVO_SQRT_LN4: f64 = 1.177_410_022_515_474_7;

/// Compute `(r, dr_dt, s0, ds0_dt)` where
/// $\sigma_0(t) = \frac{\operatorname{asinh}(t\sqrt{\ln 4})}{\sqrt{\ln 4}}$ and $r(t) = \sigma_0(t)/t$,
/// $C^\infty$-smooth through $t = 0$.
#[inline]
fn novo_sigma0_and_ratio(t: f64) -> (f64, f64, f64, f64) {
    let s0 = (t * NOVO_SQRT_LN4).asinh() / NOVO_SQRT_LN4;
    let ds0_dt = 1.0 / (1.0 + NOVO_LN4 * t * t).sqrt();
    if t.abs() > 1e-4 {
        let r = s0 / t;
        let dr_dt = (t * ds0_dt - s0) / (t * t);
        (r, dr_dt, s0, ds0_dt)
    } else {
        let z2 = NOVO_LN4 * t * t;
        let r =
            1.0 - z2 * (1.0 / 6.0 - z2 * (3.0 / 40.0 - z2 * (5.0 / 112.0 - z2 * (35.0 / 1152.0))));
        let dr_dt = NOVO_LN4
            * t
            * (-1.0 / 3.0 + z2 * (3.0 / 10.0 - z2 * (15.0 / 56.0 - z2 * (35.0 / 144.0))));
        (r, dr_dt, s0, ds0_dt)
    }
}

/// Compute `(u, du_dd, du_dt)` for $u(d, t) = \ln(1 - t d) / \sigma_0(t)$, returning `None`
/// when $1 - t d \le 0$. Smooth through $t = 0$ where $u \to -d$, $\partial_d u \to -1$,
/// $\partial_t u \to -\frac{1}{2} d^2$.
#[inline]
fn novo_u_and_derivs(d: f64, t: f64) -> Option<(f64, f64, f64)> {
    let q = 1.0 - t * d;
    if !q.is_finite() || q <= 0.0 {
        return None;
    }
    let (r, dr_dt, s0, ds0_dt) = novo_sigma0_and_ratio(t);
    let p = t * d;
    if t.abs() > 1e-4 || p.abs() >= 0.1 {
        let u = q.ln() / s0;
        let du_dd = -1.0 / (r * q);
        let du_dt = (-d / q - u * ds0_dt) / s0;
        Some((u, du_dd, du_dt))
    } else {
        // phi = ln(1 - p) / t = -d * sum_{m=0}^7 p^m / (m + 1)
        let poly = 1.0
            + p * (0.5
                + p * (1.0 / 3.0
                    + p * (0.25 + p * (0.2 + p * (1.0 / 6.0 + p * (1.0 / 7.0 + p * 0.125))))));
        let dpoly = 0.5
            + p * (2.0 / 3.0
                + p * (0.75 + p * (0.8 + p * (5.0 / 6.0 + p * (6.0 / 7.0 + p * 0.875)))));
        let phi = -d * poly;
        let dphi_dt = -d * d * dpoly;
        let u = phi / r;
        let du_dd = -1.0 / (r * q);
        let du_dt = (dphi_dt - u * dr_dt) / r;
        Some((u, du_dd, du_dt))
    }
}

/// Novosibirsk PDF matching RooFit's `RooNovosibirsk(x; peak, width, tail)`:
/// $$g(x) = \exp\!\left(-\frac{1}{2}\left(\frac{\ln(1 - t \cdot (x - \mu)/w)}{\sigma_0(t)}\right)^2 - \frac{1}{2}\sigma_0(t)^2\right),$$
/// where $\sigma_0(t) = \operatorname{asinh}(t\sqrt{\ln 4})/\sqrt{\ln 4}$.
///
/// Smoothly ($C^\infty$) reduces to a Gaussian $\exp(-\frac{1}{2}((x-\mu)/w)^2)$ as `tail -> 0`,
/// with closed-form `erf` integral and exact analytic gradients across all `tail` values including `0`.
#[derive(Debug, Clone, PartialEq)]
pub struct Novosibirsk {
    pub obs_idx: usize,
    pub peak: ParamRef,
    pub width: ParamRef,
    pub tail: ParamRef,
}

impl Novosibirsk {
    fn check([peak, width, tail]: [f64; 3]) -> Result<(), String> {
        if !peak.is_finite() || !width.is_finite() || width <= 0.0 || !tail.is_finite() {
            return Err(format!(
                "Novosibirsk invalid parameters peak={peak}, width={width}, tail={tail}"
            ));
        }
        Ok(())
    }
}

impl ShapePdf<3> for Novosibirsk {
    fn density(&self, x: f64, [pk, w, t]: [f64; 3], want_grad: bool) -> WithPartials<3> {
        if w <= 0.0 {
            return (0.0, [0.0; 3]);
        }
        let inv_w = 1.0 / w;
        let d = (x - pk) * inv_w;
        let Some((u, du_dd, du_dt)) = novo_u_and_derivs(d, t) else {
            return (0.0, [0.0; 3]);
        };
        let (_, _, s0, ds0_dt) = novo_sigma0_and_ratio(t);
        let val = (-0.5 * (u * u + s0 * s0)).exp();
        with_partials(val, want_grad, || {
            [
                val * u * du_dd * inv_w,
                val * u * du_dd * d * inv_w,
                val * (-u * du_dt - s0 * ds0_dt),
            ]
        })
    }

    fn area(
        &self,
        lo: f64,
        hi: f64,
        p: [f64; 3],
        _want_grad: bool,
    ) -> Result<WithPartials<3>, String> {
        Self::check(p)?;
        let [pk, w, t] = p;
        let inv_w = 1.0 / w;
        let d_lo = (lo - pk) * inv_w;
        let d_hi = (hi - pk) * inv_w;
        let (r, dr_dt, s0, ds0_dt) = novo_sigma0_and_ratio(t);
        let u_lo = novo_u_and_derivs(d_lo, t);
        let u_hi = novo_u_and_derivs(d_hi, t);

        // If neither endpoint is inside support (q <= 0 at both), the entire interval is outside support
        // since q(x) = 1 - t*(x - pk)/w is monotone in x.
        if u_lo.is_none() && u_hi.is_none() {
            return Ok((0.0, [0.0; 3]));
        }

        // s = u - s0, exp(-s²/2), the density and ds/dt at an edge, with s = `beyond` outside the support.
        let edge = |u: Option<(f64, f64, f64)>, beyond: f64| {
            u.map_or((beyond, 0.0, 0.0, 0.0), |(u, _, du_dt)| {
                let s = u - s0;
                let density = (-0.5 * (u * u + s0 * s0)).exp();
                (s, (-0.5 * s * s).exp(), density, du_dt - ds0_dt)
            })
        };
        // q(lo) <= 0 with q(hi) > 0 only happens when t < 0 (s0 < 0), where u -> +inf as q -> 0+.
        let (s_lo, e_lo, g_lo, ds_lo_dt) = edge(u_lo, f64::INFINITY);
        // q(hi) <= 0 with q(lo) > 0 only happens when t > 0 (s0 > 0), where u -> -inf as q -> 0+.
        let (s_hi, e_hi, g_hi, ds_hi_dt) = edge(u_hi, f64::NEG_INFINITY);

        let e_int = SQRT_PI_OVER_2 * erf_diff_ext(s_hi * INV_SQRT_2, s_lo * INV_SQRT_2);
        let z = w * r * e_int;
        let dz_dw = z * inv_w + d_lo * g_lo - d_hi * g_hi;
        let dz_dt = w * dr_dt * e_int + w * r * (e_lo * ds_lo_dt - e_hi * ds_hi_dt);
        Ok((z, [g_lo - g_hi, dz_dw, dz_dt]))
    }

    fn hints_for(&self, [pk, w, _]: [f64; 3]) -> Vec<f64> {
        let w = w.abs();
        if !pk.is_finite() || !w.is_finite() || w <= 0.0 {
            return Vec::new();
        }
        around(pk, w, [-3.0, -1.0, 0.0, 1.0, 3.0])
    }

    fn features_for(&self, [pk, w, _]: [f64; 3], _: Option<(f64, f64)>) -> Vec<(f64, f64)> {
        vec![(pk, w.abs())]
    }

    fn breakpoints_for(&self, p: [f64; 3], _: Option<(f64, f64)>) -> Vec<f64> {
        let [pk, w, t] = p;
        if Self::check(p).is_err() || t.abs() <= 1e-12 {
            return Vec::new();
        }
        vec![pk + w / t]
    }

    fn draws(&self, lo: f64, hi: f64, p: [f64; 3], n: usize, rng: &mut Rng) -> Draws {
        Self::check(p)?;
        let [pk, w, t] = p;
        let (_, _, s0, _) = novo_sigma0_and_ratio(t);
        let u_lo = novo_u_and_derivs((lo - pk) / w, t);
        let u_hi = novo_u_and_derivs((hi - pk) / w, t);
        if u_lo.is_none() && u_hi.is_none() {
            return Err("Novosibirsk has zero support on sampling interval".into());
        }
        let s_lo = u_lo.map_or(f64::INFINITY, |(u, _, _)| u - s0);
        let s_hi = u_hi.map_or(f64::NEG_INFINITY, |(u, _, _)| u - s0);
        let to_x = |s: f64| {
            let x = if t.abs() <= 1e-8 {
                // s = u - s0 ≈ -d -> x = pk - w * s
                pk - w * s
            } else {
                pk + (w / t) * (1.0 - (s0 * (s + s0)).exp())
            };
            x.clamp(lo, hi)
        };
        sample_truncated_std_normal(s_hi, s_lo, to_x, n, rng).map(Some)
    }
}

// ============================================================================
// Johnson S_U (RooJohnson)
// ============================================================================

/// Johnson $S_U$ PDF matching RooFit's `RooJohnson(x; mu, lambda, gamma, delta, mass_threshold)`:
/// $$g(x) = \frac{\delta}{\lambda\sqrt{2\pi}\sqrt{1 + y^2}} \exp\!\left(-\frac{1}{2}\bigl(\gamma + \delta\operatorname{asinh}(y)\bigr)^2\right), \quad y = \frac{x - \mu}{\lambda},$$
/// for $x \ge \text{mass\_threshold}$ (zero below `mass_threshold`), with exact closed-form `erf`
/// normalization integral and exact analytic gradients.
#[derive(Debug, Clone, PartialEq)]
pub struct Johnson {
    pub obs_idx: usize,
    pub mu: ParamRef,
    pub lambda: ParamRef,
    pub gamma: ParamRef,
    pub delta: ParamRef,
    /// Optional lower cutoff (`_massThreshold`, defaults to `f64::NEG_INFINITY` / `-1e300`).
    pub mass_threshold: f64,
}

impl Johnson {
    pub fn new(
        obs_idx: usize,
        mu: ParamRef,
        lambda: ParamRef,
        gamma: ParamRef,
        delta: ParamRef,
    ) -> Self {
        Self {
            obs_idx,
            mu,
            lambda,
            gamma,
            delta,
            mass_threshold: f64::NEG_INFINITY,
        }
    }

    pub fn with_mass_threshold(mut self, threshold: f64) -> Self {
        self.mass_threshold = threshold;
        self
    }

    fn check([mu, lam, gam, del]: [f64; 4]) -> Result<(), String> {
        let positive = lam > 0.0 && del > 0.0;
        if positive && [mu, lam, gam, del].iter().all(|v| v.is_finite()) {
            Ok(())
        } else {
            Err(format!(
                "Johnson invalid parameters mu={mu}, lambda={lam}, gamma={gam}, delta={del}"
            ))
        }
    }
}

impl ShapePdf<4> for Johnson {
    fn density(&self, x: f64, [mu, lam, gam, del]: [f64; 4], want_grad: bool) -> WithPartials<4> {
        if x < self.mass_threshold || lam <= 0.0 || del <= 0.0 {
            return (0.0, [0.0; 4]);
        }
        let inv_lam = 1.0 / lam;
        let y = (x - mu) * inv_lam;
        let r2 = 1.0 + y * y;
        let r = r2.sqrt();
        let s = y.asinh();
        let z = gam + del * s;
        let val = (del * inv_lam / (SQRT_2PI * r)) * (-0.5 * z * z).exp();
        with_partials(val, want_grad, || {
            let dln_dy = -y / r2 - z * del / r;
            [
                val * (-inv_lam * dln_dy),
                val * (-inv_lam - y * inv_lam * dln_dy),
                -val * z,
                val * (1.0 / del - z * s),
            ]
        })
    }

    fn area(
        &self,
        lo: f64,
        hi: f64,
        p: [f64; 4],
        want_grad: bool,
    ) -> Result<WithPartials<4>, String> {
        Self::check(p)?;
        let a = lo.max(self.mass_threshold);
        if a >= hi {
            return Ok((0.0, [0.0; 4]));
        }
        let [mu, lam, gam, del] = p;
        let inv_lam = 1.0 / lam;
        let ya = (a - mu) * inv_lam;
        let yb = (hi - mu) * inv_lam;
        let za = gam + del * ya.asinh();
        let zb = gam + del * yb.asinh();
        let integral = 0.5 * erf_diff(za * INV_SQRT_2, zb * INV_SQRT_2);
        if !want_grad {
            return Ok((integral, [0.0; 4]));
        }
        // phi(z) dz/dp at an edge, where dz/dmu = -del / (lam * r),
        // dz/dlam = -del * y / (lam * r), dz/dgam = 1, dz/ddel = asinh(y).
        let edge = |y: f64, z: f64| {
            let r = (1.0 + y * y).sqrt();
            let phi = (-0.5 * z * z).exp() / SQRT_2PI;
            let d_mu = phi * (-del * inv_lam / r);
            let d_lam = phi * (-del * y * inv_lam / r);
            [d_mu, d_lam, phi, phi * y.asinh()]
        };
        let (at_a, at_b) = (edge(ya, za), edge(yb, zb));
        Ok((integral, std::array::from_fn(|k| at_b[k] - at_a[k])))
    }

    fn hints_for(&self, [mu, lam, gam, del]: [f64; 4]) -> Vec<f64> {
        let (lam, del) = (lam.abs(), del.abs());
        if !mu.is_finite() || !lam.is_finite() || lam <= 0.0 || !gam.is_finite() || del <= 0.0 {
            return Vec::new();
        }
        let x = |z: f64| mu + lam * ((z - gam) / del).sinh();
        let mut hints = vec![x(-1.0), x(0.0), x(1.0)];
        if self.mass_threshold.is_finite() {
            hints.push(self.mass_threshold);
        }
        hints
    }

    fn features_for(
        &self,
        [mu, lam, gam, del]: [f64; 4],
        _: Option<(f64, f64)>,
    ) -> Vec<(f64, f64)> {
        let (lam, del) = (lam.abs(), del.abs());
        if lam <= 0.0 || del <= 0.0 {
            return Vec::new();
        }
        vec![(mu + lam * (-gam / del).sinh(), (lam / del).max(1e-9))]
    }

    fn breakpoints_for(&self, _: [f64; 4], _: Option<(f64, f64)>) -> Vec<f64> {
        vec![self.mass_threshold]
    }

    fn draws(&self, lo: f64, hi: f64, p: [f64; 4], n: usize, rng: &mut Rng) -> Draws {
        let a = lo.max(self.mass_threshold);
        if a >= hi {
            return Err("Johnson has zero support on sampling interval".into());
        }
        Self::check(p)?;
        let [mu, lam, gam, del] = p;
        let z = |x: f64| gam + del * ((x - mu) / lam).asinh();
        let to_x = |z: f64| (mu + lam * ((z - gam) / del).sinh()).clamp(a, hi);
        sample_truncated_std_normal(z(a), z(hi), to_x, n, rng).map(Some)
    }
}

// ============================================================================
// SumTwoExpPdf (CMS Combine RooSumTwoExpPdf)
// ============================================================================

/// Overflow-free normalized 1-exponential density $p(x; a, [lo, hi]) = \frac{e^{a x}}{\int_{lo}^{hi} e^{a t}\,dt}$
/// and exact derivative $\partial p / \partial a$, $C^\infty$-smooth through $a = 0$.
#[inline]
fn norm_exp_density_and_deriv(x: f64, a: f64, lo: f64, hi: f64) -> (f64, f64) {
    let anchor = if a >= 0.0 { hi } else { lo };
    let (int_v, dint_v) = exp_integral_and_deriv(a, lo - anchor, hi - anchor);
    let t = x - anchor;
    let e = (a * t).exp();
    let p = e / int_v;
    let dp = p * (t - dint_v / int_v);
    (p, dp)
}

/// Overflow-free normalized 1-exponential sub-interval probability
/// $F([sub\_lo, sub\_hi]; a, [lo, hi]) = \frac{\int_{sub\_lo}^{sub\_hi} e^{a t}\,dt}{\int_{lo}^{hi} e^{a t}\,dt}$
/// and exact derivative $\partial F / \partial a$, $C^\infty$-smooth through $a = 0$.
#[inline]
fn norm_exp_subintegral_and_deriv(
    sub_lo: f64,
    sub_hi: f64,
    a: f64,
    lo: f64,
    hi: f64,
) -> (f64, f64) {
    if sub_hi <= sub_lo {
        return (0.0, 0.0);
    }
    let anchor = if a >= 0.0 { hi } else { lo };
    let (int_full, dint_full) = exp_integral_and_deriv(a, lo - anchor, hi - anchor);
    let (int_sub, dint_sub) = exp_integral_and_deriv(a, sub_lo - anchor, sub_hi - anchor);
    let frac = int_sub / int_full;
    let dfrac = (dint_sub - frac * dint_full) / int_full;
    (frac, dfrac)
}

/// CMS Combine `RooSumTwoExpPdf` (`HMuMuRooPdfs.cc`): self-normalized mixture of two
/// individually normalized exponentials on `[lo, hi]`:
/// `p(x; a1, a2, f) = f * a1*exp(a1*x)/(exp(a1*hi) - exp(a1*lo)) + (1 - f) * a2*exp(a2*x)/(exp(a2*hi) - exp(a2*lo))`.
/// Smooth ($C^\infty$) through $a_1 = 0$ and $a_2 = 0$, with closed-form analytic normalization
/// and exact analytic parameter gradients.
#[derive(Debug, Clone, PartialEq)]
pub struct SumTwoExpPdf {
    pub obs_idx: usize,
    pub a1: ParamRef,
    pub a2: ParamRef,
    pub f: ParamRef,
    /// Optional fixed normalization domain `[lo, hi]` (from `RooRealVar` range when compiled;
    /// falls back to the passed `domain[obs_idx]` when `None`).
    pub norm_domain: Option<(f64, f64)>,
}

impl SumTwoExpPdf {
    pub fn new(obs_idx: usize, a1: ParamRef, a2: ParamRef, f: ParamRef) -> Self {
        Self {
            obs_idx,
            a1,
            a2,
            f,
            norm_domain: None,
        }
    }

    pub fn with_norm_domain(mut self, lo: f64, hi: f64) -> Self {
        self.norm_domain = Some((lo, hi));
        self
    }

    /// `f * part(a1) + (1 - f) * part(a2)`, where `part` returns a value and its derivative.
    #[inline]
    fn mix([a1, a2, f]: [f64; 3], part: impl Fn(f64) -> (f64, f64)) -> WithPartials<3> {
        let (v1, d1) = part(a1);
        let (v2, d2) = part(a2);
        (f * v1 + (1.0 - f) * v2, [f * d1, (1.0 - f) * d2, v1 - v2])
    }

    /// Mixture of the exponentials normalized on `[lo, hi]`.
    #[inline]
    fn normalized_on(x: f64, p: [f64; 3], (lo, hi): (f64, f64)) -> WithPartials<3> {
        Self::mix(p, |a| norm_exp_density_and_deriv(x, a, lo, hi))
    }

    fn check(p: [f64; 3]) -> Result<(), String> {
        if p.iter().all(|v| v.is_finite()) {
            Ok(())
        } else {
            Err("SumTwoExpPdf has non-finite parameter".into())
        }
    }

    /// Exact normalized density on `domain[obs_idx]` and exact analytic gradient.
    pub fn eval_norm_and_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let range = domain_1d(domain, self.obs_idx)?;
        let xv = value_or_nan(x, self.obs_idx);
        let refs = [&self.a1, &self.a2, &self.f];
        let p = refs.map(|param| param.eval_at(x, params));
        if !xv.is_finite() || !p.iter().all(|v| v.is_finite()) {
            return Err("SumTwoExpPdf encountered non-finite observable or parameter".into());
        }
        let (val, partials) = Self::normalized_on(xv, p, range);
        if !grad_out.is_empty() {
            chain_partials(&refs, &partials, x, params, grad_out);
        }
        Ok(val)
    }

    /// `n` exact draws on `[lo, hi]`.
    pub fn sample_1d(
        &self,
        cond_x: &[f64],
        lo: f64,
        hi: f64,
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<f64>, String> {
        let draws = LeafPdf::sample_1d(self, cond_x, (lo, hi), params, n, rng)?;
        Ok(draws.unwrap_or_default())
    }

    /// Exact closed-form per-bin probabilities and analytic gradients over `edges`.
    pub fn bin_integrals_and_grad(
        &self,
        edges: &[f64],
        params: &[f64],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        let &[lo, .., hi] = edges else {
            return Err("SumTwoExpPdf bin_integrals_and_grad requires at least 2 edges".into());
        };
        let refs = [&self.a1, &self.a2, &self.f];
        let p = refs.map(|param| param.eval(params));
        Self::check(p)?;
        let bin = |w: &[f64]| {
            let (prob, partials) =
                Self::mix(p, |a| norm_exp_subintegral_and_deriv(w[0], w[1], a, lo, hi));
            let mut grad = vec![0.0_f64; params.len()];
            chain_partials(&refs, &partials, &[], params, &mut grad);
            (prob, grad)
        };
        Ok(edges.windows(2).map(bin).unzip())
    }
}

impl ShapePdf<3> for SumTwoExpPdf {
    fn density(&self, x: f64, p: [f64; 3], _want_grad: bool) -> WithPartials<3> {
        if let Some(range) = self.norm_domain {
            return Self::normalized_on(x, p, range);
        }
        let [a1, a2, f] = p;
        let e1 = (a1 * x).exp();
        let e2 = (a2 * x).exp();
        (
            f * e1 + (1.0 - f) * e2,
            [f * x * e1, (1.0 - f) * x * e2, e1 - e2],
        )
    }

    /// When `norm_domain` is `None` or equals `[lo, hi]`, this is `1.0` with zero derivatives
    /// (since `RooSumTwoExpPdf` is analytically self-normalized on its full domain).
    fn area(
        &self,
        lo: f64,
        hi: f64,
        p: [f64; 3],
        _want_grad: bool,
    ) -> Result<WithPartials<3>, String> {
        let (norm_lo, norm_hi) = self.norm_domain.unwrap_or((lo, hi));
        if !norm_lo.is_finite() || !norm_hi.is_finite() || norm_hi <= norm_lo {
            return Err(format!(
                "SumTwoExpPdf invalid norm_domain [{norm_lo}, {norm_hi}]"
            ));
        }
        Self::check(p)?;
        Ok(Self::mix(p, |a| {
            norm_exp_subintegral_and_deriv(lo, hi, a, norm_lo, norm_hi)
        }))
    }

    fn features_for(&self, [a1, a2, _]: [f64; 3], range: Option<(f64, f64)>) -> Vec<(f64, f64)> {
        let edges = [a1, a2].map(|a| steep_exponential(a, range));
        edges.into_iter().flatten().collect()
    }

    fn draws(&self, lo: f64, hi: f64, p: [f64; 3], n: usize, rng: &mut Rng) -> Draws {
        Self::check(p)?;
        let [a1, a2, f] = p;
        if !(0.0..=1.0).contains(&f) {
            return Err(format!(
                "SumTwoExpPdf fraction f must be in [0, 1] for direct mixture sampling, got {f}"
            ));
        }
        sample_two_components(f, n, rng, |component, count, rng| {
            Ok(sample_exponential_1d(
                [a1, a2][component],
                lo,
                hi,
                count,
                rng,
            ))
        })
        .map(Some)
    }
}

// ============================================================================
// ModZPdf (CMS Combine RooModZPdf: BWZ, BWZRedux, BWZ x Bernstein)
// ============================================================================

/// Exact binomial coefficient $\binom{n}{k}$ as `f64`.
#[inline]
fn modz_binomial(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    let mut res = 1.0_f64;
    for i in 0..k {
        res = res * ((n - i) as f64) / ((i + 1) as f64);
    }
    res
}

/// CMS Combine `RooModZPdf` ($H \to \mu\mu$ / modified Breit–Wigner continuum shape:
/// BWZ, BWZRedux, and BWZ(Redux) $\times$ Bernstein):
/// $$g(x; a, b, c, m, w, \{\beta_i\}) = \frac{\exp(a x + b x^2)}{(x^2 - m^2)^c + (w m)^c}
///   \cdot B(x; \{\beta_i\}),$$
/// with defaults $b = 0$, $c = 2$, $m = 91.2$, $w = 2.5$, and optional Bernstein multiplier
/// $B(x) = 1 + \sum_{i=0}^{d-1} \beta_i \left[(d+1)\binom{d}{i} u^{d-i}(1-u)^i - (1-u)^d\right]$
/// where $u = (x - x_{\min}) / (x_{\max} - x_{\min})$.
#[derive(Debug, Clone, PartialEq)]
pub struct ModZPdf {
    pub obs_idx: usize,
    pub a: ParamRef,
    pub b: ParamRef,
    pub c: ParamRef,
    pub m: ParamRef,
    pub w: ParamRef,
    pub bern_coeffs: Vec<ParamRef>,
    /// Optional explicit `[xmin, xmax]` for the Bernstein multiplier (falls back to `domain[obs_idx]`).
    pub xmin: Option<f64>,
    pub xmax: Option<f64>,
}

impl ModZPdf {
    /// Construct standard CMS BWZRedux (`RooModZPdf(x, a, b, c)`) with default $m_Z = 91.2$, $\Gamma_Z = 2.5$.
    pub fn bwz_redux(obs_idx: usize, a: ParamRef, b: ParamRef, c: ParamRef) -> Self {
        Self {
            obs_idx,
            a,
            b,
            c,
            m: ParamRef::Const(91.2),
            w: ParamRef::Const(2.5),
            bern_coeffs: Vec::new(),
            xmin: None,
            xmax: None,
        }
    }

    pub(crate) const NORM_ERROR: &'static str = "ModZPdf has non-positive normalization integral";

    /// The shape parameters `[a, b, c, m, w]`.
    #[inline]
    pub(crate) fn shape_refs(&self) -> [&ParamRef; 5] {
        [&self.a, &self.b, &self.c, &self.m, &self.w]
    }

    /// Bernstein range `[xmin, xmax]`, or `domain` unless both ends are set.
    pub(crate) fn bernstein_range_or(&self, domain: (f64, f64)) -> (f64, f64) {
        self.xmin.zip(self.xmax).unwrap_or(domain)
    }

    /// Value and derivatives with respect to `[a, b, c, m, w]` at scalar `xv`; the derivatives
    /// with respect to the Bernstein coefficients go to `bern_grad_out`.
    pub(crate) fn eval_core(
        xv: f64,
        shape: [f64; 5],
        bern_vals: &[f64],
        bern_range: Option<(f64, f64)>,
        want_grad: bool,
        bern_grad_out: &mut [f64],
    ) -> WithPartials<5> {
        Self::try_eval_core(xv, shape, bern_vals, bern_range, want_grad, bern_grad_out)
            .unwrap_or_else(|| {
                // Callers reuse the buffer from point to point.
                bern_grad_out.fill(0.0);
                (0.0, [0.0; 5])
            })
    }

    /// [`Self::eval_core`], or `None` outside the support and where a factor is not finite.
    #[inline]
    fn try_eval_core(
        xv: f64,
        [a, b, c, m, w]: [f64; 5],
        bern_vals: &[f64],
        bern_range: Option<(f64, f64)>,
        want_grad: bool,
        bern_grad_out: &mut [f64],
    ) -> Option<WithPartials<5>> {
        let finite = |v: f64| v.is_finite().then_some(v);
        if ![xv, a, b, c, m, w].iter().all(|v| v.is_finite()) {
            return None;
        }
        let wm = finite(w * m).filter(|&wm| wm > 0.0)?;
        let diff = xv * xv - m * m;
        let (t1, dt1_dc, dt1_dm) = if diff > 0.0 {
            let ln_d = diff.ln();
            let t = finite((c * ln_d).exp())?;
            (t, t * ln_d, -2.0 * m * c * (t / diff))
        } else if diff == 0.0 {
            if c < 0.0 {
                return None;
            }
            (if c == 0.0 { 1.0 } else { 0.0 }, 0.0, 0.0)
        } else if (c - c.round()).abs() <= 1e-12 && c.abs() <= 100.0 {
            let ci = c.round() as i32;
            let dm = if ci == 0 {
                0.0
            } else {
                -2.0 * m * (ci as f64) * diff.powi(ci - 1)
            };
            (diff.powi(ci), 0.0, dm)
        } else {
            return None;
        };

        let ln_wm = wm.ln();
        let t2 = finite((c * ln_wm).exp())?;
        let dt2_dc = t2 * ln_wm;
        let t2_over_wm = t2 / wm;
        let dt2_dm = c * w * t2_over_wm;
        let dt2_dw = c * m * t2_over_wm;

        let denom = finite(t1 + t2).filter(|&denom| denom > 0.0)?;
        let exp_arg = finite(a * xv + b * xv * xv).filter(|&arg| arg >= -745.0)?;
        let base = finite(finite(exp_arg.exp())? / denom)?;

        let bern_val = if bern_vals.is_empty() {
            1.0
        } else {
            let (lo, hi) = bern_range?;
            if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                return None;
            }
            let d = bern_vals.len();
            let u = (xv - lo) / (hi - lo);
            let one_m_u = 1.0 - u;
            let base_tail = one_m_u.powi(d as i32);
            let mut total = 1.0_f64;
            for (i, &coeff) in bern_vals.iter().enumerate() {
                let basis = ((d + 1) as f64)
                    * modz_binomial(d, i)
                    * u.powi((d - i) as i32)
                    * one_m_u.powi(i as i32)
                    - base_tail;
                total += finite(coeff)? * basis;
                if want_grad {
                    bern_grad_out[i] = base * basis;
                }
            }
            total
        };

        let g = finite(base * bern_val)?;
        if !want_grad {
            return Some((g, [0.0; 5]));
        }
        let inv_denom = 1.0 / denom;
        let dg_da = g * xv;
        let dg_db = g * xv * xv;
        let dg_dc = -g * (dt1_dc + dt2_dc) * inv_denom;
        let dg_dm = -g * (dt1_dm + dt2_dm) * inv_denom;
        let dg_dw = -g * dt2_dw * inv_denom;
        Some((g, [dg_da, dg_db, dg_dc, dg_dm, dg_dw]))
    }

    pub(crate) fn eval_at_range(
        &self,
        x: &[f64],
        params: &[f64],
        bern_range: Option<(f64, f64)>,
        grad_out: &mut [f64],
    ) -> f64 {
        let xv = value_or_nan(x, self.obs_idx);
        let shape = self.shape_refs().map(|r| r.eval_at(x, params));
        let nb = self.bern_coeffs.len();
        let want_grad = !grad_out.is_empty();
        with_small_buf::<16, _>(nb, |bern_vals| {
            for (val, r) in bern_vals.iter_mut().zip(&self.bern_coeffs) {
                *val = r.eval_at(x, params);
            }
            with_small_buf::<16, _>(nb, |d_bern| {
                let (val, d_shape) =
                    Self::eval_core(xv, shape, bern_vals, bern_range, want_grad, d_bern);
                if want_grad {
                    self.accum_shape_and_bern(x, params, &d_shape, d_bern, grad_out);
                }
                val
            })
        })
    }

    /// Chain the derivatives of [`Self::eval_core`] into the global parameters.
    fn accum_shape_and_bern(
        &self,
        x: &[f64],
        params: &[f64],
        d_shape: &[f64],
        d_bern: &[f64],
        grad_out: &mut [f64],
    ) {
        chain_partials(&self.shape_refs(), d_shape, x, params, grad_out);
        for (r, &d) in self.bern_coeffs.iter().zip(d_bern) {
            r.accum_grad_at(x, params, d, grad_out);
        }
    }

    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        self.eval_at_range(x, params, self.xmin.zip(self.xmax), grad_out)
    }

    /// Feature hints `(centre, scale)` on `[lo, hi]` capturing the Z resonance and/or steep
    /// lower-edge Breit–Wigner falloff.
    fn features_on(&self, cond_x: &[f64], lo: f64, hi: f64, params: &[f64]) -> Vec<(f64, f64)> {
        let [a, b, c, m, w] = self.shape_refs().map(|r| r.eval_at(cond_x, params));
        let w = w.abs();
        let range = hi - lo;
        let mut feats = Vec::new();
        if m.is_finite() && w.is_finite() && w > 0.0 {
            if m >= lo - 6.0 * w && m <= hi + 6.0 * w {
                feats.push((m, w.max(1e-4 * range)));
            } else if lo > m && c.is_finite() {
                let s_lo = (lo * lo - m * m) / (2.0 * lo * c.abs().max(1.0));
                if s_lo.is_finite() && s_lo > 0.0 && s_lo < 0.25 * range {
                    feats.push((lo, s_lo));
                }
            }
        }
        if a.is_finite() && b.is_finite() {
            for edge in [lo, hi] {
                let slope = a + 2.0 * b * edge;
                let scale = 1.0 / slope.abs();
                if slope != 0.0 && scale < 0.05 * range {
                    feats.push((edge, scale));
                }
            }
        }
        feats
    }

    /// Adaptive graded Gauss–Kronrod normalization integral and exact analytic gradient.
    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let shape = self.shape_refs().map(|r| r.eval_at(cond_x, params));
        if !shape.iter().all(|v| v.is_finite()) {
            return Err("ModZPdf has non-finite shape parameter".into());
        }
        let [_, _, _, m, w] = shape;
        if w * m <= 0.0 {
            return Err(format!("ModZPdf requires w*m > 0, got m={m}, w={w}"));
        }
        let bern_values = self.bern_coeffs.iter().map(|r| r.eval_at(cond_x, params));
        let bern_vals: Vec<f64> = bern_values.collect();
        if bern_vals.iter().any(|v| !v.is_finite()) {
            return Err("ModZPdf has non-finite Bernstein coefficient".into());
        }
        let bern_range = Some(self.bernstein_range_or((lo, hi)));

        let feats = self.features_on(cond_x, lo, hi, params);
        let edges = graded_mesh_edges_params(lo, hi, 16, &feats, &[], 0.5, 10.0, 1.5);
        let want_grad = !grad_out.is_empty();
        let n_extra = if want_grad { 5 + bern_vals.len() } else { 0 };
        let cfg = QuadConfig::relative(1e-13, 16);
        let mut d_bern = vec![0.0_f64; bern_vals.len()];
        let (z, ext) = adaptive_integrate_vec(lo, hi, n_extra, cfg, &edges, |xv, out| {
            let (val, d_shape) =
                Self::eval_core(xv, shape, &bern_vals, bern_range, want_grad, &mut d_bern);
            if want_grad {
                out[..5].copy_from_slice(&d_shape);
                out[5..].copy_from_slice(&d_bern);
            }
            val
        })?;
        if want_grad {
            self.accum_shape_and_bern(cond_x, params, &ext[..5], &ext[5..], grad_out);
        }
        Ok(z)
    }

    pub fn eval_norm_and_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let bern_range = Some(self.bernstein_range_or(domain_1d(domain, self.obs_idx)?));
        normalized_value_and_grad(
            grad_out,
            Self::NORM_ERROR,
            |g| Ok(self.eval_at_range(x, params, bern_range, g)),
            |g| self.integral_and_grad_at(x, domain, params, g),
        )
    }

    pub fn has_constant_norm(&self) -> bool {
        let range_known = self.bern_coeffs.is_empty() || self.xmin.zip(self.xmax).is_some();
        range_known && !self.params_use_obs()
    }
}

impl LeafPdf for ModZPdf {
    fn obs_idx(&self) -> usize {
        self.obs_idx
    }

    fn hints(&self, cond_x: &[f64], params: &[f64]) -> Vec<f64> {
        let m = self.m.eval_at(cond_x, params);
        let w = self.w.eval_at(cond_x, params).abs();
        around(m, w, [-4.0, -1.0, 0.0, 1.0, 4.0])
    }

    fn features(&self, cond_x: &[f64], domain: &[(f64, f64)], params: &[f64]) -> Vec<(f64, f64)> {
        if let Ok((lo, hi)) = domain_1d(domain, self.obs_idx) {
            return self.features_on(cond_x, lo, hi, params);
        }
        let m = self.m.eval_at(cond_x, params);
        let w = self.w.eval_at(cond_x, params).abs();
        if m.is_finite() && w.is_finite() && w > 0.0 {
            vec![(m, w)]
        } else {
            Vec::new()
        }
    }
}
