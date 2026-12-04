//! Core 1D analytic PDFs matching CMS Combine / RooFit conventions, with exact analytic (or
//! high-accuracy adaptive Gauss–Kronrod) normalization integrals and exact parameter gradients.

use std::f64::consts::PI;

use statrs::function::gamma::{digamma, gamma_lr, gamma_ur, ln_gamma};

use super::special::{
    adaptive_integrate_vec, erf_diff, erf_inv, exp_integral_and_deriv, faddeeva_and_deriv,
    gauss_legendre_32, graded_mesh_edges_params, landau_pdf_and_deriv, landau_pdf_deriv_cdf,
    QuadConfig, INV_SQRT_2, SQRT_2PI, SQRT_PI, SQRT_PI_OVER_2,
};
use super::ParamRef;
use crate::fit::Rng;

/// Helper to read `domain[obs_idx]` and validate `lo < hi` with finite bounds.
#[inline]
pub(crate) fn domain_1d(domain: &[(f64, f64)], obs_idx: usize) -> Result<(f64, f64), String> {
    let &(lo, hi) = domain.get(obs_idx).ok_or_else(|| {
        format!(
            "observable index {obs_idx} out of bounds for domain of length {}",
            domain.len()
        )
    })?;
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return Err(format!("invalid 1D domain [{lo}, {hi}] for obs {obs_idx}"));
    }
    Ok((lo, hi))
}

/// Evaluate `x[obs_idx]` safely (returns NaN if out of bounds).
#[inline]
fn obs_val(x: &[f64], obs_idx: usize) -> f64 {
    x.get(obs_idx).copied().unwrap_or(f64::NAN)
}

// ============================================================================
// 1. Gaussian (RooGaussian)
// ============================================================================

/// Gaussian PDF (`RooGaussian`): $g(x; \mu, \sigma) = \exp\bigl(-\frac{1}{2}((x-\mu)/\sigma)^2\bigr)$.
#[derive(Debug, Clone, PartialEq)]
pub struct Gaussian {
    pub obs_idx: usize,
    pub mean: ParamRef,
    pub sigma: ParamRef,
}

impl Gaussian {
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        let mu = self.mean.eval_at(x, params);
        let sigma = self.sigma.eval_at(x, params);
        if sigma <= 0.0 || !sigma.is_finite() || !mu.is_finite() || !xv.is_finite() {
            return 0.0;
        }
        let inv_s = 1.0 / sigma;
        let t = (xv - mu) * inv_s;
        let val = (-0.5 * t * t).exp();
        if !grad_out.is_empty() && val > 0.0 {
            let dmu = val * t * inv_s;
            let dsigma = val * t * t * inv_s;
            self.mean.accum_grad_at(x, params, dmu, grad_out);
            self.sigma.accum_grad_at(x, params, dsigma, grad_out);
        }
        val
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let mu = self.mean.eval_at(cond_x, params);
        let sigma = self.sigma.eval_at(cond_x, params);
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(format!("Gaussian sigma must be > 0, got {sigma}"));
        }
        if !mu.is_finite() {
            return Err(format!("Gaussian mean is non-finite: {mu}"));
        }
        let inv_s = 1.0 / sigma;
        let ta = (lo - mu) * inv_s;
        let tb = (hi - mu) * inv_s;
        let z = sigma * SQRT_PI_OVER_2 * erf_diff(ta * INV_SQRT_2, tb * INV_SQRT_2);
        if !grad_out.is_empty() {
            let ga = (-0.5 * ta * ta).exp();
            let gb = (-0.5 * tb * tb).exp();
            let dmu = ga - gb;
            let dsigma = z * inv_s + ta * ga - tb * gb;
            self.mean.accum_grad_at(cond_x, params, dmu, grad_out);
            self.sigma.accum_grad_at(cond_x, params, dsigma, grad_out);
        }
        Ok(z)
    }

    pub fn sample_1d(
        &self,
        cond_x: &[f64],
        lo: f64,
        hi: f64,
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<f64>, String> {
        let mu = self.mean.eval_at(cond_x, params);
        let sigma = self.sigma.eval_at(cond_x, params);
        if !sigma.is_finite() || sigma <= 0.0 || !mu.is_finite() {
            return Err(format!("invalid Gaussian parameters mu={mu}, sigma={sigma}"));
        }
        let ta = (lo - mu) / sigma;
        let tb = (hi - mu) / sigma;
        let ea = super::special::erf(ta * INV_SQRT_2);
        let eb = super::special::erf(tb * INV_SQRT_2);
        let diff = eb - ea;
        let mut out = Vec::with_capacity(n);
        if diff > 1e-10 {
            for _ in 0..n {
                let u = rng.uniform();
                let target = (ea + u * diff).clamp(-1.0 + 1e-15, 1.0 - 1e-15);
                let t = std::f64::consts::SQRT_2 * erf_inv(target);
                out.push((mu + sigma * t).clamp(lo, hi));
            }
            Ok(out)
        } else {
            // Extreme far-tail fallback: exponential-envelope rejection on [ta, tb].
            let mut count = 0usize;
            if ta >= 0.0 {
                // Strictly decreasing on [ta, tb]; use shifted exponential with rate ta.
                let lam = ta.max(1e-6);
                let span = tb - ta;
                while out.len() < n {
                    count += 1;
                    if count > n.saturating_mul(10_000).max(100_000) {
                        return Err("Gaussian extreme-tail sampling exceeded iteration limit".into());
                    }
                    let u = rng.uniform();
                    let s = -(1.0 + u * (-lam * span).exp_m1()).ln() / lam;
                    let t = ta + s;
                    if rng.uniform() <= (-0.5 * s * s).exp() {
                        out.push((mu + sigma * t).clamp(lo, hi));
                    }
                }
            } else {
                // Strictly increasing on [ta, tb] with tb <= 0; mirror t -> -t.
                let lam = (-tb).max(1e-6);
                let span = tb - ta;
                while out.len() < n {
                    count += 1;
                    if count > n.saturating_mul(10_000).max(100_000) {
                        return Err("Gaussian extreme-tail sampling exceeded iteration limit".into());
                    }
                    let u = rng.uniform();
                    let s = -(1.0 + u * (-lam * span).exp_m1()).ln() / lam;
                    let t = tb - s;
                    if rng.uniform() <= (-0.5 * s * s).exp() {
                        out.push((mu + sigma * t).clamp(lo, hi));
                    }
                }
            }
            Ok(out)
        }
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.mean.collect_params(out);
        self.sigma.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.mean.collect_obs(out);
        self.sigma.collect_obs(out);
    }

    pub fn hints(&self, cond_x: &[f64], params: &[f64]) -> Vec<f64> {
        let mu = self.mean.eval_at(cond_x, params);
        let s = self.sigma.eval_at(cond_x, params).abs();
        vec![mu - 3.0 * s, mu - s, mu, mu + s, mu + 3.0 * s]
    }
}

// ============================================================================
// Shared Crystal Ball tail evaluation & integral helpers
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

/// Exact integral of the left Crystal Ball tail over $[s_{\text{lo}}, s_{\text{hi}}]$ with
/// $s_{\text{lo}} < s_{\text{hi}} \le -a$, $a > 0$, $n > 0$.
///
/// Smooth ($C^\infty$) at $n = 1$ via [`exp_integral_and_deriv`].
/// Returns `(I, dI/ds_lo, dI/ds_hi, dI/da, dI/dn)` (holding $s_{\text{lo}}, s_{\text{hi}}$ independent of $a$).
fn cb_tail_integral_and_derivs(
    s_lo: f64,
    s_hi: f64,
    a: f64,
    n: f64,
) -> (f64, f64, f64, f64, f64) {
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
    let ds_lo = -g2;
    let ds_hi = g1;
    let da = -(a + 1.0 / a) * integral + (g2 * (d2 - a) - g1 * (d1 - a)) / a;
    let dn = integral / n - e_a * n_over_a * f_delta - (g2 * t2 - g1 * t1) / a;
    (integral, ds_lo, ds_hi, da, dn)
}

// ============================================================================
// 2. CrystalBall (RooCBShape)
// ============================================================================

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

impl CrystalBall {
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        let mu = self.mean.eval_at(x, params);
        let sigma = self.sigma.eval_at(x, params);
        let alpha = self.alpha.eval_at(x, params);
        let n = self.n.eval_at(x, params);
        if sigma <= 0.0
            || alpha == 0.0
            || n <= 0.0
            || !sigma.is_finite()
            || !alpha.is_finite()
            || !n.is_finite()
            || !mu.is_finite()
            || !xv.is_finite()
        {
            return 0.0;
        }
        let sgn = if alpha > 0.0 { 1.0 } else { -1.0 };
        let a = alpha.abs();
        let inv_s = 1.0 / sigma;
        let t = (xv - mu) * inv_s;
        let s = sgn * t;

        if s >= -a {
            let val = (-0.5 * s * s).exp();
            if !grad_out.is_empty() && val > 0.0 {
                let dmu = val * t * inv_s;
                let dsigma = val * t * t * inv_s;
                self.mean.accum_grad_at(x, params, dmu, grad_out);
                self.sigma.accum_grad_at(x, params, dsigma, grad_out);
            }
            val
        } else {
            let (val, ds, da, dn) = cb_tail_eval_and_derivs(s, a, n);
            if !grad_out.is_empty() && val > 0.0 {
                // s = sgn * (x - mu) / sigma => ds/dmu = -sgn/sigma, ds/dsigma = -s/sigma
                let dmu = ds * (-sgn * inv_s);
                let dsigma = ds * (-s * inv_s);
                let dalpha = da * sgn;
                self.mean.accum_grad_at(x, params, dmu, grad_out);
                self.sigma.accum_grad_at(x, params, dsigma, grad_out);
                self.alpha.accum_grad_at(x, params, dalpha, grad_out);
                self.n.accum_grad_at(x, params, dn, grad_out);
            }
            val
        }
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let mu = self.mean.eval_at(cond_x, params);
        let sigma = self.sigma.eval_at(cond_x, params);
        let alpha = self.alpha.eval_at(cond_x, params);
        let n = self.n.eval_at(cond_x, params);
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(format!("CrystalBall sigma must be > 0, got {sigma}"));
        }
        if !alpha.is_finite() || alpha == 0.0 {
            return Err(format!("CrystalBall alpha must be non-zero, got {alpha}"));
        }
        if !n.is_finite() || n <= 0.0 {
            return Err(format!("CrystalBall n must be > 0, got {n}"));
        }
        if !mu.is_finite() {
            return Err(format!("CrystalBall mean is non-finite: {mu}"));
        }

        let sgn = if alpha > 0.0 { 1.0 } else { -1.0 };
        let a = alpha.abs();
        let inv_s = 1.0 / sigma;
        let (s_lo, s_hi) = if alpha > 0.0 {
            ((lo - mu) * inv_s, (hi - mu) * inv_s)
        } else {
            (-(hi - mu) * inv_s, -(lo - mu) * inv_s)
        };

        let mut i_total = 0.0_f64;
        let mut d_slo = 0.0_f64;
        let mut d_shi = 0.0_f64;
        let mut d_a = 0.0_f64;
        let mut d_n = 0.0_f64;

        // Tail region: [s_lo, min(s_hi, -a)]
        if s_lo < -a {
            let t_hi = s_hi.min(-a);
            let hi_is_join = s_hi > -a;
            let (it, dt_lo, dt_hi, dta, dtn) = cb_tail_integral_and_derivs(s_lo, t_hi, a, n);
            i_total += it;
            d_slo += dt_lo;
            if hi_is_join {
                d_a += dta - dt_hi; // d(-a)/da = -1
            } else {
                d_shi += dt_hi;
                d_a += dta;
            }
            d_n += dtn;
        }

        // Gaussian region: [max(s_lo, -a), s_hi]
        if s_hi > -a {
            let g_lo = s_lo.max(-a);
            let lo_is_join = s_lo < -a;
            let ig = SQRT_PI_OVER_2 * erf_diff(g_lo * INV_SQRT_2, s_hi * INV_SQRT_2);
            let dg_lo = -(-0.5 * g_lo * g_lo).exp();
            let dg_hi = (-0.5 * s_hi * s_hi).exp();
            i_total += ig;
            if lo_is_join {
                d_a -= dg_lo; // dg_lo * d(-a)/da = -dg_lo
            } else {
                d_slo += dg_lo;
            }
            d_shi += dg_hi;
        }

        let z = sigma * i_total;
        if !grad_out.is_empty() {
            // For alpha > 0: ds_lo/dmu = -1/sigma, ds_hi/dmu = -1/sigma
            // For alpha < 0: ds_lo/dmu = +1/sigma, ds_hi/dmu = +1/sigma
            // So in both cases: d/dmu = sigma * (d_slo + d_shi) * (-sgn / sigma) = -sgn * (d_slo + d_shi)
            // And ds_lo/dsigma = -s_lo/sigma, ds_hi/dsigma = -s_hi/sigma
            // So d/dsigma = i_total - (d_slo * s_lo + d_shi * s_hi)
            let dmu = -sgn * (d_slo + d_shi);
            let dsigma = i_total - (d_slo * s_lo + d_shi * s_hi);
            let dalpha = sigma * sgn * d_a;
            let dn = sigma * d_n;
            self.mean.accum_grad_at(cond_x, params, dmu, grad_out);
            self.sigma.accum_grad_at(cond_x, params, dsigma, grad_out);
            self.alpha.accum_grad_at(cond_x, params, dalpha, grad_out);
            self.n.accum_grad_at(cond_x, params, dn, grad_out);
        }
        Ok(z)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.mean.collect_params(out);
        self.sigma.collect_params(out);
        self.alpha.collect_params(out);
        self.n.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.mean.collect_obs(out);
        self.sigma.collect_obs(out);
        self.alpha.collect_obs(out);
        self.n.collect_obs(out);
    }

    pub fn hints(&self, cond_x: &[f64], params: &[f64]) -> Vec<f64> {
        let mu = self.mean.eval_at(cond_x, params);
        let s = self.sigma.eval_at(cond_x, params).abs();
        let a = self.alpha.eval_at(cond_x, params);
        vec![mu - 3.0 * s, mu - a * s, mu, mu + a * s, mu + 3.0 * s]
    }
}

// ============================================================================
// 3. DoubleCrystalBall (RooDoubleCBFast / RooCrystalBall)
// ============================================================================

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

impl DoubleCrystalBall {
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        let mu = self.mean.eval_at(x, params);
        let sigma = self.sigma.eval_at(x, params);
        let al = self.alpha_l.eval_at(x, params);
        let nl = self.n_l.eval_at(x, params);
        let ar = self.alpha_r.eval_at(x, params);
        let nr = self.n_r.eval_at(x, params);
        if sigma <= 0.0
            || al <= 0.0
            || nl <= 0.0
            || ar <= 0.0
            || nr <= 0.0
            || !sigma.is_finite()
            || !al.is_finite()
            || !nl.is_finite()
            || !ar.is_finite()
            || !nr.is_finite()
            || !mu.is_finite()
            || !xv.is_finite()
        {
            return 0.0;
        }
        let inv_s = 1.0 / sigma;
        let t = (xv - mu) * inv_s;

        if t <= -al {
            let (val, dt, dal, dnl) = cb_tail_eval_and_derivs(t, al, nl);
            if !grad_out.is_empty() && val > 0.0 {
                self.mean.accum_grad_at(x, params, -dt * inv_s, grad_out);
                self.sigma
                    .accum_grad_at(x, params, -dt * t * inv_s, grad_out);
                self.alpha_l.accum_grad_at(x, params, dal, grad_out);
                self.n_l.accum_grad_at(x, params, dnl, grad_out);
            }
            val
        } else if t >= ar {
            // Right tail is mirror image s = -t <= -ar
            let (val, ds, dar, dnr) = cb_tail_eval_and_derivs(-t, ar, nr);
            if !grad_out.is_empty() && val > 0.0 {
                // s = -(x - mu)/sigma => ds/dmu = +1/sigma, ds/dsigma = +t/sigma
                self.mean.accum_grad_at(x, params, ds * inv_s, grad_out);
                self.sigma
                    .accum_grad_at(x, params, ds * t * inv_s, grad_out);
                self.alpha_r.accum_grad_at(x, params, dar, grad_out);
                self.n_r.accum_grad_at(x, params, dnr, grad_out);
            }
            val
        } else {
            let val = (-0.5 * t * t).exp();
            if !grad_out.is_empty() && val > 0.0 {
                self.mean
                    .accum_grad_at(x, params, val * t * inv_s, grad_out);
                self.sigma
                    .accum_grad_at(x, params, val * t * t * inv_s, grad_out);
            }
            val
        }
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let mu = self.mean.eval_at(cond_x, params);
        let sigma = self.sigma.eval_at(cond_x, params);
        let al = self.alpha_l.eval_at(cond_x, params);
        let nl = self.n_l.eval_at(cond_x, params);
        let ar = self.alpha_r.eval_at(cond_x, params);
        let nr = self.n_r.eval_at(cond_x, params);
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(format!("DoubleCrystalBall sigma must be > 0, got {sigma}"));
        }
        if !al.is_finite() || al <= 0.0 || !ar.is_finite() || ar <= 0.0 {
            return Err(format!(
                "DoubleCrystalBall alpha_l/alpha_r must be > 0, got ({al}, {ar})"
            ));
        }
        if !nl.is_finite() || nl <= 0.0 || !nr.is_finite() || nr <= 0.0 {
            return Err(format!(
                "DoubleCrystalBall n_l/n_r must be > 0, got ({nl}, {nr})"
            ));
        }
        if !mu.is_finite() {
            return Err(format!("DoubleCrystalBall mean is non-finite: {mu}"));
        }

        let inv_s = 1.0 / sigma;
        let t_lo = (lo - mu) * inv_s;
        let t_hi = (hi - mu) * inv_s;

        let mut i_total = 0.0_f64;
        let mut d_tlo = 0.0_f64;
        let mut d_thi = 0.0_f64;
        let mut d_al = 0.0_f64;
        let mut d_nl = 0.0_f64;
        let mut d_ar = 0.0_f64;
        let mut d_nr = 0.0_f64;

        // 1. Left tail: [t_lo, min(t_hi, -al)]
        if t_lo < -al {
            let l_hi = t_hi.min(-al);
            let hi_is_join = t_hi > -al;
            let (il, dl_lo, dl_hi, dl_a, dl_n) = cb_tail_integral_and_derivs(t_lo, l_hi, al, nl);
            i_total += il;
            d_tlo += dl_lo;
            if hi_is_join {
                d_al += dl_a - dl_hi;
            } else {
                d_thi += dl_hi;
                d_al += dl_a;
            }
            d_nl += dl_n;
        }

        // 2. Gaussian core: [max(t_lo, -al), min(t_hi, ar)]
        let c_lo = t_lo.max(-al);
        let c_hi = t_hi.min(ar);
        if c_lo < c_hi {
            let ic = SQRT_PI_OVER_2 * erf_diff(c_lo * INV_SQRT_2, c_hi * INV_SQRT_2);
            let dc_lo = -(-0.5 * c_lo * c_lo).exp();
            let dc_hi = (-0.5 * c_hi * c_hi).exp();
            i_total += ic;
            if t_lo < -al {
                d_al -= dc_lo;
            } else {
                d_tlo += dc_lo;
            }
            if t_hi > ar {
                d_ar += dc_hi;
            } else {
                d_thi += dc_hi;
            }
        }

        // 3. Right tail: [max(t_lo, ar), t_hi] mirrored via s = -t => [-t_hi, -max(t_lo, ar)]
        if t_hi > ar {
            let r_lo = t_lo.max(ar);
            let lo_is_join = t_lo < ar;
            let s_lo = -t_hi;
            let s_hi = -r_lo;
            let (ir, ds_lo, ds_hi, dr_a, dr_n) = cb_tail_integral_and_derivs(s_lo, s_hi, ar, nr);
            i_total += ir;
            // s_lo = -t_hi => d/dt_hi = -ds_lo
            d_thi -= ds_lo;
            if lo_is_join {
                // s_hi = -ar => d/dar = -ds_hi
                d_ar += dr_a - ds_hi;
            } else {
                // s_hi = -t_lo => d/dt_lo = -ds_hi
                d_tlo -= ds_hi;
                d_ar += dr_a;
            }
            d_nr += dr_n;
        }

        let z = sigma * i_total;
        if !grad_out.is_empty() {
            let dmu = -(d_tlo + d_thi);
            let dsigma = i_total - (d_tlo * t_lo + d_thi * t_hi);
            self.mean.accum_grad_at(cond_x, params, dmu, grad_out);
            self.sigma.accum_grad_at(cond_x, params, dsigma, grad_out);
            self.alpha_l
                .accum_grad_at(cond_x, params, sigma * d_al, grad_out);
            self.n_l
                .accum_grad_at(cond_x, params, sigma * d_nl, grad_out);
            self.alpha_r
                .accum_grad_at(cond_x, params, sigma * d_ar, grad_out);
            self.n_r
                .accum_grad_at(cond_x, params, sigma * d_nr, grad_out);
        }
        Ok(z)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.mean.collect_params(out);
        self.sigma.collect_params(out);
        self.alpha_l.collect_params(out);
        self.n_l.collect_params(out);
        self.alpha_r.collect_params(out);
        self.n_r.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.mean.collect_obs(out);
        self.sigma.collect_obs(out);
        self.alpha_l.collect_obs(out);
        self.n_l.collect_obs(out);
        self.alpha_r.collect_obs(out);
        self.n_r.collect_obs(out);
    }

    pub fn hints(&self, cond_x: &[f64], params: &[f64]) -> Vec<f64> {
        let mu = self.mean.eval_at(cond_x, params);
        let s = self.sigma.eval_at(cond_x, params).abs();
        let al = self.alpha_l.eval_at(cond_x, params).abs();
        let ar = self.alpha_r.eval_at(cond_x, params).abs();
        vec![
            mu - (al + 2.0) * s,
            mu - al * s,
            mu,
            mu + ar * s,
            mu + (ar + 2.0) * s,
        ]
    }
}

// ============================================================================
// 4. Voigtian (RooVoigtian)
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

/// Evaluate $V(x; \mu, \sigma, \Gamma)$ and its exact partials `(val, d/dmu, d/dwidth, d/dsigma)`.
#[inline]
fn voigt_eval_partials(x: f64, mu: f64, width: f64, sigma: f64) -> (f64, f64, f64, f64) {
    if !x.is_finite()
        || !mu.is_finite()
        || !width.is_finite()
        || !sigma.is_finite()
        || width < 0.0
        || sigma < 0.0
        || (width == 0.0 && sigma == 0.0)
    {
        return (0.0, 0.0, 0.0, 0.0);
    }

    // Pure Cauchy limit: sigma == 0 (or negligible sigma / width < 1e-8).
    if sigma == 0.0 || (width > 0.0 && sigma <= 1e-8 * width) {
        let d = x - mu;
        let h = 0.5 * width;
        let denom = d * d + h * h;
        let inv_d = 1.0 / denom;
        let val = (h / PI) * inv_d;
        let dmu = 2.0 * d * val * inv_d;
        // d/dwidth [ (width / (2*pi)) / (d^2 + width^2/4) ] = (d^2 - h^2) / (2*pi * denom^2)
        let dwidth = (d * d - h * h) / (2.0 * PI * denom * denom);
        return (val, dmu, dwidth, 0.0);
    }

    let s2 = sigma * std::f64::consts::SQRT_2;
    let inv_s2 = 1.0 / s2;
    let u = (x - mu) * inv_s2;
    let v = 0.5 * width * inv_s2;
    let ((wr, _wi), (dwr, dwi)) = faddeeva_and_deriv(u, v);

    let norm = 1.0 / (s2 * SQRT_PI); // 1 / (sigma * sqrt(2*pi))
    let val = (wr * norm).max(0.0);
    let dmu = -dwr * inv_s2 * norm;
    let dwidth = -0.5 * dwi * inv_s2 * norm;
    // Use cancellation-free asymptotic expansion of Re[w''(z)] = -2 Re[w(z) + z w'(z)] when
    // |z| > 100 in the upper half-plane (eliminates O(|z|^2) cancellation in wr + u*dwr - v*dwi
    // when sigma / width << 1).
    let r2 = u * u + v * v;
    let dsigma = if r2 > 10_000.0 && v > 0.0 {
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
    (val, dmu, dwidth, dsigma)
}

impl Voigtian {
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        let mu = self.mean.eval_at(x, params);
        let width = self.width.eval_at(x, params);
        let sigma = self.sigma.eval_at(x, params);
        let (val, dmu, dwidth, dsigma) = voigt_eval_partials(xv, mu, width, sigma);
        if !grad_out.is_empty() {
            self.mean.accum_grad_at(x, params, dmu, grad_out);
            self.width.accum_grad_at(x, params, dwidth, grad_out);
            self.sigma.accum_grad_at(x, params, dsigma, grad_out);
        }
        val
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let mu = self.mean.eval_at(cond_x, params);
        let width = self.width.eval_at(cond_x, params);
        let sigma = self.sigma.eval_at(cond_x, params);
        if !mu.is_finite() || !width.is_finite() || !sigma.is_finite() {
            return Err(format!(
                "non-finite Voigtian parameters mu={mu}, width={width}, sigma={sigma}"
            ));
        }
        if width < 0.0 || sigma < 0.0 || (width == 0.0 && sigma == 0.0) {
            return Err(format!(
                "Voigtian requires width >= 0, sigma >= 0, not both 0; got width={width}, sigma={sigma}"
            ));
        }

        // Exact Cauchy limit when sigma == 0 (or negligible).
        if sigma == 0.0 || (width > 0.0 && sigma <= 1e-8 * width) {
            let h = 0.5 * width;
            let ua = (lo - mu) / h;
            let ub = (hi - mu) / h;
            let d_atan = atan_diff(ua, ub);
            let z = d_atan / PI;
            if !grad_out.is_empty() {
                let (va, _, _, _) = voigt_eval_partials(lo, mu, width, 0.0);
                let (vb, _, _, _) = voigt_eval_partials(hi, mu, width, 0.0);
                let dmu = va - vb;
                let dwidth = ((lo - mu) * va - (hi - mu) * vb) / width;
                self.mean.accum_grad_at(cond_x, params, dmu, grad_out);
                self.width.accum_grad_at(cond_x, params, dwidth, grad_out);
            }
            return Ok(z);
        }

        // Exact Gaussian limit when width == 0 (all 3 derivatives closed-form via FTC!).
        if width == 0.0 {
            let inv_s = 1.0 / sigma;
            let ta = (lo - mu) * inv_s;
            let tb = (hi - mu) * inv_s;
            let z = 0.5 * erf_diff(ta * INV_SQRT_2, tb * INV_SQRT_2);
            if !grad_out.is_empty() {
                let va = (-0.5 * ta * ta).exp() / (sigma * SQRT_2PI);
                let vb = (-0.5 * tb * tb).exp() / (sigma * SQRT_2PI);
                let dmu = va - vb;
                let dsigma = ((lo - mu) * va - (hi - mu) * vb) * inv_s;
                self.mean.accum_grad_at(cond_x, params, dmu, grad_out);
                self.sigma.accum_grad_at(cond_x, params, dsigma, grad_out);
                if !matches!(self.width, ParamRef::Const(_) | ParamRef::Obs(_)) {
                    // Exact FTC from Cauchy–Riemann on w(z):
                    // dV/dGamma = -1/2 * d/dx [ Im[w(z)] / (sigma * sqrt(2*pi)) ]
                    let ((_, wi_lo), _) = faddeeva_and_deriv(ta * INV_SQRT_2, 0.0);
                    let ((_, wi_hi), _) = faddeeva_and_deriv(tb * INV_SQRT_2, 0.0);
                    let dwidth = (wi_lo - wi_hi) / (2.0 * sigma * SQRT_2PI);
                    self.width.accum_grad_at(cond_x, params, dwidth, grad_out);
                }
            }
            return Ok(z);
        }

        // General Voigtian: scalar adaptive Gauss-Kronrod G7/K15 for Z, plus exact closed-form
        // Fundamental Theorem of Calculus boundary expressions for ALL THREE derivatives:
        //   dZ/dmu    = V(lo) - V(hi)
        //   dZ/dGamma = (Im[w(z_lo)] - Im[w(z_hi)]) / (2 * sigma * sqrt(2*pi))   (Cauchy–Riemann)
        //   dZ/dsigma = sigma * (dV/dmu(lo) - dV/dmu(hi))                        (heat equation)
        // This avoids adaptive quadrature of oscillatory derivative integrands when sigma / Gamma << 1.
        let scale = (sigma * sigma + 0.25 * width * width).sqrt();
        let bps = [
            mu - 12.0 * scale,
            mu - 4.0 * scale,
            mu - scale,
            mu,
            mu + scale,
            mu + 4.0 * scale,
            mu + 12.0 * scale,
        ];
        let want_grad = !grad_out.is_empty();
        let (z, _) = adaptive_integrate_vec(
            lo,
            hi,
            0,
            QuadConfig::default(),
            &bps,
            |xv, _| voigt_eval_partials(xv, mu, width, sigma).0,
        )?;
        if want_grad {
            let s2 = sigma * std::f64::consts::SQRT_2;
            let inv_s2 = 1.0 / s2;
            let v_im = 0.5 * width * inv_s2;
            let norm = 1.0 / (s2 * SQRT_PI);

            let ua = (lo - mu) * inv_s2;
            let ub = (hi - mu) * inv_s2;
            let ((wr_a, wi_a), (dwr_a, _)) = faddeeva_and_deriv(ua, v_im);
            let ((wr_b, wi_b), (dwr_b, _)) = faddeeva_and_deriv(ub, v_im);

            let va = (wr_a * norm).max(0.0);
            let vb = (wr_b * norm).max(0.0);
            let dmu_a = -dwr_a * inv_s2 * norm;
            let dmu_b = -dwr_b * inv_s2 * norm;

            let dmu = va - vb;
            let dwidth = 0.5 * (wi_a - wi_b) * norm;
            let dsigma = sigma * (dmu_a - dmu_b);
            self.mean.accum_grad_at(cond_x, params, dmu, grad_out);
            self.width.accum_grad_at(cond_x, params, dwidth, grad_out);
            self.sigma.accum_grad_at(cond_x, params, dsigma, grad_out);
        }
        Ok(z)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.mean.collect_params(out);
        self.width.collect_params(out);
        self.sigma.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.mean.collect_obs(out);
        self.width.collect_obs(out);
        self.sigma.collect_obs(out);
    }

    pub fn hints(&self, cond_x: &[f64], params: &[f64]) -> Vec<f64> {
        let mu = self.mean.eval_at(cond_x, params);
        let w = self.width.eval_at(cond_x, params).abs();
        let s = self.sigma.eval_at(cond_x, params).abs();
        let scale = (s * s + 0.25 * w * w).sqrt().max(1e-6);
        vec![
            mu - 6.0 * scale,
            mu - 2.0 * scale,
            mu - 0.5 * scale,
            mu,
            mu + 0.5 * scale,
            mu + 2.0 * scale,
            mu + 6.0 * scale,
        ]
    }
}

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

// ============================================================================
// 5. BreitWigner (RooBreitWigner)
// ============================================================================

/// Non-relativistic Breit–Wigner (Cauchy) PDF (`RooBreitWigner`):
/// $$g(x; \mu, \Gamma) = \frac{1}{(x - \mu)^2 + \Gamma^2 / 4}.$$
#[derive(Debug, Clone, PartialEq)]
pub struct BreitWigner {
    pub obs_idx: usize,
    pub mean: ParamRef,
    pub width: ParamRef,
}

impl BreitWigner {
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        let mu = self.mean.eval_at(x, params);
        let width = self.width.eval_at(x, params);
        if width <= 0.0 || !width.is_finite() || !mu.is_finite() || !xv.is_finite() {
            return 0.0;
        }
        let d = xv - mu;
        let h = 0.5 * width;
        let val = 1.0 / (d * d + h * h);
        if !grad_out.is_empty() {
            let v2 = val * val;
            self.mean
                .accum_grad_at(x, params, 2.0 * d * v2, grad_out);
            self.width.accum_grad_at(x, params, -h * v2, grad_out);
        }
        val
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let mu = self.mean.eval_at(cond_x, params);
        let width = self.width.eval_at(cond_x, params);
        if !width.is_finite() || width <= 0.0 {
            return Err(format!("BreitWigner width must be > 0, got {width}"));
        }
        if !mu.is_finite() {
            return Err(format!("BreitWigner mean is non-finite: {mu}"));
        }
        let h = 0.5 * width;
        let da = lo - mu;
        let db = hi - mu;
        let z = atan_diff(da / h, db / h) / h;
        if !grad_out.is_empty() {
            let ga = 1.0 / (da * da + h * h);
            let gb = 1.0 / (db * db + h * h);
            let dmu = ga - gb;
            let dwidth = (-z + da * ga - db * gb) / width;
            self.mean.accum_grad_at(cond_x, params, dmu, grad_out);
            self.width.accum_grad_at(cond_x, params, dwidth, grad_out);
        }
        Ok(z)
    }

    pub fn sample_1d(
        &self,
        cond_x: &[f64],
        lo: f64,
        hi: f64,
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<f64>, String> {
        let mu = self.mean.eval_at(cond_x, params);
        let width = self.width.eval_at(cond_x, params);
        if !width.is_finite() || width <= 0.0 || !mu.is_finite() {
            return Err(format!(
                "invalid BreitWigner parameters mu={mu}, width={width}"
            ));
        }
        let h = 0.5 * width;
        let ta = ((lo - mu) / h).atan();
        let tb = ((hi - mu) / h).atan();
        let span = tb - ta;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let theta = ta + rng.uniform() * span;
            out.push((mu + h * theta.tan()).clamp(lo, hi));
        }
        Ok(out)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.mean.collect_params(out);
        self.width.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.mean.collect_obs(out);
        self.width.collect_obs(out);
    }
}

// ============================================================================
// 6. Landau (RooLandau)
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

impl Landau {
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        let mpv = self.mpv.eval_at(x, params);
        let sigma = self.sigma.eval_at(x, params);
        if sigma <= 0.0 || !sigma.is_finite() || !mpv.is_finite() || !xv.is_finite() {
            return 0.0;
        }
        let inv_s = 1.0 / sigma;
        let u = (xv - mpv) * inv_s;
        let (val, dval_du) = landau_pdf_and_deriv(u);
        if !grad_out.is_empty() {
            self.mpv
                .accum_grad_at(x, params, -dval_du * inv_s, grad_out);
            self.sigma
                .accum_grad_at(x, params, -dval_du * u * inv_s, grad_out);
        }
        val
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let mpv = self.mpv.eval_at(cond_x, params);
        let sigma = self.sigma.eval_at(cond_x, params);
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(format!("Landau sigma must be > 0, got {sigma}"));
        }
        if !mpv.is_finite() {
            return Err(format!("Landau mpv is non-finite: {mpv}"));
        }
        let inv_s = 1.0 / sigma;
        let ua = (lo - mpv) * inv_s;
        let ub = (hi - mpv) * inv_s;
        let (pa, _, ca) = landau_pdf_deriv_cdf(ua);
        let (pb, _, cb) = landau_pdf_deriv_cdf(ub);
        let z = sigma * (cb - ca).max(0.0);
        if !grad_out.is_empty() {
            let dmpv = pa - pb;
            let dsigma = (cb - ca) + ua * pa - ub * pb;
            self.mpv.accum_grad_at(cond_x, params, dmpv, grad_out);
            self.sigma.accum_grad_at(cond_x, params, dsigma, grad_out);
        }
        Ok(z)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.mpv.collect_params(out);
        self.sigma.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.mpv.collect_obs(out);
        self.sigma.collect_obs(out);
    }

    pub fn hints(&self, cond_x: &[f64], params: &[f64]) -> Vec<f64> {
        let mpv = self.mpv.eval_at(cond_x, params);
        let s = self.sigma.eval_at(cond_x, params).abs();
        vec![
            mpv - 2.0 * s,
            mpv - 0.22 * s,
            mpv + s,
            mpv + 4.0 * s,
            mpv + 12.0 * s,
        ]
    }
}

// ============================================================================
// 7. Argus (RooArgusBG)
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

    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        let m0 = self.m0.eval_at(x, params);
        let c = self.c.eval_at(x, params);
        let p = self.p.eval_at(x, params);
        if !xv.is_finite()
            || !m0.is_finite()
            || !c.is_finite()
            || !p.is_finite()
            || m0 <= 0.0
            || xv <= 0.0
            || xv >= m0
        {
            return 0.0;
        }
        let t = xv / m0;
        let t2 = t * t;
        // Cancellation-free 1 - (x/m0)^2 = ((m0 - x) / m0) * (1 + x/m0) near the endpoint m0.
        let u = ((m0 - xv) / m0) * (1.0 + t);
        if u <= 0.0 {
            return 0.0;
        }
        let ln_u = u.ln();
        let val = xv * (p * ln_u + c * u).exp();
        if !grad_out.is_empty() && val > 0.0 {
            let dc = val * u;
            let dp = val * ln_u;
            // du/dm0 = 2 * t^2 / m0; d(ln val)/du = p/u + c
            let dm0 = val * (p / u + c) * (2.0 * t2 / m0);
            self.m0.accum_grad_at(x, params, dm0, grad_out);
            self.c.accum_grad_at(x, params, dc, grad_out);
            self.p.accum_grad_at(x, params, dp, grad_out);
        }
        val
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let m0 = self.m0.eval_at(cond_x, params);
        let c = self.c.eval_at(cond_x, params);
        let p = self.p.eval_at(cond_x, params);
        if !m0.is_finite() || m0 <= 0.0 {
            return Err(format!("Argus m0 must be > 0, got {m0}"));
        }
        if !c.is_finite() || !p.is_finite() || p <= -1.0 {
            return Err(format!("invalid Argus parameters c={c}, p={p}"));
        }
        let a = lo.max(0.0);
        let b = hi.min(m0);
        if a >= b {
            return Ok(0.0);
        }
        // Substitution s = sqrt(1 - (x/m0)^2) in [s_b, s_a]:
        // Z = m0^2 * int_{s_b}^{s_a} s^{2p + 1} exp(c s^2) ds
        let ua = (((m0 - a) / m0) * (1.0 + a / m0)).max(0.0);
        let ub = (((m0 - b) / m0) * (1.0 + b / m0)).max(0.0);
        let sa = ua.sqrt();
        let sb = ub.sqrt();
        let exp_s = 2.0 * p + 1.0;

        let want_grad = !grad_out.is_empty();
        // Smooth polynomial-in-s only when 2*p is an integer (e.g. standard p = 0.5) or bounded away from s = 0.
        let smooth_gl32 = p >= 0.0
            && c.abs() <= 50.0
            && (sb > 0.0 || (2.0 * p - (2.0 * p).round()).abs() < 1e-12);
        let (int_val, ext) = if smooth_gl32 {
            // Smooth integrand on [sb, sa]: single 32-pt Gauss-Legendre achieves full double precision!
            let mut sum_i = 0.0_f64;
            let mut sum_c = 0.0_f64;
            let mut sum_p = 0.0_f64;
            let mid = 0.5 * (sb + sa);
            let half = 0.5 * (sa - sb);
            for &(xi, wi) in &super::special::GL32_HALF {
                let d = half * xi;
                for &s in &[mid - d, mid + d] {
                    if s > 0.0 {
                        let s2 = s * s;
                        let ln_s = s.ln();
                        let term = wi * (exp_s * ln_s + c * s2).exp();
                        sum_i += term;
                        if want_grad {
                            sum_c += term * s2;
                            sum_p += term * 2.0 * ln_s;
                        }
                    }
                }
            }
            (half * sum_i, vec![half * sum_c, half * sum_p])
        } else {
            let n_extra = if want_grad { 2 } else { 0 };
            adaptive_integrate_vec(sb, sa, n_extra, QuadConfig::default(), &[], |s, out| {
                if s <= 0.0 {
                    if want_grad {
                        out[0] = 0.0;
                        out[1] = 0.0;
                    }
                    return 0.0;
                }
                let s2 = s * s;
                let ln_s = s.ln();
                let term = (exp_s * ln_s + c * s2).exp();
                if want_grad {
                    out[0] = term * s2;
                    out[1] = term * 2.0 * ln_s;
                }
                term
            })?
        };

        let m02 = m0 * m0;
        let z = m02 * int_val;
        if want_grad {
            let ga = if a > 0.0 && ua > 0.0 {
                a * (p * ua.ln() + c * ua).exp()
            } else {
                0.0
            };
            let gb = if b < m0 && ub > 0.0 {
                b * (p * ub.ln() + c * ub).exp()
            } else {
                0.0
            };
            let dm0 = (2.0 * z + a * ga - b * gb) / m0;
            let dc = m02 * ext[0];
            let dp = m02 * ext[1];
            self.m0.accum_grad_at(cond_x, params, dm0, grad_out);
            self.c.accum_grad_at(cond_x, params, dc, grad_out);
            self.p.accum_grad_at(cond_x, params, dp, grad_out);
        }
        Ok(z)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.m0.collect_params(out);
        self.c.collect_params(out);
        self.p.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.m0.collect_obs(out);
        self.c.collect_obs(out);
        self.p.collect_obs(out);
    }

    pub fn hints(&self, cond_x: &[f64], params: &[f64]) -> Vec<f64> {
        let m0 = self.m0.eval_at(cond_x, params);
        vec![m0 * 0.99, m0 * 0.999, m0]
    }
}

// ============================================================================
// 8. Exponential (RooExponential) & 9. SumExp
// ============================================================================

/// Exponential PDF (`RooExponential`): $g(x; \lambda) = e^{\lambda x}$.
///
/// Closed-form integral is $C^\infty$-smooth through $\lambda = 0$.
#[derive(Debug, Clone, PartialEq)]
pub struct Exponential {
    pub obs_idx: usize,
    pub lambda: ParamRef,
}

impl Exponential {
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        let lam = self.lambda.eval_at(x, params);
        if !xv.is_finite() || !lam.is_finite() {
            return 0.0;
        }
        let val = (lam * xv).exp();
        if !grad_out.is_empty() && val.is_finite() {
            self.lambda.accum_grad_at(x, params, xv * val, grad_out);
        }
        val
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let lam = self.lambda.eval_at(cond_x, params);
        if !lam.is_finite() {
            return Err(format!("Exponential lambda is non-finite: {lam}"));
        }
        let (z, dlam) = exp_integral_and_deriv(lam, lo, hi);
        if !z.is_finite() {
            return Err(format!(
                "Exponential integral overflowed for lambda={lam} on [{lo}, {hi}]"
            ));
        }
        if !grad_out.is_empty() {
            self.lambda.accum_grad_at(cond_x, params, dlam, grad_out);
        }
        Ok(z)
    }

    pub fn sample_1d(
        &self,
        cond_x: &[f64],
        lo: f64,
        hi: f64,
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<f64>, String> {
        let lam = self.lambda.eval_at(cond_x, params);
        if !lam.is_finite() {
            return Err(format!("Exponential lambda is non-finite: {lam}"));
        }
        Ok(sample_exponential_1d(lam, lo, hi, n, rng))
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.lambda.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.lambda.collect_obs(out);
    }
}

/// Exact inverse-CDF sampler for $p(x) \propto e^{\lambda x}$ on $[a, b]$, smooth as $\lambda \to 0$.
pub(crate) fn sample_exponential_1d(
    lam: f64,
    lo: f64,
    hi: f64,
    n: usize,
    rng: &mut Rng,
) -> Vec<f64> {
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

/// Sum of exponentials PDF: $g(x) = \sum_k c_k e^{\lambda_k x}$.
#[derive(Debug, Clone, PartialEq)]
pub struct SumExp {
    pub obs_idx: usize,
    /// `(coeff, lambda)` pairs for each exponential term.
    pub terms: Vec<(ParamRef, ParamRef)>,
}

impl SumExp {
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        if !xv.is_finite() {
            return 0.0;
        }
        let mut total = 0.0;
        for (coeff, slope) in &self.terms {
            let c = coeff.eval_at(x, params);
            let lam = slope.eval_at(x, params);
            let e = (lam * xv).exp();
            total += c * e;
            if !grad_out.is_empty() {
                coeff.accum_grad_at(x, params, e, grad_out);
                slope.accum_grad_at(x, params, c * xv * e, grad_out);
            }
        }
        total
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let mut total = 0.0;
        for (coeff, slope) in &self.terms {
            let c = coeff.eval_at(cond_x, params);
            let lam = slope.eval_at(cond_x, params);
            if !c.is_finite() || !lam.is_finite() {
                return Err(format!("non-finite SumExp parameter c={c}, lambda={lam}"));
            }
            let (ik, dik) = exp_integral_and_deriv(lam, lo, hi);
            total += c * ik;
            if !grad_out.is_empty() {
                coeff.accum_grad_at(cond_x, params, ik, grad_out);
                slope.accum_grad_at(cond_x, params, c * dik, grad_out);
            }
        }
        Ok(total)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        for (c, l) in &self.terms {
            c.collect_params(out);
            l.collect_params(out);
        }
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        for (c, l) in &self.terms {
            c.collect_obs(out);
            l.collect_obs(out);
        }
    }
}

// ============================================================================
// 10. PowerLaw (RooPower)
// ============================================================================

/// Power-law PDF (`RooPower`): $g(x; \alpha) = x^\alpha$ ($x > 0$).
///
/// Closed-form integral is $C^\infty$-smooth through $\alpha = -1$.
#[derive(Debug, Clone, PartialEq)]
pub struct PowerLaw {
    pub obs_idx: usize,
    pub alpha: ParamRef,
}

impl PowerLaw {
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        let alpha = self.alpha.eval_at(x, params);
        if !xv.is_finite() || xv <= 0.0 || !alpha.is_finite() {
            return 0.0;
        }
        let ln_x = xv.ln();
        let val = (alpha * ln_x).exp();
        if !grad_out.is_empty() && val.is_finite() {
            self.alpha.accum_grad_at(x, params, val * ln_x, grad_out);
        }
        val
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        if lo <= 0.0 {
            return Err(format!("PowerLaw requires domain lo > 0, got [{lo}, {hi}]"));
        }
        let alpha = self.alpha.eval_at(cond_x, params);
        if !alpha.is_finite() {
            return Err(format!("PowerLaw alpha is non-finite: {alpha}"));
        }
        let (z, dalpha) = exp_integral_and_deriv(alpha + 1.0, lo.ln(), hi.ln());
        if !grad_out.is_empty() {
            self.alpha.accum_grad_at(cond_x, params, dalpha, grad_out);
        }
        Ok(z)
    }

    pub fn sample_1d(
        &self,
        cond_x: &[f64],
        lo: f64,
        hi: f64,
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<f64>, String> {
        if lo <= 0.0 {
            return Err(format!("PowerLaw sampling requires lo > 0, got [{lo}, {hi}]"));
        }
        let alpha = self.alpha.eval_at(cond_x, params);
        if !alpha.is_finite() {
            return Err(format!("PowerLaw alpha is non-finite: {alpha}"));
        }
        let mut out = sample_exponential_1d(alpha + 1.0, lo.ln(), hi.ln(), n, rng);
        for v in &mut out {
            *v = v.exp().clamp(lo, hi);
        }
        Ok(out)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.alpha.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.alpha.collect_obs(out);
    }
}

// ============================================================================
// 11. Bernstein (RooBernstein / RooBernsteinFast)
// ============================================================================

/// Evaluate all degree-$d$ Bernstein basis polynomials $B_{0,d}(t), \dots, B_{d,d}(t)$ into `basis`
/// (which must have length `d + 1`) via the overflow-free De Casteljau triangle recurrence.
#[inline]
fn bernstein_basis(d: usize, t: f64, basis: &mut [f64]) {
    let om = 1.0 - t;
    basis[0] = 1.0;
    for r in 1..=d {
        basis[r] = t * basis[r - 1];
        for k in (1..r).rev() {
            basis[k] = om * basis[k] + t * basis[k - 1];
        }
        basis[0] *= om;
    }
}

/// Bernstein polynomial PDF (`RooBernstein` / `RooBernsteinFast`) of degree $d = \text{coeffs.len()} - 1$
/// on reference range `[x_min, x_max]`:
/// $$g(x) = \sum_{k=0}^{d} w_k \, \binom{d}{k} t^k (1 - t)^{d - k}, \qquad t = \frac{x - x_{\min}}{x_{\max} - x_{\min}},$$
/// where $w_k = c_k^2$ if `squared_coeffs` is true (CMS Combine non-negative parameterization), else $w_k = c_k$.
#[derive(Debug, Clone, PartialEq)]
pub struct Bernstein {
    pub obs_idx: usize,
    pub x_min: f64,
    pub x_max: f64,
    pub coeffs: Vec<ParamRef>,
    /// If true, uses $c_k^2$ as the Bernstein weights (guarantees non-negativity in unconstrained fits).
    pub squared_coeffs: bool,
}

impl Bernstein {
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let n_c = self.coeffs.len();
        if n_c == 0 || self.x_max <= self.x_min {
            return 0.0;
        }
        let xv = obs_val(x, self.obs_idx);
        if !xv.is_finite() {
            return 0.0;
        }
        let d = n_c - 1;
        let t = (xv - self.x_min) / (self.x_max - self.x_min);

        let mut stack_buf = [0.0_f64; 33];
        let mut heap_buf;
        let basis: &mut [f64] = if n_c <= stack_buf.len() {
            &mut stack_buf[..n_c]
        } else {
            heap_buf = vec![0.0_f64; n_c];
            &mut heap_buf
        };
        bernstein_basis(d, t, basis);

        let mut total = 0.0_f64;
        for (k, coeff) in self.coeffs.iter().enumerate() {
            let c = coeff.eval_at(x, params);
            let (w, dw_dc) = if self.squared_coeffs {
                (c * c, 2.0 * c)
            } else {
                (c, 1.0)
            };
            let bk = basis[k];
            total += w * bk;
            if !grad_out.is_empty() {
                coeff.accum_grad_at(x, params, bk * dw_dc, grad_out);
            }
        }
        total
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let n_c = self.coeffs.len();
        if n_c == 0 {
            return Err("Bernstein PDF requires at least 1 coefficient".into());
        }
        if !self.x_min.is_finite() || !self.x_max.is_finite() || self.x_max <= self.x_min {
            return Err(format!(
                "invalid Bernstein range [{}, {}]",
                self.x_min, self.x_max
            ));
        }
        let d = n_c - 1;
        let span = self.x_max - self.x_min;
        let ua = (lo - self.x_min) / span;
        let ub = (hi - self.x_min) / span;
        let scale = span / (d + 1) as f64;

        // Exact subinterval integral using antiderivative:
        // int_0^u B_{k,d}(t) dt = (1 / (d+1)) * sum_{j=k+1}^{d+1} B_{j,d+1}(u)
        let full_domain = (ua - 0.0).abs() <= 1e-14 && (ub - 1.0).abs() <= 1e-14;
        let mut total = 0.0_f64;
        if full_domain {
            for coeff in &self.coeffs {
                let c = coeff.eval_at(cond_x, params);
                let (w, dw_dc) = if self.squared_coeffs {
                    (c * c, 2.0 * c)
                } else {
                    (c, 1.0)
                };
                total += w * scale;
                if !grad_out.is_empty() {
                    coeff.accum_grad_at(cond_x, params, scale * dw_dc, grad_out);
                }
            }
            return Ok(total);
        }

        let m = n_c + 1; // d + 2 basis functions of degree d + 1
        let mut ba = vec![0.0_f64; m];
        let mut bb = vec![0.0_f64; m];
        bernstein_basis(d + 1, ua, &mut ba);
        bernstein_basis(d + 1, ub, &mut bb);

        // Suffix sums S_k = sum_{j=k+1}^{d+1} (B_{j,d+1}(ub) - B_{j,d+1}(ua))
        let mut suffix = 0.0_f64;
        for k in (0..n_c).rev() {
            suffix += bb[k + 1] - ba[k + 1];
            let ik = scale * suffix;
            let c = self.coeffs[k].eval_at(cond_x, params);
            let (w, dw_dc) = if self.squared_coeffs {
                (c * c, 2.0 * c)
            } else {
                (c, 1.0)
            };
            total += w * ik;
            if !grad_out.is_empty() {
                self.coeffs[k].accum_grad_at(cond_x, params, ik * dw_dc, grad_out);
            }
        }
        Ok(total)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        for c in &self.coeffs {
            c.collect_params(out);
        }
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        for c in &self.coeffs {
            c.collect_obs(out);
        }
    }
}

// ============================================================================
// 12. Chebychev (RooChebychev)
// ============================================================================

/// Chebyshev polynomial PDF (`RooChebychev`) on `[x_min, x_max]`:
/// $$g(x) = 1 + \sum_{k=0}^{d-1} c_k \, T_{k+1}(u), \qquad u = \frac{2x - (x_{\max} + x_{\min})}{x_{\max} - x_{\min}}.$$
#[derive(Debug, Clone, PartialEq)]
pub struct Chebychev {
    pub obs_idx: usize,
    pub x_min: f64,
    pub x_max: f64,
    pub coeffs: Vec<ParamRef>,
}

impl Chebychev {
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        if self.x_max <= self.x_min {
            return 0.0;
        }
        let xv = obs_val(x, self.obs_idx);
        if !xv.is_finite() {
            return 0.0;
        }
        let mid = 0.5 * (self.x_min + self.x_max);
        let half = 0.5 * (self.x_max - self.x_min);
        let u = (xv - mid) / half;

        let mut total = 1.0_f64;
        let mut t_prev = 1.0_f64; // T_0
        let mut t_curr = u; // T_1
        for (k, coeff) in self.coeffs.iter().enumerate() {
            let tk = if k == 0 {
                t_curr
            } else {
                let next = 2.0 * u * t_curr - t_prev;
                t_prev = t_curr;
                t_curr = next;
                next
            };
            let c = coeff.eval_at(x, params);
            total += c * tk;
            if !grad_out.is_empty() {
                coeff.accum_grad_at(x, params, tk, grad_out);
            }
        }
        total
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        if !self.x_min.is_finite() || !self.x_max.is_finite() || self.x_max <= self.x_min {
            return Err(format!(
                "invalid Chebychev range [{}, {}]",
                self.x_min, self.x_max
            ));
        }
        let mid = 0.5 * (self.x_min + self.x_max);
        let half = 0.5 * (self.x_max - self.x_min);
        let ua = (lo - mid) / half;
        let ub = (hi - mid) / half;

        // Constant term: int_{lo}^{hi} 1 dx = half * (ub - ua)
        let mut total = half * (ub - ua);
        let d = self.coeffs.len();
        if d == 0 {
            return Ok(total);
        }

        // Precompute T_0..=T_{d+1} at ua and ub for exact antiderivatives:
        // int T_1(u) du = 0.5 * u^2
        // int T_n(u) du = 0.5 * (T_{n+1}(u)/(n+1) - T_{n-1}(u)/(n-1)) for n >= 2
        let mut ta = vec![0.0_f64; d + 2];
        let mut tb = vec![0.0_f64; d + 2];
        ta[0] = 1.0;
        tb[0] = 1.0;
        ta[1] = ua;
        tb[1] = ub;
        for n in 2..=(d + 1) {
            ta[n] = 2.0 * ua * ta[n - 1] - ta[n - 2];
            tb[n] = 2.0 * ub * tb[n - 1] - tb[n - 2];
        }

        for (k, coeff) in self.coeffs.iter().enumerate() {
            let n = k + 1; // T_n
            let ik = if n == 1 {
                half * 0.5 * (ub * ub - ua * ua)
            } else {
                let np1 = (n + 1) as f64;
                let nm1 = (n - 1) as f64;
                let fb = 0.5 * (tb[n + 1] / np1 - tb[n - 1] / nm1);
                let fa = 0.5 * (ta[n + 1] / np1 - ta[n - 1] / nm1);
                half * (fb - fa)
            };
            let c = coeff.eval_at(cond_x, params);
            total += c * ik;
            if !grad_out.is_empty() {
                coeff.accum_grad_at(cond_x, params, ik, grad_out);
            }
        }
        Ok(total)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        for c in &self.coeffs {
            c.collect_params(out);
        }
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        for c in &self.coeffs {
            c.collect_obs(out);
        }
    }
}

// ============================================================================
// 13. Laurent (RooLaurent)
// ============================================================================

/// Laurent series PDF (`RooLaurent`):
/// $$g(x) = \sum_{k} c_k \, x^{-p_k} \qquad (x > 0).$$
///
/// Use [`Laurent::cms_diphoton`] for the standard CMS $H\to\gamma\gamma$ power sequence
/// $p \in \{4, 3, 5, 2, 6, 1, 7, \dots\}$.
#[derive(Debug, Clone, PartialEq)]
pub struct Laurent {
    pub obs_idx: usize,
    pub coeffs: Vec<ParamRef>,
    /// Positive powers $p_k$ in $x^{-p_k}$.
    pub powers: Vec<f64>,
}

impl Laurent {
    /// Standard CMS diphoton Laurent power sequence: `[4, 3, 5, 2, 6, 1, 7, ...]`.
    pub fn cms_default_powers(order: usize) -> Vec<f64> {
        let mut powers = Vec::with_capacity(order);
        for k in 0..order {
            let p = if k == 0 {
                4
            } else if k % 2 == 1 {
                4 - k.div_ceil(2) as isize
            } else {
                4 + (k / 2) as isize
            };
            powers.push(p as f64);
        }
        powers
    }

    /// Construct a CMS diphoton Laurent PDF with the standard alternating power sequence around $x^{-4}$.
    pub fn cms_diphoton(obs_idx: usize, coeffs: Vec<ParamRef>) -> Self {
        let powers = Self::cms_default_powers(coeffs.len());
        Self {
            obs_idx,
            coeffs,
            powers,
        }
    }

    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        if !xv.is_finite() || xv <= 0.0 || self.coeffs.len() != self.powers.len() {
            return 0.0;
        }
        let ln_x = xv.ln();
        let mut total = 0.0_f64;
        for (coeff, &p) in self.coeffs.iter().zip(&self.powers) {
            let basis = (-p * ln_x).exp();
            let c = coeff.eval_at(x, params);
            total += c * basis;
            if !grad_out.is_empty() {
                coeff.accum_grad_at(x, params, basis, grad_out);
            }
        }
        total
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        if lo <= 0.0 {
            return Err(format!("Laurent requires domain lo > 0, got [{lo}, {hi}]"));
        }
        if self.coeffs.len() != self.powers.len() {
            return Err(format!(
                "Laurent coeffs ({}) and powers ({}) length mismatch",
                self.coeffs.len(),
                self.powers.len()
            ));
        }
        let ln_a = lo.ln();
        let ln_b = hi.ln();
        let mut total = 0.0_f64;
        for (coeff, &p) in self.coeffs.iter().zip(&self.powers) {
            let (ik, _) = exp_integral_and_deriv(1.0 - p, ln_a, ln_b);
            let c = coeff.eval_at(cond_x, params);
            total += c * ik;
            if !grad_out.is_empty() {
                coeff.accum_grad_at(cond_x, params, ik, grad_out);
            }
        }
        Ok(total)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        for c in &self.coeffs {
            c.collect_params(out);
        }
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        for c in &self.coeffs {
            c.collect_obs(out);
        }
    }
}

// ============================================================================
// 14. Dijet (CMS EXO scouting / dijet family)
// ============================================================================

/// CMS EXO dijet / scouting background PDF family (2, 3, 4, or 5 parameters):
/// $$g(x) = (1 - u)^{p_1} \, u^{p_2 + p_3 \ln u + p_4 \ln^2 u + p_5 \ln^3 u}, \qquad u = \frac{x}{\sqrt{s}} \in (0, 1).$$
#[derive(Debug, Clone, PartialEq)]
pub struct Dijet {
    pub obs_idx: usize,
    /// Center-of-mass energy $\sqrt{s}$ in the same units as $x$ (e.g. `13000.0` GeV).
    pub sqrt_s: f64,
    /// 2 to 5 shape parameters $[p_1, p_2, (p_3), (p_4), (p_5)]$.
    pub params: Vec<ParamRef>,
}

impl Dijet {
    /// Evaluate `g(x)` given already-evaluated parameter slice `pv` (len 2..=5).
    #[inline]
    fn eval_raw(x: f64, sqrt_s: f64, pv: &[f64]) -> f64 {
        let u = x / sqrt_s;
        if u <= 0.0 || u >= 1.0 {
            return 0.0;
        }
        let l1 = (-u).ln_1p();
        let lu = u.ln();
        let mut exponent = pv[0] * l1;
        let mut lu_pow = lu;
        for &pk in &pv[1..] {
            exponent += pk * lu_pow;
            lu_pow *= lu;
        }
        exponent.exp()
    }

    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let np = self.params.len();
        if !(2..=5).contains(&np) || self.sqrt_s <= 0.0 || !self.sqrt_s.is_finite() {
            return 0.0;
        }
        let xv = obs_val(x, self.obs_idx);
        if !xv.is_finite() {
            return 0.0;
        }
        let u = xv / self.sqrt_s;
        if u <= 0.0 || u >= 1.0 {
            return 0.0;
        }
        let mut pv = [0.0_f64; 5];
        for (slot, p_ref) in pv.iter_mut().zip(&self.params) {
            *slot = p_ref.eval_at(x, params);
        }
        let l1 = (-u).ln_1p();
        let lu = u.ln();
        let mut exponent = pv[0] * l1;
        let mut lu_pow = lu;
        for &pk in &pv[1..np] {
            exponent += pk * lu_pow;
            lu_pow *= lu;
        }
        let val = exponent.exp();
        if !grad_out.is_empty() && val > 0.0 && val.is_finite() {
            self.params[0].accum_grad_at(x, params, val * l1, grad_out);
            let mut pow_lu = lu;
            for p_ref in &self.params[1..np] {
                p_ref.accum_grad_at(x, params, val * pow_lu, grad_out);
                pow_lu *= lu;
            }
        }
        val
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let np = self.params.len();
        if !(2..=5).contains(&np) {
            return Err(format!("Dijet expects 2..=5 parameters, got {np}"));
        }
        if !self.sqrt_s.is_finite() || self.sqrt_s <= 0.0 {
            return Err(format!("Dijet sqrt_s must be > 0, got {}", self.sqrt_s));
        }
        if lo <= 0.0 || hi >= self.sqrt_s {
            return Err(format!(
                "Dijet requires 0 < lo < hi < sqrt_s ({}), got [{lo}, {hi}]",
                self.sqrt_s
            ));
        }
        let mut pv = [0.0_f64; 5];
        for (k, (slot, p_ref)) in pv.iter_mut().zip(&self.params).enumerate() {
            let v = p_ref.eval_at(cond_x, params);
            if !v.is_finite() {
                return Err(format!("Dijet parameter p{} is non-finite: {v}", k + 1));
            }
            *slot = v;
        }

        // Integrate in log-space t = ln(x) so steeply falling spectra become smooth.
        let lt_lo = lo.ln();
        let lt_hi = hi.ln();
        let want_grad = !grad_out.is_empty();
        let n_extra = if want_grad { np } else { 0 };
        let sqrt_s = self.sqrt_s;

        let cfg = QuadConfig {
            rtol: 1e-11,
            atol: 1e-13,
            max_depth: 12,
        };
        let (z, ext) = adaptive_integrate_vec(lt_lo, lt_hi, n_extra, cfg, &[], |lt, out| {
            let xv = lt.exp();
            let u = xv / sqrt_s;
            let l1 = (-u).ln_1p();
            let lu = u.ln();
            let val = Self::eval_raw(xv, sqrt_s, &pv[..np]) * xv; // Jacobian dx/dt = x
            if want_grad {
                out[0] = val * l1;
                let mut pow_lu = lu;
                for slot in &mut out[1..np] {
                    *slot = val * pow_lu;
                    pow_lu *= lu;
                }
            }
            val
        })?;

        if want_grad {
            for (p_ref, &g) in self.params.iter().zip(&ext) {
                p_ref.accum_grad_at(cond_x, params, g, grad_out);
            }
        }
        Ok(z)
    }

    /// Fast 32-pt log-space Gauss–Legendre value-only helper (exposed for diagnostics/benchmarks).
    pub fn integral_gl32(&self, lo: f64, hi: f64, params: &[f64]) -> Result<f64, String> {
        let np = self.params.len();
        if !(2..=5).contains(&np) || lo <= 0.0 || hi >= self.sqrt_s {
            return Err("invalid Dijet configuration for GL32".into());
        }
        let mut pv = [0.0_f64; 5];
        for (slot, p_ref) in pv.iter_mut().zip(&self.params) {
            *slot = p_ref.eval_at(&[], params);
        }
        Ok(gauss_legendre_32(lo.ln(), hi.ln(), |lt| {
            let xv = lt.exp();
            Self::eval_raw(xv, self.sqrt_s, &pv[..np]) * xv
        }))
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        for p in &self.params {
            p.collect_params(out);
        }
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        for p in &self.params {
            p.collect_obs(out);
        }
    }
}

// ============================================================================
// 15. BifurGauss (RooBifurGauss)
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
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        let mu = self.mean.eval_at(x, params);
        let sl = self.sigma_l.eval_at(x, params);
        let sr = self.sigma_r.eval_at(x, params);
        if !xv.is_finite()
            || !mu.is_finite()
            || !sl.is_finite()
            || !sr.is_finite()
            || sl <= 0.0
            || sr <= 0.0
        {
            return 0.0;
        }
        if xv < mu {
            let inv_s = 1.0 / sl;
            let t = (xv - mu) * inv_s;
            let val = (-0.5 * t * t).exp();
            if !grad_out.is_empty() && val > 0.0 {
                self.mean.accum_grad_at(x, params, val * t * inv_s, grad_out);
                self.sigma_l
                    .accum_grad_at(x, params, val * t * t * inv_s, grad_out);
            }
            val
        } else {
            let inv_s = 1.0 / sr;
            let t = (xv - mu) * inv_s;
            let val = (-0.5 * t * t).exp();
            if !grad_out.is_empty() && val > 0.0 {
                self.mean.accum_grad_at(x, params, val * t * inv_s, grad_out);
                self.sigma_r
                    .accum_grad_at(x, params, val * t * t * inv_s, grad_out);
            }
            val
        }
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let mu = self.mean.eval_at(cond_x, params);
        let sl = self.sigma_l.eval_at(cond_x, params);
        let sr = self.sigma_r.eval_at(cond_x, params);
        if !sl.is_finite() || sl <= 0.0 || !sr.is_finite() || sr <= 0.0 {
            return Err(format!(
                "BifurGauss sigma_l/sigma_r must be > 0, got ({sl}, {sr})"
            ));
        }
        if !mu.is_finite() {
            return Err(format!("BifurGauss mean is non-finite: {mu}"));
        }

        let mut z = 0.0_f64;
        let mut dsl = 0.0_f64;
        let mut dsr = 0.0_f64;

        if lo < mu {
            let inv_sl = 1.0 / sl;
            let hi_l = hi.min(mu);
            let ta = (lo - mu) * inv_sl;
            let tb = (hi_l - mu) * inv_sl;
            let il = sl * SQRT_PI_OVER_2 * erf_diff(ta * INV_SQRT_2, tb * INV_SQRT_2);
            z += il;
            if !grad_out.is_empty() {
                let ga = (-0.5 * ta * ta).exp();
                let gb = (-0.5 * tb * tb).exp();
                dsl = il * inv_sl + ta * ga - tb * gb;
            }
        }
        if hi > mu {
            let inv_sr = 1.0 / sr;
            let lo_r = lo.max(mu);
            let ta = (lo_r - mu) * inv_sr;
            let tb = (hi - mu) * inv_sr;
            let ir = sr * SQRT_PI_OVER_2 * erf_diff(ta * INV_SQRT_2, tb * INV_SQRT_2);
            z += ir;
            if !grad_out.is_empty() {
                let ga = (-0.5 * ta * ta).exp();
                let gb = (-0.5 * tb * tb).exp();
                dsr = ir * inv_sr + ta * ga - tb * gb;
            }
        }

        if !grad_out.is_empty() {
            let g_at = |xv: f64| -> f64 {
                let s = if xv < mu { sl } else { sr };
                let t = (xv - mu) / s;
                (-0.5 * t * t).exp()
            };
            // Leibniz boundary terms at x = mu cancel identically since g_L(mu) = g_R(mu) = 1.
            let dmu = g_at(lo) - g_at(hi);
            self.mean.accum_grad_at(cond_x, params, dmu, grad_out);
            self.sigma_l.accum_grad_at(cond_x, params, dsl, grad_out);
            self.sigma_r.accum_grad_at(cond_x, params, dsr, grad_out);
        }
        Ok(z)
    }

    pub fn sample_1d(
        &self,
        cond_x: &[f64],
        lo: f64,
        hi: f64,
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<f64>, String> {
        let mu = self.mean.eval_at(cond_x, params);
        let sl = self.sigma_l.eval_at(cond_x, params);
        let sr = self.sigma_r.eval_at(cond_x, params);
        if !mu.is_finite() || !sl.is_finite() || sl <= 0.0 || !sr.is_finite() || sr <= 0.0 {
            return Err(format!(
                "invalid BifurGauss parameters mu={mu}, sigma_l={sl}, sigma_r={sr}"
            ));
        }
        let il = if lo < mu {
            let ta = (lo - mu) / sl;
            let tb = (hi.min(mu) - mu) / sl;
            sl * SQRT_PI_OVER_2 * erf_diff(ta * INV_SQRT_2, tb * INV_SQRT_2)
        } else {
            0.0
        };
        let ir = if hi > mu {
            let ta = (lo.max(mu) - mu) / sr;
            let tb = (hi - mu) / sr;
            sr * SQRT_PI_OVER_2 * erf_diff(ta * INV_SQRT_2, tb * INV_SQRT_2)
        } else {
            0.0
        };
        let total = il + ir;
        if !(total > 0.0 && total.is_finite()) {
            return Err(format!(
                "BifurGauss has zero probability mass on [{lo}, {hi}]"
            ));
        }
        let p_left = il / total;
        let g_left = Gaussian {
            obs_idx: self.obs_idx,
            mean: ParamRef::Const(mu),
            sigma: ParamRef::Const(sl),
        };
        let g_right = Gaussian {
            obs_idx: self.obs_idx,
            mean: ParamRef::Const(mu),
            sigma: ParamRef::Const(sr),
        };
        let mut n_left = 0usize;
        for _ in 0..n {
            if rng.uniform() < p_left {
                n_left += 1;
            }
        }
        let n_right = n - n_left;
        let mut left_draws = if n_left > 0 {
            g_left.sample_1d(&[], lo, hi.min(mu), &[], n_left, rng)?
        } else {
            Vec::new()
        };
        let mut right_draws = if n_right > 0 {
            g_right.sample_1d(&[], lo.max(mu), hi, &[], n_right, rng)?
        } else {
            Vec::new()
        };
        // Interleave deterministically by drawing a random Fisher-Yates shuffle.
        left_draws.append(&mut right_draws);
        for i in (1..left_draws.len()).rev() {
            let j = (rng.uniform() * ((i + 1) as f64)) as usize;
            let j = j.min(i);
            left_draws.swap(i, j);
        }
        Ok(left_draws)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.mean.collect_params(out);
        self.sigma_l.collect_params(out);
        self.sigma_r.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.mean.collect_obs(out);
        self.sigma_l.collect_obs(out);
        self.sigma_r.collect_obs(out);
    }

    pub fn hints(&self, cond_x: &[f64], params: &[f64]) -> Vec<f64> {
        let mu = self.mean.eval_at(cond_x, params);
        let sl = self.sigma_l.eval_at(cond_x, params).abs();
        let sr = self.sigma_r.eval_at(cond_x, params).abs();
        vec![mu - 3.0 * sl, mu - sl, mu, mu + sr, mu + 3.0 * sr]
    }
}

// ============================================================================
// 16. Uniform (RooUniform)
// ============================================================================

/// Flat normalized uniform PDF (`RooUniform`) over one or more observables.
#[derive(Debug, Clone, PartialEq)]
pub struct Uniform {
    pub obs_indices: Vec<usize>,
}

impl Uniform {
    /// Convenience constructor for a 1D uniform PDF on `obs_idx`.
    pub fn new_1d(obs_idx: usize) -> Self {
        Self {
            obs_indices: vec![obs_idx],
        }
    }

    pub fn eval_unnorm_and_grad(&self, x: &[f64], _params: &[f64], _grad_out: &mut [f64]) -> f64 {
        for &oi in &self.obs_indices {
            if !obs_val(x, oi).is_finite() {
                return 0.0;
            }
        }
        1.0
    }

    pub fn integral_and_grad_at(
        &self,
        _cond_x: &[f64],
        domain: &[(f64, f64)],
        _params: &[f64],
        _grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let mut vol = 1.0_f64;
        for &oi in &self.obs_indices {
            let (lo, hi) = domain_1d(domain, oi)?;
            vol *= hi - lo;
        }
        Ok(vol)
    }

    pub fn sample(
        &self,
        domain: &[(f64, f64)],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<Vec<f64>>, String> {
        let mut out = vec![vec![0.0; n]; domain.len()];
        for &oi in &self.obs_indices {
            let (lo, hi) = domain_1d(domain, oi)?;
            let span = hi - lo;
            for slot in &mut out[oi] {
                *slot = lo + rng.uniform() * span;
            }
        }
        Ok(out)
    }

    pub fn sample_1d(&self, lo: f64, hi: f64, n: usize, rng: &mut Rng) -> Result<Vec<f64>, String> {
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return Err(format!("invalid Uniform sampling interval [{lo}, {hi}]"));
        }
        let span = hi - lo;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(lo + rng.uniform() * span);
        }
        Ok(out)
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.extend_from_slice(&self.obs_indices);
    }
}

// ============================================================================
// 17. Gamma (RooGamma)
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

#[inline]
fn gamma_density_raw(x: f64, gamma: f64, beta: f64, mu: f64) -> f64 {
    let y = x - mu;
    if y < 0.0 {
        return 0.0;
    }
    if y == 0.0 {
        return if (gamma - 1.0).abs() == 0.0 {
            1.0 / beta
        } else {
            0.0
        };
    }
    let u = y / beta;
    let log_u = u.ln();
    let val = ((gamma - 1.0) * log_u - u - ln_gamma(gamma)).exp() / beta;
    if val.is_finite() {
        val
    } else {
        0.0
    }
}

impl Gamma {
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        let gamma = self.gamma.eval_at(x, params);
        let beta = self.beta.eval_at(x, params);
        let mu = self.mu.eval_at(x, params);
        if !xv.is_finite()
            || !gamma.is_finite()
            || !beta.is_finite()
            || !mu.is_finite()
            || gamma <= 0.0
            || beta <= 0.0
        {
            return 0.0;
        }
        let y = xv - mu;
        if y <= 0.0 {
            if y == 0.0 && gamma == 1.0 {
                let val = 1.0 / beta;
                if !grad_out.is_empty() {
                    self.beta
                        .accum_grad_at(x, params, -val / beta, grad_out);
                }
                return val;
            }
            return 0.0;
        }
        let u = y / beta;
        let ln_u = u.ln();
        let val = ((gamma - 1.0) * ln_u - u - ln_gamma(gamma)).exp() / beta;
        if !val.is_finite() {
            return 0.0;
        }
        if !grad_out.is_empty() && val > 0.0 {
            let d_gamma = val * (ln_u - digamma(gamma));
            let d_beta = val * (u - gamma) / beta;
            let d_mu = val * (1.0 / beta - (gamma - 1.0) / y);
            self.gamma.accum_grad_at(x, params, d_gamma, grad_out);
            self.beta.accum_grad_at(x, params, d_beta, grad_out);
            self.mu.accum_grad_at(x, params, d_mu, grad_out);
        }
        val
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let gamma = self.gamma.eval_at(cond_x, params);
        let beta = self.beta.eval_at(cond_x, params);
        let mu = self.mu.eval_at(cond_x, params);
        if !gamma.is_finite() || gamma <= 0.0 {
            return Err(format!("Gamma shape gamma must be > 0, got {gamma}"));
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err(format!("Gamma scale beta must be > 0, got {beta}"));
        }
        if !mu.is_finite() {
            return Err(format!("Gamma shift mu is non-finite: {mu}"));
        }

        let a = lo.max(mu);
        let b = hi;
        if b <= a {
            return Ok(0.0);
        }
        let ua = ((a - mu) / beta).max(0.0);
        let ub = (b - mu) / beta;
        let z = if ub <= 0.0 {
            0.0
        } else if ua <= 0.0 {
            gamma_lr(gamma, ub).max(0.0)
        } else if ua > gamma {
            (gamma_ur(gamma, ua) - gamma_ur(gamma, ub)).max(0.0)
        } else {
            (gamma_lr(gamma, ub) - gamma_lr(gamma, ua)).max(0.0)
        };

        if !grad_out.is_empty() {
            let ga = if lo > mu {
                gamma_density_raw(a, gamma, beta, mu)
            } else {
                0.0
            };
            let gb = gamma_density_raw(b, gamma, beta, mu);
            let d_mu = ga - gb;
            let d_beta = (if lo > mu { (a - mu) * ga / beta } else { 0.0 })
                - (b - mu) * gb / beta;
            self.mu.accum_grad_at(cond_x, params, d_mu, grad_out);
            self.beta.accum_grad_at(cond_x, params, d_beta, grad_out);

            if !matches!(self.gamma, ParamRef::Const(_) | ParamRef::Obs(_)) {
                let u_cap = gamma + 40.0 * gamma.sqrt().max(1.0) + 60.0;
                let ub_eff = ub.min(u_cap);
                let d_gamma = if ub_eff > ua {
                    // Use power substitution u = t^p near 0 when gamma < 1.5 so integrand is smooth.
                    let p = if ua < 1e-3 && gamma < 1.5 {
                        (2.0 / gamma).max(1.0)
                    } else {
                        1.0
                    };
                    let ta = ua.powf(1.0 / p);
                    let tb = ub_eff.powf(1.0 / p);
                    let u_mode = (gamma - 1.0).max(0.0);
                    let t_mode = u_mode.powf(1.0 / p);
                    let t_scale = (gamma.sqrt().max(0.25)
                        / (p * u_mode.max(1e-2).powf(1.0 - 1.0 / p)))
                    .max(1e-6 * (tb - ta));
                    let edges = graded_mesh_edges_params(
                        ta,
                        tb,
                        16,
                        &[(t_mode, t_scale)],
                        &[],
                        0.5,
                        10.0,
                        1.5,
                    );
                    let psi_g = digamma(gamma);
                    let lg_g = ln_gamma(gamma);
                    let cfg = QuadConfig {
                        rtol: 1e-10,
                        atol: 1e-14,
                        max_depth: 16,
                    };
                    let (dg, _) = adaptive_integrate_vec(ta, tb, 0, cfg, &edges, |t, _| {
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
                    dg
                } else {
                    0.0
                };
                self.gamma.accum_grad_at(cond_x, params, d_gamma, grad_out);
            }
        }
        Ok(z)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.gamma.collect_params(out);
        self.beta.collect_params(out);
        self.mu.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.gamma.collect_obs(out);
        self.beta.collect_obs(out);
        self.mu.collect_obs(out);
    }

    pub fn hints(&self, cond_x: &[f64], params: &[f64]) -> Vec<f64> {
        let gamma = self.gamma.eval_at(cond_x, params);
        let beta = self.beta.eval_at(cond_x, params).abs();
        let mu = self.mu.eval_at(cond_x, params);
        let mode = mu + (gamma - 1.0).max(0.0) * beta;
        let sd = beta * gamma.max(1e-6).sqrt();
        vec![mu, mode, mode + sd, mode + 3.0 * sd]
    }
}

// ============================================================================
// 18. Poisson (RooPoisson / SimplePoissonConstraint)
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
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        let mu = self.mean.eval_at(x, params);
        if !xv.is_finite() || !mu.is_finite() {
            return 0.0;
        }
        if mu < 0.0 && self.protect_negative {
            return 0.0;
        }
        let k = if self.no_rounding { xv } else { xv.floor() };
        if k < 0.0 || mu < 0.0 {
            return 0.0;
        }
        let (val, dmu) = poisson_pmf_and_dmu(k, mu);
        if !grad_out.is_empty() && dmu != 0.0 && dmu.is_finite() {
            self.mean.accum_grad_at(x, params, dmu, grad_out);
        }
        val
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let mu = self.mean.eval_at(cond_x, params);
        if !mu.is_finite() || mu < 0.0 {
            return Err(format!("Poisson mean must be finite >= 0, got {mu}"));
        }
        let a = lo.max(0.0);
        let b = hi;
        if b <= a {
            return Ok(0.0);
        }

        if !self.no_rounding {
            // Exact O(1) integral of piecewise-constant step function P(floor(x); mu) on [a, b].
            let k0 = a.floor();
            let k1 = b.floor();
            let (z, dmu) = if k0 == k1 {
                let (p, dp) = poisson_pmf_and_dmu(k0, mu);
                let w = b - a;
                (w * p, w * dp)
            } else {
                let w_l = (k0 + 1.0) - a;
                let (p0, dp0) = poisson_pmf_and_dmu(k0, mu);
                let mut sum_z = w_l * p0;
                let mut sum_d = w_l * dp0;

                if k1 >= k0 + 2.0 {
                    let ka = k0 + 1.0;
                    let kb = k1 - 1.0;
                    let mid_z = if mu == 0.0 {
                        0.0
                    } else if ka == 0.0 {
                        gamma_ur(kb + 1.0, mu)
                    } else if ka > mu {
                        (gamma_lr(ka, mu) - gamma_lr(kb + 1.0, mu)).max(0.0)
                    } else {
                        (gamma_ur(kb + 1.0, mu) - gamma_ur(ka, mu)).max(0.0)
                    };
                    // Exact telescoping derivative: d/dmu sum_{k=ka}^{kb} P(k; mu) = P(ka - 1; mu) - P(kb; mu).
                    let mid_d = (if ka > 0.0 {
                        poisson_pmf_and_dmu(ka - 1.0, mu).0
                    } else {
                        0.0
                    }) - poisson_pmf_and_dmu(kb, mu).0;
                    sum_z += mid_z;
                    sum_d += mid_d;
                }

                let w_r = b - k1;
                if w_r > 0.0 {
                    let (p1, dp1) = poisson_pmf_and_dmu(k1, mu);
                    sum_z += w_r * p1;
                    sum_d += w_r * dp1;
                }
                (sum_z, sum_d)
            };
            if !grad_out.is_empty() && dmu != 0.0 && dmu.is_finite() {
                self.mean.accum_grad_at(cond_x, params, dmu, grad_out);
            }
            return Ok(z);
        }

        // Continuous (no_rounding = true) integral via graded adaptive Gauss-Kronrod quadrature.
        if mu == 0.0 {
            return Ok(0.0);
        }
        let b_eff = b.min(mu + 40.0 * mu.sqrt().max(1.0) + 60.0);
        if b_eff <= a {
            return Ok(0.0);
        }
        let want_grad = !grad_out.is_empty();
        let scale = mu.sqrt().max(1.0);
        let edges = graded_mesh_edges_params(a, b_eff, 16, &[(mu, scale)], &[], 0.5, 10.0, 1.5);
        let cfg = QuadConfig {
            rtol: 1e-10,
            atol: 1e-14,
            max_depth: 16,
        };
        let (z, ext) = adaptive_integrate_vec(
            a,
            b_eff,
            usize::from(want_grad),
            cfg,
            &edges,
            |xv, out| {
                let (v, dv) = poisson_pmf_and_dmu(xv, mu);
                if want_grad {
                    out[0] = dv;
                }
                v
            },
        )?;
        if want_grad {
            self.mean.accum_grad_at(cond_x, params, ext[0], grad_out);
        }
        Ok(z)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.mean.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.mean.collect_obs(out);
    }

    pub fn hints(&self, cond_x: &[f64], params: &[f64]) -> Vec<f64> {
        let mu = self.mean.eval_at(cond_x, params).max(0.0);
        let s = mu.sqrt().max(1.0);
        vec![(mu - 3.0 * s).max(0.0), (mu - s).max(0.0), mu, mu + s, mu + 3.0 * s]
    }
}
