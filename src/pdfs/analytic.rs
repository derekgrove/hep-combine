//! Core 1D analytic PDFs matching CMS Combine / RooFit conventions, with exact analytic (or
//! high-accuracy adaptive Gauss–Kronrod) normalization integrals and exact parameter gradients.

use std::f64::consts::PI;

use statrs::function::gamma::{digamma, gamma_lr, gamma_ur, ln_gamma};

use super::special::{
    adaptive_integrate_vec, erf_diff, erf_inv, exp_integral_and_deriv, faddeeva_and_deriv,
    gauss_legendre_32, graded_mesh_edges_params, landau_pdf_and_deriv, landau_pdf_deriv_cdf,
    QuadConfig, INV_SQRT_2, SQRT_2PI, SQRT_PI, SQRT_PI_OVER_2,
};
use super::{validate_batch_columns, ParamRef};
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
    #[inline]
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
            return Err(format!(
                "invalid Gaussian parameters mu={mu}, sigma={sigma}"
            ));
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
                        return Err(
                            "Gaussian extreme-tail sampling exceeded iteration limit".into()
                        );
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
                        return Err(
                            "Gaussian extreme-tail sampling exceeded iteration limit".into()
                        );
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
fn cb_tail_integral_and_derivs(s_lo: f64, s_hi: f64, a: f64, n: f64) -> (f64, f64, f64, f64, f64) {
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
        if sigma == 0.0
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
        // RooCBShape mirrors the tail when sigma < 0 via signed t = (x - mu) / sigma.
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
        if !sigma.is_finite() || sigma == 0.0 {
            return Err(format!("CrystalBall sigma must be non-zero, got {sigma}"));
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

        // Mirror RooCBShape: signed sigma flips the tail side identically to flipping alpha.
        let sgn_alpha = if alpha > 0.0 { 1.0 } else { -1.0 };
        let sgn_sigma = if sigma > 0.0 { 1.0 } else { -1.0 };
        let sgn_eff = sgn_alpha * sgn_sigma;
        let abs_sigma = sigma.abs();
        let a = alpha.abs();
        let inv_abs_s = 1.0 / abs_sigma;
        let (s_lo, s_hi) = if sgn_eff > 0.0 {
            ((lo - mu) * inv_abs_s, (hi - mu) * inv_abs_s)
        } else {
            (-(hi - mu) * inv_abs_s, -(lo - mu) * inv_abs_s)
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

        let z = abs_sigma * i_total;
        if !grad_out.is_empty() {
            // dZ/dmu = -sgn_eff * (d_slo + d_shi)
            // dZ/d|sigma| = i_total - (d_slo * s_lo + d_shi * s_hi), d|sigma|/dsigma = sgn_sigma
            let dmu = -sgn_eff * (d_slo + d_shi);
            let dsigma = sgn_sigma * (i_total - (d_slo * s_lo + d_shi * s_hi));
            let dalpha = abs_sigma * sgn_alpha * d_a;
            let dn = abs_sigma * d_n;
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
/// Matches RooFit `RooVoigtian` by using `|width|` and `|sigma|` with exact chain-rule signs.
#[inline]
fn voigt_eval_partials(x: f64, mu: f64, width: f64, sigma: f64) -> (f64, f64, f64, f64) {
    if !x.is_finite()
        || !mu.is_finite()
        || !width.is_finite()
        || !sigma.is_finite()
        || (width == 0.0 && sigma == 0.0)
    {
        return (0.0, 0.0, 0.0, 0.0);
    }

    let sgn_w = if width >= 0.0 { 1.0 } else { -1.0 };
    let sgn_s = if sigma >= 0.0 { 1.0 } else { -1.0 };
    let width = width.abs();
    let sigma = sigma.abs();

    // Pure Cauchy limit: sigma == 0 (or negligible sigma / width < 1e-8).
    if sigma == 0.0 || (width > 0.0 && sigma <= 1e-8 * width) {
        let d = x - mu;
        let h = 0.5 * width;
        let denom = d * d + h * h;
        let inv_d = 1.0 / denom;
        let val = (h / PI) * inv_d;
        let dmu = 2.0 * d * val * inv_d;
        // d/dwidth [ (width / (2*pi)) / (d^2 + width^2/4) ] = (d^2 - h^2) / (2*pi * denom^2)
        let dwidth = sgn_w * (d * d - h * h) / (2.0 * PI * denom * denom);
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
    (val, dmu, dwidth, sgn_s * dsigma_abs)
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
        if width == 0.0 && sigma == 0.0 {
            return Err(format!(
                "Voigtian requires width and sigma not both 0; got width={width}, sigma={sigma}"
            ));
        }
        let sgn_w = if width >= 0.0 { 1.0 } else { -1.0 };
        let sgn_s = if sigma >= 0.0 { 1.0 } else { -1.0 };
        let width = width.abs();
        let sigma = sigma.abs();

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
                let dwidth = sgn_w * ((lo - mu) * va - (hi - mu) * vb) / width;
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
                let dsigma = sgn_s * ((lo - mu) * va - (hi - mu) * vb) * inv_s;
                self.mean.accum_grad_at(cond_x, params, dmu, grad_out);
                self.sigma.accum_grad_at(cond_x, params, dsigma, grad_out);
                if !matches!(self.width, ParamRef::Const(_) | ParamRef::Obs(_)) {
                    // Exact FTC from Cauchy–Riemann on w(z):
                    // dV/dGamma = -1/2 * d/dx [ Im[w(z)] / (sigma * sqrt(2*pi)) ]
                    let ((_, wi_lo), _) = faddeeva_and_deriv(ta * INV_SQRT_2, 0.0);
                    let ((_, wi_hi), _) = faddeeva_and_deriv(tb * INV_SQRT_2, 0.0);
                    let dwidth = sgn_w * (wi_lo - wi_hi) / (2.0 * sigma * SQRT_2PI);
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
        let (z, _) = adaptive_integrate_vec(lo, hi, 0, QuadConfig::default(), &bps, |xv, _| {
            voigt_eval_partials(xv, mu, width, sigma).0
        })?;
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
            let dwidth = sgn_w * 0.5 * (wi_a - wi_b) * norm;
            let dsigma = sgn_s * sigma * (dmu_a - dmu_b);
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
            self.mean.accum_grad_at(x, params, 2.0 * d * v2, grad_out);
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
        // Substitution u = 1 - (x/m0)^2 in [u_b, u_a]:
        // Z = (m0^2 / 2) * int_{u_b}^{u_a} u^p exp(c u) du
        //   = m0^2 * int_{s_b}^{s_a} s^{2p + 1} exp(c s^2) ds  (s = sqrt(u)).
        let ua = (((m0 - a) / m0) * (1.0 + a / m0)).max(0.0);
        let ub = (((m0 - b) / m0) * (1.0 + b / m0)).max(0.0);
        let want_grad = !grad_out.is_empty();

        // For -1 < p < 0 (`EXT-43.15`), u^p has an integrable algebraic singularity at u = 0
        // (x = m0). Handle it to machine precision by splitting at `u_cut` where |c|*u <= 1e-3:
        // - on [u_b, u_cut]: integrate the 10-term Taylor expansion of exp(c u) analytically
        //   (exact for all p > -1, even p = -0.999999, with exact d/dc and d/dp derivatives);
        // - on [u_cut, u_a]: integrate smoothly in log space u = u_a * exp(-y), y in [0, ln(u_a/u_cut)].
        let (int_val, ext) = if p < 0.0 {
            let alpha = p + 1.0; // > 0
            let u_cut = ua.min(ub.max(1e-3 / c.abs().max(1.0)));

            // 1. Exact analytic Taylor series on [ub, u_cut].
            let mut tail_i = 0.0_f64;
            let mut tail_c = 0.0_f64;
            let mut tail_p = 0.0_f64;
            let mut ck_over_kfact = 1.0_f64;
            let ln_ucut = if u_cut > 0.0 { u_cut.ln() } else { 0.0 };
            let ln_ub = if ub > 0.0 { ub.ln() } else { 0.0 };
            for k in 0..10usize {
                let ak = alpha + k as f64;
                let t_hi = if u_cut > 0.0 { u_cut.powf(ak) } else { 0.0 };
                let t_lo = if ub > 0.0 { ub.powf(ak) } else { 0.0 };
                let term = (t_hi - t_lo) / ak;
                tail_i += ck_over_kfact * term;
                if want_grad {
                    let d_hi = if u_cut > 0.0 {
                        t_hi * (ak * ln_ucut - 1.0) / (ak * ak)
                    } else {
                        0.0
                    };
                    let d_lo = if ub > 0.0 {
                        t_lo * (ak * ln_ub - 1.0) / (ak * ak)
                    } else {
                        0.0
                    };
                    tail_p += ck_over_kfact * (d_hi - d_lo);
                }
                ck_over_kfact *= c / ((k + 1) as f64);
            }
            if want_grad {
                // Compute tail_c cleanly with zero division by c (works identically when c == 0).
                let mut coeff_c = 1.0_f64;
                for k in 1..10usize {
                    let ak = alpha + k as f64;
                    let t_hi = if u_cut > 0.0 { u_cut.powf(ak) } else { 0.0 };
                    let t_lo = if ub > 0.0 { ub.powf(ak) } else { 0.0 };
                    tail_c += coeff_c * (t_hi - t_lo) / ak;
                    coeff_c *= c / (k as f64);
                }
            }

            // 2. Smooth log-space adaptive quadrature on [u_cut, ua].
            let (bulk_i, bulk_c, bulk_p) = if ua > u_cut && u_cut > 0.0 {
                let ymax = (ua / u_cut).ln();
                let ln_ua = ua.ln();
                let ua_alpha = ua.powf(alpha);
                let n_extra = if want_grad { 2 } else { 0 };
                let (bi, bext) = adaptive_integrate_vec(
                    0.0,
                    ymax,
                    n_extra,
                    QuadConfig::default(),
                    &[],
                    |y, out| {
                        let u = ua * (-y).exp();
                        let val = (-alpha * y + c * u).exp();
                        if want_grad {
                            out[0] = val * u;
                            out[1] = val * (ln_ua - y);
                        }
                        val
                    },
                )?;
                if want_grad {
                    (ua_alpha * bi, ua_alpha * bext[0], ua_alpha * bext[1])
                } else {
                    (ua_alpha * bi, 0.0, 0.0)
                }
            } else {
                (0.0, 0.0, 0.0)
            };

            // Convert from `int u^p exp(c u) du` to `2 * int s^{2p+1} exp(c s^2) ds` convention
            // (`z = m0^2 * int_val`, so `int_val = 0.5 * int_u`).
            (
                0.5 * (tail_i + bulk_i),
                if want_grad {
                    vec![0.5 * (tail_c + bulk_c), 0.5 * (tail_p + bulk_p)]
                } else {
                    Vec::new()
                },
            )
        } else {
            let sa = ua.sqrt();
            let sb = ub.sqrt();
            let exp_s = 2.0 * p + 1.0;

            // Smooth polynomial-in-s only when 2*p is an integer (e.g. standard p = 0.5) or bounded away from s = 0.
            let smooth_gl32 =
                c.abs() <= 50.0 && (sb > 0.0 || (2.0 * p - (2.0 * p).round()).abs() < 1e-12);
            if smooth_gl32 {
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
            }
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
    #[inline]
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
            return Err(format!(
                "PowerLaw sampling requires lo > 0, got [{lo}, {hi}]"
            ));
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
/// where $w_k = c_k^2$ if `squared_coeffs` is true (optional hep-combine non-negative
/// parameterization; note that RooFit `RooBernstein` and Combine `RooBernsteinFast` use linear
/// weights $w_k = c_k$, i.e. `squared_coeffs: false`), else $w_k = c_k$.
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
// 13. Laurent (hep-combine native Laurent series; flashgg uses RooAddPdf of RooPower)
// ============================================================================

/// Laurent series PDF (hep-combine native parameterization; note that RooFit/Combine have no
/// `RooLaurent` class — CMS flashgg builds Laurent backgrounds as a `RooAddPdf` of `RooPower`
/// components with recursive fractions):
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

/// Dijet / scouting background PDF family (2, 3, 4, or 5 parameters):
/// $$g(x) = (1 - u)^{p_1} \, u^{+(p_2 + p_3 \ln u + p_4 \ln^2 u + p_5 \ln^3 u)}, \qquad u = \frac{x}{\sqrt{s}} \in (0, 1).$$
///
/// **Sign convention:** This struct places $+p_2 + p_3 \ln u + \dots$ in the numerator exponent
/// (so falling dijet spectra have $p_2 < 0$), whereas the CMS EXO dijet parameterization is
/// commonly written $(1 - u)^{p_1} / u^{p_2 + p_3 \ln u + \dots}$ with opposite signs on
/// $p_2, p_3, \dots$ (negate $p_2, \dots, p_5$ when converting between conventions).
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
                self.mean
                    .accum_grad_at(x, params, val * t * inv_s, grad_out);
                self.sigma_l
                    .accum_grad_at(x, params, val * t * t * inv_s, grad_out);
            }
            val
        } else {
            let inv_s = 1.0 / sr;
            let t = (xv - mu) * inv_s;
            let val = (-0.5 * t * t).exp();
            if !grad_out.is_empty() && val > 0.0 {
                self.mean
                    .accum_grad_at(x, params, val * t * inv_s, grad_out);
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
                    self.beta.accum_grad_at(x, params, -val / beta, grad_out);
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
            let d_beta = (if lo > mu { (a - mu) * ga / beta } else { 0.0 }) - (b - mu) * gb / beta;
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
            // Matches RooFit `RooPoisson::evaluate()`: return 1e-3 under protectNegative.
            return 1e-3;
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
        if !mu.is_finite() || (mu < 0.0 && !self.protect_negative) {
            return Err(format!("Poisson mean must be finite >= 0, got {mu}"));
        }
        let a = lo.max(0.0);
        let b = hi;
        if b < a {
            return Ok(0.0);
        }

        if mu < 0.0 && self.protect_negative {
            if !self.no_rounding {
                let k_lo = a.ceil();
                let k_hi = b.floor();
                return Ok(if k_hi >= k_lo {
                    (k_hi - k_lo + 1.0) * 1e-3
                } else {
                    0.0
                });
            }
            return Ok((b - a).max(0.0) * 1e-3);
        }

        if !self.no_rounding {
            // Exact discrete sum over integers k in ceil(lo.max(0))..=floor(hi),
            // matching RooFit `RooPoisson::analyticalIntegral` (including the upper endpoint k = floor(hi)).
            let k_lo = a.ceil();
            let k_hi = b.floor();
            if k_hi < k_lo {
                return Ok(0.0);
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
            let dmu = (if k_lo > 0.0 {
                poisson_pmf_and_dmu(k_lo - 1.0, mu).0
            } else {
                0.0
            }) - poisson_pmf_and_dmu(k_hi, mu).0;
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
        let (z, ext) =
            adaptive_integrate_vec(a, b_eff, usize::from(want_grad), cfg, &edges, |xv, out| {
                let (v, dv) = poisson_pmf_and_dmu(xv, mu);
                if want_grad {
                    out[0] = dv;
                }
                v
            })?;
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
        vec![
            (mu - 3.0 * s).max(0.0),
            (mu - s).max(0.0),
            mu,
            mu + s,
            mu + 3.0 * s,
        ]
    }
}

// ============================================================================
// 19. FastVerticalInterpHist2DPdf (CMS Combine FastVerticalInterpHistPdf2D / 2D2)
// ============================================================================

/// Smooth $C^2$ vertical-morphing step function $h(\theta; s)$ and derivative
/// $\frac{d}{d\theta}[\theta\,h(\theta; s)]$ matching CMS Combine
/// `FastVerticalInterpHistPdfBase::smoothStepFunc`:
/// $$h(\theta; s) = \begin{cases}
///   \operatorname{sgn}(\theta), & s \le 0 \text{ or } |\theta| \ge s, \\
///   \tfrac{1}{8} u (3 u^4 - 10 u^2 + 15), & u = \theta / s,\; |u| < 1.
/// \end{cases}$$
#[inline]
fn fast_interp_smooth_step_and_theta_deriv(theta: f64, smooth_region: f64) -> (f64, f64) {
    if smooth_region <= 0.0 || theta.abs() >= smooth_region {
        let sgn = if theta > 0.0 {
            1.0
        } else if theta < 0.0 {
            -1.0
        } else {
            0.0
        };
        (sgn, sgn)
    } else {
        let u = theta / smooth_region;
        let u2 = u * u;
        let h = 0.125 * u * (u2 * (3.0 * u2 - 10.0) + 15.0);
        let dh = 0.125 * (15.0 * u2 * u2 - 30.0 * u2 + 15.0);
        (h, h + u * dh)
    }
}

/// 2D binned vertically-morphed histogram PDF matching CMS Combine
/// `FastVerticalInterpHistPdf2D` and `FastVerticalInterpHistPdf2D2`.
///
/// Bins are flattened in Combine's `FastHisto2D` row-major order `idx = ix * ny + iy`
/// (`ix in 0..nx`, `iy in 0..ny`), where `nx = x_edges.len() - 1` and `ny = y_edges.len() - 1`.
///
/// - `smooth_algo >= 0`: additive smooth-quadratic/linear morphing with floor `min_bin_density`
///   (default `1e-9`, matching `FastTemplate::CropUnderflows`).
/// - `smooth_algo < 0`: log-additive (multiplicative) smooth-quadratic/linear morphing.
/// - `conditional == false`: normalized jointly over `(x, y)` ($\sum_{ix,iy} p_{ix,iy}\,\Delta x_{ix}\Delta y_{iy} = 1$).
/// - `conditional == true`: normalized along `y` separately for each `x` bin ($\sum_{iy} p_{ix,iy}\,\Delta y_{iy} = 1$).
#[derive(Debug, Clone, PartialEq)]
pub struct FastVerticalInterpHist2DPdf {
    pub obs_x: usize,
    pub obs_y: usize,
    /// Strictly increasing X bin edges (`len == nx + 1`).
    pub x_edges: Vec<f64>,
    /// Strictly increasing Y bin edges (`len == ny + 1`).
    pub y_edges: Vec<f64>,
    /// Normalized nominal 2D bin densities (`len == nx * ny`, `idx = ix * ny + iy`).
    pub nominal: Vec<f64>,
    /// Morphing nuisance parameters $\theta_0, \dots, \theta_{M-1}$.
    pub morph_params: Vec<ParamRef>,
    /// Per-nuisance `(d_hi - d_lo)` arrays (`morph_diffs[m][idx]`).
    pub morph_diffs: Vec<Vec<f64>>,
    /// Per-nuisance `(d_hi + d_lo)` arrays (`morph_sums[m][idx]`).
    pub morph_sums: Vec<Vec<f64>>,
    /// Smooth transition half-width (`_smoothRegion`, default `1.0`).
    pub smooth_region: f64,
    /// Interpolation mode (`>= 0` additive, `< 0` multiplicative / log; default `1`).
    pub smooth_algo: i32,
    /// If `true`, normalize along `y` independently for each `x` bin ($p(y \mid x)$).
    pub conditional: bool,
    /// Lower crop floor for additive morphing (default `1e-9`, matching `CropUnderflows`).
    pub min_bin_density: f64,
}

impl FastVerticalInterpHist2DPdf {
    /// Normalize a 2D density grid in place over `(x, y)` (when `!conditional`) or over `y`
    /// independently for each `x` slice (when `conditional`).
    fn normalize_density_grid(
        vals: &mut [f64],
        x_edges: &[f64],
        y_edges: &[f64],
        conditional: bool,
    ) -> Result<(), String> {
        let nx = x_edges.len().saturating_sub(1);
        let ny = y_edges.len().saturating_sub(1);
        if vals.len() != nx.saturating_mul(ny) {
            return Err(format!(
                "FastVerticalInterpHist2DPdf template length ({}) != nx*ny ({nx}*{ny})",
                vals.len()
            ));
        }
        for (i, &v) in vals.iter().enumerate() {
            if !v.is_finite() {
                return Err(format!(
                    "FastVerticalInterpHist2DPdf template bin {i} is non-finite: {v}"
                ));
            }
        }
        if conditional {
            for ix in 0..nx {
                let offs = ix * ny;
                let mut total = 0.0_f64;
                for iy in 0..ny {
                    let dy = y_edges[iy + 1] - y_edges[iy];
                    total += vals[offs + iy].max(0.0) * dy;
                }
                if total > 0.0 && total.is_finite() {
                    let inv = 1.0 / total;
                    for iy in 0..ny {
                        vals[offs + iy] = vals[offs + iy].max(0.0) * inv;
                    }
                }
            }
        } else {
            let mut total = 0.0_f64;
            for ix in 0..nx {
                let dx = x_edges[ix + 1] - x_edges[ix];
                let offs = ix * ny;
                for iy in 0..ny {
                    let dy = y_edges[iy + 1] - y_edges[iy];
                    total += vals[offs + iy].max(0.0) * dx * dy;
                }
            }
            if !total.is_finite() || total <= 0.0 {
                return Err(format!(
                    "FastVerticalInterpHist2DPdf template has non-positive integral {total}"
                ));
            }
            let inv = 1.0 / total;
            for v in vals.iter_mut() {
                *v = v.max(0.0) * inv;
            }
        }
        Ok(())
    }

    /// Construct from raw 2D bin **counts** (converting each bin count $w_{ix,iy}$ into bin
    /// density $w_{ix,iy} / (\Delta x_{ix}\Delta y_{iy})$ before normalizing and computing morph
    /// differences), matching `RooDataHist` / `RooHistPdf` inputs to `FastVerticalInterpHistPdf2D`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_counts(
        obs_x: usize,
        obs_y: usize,
        x_edges: Vec<f64>,
        y_edges: Vec<f64>,
        nominal_counts: &[f64],
        morph_params: Vec<ParamRef>,
        morph_up_down_counts: &[(Vec<f64>, Vec<f64>)],
        smooth_region: f64,
        smooth_algo: i32,
        conditional: bool,
    ) -> Result<Self, String> {
        Self::validate_axes(&x_edges, &y_edges)?;
        let nx = x_edges.len() - 1;
        let ny = y_edges.len() - 1;
        let to_densities = |counts: &[f64]| -> Result<Vec<f64>, String> {
            if counts.len() != nx * ny {
                return Err(format!(
                    "FastVerticalInterpHist2DPdf counts length ({}) != nx*ny ({})",
                    counts.len(),
                    nx * ny
                ));
            }
            let mut out = Vec::with_capacity(nx * ny);
            for ix in 0..nx {
                let dx = x_edges[ix + 1] - x_edges[ix];
                let offs = ix * ny;
                for iy in 0..ny {
                    let dy = y_edges[iy + 1] - y_edges[iy];
                    out.push(counts[offs + iy] / (dx * dy));
                }
            }
            Ok(out)
        };
        let nom_d = to_densities(nominal_counts)?;
        let mut morph_d = Vec::with_capacity(morph_up_down_counts.len());
        for (up, dn) in morph_up_down_counts {
            morph_d.push((to_densities(up)?, to_densities(dn)?));
        }
        Self::from_densities(
            obs_x,
            obs_y,
            x_edges,
            y_edges,
            nom_d,
            morph_params,
            morph_d,
            smooth_region,
            smooth_algo,
            conditional,
        )
    }

    /// Construct from 2D bin **densities** (normalizing nominal and each `(up, down)` pair and
    /// precomputing Combine's `diff` and `sum` morph templates).
    #[allow(clippy::too_many_arguments)]
    pub fn from_densities(
        obs_x: usize,
        obs_y: usize,
        x_edges: Vec<f64>,
        y_edges: Vec<f64>,
        mut nominal: Vec<f64>,
        morph_params: Vec<ParamRef>,
        morph_up_down: Vec<(Vec<f64>, Vec<f64>)>,
        smooth_region: f64,
        smooth_algo: i32,
        conditional: bool,
    ) -> Result<Self, String> {
        Self::validate_axes(&x_edges, &y_edges)?;
        if morph_params.len() != morph_up_down.len() {
            return Err(format!(
                "FastVerticalInterpHist2DPdf morph_params length ({}) != morph_up_down length ({})",
                morph_params.len(),
                morph_up_down.len()
            ));
        }
        if !smooth_region.is_finite() {
            return Err(format!(
                "FastVerticalInterpHist2DPdf smooth_region must be finite, got {smooth_region}"
            ));
        }
        Self::normalize_density_grid(&mut nominal, &x_edges, &y_edges, conditional)?;
        let n_bins = nominal.len();
        let mut morph_diffs = Vec::with_capacity(morph_up_down.len());
        let mut morph_sums = Vec::with_capacity(morph_up_down.len());

        for (mut up, mut dn) in morph_up_down {
            Self::normalize_density_grid(&mut up, &x_edges, &y_edges, conditional)?;
            Self::normalize_density_grid(&mut dn, &x_edges, &y_edges, conditional)?;
            let mut diff = Vec::with_capacity(n_bins);
            let mut sum = Vec::with_capacity(n_bins);
            for b in 0..n_bins {
                let (d_hi, d_lo) = if smooth_algo < 0 {
                    let n0 = nominal[b];
                    let r_hi = if up[b] > 0.0 && n0 > 0.0 {
                        (up[b] / n0).ln()
                    } else {
                        0.0
                    };
                    let r_lo = if dn[b] > 0.0 && n0 > 0.0 {
                        (dn[b] / n0).ln()
                    } else {
                        0.0
                    };
                    (r_hi, r_lo)
                } else {
                    (up[b] - nominal[b], dn[b] - nominal[b])
                };
                sum.push(d_hi + d_lo);
                diff.push(d_hi - d_lo);
            }
            morph_diffs.push(diff);
            morph_sums.push(sum);
        }

        let pdf = Self {
            obs_x,
            obs_y,
            x_edges,
            y_edges,
            nominal,
            morph_params,
            morph_diffs,
            morph_sums,
            smooth_region,
            smooth_algo,
            conditional,
            min_bin_density: 1e-9,
        };
        pdf.validate()?;
        Ok(pdf)
    }

    fn validate_axes(x_edges: &[f64], y_edges: &[f64]) -> Result<(), String> {
        if x_edges.len() < 2 || y_edges.len() < 2 {
            return Err(
                "FastVerticalInterpHist2DPdf requires at least 2 x_edges and 2 y_edges".into(),
            );
        }
        for (axis, edges) in [("x", x_edges), ("y", y_edges)] {
            for w in edges.windows(2) {
                if !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0] {
                    return Err(format!(
                        "FastVerticalInterpHist2DPdf {axis}_edges must be finite and strictly increasing, got {}..{}",
                        w[0], w[1]
                    ));
                }
            }
        }
        Ok(())
    }

    /// Validate structural invariants.
    pub fn validate(&self) -> Result<(), String> {
        if self.obs_x == self.obs_y {
            return Err(format!(
                "FastVerticalInterpHist2DPdf obs_x and obs_y must be distinct (both {})",
                self.obs_x
            ));
        }
        Self::validate_axes(&self.x_edges, &self.y_edges)?;
        let nx = self.x_edges.len() - 1;
        let ny = self.y_edges.len() - 1;
        let n_bins = nx
            .checked_mul(ny)
            .ok_or_else(|| "FastVerticalInterpHist2DPdf bin count overflow".to_string())?;
        if self.nominal.len() != n_bins {
            return Err(format!(
                "FastVerticalInterpHist2DPdf nominal length ({}) != nx*ny ({n_bins})",
                self.nominal.len()
            ));
        }
        let m = self.morph_params.len();
        if self.morph_diffs.len() != m || self.morph_sums.len() != m {
            return Err(format!(
                "FastVerticalInterpHist2DPdf morph array count mismatch (params={m}, diffs={}, sums={})",
                self.morph_diffs.len(),
                self.morph_sums.len()
            ));
        }
        for k in 0..m {
            if self.morph_diffs[k].len() != n_bins || self.morph_sums[k].len() != n_bins {
                return Err(format!(
                    "FastVerticalInterpHist2DPdf morph {k} bin length mismatch (expected {n_bins})"
                ));
            }
        }
        if !self.smooth_region.is_finite() {
            return Err(format!(
                "FastVerticalInterpHist2DPdf smooth_region must be finite, got {}",
                self.smooth_region
            ));
        }
        if !self.min_bin_density.is_finite() || self.min_bin_density < 0.0 {
            return Err(format!(
                "FastVerticalInterpHist2DPdf min_bin_density must be finite >= 0, got {}",
                self.min_bin_density
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn nx(&self) -> usize {
        self.x_edges.len().saturating_sub(1)
    }

    #[inline]
    pub fn ny(&self) -> usize {
        self.y_edges.len().saturating_sub(1)
    }

    #[inline]
    pub(crate) fn find_axis_bin(edges: &[f64], v: f64) -> Option<usize> {
        let nb = edges.len().saturating_sub(1);
        if nb == 0 || !v.is_finite() || v < edges[0] || v > edges[nb] {
            return None;
        }
        if v == edges[nb] {
            return Some(nb - 1);
        }
        let pos = edges.partition_point(|&e| e <= v);
        Some(pos.saturating_sub(1).min(nb - 1))
    }

    #[inline]
    pub(crate) fn eval_morph_factors(&self, x: &[f64], params: &[f64]) -> Vec<(f64, f64, f64)> {
        // Returns `(0.5 * th, h(th/s), 0.5 * d(th * h(th/s))/dth)` per morph nuisance.
        let mut out = Vec::with_capacity(self.morph_params.len());
        for p in &self.morph_params {
            let th = p.eval_at(x, params);
            let (h, d_th_h) = fast_interp_smooth_step_and_theta_deriv(th, self.smooth_region);
            out.push((0.5 * th, h, d_th_h));
        }
        out
    }

    /// Evaluate unnormalized morphed bin value `u_b(theta)` and accumulate
    /// `adjoint * grad_theta u_b(theta)` into `grad_out`.
    #[inline]
    pub(crate) fn eval_bin_unnorm_and_accum(
        &self,
        bin_idx: usize,
        x: &[f64],
        params: &[f64],
        factors: &[(f64, f64, f64)],
        adjoint: f64,
        grad_out: &mut [f64],
    ) -> f64 {
        let n0 = self.nominal[bin_idx];
        if self.smooth_algo < 0 {
            let mut log_v = if n0 > 0.0 { n0.ln() } else { -999.0 };
            for (k, &(half_th, h, _)) in factors.iter().enumerate() {
                log_v += half_th * (self.morph_diffs[k][bin_idx] + h * self.morph_sums[k][bin_idx]);
            }
            let val = if log_v < -745.0 {
                0.0
            } else {
                log_v.min(700.0).exp()
            };
            if !grad_out.is_empty() && adjoint != 0.0 && val > 0.0 && val.is_finite() {
                let adj_v = adjoint * val;
                for (k, &(_, _, d_th_h)) in factors.iter().enumerate() {
                    let dl_dth =
                        0.5 * (self.morph_diffs[k][bin_idx] + d_th_h * self.morph_sums[k][bin_idx]);
                    if dl_dth != 0.0 && dl_dth.is_finite() {
                        self.morph_params[k].accum_grad_at(x, params, adj_v * dl_dth, grad_out);
                    }
                }
            }
            val
        } else {
            let mut raw = n0;
            for (k, &(half_th, h, _)) in factors.iter().enumerate() {
                raw += half_th * (self.morph_diffs[k][bin_idx] + h * self.morph_sums[k][bin_idx]);
            }
            let floor = self.min_bin_density;
            let val = if raw.is_finite() {
                raw.max(floor)
            } else {
                floor
            };
            if !grad_out.is_empty() && adjoint != 0.0 && raw.is_finite() && raw > floor {
                for (k, &(_, _, d_th_h)) in factors.iter().enumerate() {
                    let dv_dth =
                        0.5 * (self.morph_diffs[k][bin_idx] + d_th_h * self.morph_sums[k][bin_idx]);
                    if dv_dth != 0.0 && dv_dth.is_finite() {
                        self.morph_params[k].accum_grad_at(x, params, adjoint * dv_dth, grad_out);
                    }
                }
            }
            val
        }
    }

    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_x);
        let yv = obs_val(x, self.obs_y);
        let (Some(ix), Some(iy)) = (
            Self::find_axis_bin(&self.x_edges, xv),
            Self::find_axis_bin(&self.y_edges, yv),
        ) else {
            return 0.0;
        };
        let nm = self.morph_params.len();
        let mut stack_f = [(0.0_f64, 0.0_f64, 0.0_f64); 16];
        let heap_f;
        let factors: &[(f64, f64, f64)] = if nm <= stack_f.len() {
            for (k, p) in self.morph_params.iter().enumerate() {
                let th = p.eval_at(x, params);
                let (h, d_th_h) = fast_interp_smooth_step_and_theta_deriv(th, self.smooth_region);
                stack_f[k] = (0.5 * th, h, d_th_h);
            }
            &stack_f[..nm]
        } else {
            heap_f = self.eval_morph_factors(x, params);
            &heap_f
        };
        let bin_idx = ix * self.ny() + iy;
        self.eval_bin_unnorm_and_accum(bin_idx, x, params, factors, 1.0, grad_out)
    }

    /// Exact 2D normalization integral over `domain[obs_x] x domain[obs_y]` and exact analytic
    /// gradient wrt morphing parameters.
    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        self.validate()?;
        let (x_lo, x_hi) = domain_1d(domain, self.obs_x)?;
        let (y_lo, y_hi) = domain_1d(domain, self.obs_y)?;
        let nx = self.nx();
        let ny = self.ny();
        let factors = self.eval_morph_factors(cond_x, params);
        let mut total = 0.0_f64;

        for ix in 0..nx {
            let ox = (self.x_edges[ix + 1].min(x_hi) - self.x_edges[ix].max(x_lo)).max(0.0);
            if ox <= 0.0 {
                continue;
            }
            let offs = ix * ny;
            for iy in 0..ny {
                let oy = (self.y_edges[iy + 1].min(y_hi) - self.y_edges[iy].max(y_lo)).max(0.0);
                if oy <= 0.0 {
                    continue;
                }
                let area = ox * oy;
                let u = self.eval_bin_unnorm_and_accum(
                    offs + iy,
                    cond_x,
                    params,
                    &factors,
                    area,
                    grad_out,
                );
                total += u * area;
            }
        }
        Ok(total)
    }

    /// Exact normalized density $p(x, y; \theta)$ (or conditional $p(y \mid x; \theta)$ when
    /// `self.conditional == true`) and exact analytic gradient accumulated into `grad_out`.
    pub fn eval_norm_and_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        self.validate()?;
        if self.conditional {
            return self.eval_x_slice_norm_and_grad(x, domain, params, grad_out);
        }
        let want_grad = !grad_out.is_empty();
        let mut gx = if want_grad {
            vec![0.0_f64; grad_out.len()]
        } else {
            Vec::new()
        };
        let mut gz = if want_grad {
            vec![0.0_f64; grad_out.len()]
        } else {
            Vec::new()
        };
        let val = self.eval_unnorm_and_grad(x, params, &mut gx);
        let z = self.integral_and_grad_at(x, domain, params, &mut gz)?;
        if !z.is_finite() || z <= 0.0 {
            return Err(format!(
                "FastVerticalInterpHist2DPdf has non-positive 2D normalization integral {z}"
            ));
        }
        let prob = val / z;
        if want_grad {
            let inv_z = 1.0 / z;
            for i in 0..grad_out.len() {
                grad_out[i] += (gx[i] - prob * gz[i]) * inv_z;
            }
        }
        Ok(prob)
    }

    /// Conditional $p(y \mid x; \theta)$ normalized along `y` over `domain[obs_y]` for the `x`-bin
    /// containing `x[obs_x]`, with exact analytic gradient.
    pub fn eval_x_slice_norm_and_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        self.validate()?;
        let (y_lo, y_hi) = domain_1d(domain, self.obs_y)?;
        let xv = obs_val(x, self.obs_x);
        let yv = obs_val(x, self.obs_y);
        let (Some(ix), Some(iy)) = (
            Self::find_axis_bin(&self.x_edges, xv),
            Self::find_axis_bin(&self.y_edges, yv),
        ) else {
            return Ok(0.0);
        };
        let ny = self.ny();
        let offs = ix * ny;
        let factors = self.eval_morph_factors(x, params);
        let want_grad = !grad_out.is_empty();
        let mut gx = if want_grad {
            vec![0.0_f64; grad_out.len()]
        } else {
            Vec::new()
        };
        let mut gz = if want_grad {
            vec![0.0_f64; grad_out.len()]
        } else {
            Vec::new()
        };
        let val = self.eval_bin_unnorm_and_accum(offs + iy, x, params, &factors, 1.0, &mut gx);
        let mut z_slice = 0.0_f64;
        for jy in 0..ny {
            let oy = (self.y_edges[jy + 1].min(y_hi) - self.y_edges[jy].max(y_lo)).max(0.0);
            if oy <= 0.0 {
                continue;
            }
            let uj = self.eval_bin_unnorm_and_accum(offs + jy, x, params, &factors, oy, &mut gz);
            z_slice += uj * oy;
        }
        if !z_slice.is_finite() || z_slice <= 0.0 {
            return Err(format!(
                "FastVerticalInterpHist2DPdf conditional x-slice {ix} has non-positive integral {z_slice}"
            ));
        }
        let prob = val / z_slice;
        if want_grad {
            let inv_z = 1.0 / z_slice;
            for i in 0..grad_out.len() {
                grad_out[i] += (gx[i] - prob * gz[i]) * inv_z;
            }
        }
        Ok(prob)
    }

    /// Fast batch log-likelihood evaluation delegating to [`super::PreparedPdf`] (`PDF-17`).
    pub fn eval_log_norm_batch(
        &self,
        columns: &[&[f64]],
        domain: &[(f64, f64)],
        params: &[f64],
        weights: Option<&[f64]>,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let n_events = validate_batch_columns(columns, weights)?;
        let prep =
            super::PreparedPdf::prepare_fast_interp_2d(self, domain, params, !grad_out.is_empty())?;
        if n_events == 0 {
            return Ok(0.0);
        }
        prep.eval_log_norm_batch(columns, weights, grad_out)
    }

    /// Exact normalized 2D per-bin probabilities $P_{ix,iy}(\theta)$ (in `ix * ny + iy` order)
    /// and their exact analytic parameter gradients $\partial P_{ix,iy} / \partial\theta_j$.
    ///
    /// When `conditional == false`, $\sum_{ix,iy} P_{ix,iy} = 1$.
    /// When `conditional == true`, $\sum_{iy} P_{ix,iy} = 1$ for every `ix`.
    pub fn bin_integrals_2d_and_grad(
        &self,
        params: &[f64],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        self.validate()?;
        let nx = self.nx();
        let ny = self.ny();
        let n_bins = nx * ny;
        let n_params = params.len();
        let factors = self.eval_morph_factors(&[], params);

        let mut probs = vec![0.0_f64; n_bins];
        let mut grads = vec![vec![0.0_f64; n_params]; n_bins];

        if self.conditional {
            for ix in 0..nx {
                let offs = ix * ny;
                let mut z_s = 0.0_f64;
                let mut gz_s = vec![0.0_f64; n_params];
                let mut raw = vec![0.0_f64; ny];
                let mut graw = vec![vec![0.0_f64; n_params]; ny];
                for iy in 0..ny {
                    let dy = self.y_edges[iy + 1] - self.y_edges[iy];
                    let u = self.eval_bin_unnorm_and_accum(
                        offs + iy,
                        &[],
                        params,
                        &factors,
                        dy,
                        &mut graw[iy],
                    );
                    raw[iy] = u * dy;
                    z_s += raw[iy];
                    for j in 0..n_params {
                        gz_s[j] += graw[iy][j];
                    }
                }
                if !z_s.is_finite() || z_s <= 0.0 {
                    return Err(format!(
                        "FastVerticalInterpHist2DPdf conditional x-slice {ix} has non-positive integral {z_s}"
                    ));
                }
                let inv_z = 1.0 / z_s;
                for iy in 0..ny {
                    let pb = raw[iy] * inv_z;
                    probs[offs + iy] = pb;
                    for j in 0..n_params {
                        grads[offs + iy][j] = (graw[iy][j] - pb * gz_s[j]) * inv_z;
                    }
                }
            }
        } else {
            let mut z = 0.0_f64;
            let mut gz = vec![0.0_f64; n_params];
            let mut raw = vec![0.0_f64; n_bins];
            let mut graw = vec![vec![0.0_f64; n_params]; n_bins];
            for ix in 0..nx {
                let dx = self.x_edges[ix + 1] - self.x_edges[ix];
                let offs = ix * ny;
                for iy in 0..ny {
                    let dy = self.y_edges[iy + 1] - self.y_edges[iy];
                    let area = dx * dy;
                    let b = offs + iy;
                    let u = self.eval_bin_unnorm_and_accum(
                        b,
                        &[],
                        params,
                        &factors,
                        area,
                        &mut graw[b],
                    );
                    raw[b] = u * area;
                    z += raw[b];
                    for j in 0..n_params {
                        gz[j] += graw[b][j];
                    }
                }
            }
            if !z.is_finite() || z <= 0.0 {
                return Err(format!(
                    "FastVerticalInterpHist2DPdf has non-positive 2D integral {z}"
                ));
            }
            let inv_z = 1.0 / z;
            for b in 0..n_bins {
                let pb = raw[b] * inv_z;
                probs[b] = pb;
                for j in 0..n_params {
                    grads[b][j] = (graw[b][j] - pb * gz[j]) * inv_z;
                }
            }
        }
        Ok((probs, grads))
    }

    /// Exact deterministic 2D sampling on `domain`.
    pub fn sample(
        &self,
        domain: &[(f64, f64)],
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<Vec<f64>>, String> {
        self.validate()?;
        let (x_lo, x_hi) = domain_1d(domain, self.obs_x)?;
        let (y_lo, y_hi) = domain_1d(domain, self.obs_y)?;
        let nx = self.nx();
        let ny = self.ny();
        let factors = self.eval_morph_factors(&[], params);

        let mut cells: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
        let mut total = 0.0_f64;
        for ix in 0..nx {
            let xa = self.x_edges[ix].max(x_lo);
            let xb = self.x_edges[ix + 1].min(x_hi);
            if xb <= xa {
                continue;
            }
            let offs = ix * ny;
            for iy in 0..ny {
                let ya = self.y_edges[iy].max(y_lo);
                let yb = self.y_edges[iy + 1].min(y_hi);
                if yb <= ya {
                    continue;
                }
                let u =
                    self.eval_bin_unnorm_and_accum(offs + iy, &[], params, &factors, 0.0, &mut []);
                let mass = u * (xb - xa) * (yb - ya);
                if mass > 0.0 && mass.is_finite() {
                    total += mass;
                    cells.push((xa, xb, ya, yb, total));
                }
            }
        }
        if total <= 0.0 {
            return Err("FastVerticalInterpHist2DPdf has zero probability mass on domain".into());
        }
        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        for _ in 0..n {
            let target = rng.uniform() * total;
            let idx = cells
                .partition_point(|&(_, _, _, _, cum)| cum < target)
                .min(cells.len() - 1);
            let (xa, xb, ya, yb, _) = cells[idx];
            xs.push(xa + rng.uniform() * (xb - xa));
            ys.push(ya + rng.uniform() * (yb - ya));
        }
        let mut out = vec![vec![0.0_f64; n]; domain.len()];
        out[self.obs_x] = xs;
        out[self.obs_y] = ys;
        Ok(out)
    }

    /// Peak feature hints `(bin_center, bin_width)` along `obs_x` or `obs_y` for local peaks
    /// of the 1D marginal projection.
    pub fn features_at(&self, obs_idx: usize, cond_x: &[f64], params: &[f64]) -> Vec<(f64, f64)> {
        if obs_idx != self.obs_x && obs_idx != self.obs_y {
            return Vec::new();
        }
        let nx = self.nx();
        let ny = self.ny();
        if nx == 0 || ny == 0 {
            return Vec::new();
        }
        let factors = self.eval_morph_factors(cond_x, params);
        let (edges, profile): (&[f64], Vec<f64>) = if obs_idx == self.obs_x {
            let mut prof = vec![0.0_f64; nx];
            for (ix, slot) in prof.iter_mut().enumerate() {
                let offs = ix * ny;
                let mut s = 0.0_f64;
                for iy in 0..ny {
                    let dy = self.y_edges[iy + 1] - self.y_edges[iy];
                    let u = self.eval_bin_unnorm_and_accum(
                        offs + iy,
                        cond_x,
                        params,
                        &factors,
                        0.0,
                        &mut [],
                    );
                    s += u * dy;
                }
                *slot = s;
            }
            (&self.x_edges, prof)
        } else {
            let mut prof = vec![0.0_f64; ny];
            for ix in 0..nx {
                let dx = self.x_edges[ix + 1] - self.x_edges[ix];
                let offs = ix * ny;
                for (iy, slot) in prof.iter_mut().enumerate() {
                    let u = self.eval_bin_unnorm_and_accum(
                        offs + iy,
                        cond_x,
                        params,
                        &factors,
                        0.0,
                        &mut [],
                    );
                    *slot += u * dx;
                }
            }
            (&self.y_edges, prof)
        };
        let nb = profile.len();
        let max_d = profile.iter().copied().fold(0.0_f64, f64::max);
        if max_d <= 0.0 || !max_d.is_finite() {
            return Vec::new();
        }
        let mut feats = Vec::new();
        for b in 0..nb {
            let d = profile[b];
            let is_local_peak =
                (b == 0 || d >= profile[b - 1]) && (b + 1 == nb || d >= profile[b + 1]);
            if is_local_peak && d >= 0.1 * max_d {
                let w = edges[b + 1] - edges[b];
                feats.push((0.5 * (edges[b] + edges[b + 1]), w));
            }
        }
        feats
    }

    pub fn breakpoints_at(&self, obs_idx: usize) -> Vec<f64> {
        if obs_idx == self.obs_x {
            self.x_edges.clone()
        } else if obs_idx == self.obs_y {
            self.y_edges.clone()
        } else {
            Vec::new()
        }
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        for p in &self.morph_params {
            p.collect_params(out);
        }
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_x);
        out.push(self.obs_y);
        for p in &self.morph_params {
            p.collect_obs(out);
        }
    }
}

// ============================================================================
// 20. ModZPdf (CMS Combine RooModZPdf: BWZ, BWZRedux, BWZ x Bernstein)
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

    /// Evaluate `(val, dg_da, dg_db, dg_dc, dg_dm, dg_dw, bern_basis_times_base)` at scalar `xv`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_core(
        xv: f64,
        a: f64,
        b: f64,
        c: f64,
        m: f64,
        w: f64,
        bern_vals: &[f64],
        bern_range: Option<(f64, f64)>,
        want_grad: bool,
        bern_grad_out: &mut [f64],
    ) -> (f64, [f64; 5]) {
        let zero = (0.0, [0.0; 5]);
        if !xv.is_finite()
            || !a.is_finite()
            || !b.is_finite()
            || !c.is_finite()
            || !m.is_finite()
            || !w.is_finite()
        {
            return zero;
        }
        let wm = w * m;
        if !wm.is_finite() || wm <= 0.0 {
            return zero;
        }
        let diff = xv * xv - m * m;
        let (t1, dt1_dc, dt1_dm) = if diff > 0.0 {
            let ln_d = diff.ln();
            let t = (c * ln_d).exp();
            if !t.is_finite() {
                return zero;
            }
            (t, t * ln_d, -2.0 * m * c * (t / diff))
        } else if diff == 0.0 {
            if c > 0.0 {
                (0.0, 0.0, 0.0)
            } else if c == 0.0 {
                (1.0, 0.0, 0.0)
            } else {
                return zero;
            }
        } else if (c - c.round()).abs() <= 1e-12 && c.abs() <= 100.0 {
            let ci = c.round() as i32;
            let t = diff.powi(ci);
            let dm = if ci == 0 {
                0.0
            } else {
                -2.0 * m * (ci as f64) * diff.powi(ci - 1)
            };
            (t, 0.0, dm)
        } else {
            return zero;
        };

        let ln_wm = wm.ln();
        let t2 = (c * ln_wm).exp();
        if !t2.is_finite() {
            return zero;
        }
        let dt2_dc = t2 * ln_wm;
        let t2_over_wm = t2 / wm;
        let dt2_dm = c * w * t2_over_wm;
        let dt2_dw = c * m * t2_over_wm;

        let denom = t1 + t2;
        if !denom.is_finite() || denom <= 0.0 {
            return zero;
        }

        let exp_arg = a * xv + b * xv * xv;
        if !exp_arg.is_finite() || exp_arg < -745.0 {
            return zero;
        }
        let exp_val = exp_arg.exp();
        if !exp_val.is_finite() {
            return zero;
        }
        let base = exp_val / denom;
        if !base.is_finite() {
            return zero;
        }

        let bern_val = if bern_vals.is_empty() {
            1.0
        } else {
            let Some((lo, hi)) = bern_range else {
                return zero;
            };
            if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                return zero;
            }
            let d = bern_vals.len();
            let u = (xv - lo) / (hi - lo);
            let one_m_u = 1.0 - u;
            let base_tail = one_m_u.powi(d as i32);
            let mut bv = 1.0_f64;
            for (i, &ci) in bern_vals.iter().enumerate() {
                if !ci.is_finite() {
                    return zero;
                }
                let basis = ((d + 1) as f64)
                    * modz_binomial(d, i)
                    * u.powi((d - i) as i32)
                    * one_m_u.powi(i as i32)
                    - base_tail;
                bv += ci * basis;
                if want_grad {
                    bern_grad_out[i] = base * basis;
                }
            }
            bv
        };

        let g = base * bern_val;
        if !g.is_finite() {
            return zero;
        }
        if !want_grad {
            return (g, [0.0; 5]);
        }
        let inv_denom = 1.0 / denom;
        let dg_da = g * xv;
        let dg_db = g * xv * xv;
        let dg_dc = -g * (dt1_dc + dt2_dc) * inv_denom;
        let dg_dm = -g * (dt1_dm + dt2_dm) * inv_denom;
        let dg_dw = -g * dt2_dw * inv_denom;
        (g, [dg_da, dg_db, dg_dc, dg_dm, dg_dw])
    }

    pub(crate) fn eval_at_range(
        &self,
        x: &[f64],
        params: &[f64],
        bern_range: Option<(f64, f64)>,
        grad_out: &mut [f64],
    ) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        let a = self.a.eval_at(x, params);
        let b = self.b.eval_at(x, params);
        let c = self.c.eval_at(x, params);
        let m = self.m.eval_at(x, params);
        let w = self.w.eval_at(x, params);
        let nb = self.bern_coeffs.len();
        let want_grad = !grad_out.is_empty();
        let mut bv_stack = [0.0_f64; 16];
        let mut bg_stack = [0.0_f64; 16];
        let bv_heap;
        let mut bg_heap;
        let (bern_vals, bg): (&[f64], &mut [f64]) = if nb <= bv_stack.len() {
            for (k, r) in self.bern_coeffs.iter().enumerate() {
                bv_stack[k] = r.eval_at(x, params);
            }
            let bg_slice = if want_grad {
                &mut bg_stack[..nb]
            } else {
                &mut []
            };
            (&bv_stack[..nb], bg_slice)
        } else {
            bv_heap = self
                .bern_coeffs
                .iter()
                .map(|r| r.eval_at(x, params))
                .collect::<Vec<f64>>();
            bg_heap = if want_grad {
                vec![0.0_f64; nb]
            } else {
                Vec::new()
            };
            (&bv_heap, &mut bg_heap)
        };
        let (val, [da, db, dc, dm, dw]) =
            Self::eval_core(xv, a, b, c, m, w, bern_vals, bern_range, want_grad, bg);
        if want_grad {
            self.a.accum_grad_at(x, params, da, grad_out);
            self.b.accum_grad_at(x, params, db, grad_out);
            self.c.accum_grad_at(x, params, dc, grad_out);
            self.m.accum_grad_at(x, params, dm, grad_out);
            self.w.accum_grad_at(x, params, dw, grad_out);
            for (cr, &dbi) in self.bern_coeffs.iter().zip(bg.iter()) {
                cr.accum_grad_at(x, params, dbi, grad_out);
            }
        }
        val
    }

    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let bern_range = match (self.xmin, self.xmax) {
            (Some(lo), Some(hi)) => Some((lo, hi)),
            _ => None,
        };
        self.eval_at_range(x, params, bern_range, grad_out)
    }

    /// Feature hints `(centre, scale)` on `[lo, hi]` capturing the Z resonance and/or steep
    /// lower-edge Breit–Wigner falloff.
    pub fn features_on(&self, cond_x: &[f64], lo: f64, hi: f64, params: &[f64]) -> Vec<(f64, f64)> {
        let a = self.a.eval_at(cond_x, params);
        let b = self.b.eval_at(cond_x, params);
        let c = self.c.eval_at(cond_x, params);
        let m = self.m.eval_at(cond_x, params);
        let w = self.w.eval_at(cond_x, params).abs();
        let range = hi - lo;
        let mut feats = Vec::new();
        if m.is_finite() && w.is_finite() && w > 0.0 && range > 0.0 {
            if m >= lo - 6.0 * w && m <= hi + 6.0 * w {
                feats.push((m, w.max(1e-4 * range)));
            } else if lo > m && c.is_finite() {
                let s_lo = (lo * lo - m * m) / (2.0 * lo * c.abs().max(1.0));
                if s_lo.is_finite() && s_lo > 0.0 && s_lo < 0.25 * range {
                    feats.push((lo, s_lo));
                }
            }
        }
        if a.is_finite() && b.is_finite() && range > 0.0 {
            for edge in [lo, hi] {
                let slope = a + 2.0 * b * edge;
                if slope != 0.0 {
                    let s = 1.0 / slope.abs();
                    if s < 0.05 * range {
                        feats.push((edge, s));
                    }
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
        let a = self.a.eval_at(cond_x, params);
        let b = self.b.eval_at(cond_x, params);
        let c = self.c.eval_at(cond_x, params);
        let m = self.m.eval_at(cond_x, params);
        let w = self.w.eval_at(cond_x, params);
        if !a.is_finite() || !b.is_finite() || !c.is_finite() || !m.is_finite() || !w.is_finite() {
            return Err("ModZPdf has non-finite shape parameter".into());
        }
        if w * m <= 0.0 {
            return Err(format!("ModZPdf requires w*m > 0, got m={m}, w={w}"));
        }
        let bern_vals: Vec<f64> = self
            .bern_coeffs
            .iter()
            .map(|r| r.eval_at(cond_x, params))
            .collect();
        if bern_vals.iter().any(|v| !v.is_finite()) {
            return Err("ModZPdf has non-finite Bernstein coefficient".into());
        }
        let bern_range = match (self.xmin, self.xmax) {
            (Some(xlo), Some(xhi)) => Some((xlo, xhi)),
            _ => Some((lo, hi)),
        };

        let feats = self.features_on(cond_x, lo, hi, params);
        let edges = graded_mesh_edges_params(lo, hi, 16, &feats, &[], 0.5, 10.0, 1.5);
        let want_grad = !grad_out.is_empty();
        let n_bern = bern_vals.len();
        let n_extra = if want_grad { 5 + n_bern } else { 0 };
        let cfg = QuadConfig {
            rtol: 1e-13,
            atol: 0.0,
            max_depth: 16,
        };
        let mut bg_buf = vec![0.0_f64; n_bern];
        let (z, ext) = adaptive_integrate_vec(lo, hi, n_extra, cfg, &edges, |xv, out| {
            let (val, d5) = Self::eval_core(
                xv,
                a,
                b,
                c,
                m,
                w,
                &bern_vals,
                bern_range,
                want_grad,
                &mut bg_buf,
            );
            if want_grad {
                out[0..5].copy_from_slice(&d5);
                out[5..(5 + n_bern)].copy_from_slice(&bg_buf);
            }
            val
        })?;
        if want_grad {
            self.a.accum_grad_at(cond_x, params, ext[0], grad_out);
            self.b.accum_grad_at(cond_x, params, ext[1], grad_out);
            self.c.accum_grad_at(cond_x, params, ext[2], grad_out);
            self.m.accum_grad_at(cond_x, params, ext[3], grad_out);
            self.w.accum_grad_at(cond_x, params, ext[4], grad_out);
            for (i, cr) in self.bern_coeffs.iter().enumerate() {
                cr.accum_grad_at(cond_x, params, ext[5 + i], grad_out);
            }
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
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let bern_range = match (self.xmin, self.xmax) {
            (Some(xlo), Some(xhi)) => Some((xlo, xhi)),
            _ => Some((lo, hi)),
        };
        let want_grad = !grad_out.is_empty();
        let ng = grad_out.len();
        let mut gx_stack = [0.0_f64; 32];
        let mut gz_stack = [0.0_f64; 32];
        let mut gx_heap;
        let mut gz_heap;
        let (gx, gz): (&mut [f64], &mut [f64]) = if !want_grad {
            (&mut [], &mut [])
        } else if ng <= gx_stack.len() {
            (&mut gx_stack[..ng], &mut gz_stack[..ng])
        } else {
            gx_heap = vec![0.0_f64; ng];
            gz_heap = vec![0.0_f64; ng];
            (&mut gx_heap, &mut gz_heap)
        };
        let val = self.eval_at_range(x, params, bern_range, gx);
        let z = self.integral_and_grad_at(x, domain, params, gz)?;
        if !z.is_finite() || z <= 0.0 {
            return Err(format!(
                "ModZPdf has non-positive normalization integral {z}"
            ));
        }
        let prob = val / z;
        if want_grad {
            let inv_z = 1.0 / z;
            for i in 0..ng {
                grad_out[i] += (gx[i] - prob * gz[i]) * inv_z;
            }
        }
        Ok(prob)
    }

    pub fn has_constant_norm(&self) -> bool {
        let range_known =
            self.bern_coeffs.is_empty() || (self.xmin.is_some() && self.xmax.is_some());
        range_known
            && !self.a.uses_obs()
            && !self.b.uses_obs()
            && !self.c.uses_obs()
            && !self.m.uses_obs()
            && !self.w.uses_obs()
            && self.bern_coeffs.iter().all(|r| !r.uses_obs())
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.a.collect_params(out);
        self.b.collect_params(out);
        self.c.collect_params(out);
        self.m.collect_params(out);
        self.w.collect_params(out);
        for cr in &self.bern_coeffs {
            cr.collect_params(out);
        }
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.a.collect_obs(out);
        self.b.collect_obs(out);
        self.c.collect_obs(out);
        self.m.collect_obs(out);
        self.w.collect_obs(out);
        for cr in &self.bern_coeffs {
            cr.collect_obs(out);
        }
    }

    pub fn hints(&self, cond_x: &[f64], params: &[f64]) -> Vec<f64> {
        let m = self.m.eval_at(cond_x, params);
        let w = self.w.eval_at(cond_x, params).abs();
        vec![m - 4.0 * w, m - w, m, m + w, m + 4.0 * w]
    }
}

// ============================================================================
// 21. SumTwoExpPdf (CMS Combine RooSumTwoExpPdf)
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

    #[inline]
    fn eval_on_domain(
        &self,
        x: &[f64],
        lo: f64,
        hi: f64,
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let xv = obs_val(x, self.obs_idx);
        let a1 = self.a1.eval_at(x, params);
        let a2 = self.a2.eval_at(x, params);
        let fv = self.f.eval_at(x, params);
        if !xv.is_finite() || !a1.is_finite() || !a2.is_finite() || !fv.is_finite() {
            return Err("SumTwoExpPdf encountered non-finite observable or parameter".into());
        }
        let (p1, dp1) = norm_exp_density_and_deriv(xv, a1, lo, hi);
        let (p2, dp2) = norm_exp_density_and_deriv(xv, a2, lo, hi);
        let val = fv * p1 + (1.0 - fv) * p2;
        if !grad_out.is_empty() {
            self.a1.accum_grad_at(x, params, fv * dp1, grad_out);
            self.a2.accum_grad_at(x, params, (1.0 - fv) * dp2, grad_out);
            self.f.accum_grad_at(x, params, p1 - p2, grad_out);
        }
        Ok(val)
    }

    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        if let Some((lo, hi)) = self.norm_domain {
            return self
                .eval_on_domain(x, lo, hi, params, grad_out)
                .unwrap_or(0.0);
        }
        let xv = obs_val(x, self.obs_idx);
        let a1 = self.a1.eval_at(x, params);
        let a2 = self.a2.eval_at(x, params);
        let fv = self.f.eval_at(x, params);
        if !xv.is_finite() || !a1.is_finite() || !a2.is_finite() || !fv.is_finite() {
            return 0.0;
        }
        let e1 = (a1 * xv).exp();
        let e2 = (a2 * xv).exp();
        if !grad_out.is_empty() {
            self.a1.accum_grad_at(x, params, fv * xv * e1, grad_out);
            self.a2
                .accum_grad_at(x, params, (1.0 - fv) * xv * e2, grad_out);
            self.f.accum_grad_at(x, params, e1 - e2, grad_out);
        }
        fv * e1 + (1.0 - fv) * e2
    }

    /// Closed-form integral over `domain[obs_idx]` and exact analytic gradient.
    ///
    /// When `norm_domain` is `None` or equals `domain[obs_idx]`, returns `1.0` with zero gradient
    /// (since `RooSumTwoExpPdf` is analytically self-normalized on its full domain).
    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (a, b) = domain_1d(domain, self.obs_idx)?;
        let (nlo, nhi) = self.norm_domain.unwrap_or((a, b));
        if !nlo.is_finite() || !nhi.is_finite() || nhi <= nlo {
            return Err(format!("SumTwoExpPdf invalid norm_domain [{nlo}, {nhi}]"));
        }
        let a1 = self.a1.eval_at(cond_x, params);
        let a2 = self.a2.eval_at(cond_x, params);
        let fv = self.f.eval_at(cond_x, params);
        if !a1.is_finite() || !a2.is_finite() || !fv.is_finite() {
            return Err("SumTwoExpPdf has non-finite parameter".into());
        }
        let (f1, df1) = norm_exp_subintegral_and_deriv(a, b, a1, nlo, nhi);
        let (f2, df2) = norm_exp_subintegral_and_deriv(a, b, a2, nlo, nhi);
        let total = fv * f1 + (1.0 - fv) * f2;
        if !grad_out.is_empty() {
            self.a1.accum_grad_at(cond_x, params, fv * df1, grad_out);
            self.a2
                .accum_grad_at(cond_x, params, (1.0 - fv) * df2, grad_out);
            self.f.accum_grad_at(cond_x, params, f1 - f2, grad_out);
        }
        Ok(total)
    }

    /// Exact normalized density on `domain[obs_idx]` and exact analytic gradient.
    pub fn eval_norm_and_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        self.eval_on_domain(x, lo, hi, params, grad_out)
    }

    /// Fast vectorized batch log-likelihood delegating to [`super::PreparedPdf`] (`PDF-17`).
    pub fn eval_log_norm_batch(
        &self,
        columns: &[&[f64]],
        domain: &[(f64, f64)],
        params: &[f64],
        weights: Option<&[f64]>,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let n_events = validate_batch_columns(columns, weights)?;
        let prep =
            super::PreparedPdf::prepare_sum_two_exp(self, domain, params, !grad_out.is_empty())?;
        if n_events == 0 {
            return Ok(0.0);
        }
        prep.eval_log_norm_batch(columns, weights, grad_out)
    }

    /// Exact closed-form per-bin probabilities and analytic gradients over `edges`.
    pub fn bin_integrals_and_grad(
        &self,
        edges: &[f64],
        params: &[f64],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        let n_bins = edges.len().saturating_sub(1);
        if n_bins == 0 {
            return Err("SumTwoExpPdf bin_integrals_and_grad requires at least 2 edges".into());
        }
        let lo = edges[0];
        let hi = edges[n_bins];
        let a1 = self.a1.eval(params);
        let a2 = self.a2.eval(params);
        let fv = self.f.eval(params);
        if !a1.is_finite() || !a2.is_finite() || !fv.is_finite() {
            return Err("SumTwoExpPdf has non-finite parameter".into());
        }
        let n_params = params.len();
        let mut probs = Vec::with_capacity(n_bins);
        let mut grads = Vec::with_capacity(n_bins);
        for b in 0..n_bins {
            let (f1, df1) = norm_exp_subintegral_and_deriv(edges[b], edges[b + 1], a1, lo, hi);
            let (f2, df2) = norm_exp_subintegral_and_deriv(edges[b], edges[b + 1], a2, lo, hi);
            probs.push(fv * f1 + (1.0 - fv) * f2);
            let mut gb = vec![0.0_f64; n_params];
            if n_params > 0 {
                self.a1.accum_grad_at(&[], params, fv * df1, &mut gb);
                self.a2
                    .accum_grad_at(&[], params, (1.0 - fv) * df2, &mut gb);
                self.f.accum_grad_at(&[], params, f1 - f2, &mut gb);
            }
            grads.push(gb);
        }
        Ok((probs, grads))
    }

    /// Exact deterministic inverse-CDF sampling on `[lo, hi]`.
    pub fn sample_1d(
        &self,
        cond_x: &[f64],
        lo: f64,
        hi: f64,
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<f64>, String> {
        let a1 = self.a1.eval_at(cond_x, params);
        let a2 = self.a2.eval_at(cond_x, params);
        let fv = self.f.eval_at(cond_x, params);
        if !a1.is_finite() || !a2.is_finite() || !fv.is_finite() {
            return Err("SumTwoExpPdf has non-finite parameter".into());
        }
        if !(0.0..=1.0).contains(&fv) {
            return Err(format!(
                "SumTwoExpPdf fraction f must be in [0, 1] for direct mixture sampling, got {fv}"
            ));
        }
        let mut n1 = 0usize;
        for _ in 0..n {
            if rng.uniform() < fv {
                n1 += 1;
            }
        }
        let n2 = n - n1;
        let mut draws = sample_exponential_1d(a1, lo, hi, n1, rng);
        let mut draws2 = sample_exponential_1d(a2, lo, hi, n2, rng);
        draws.append(&mut draws2);
        for i in (1..draws.len()).rev() {
            let j = ((rng.uniform() * ((i + 1) as f64)) as usize).min(i);
            draws.swap(i, j);
        }
        Ok(draws)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.a1.collect_params(out);
        self.a2.collect_params(out);
        self.f.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.a1.collect_obs(out);
        self.a2.collect_obs(out);
        self.f.collect_obs(out);
    }
}

// ============================================================================
// Wave 4 Analytic PDFs (`PDF-21`):
// Lognormal, Novosibirsk, Johnson, ExpPdf, PowerLawPdf
// ============================================================================

/// Cancellation-free $\operatorname{erf}(b) - \operatorname{erf}(a)$ supporting infinite endpoints.
#[inline]
fn erf_diff_ext(a: f64, b: f64) -> f64 {
    if a == b {
        return 0.0;
    }
    match (a.is_finite(), b.is_finite()) {
        (true, true) => erf_diff(a, b),
        (false, true) => {
            if a.is_sign_negative() {
                // erf(b) - (-1) = erfc(-b)
                super::special::erfc(-b)
            } else {
                // erf(b) - 1 = -erfc(b)
                -super::special::erfc(b)
            }
        }
        (true, false) => {
            if b.is_sign_positive() {
                // 1 - erf(a) = erfc(a)
                super::special::erfc(a)
            } else {
                // -1 - erf(a) = -erfc(-a)
                -super::special::erfc(-a)
            }
        }
        (false, false) => {
            if a.is_sign_negative() && b.is_sign_positive() {
                2.0
            } else if a.is_sign_positive() && b.is_sign_negative() {
                -2.0
            } else {
                0.0
            }
        }
    }
}

/// Sample a standard normal variable $Z \sim \mathcal{N}(0, 1)$ truncated to $[z_a, z_b]$.
fn sample_truncated_std_normal(
    za: f64,
    zb: f64,
    n: usize,
    rng: &mut Rng,
) -> Result<Vec<f64>, String> {
    if zb <= za {
        return Err(format!(
            "truncated normal sampling requires za < zb, got [{za}, {zb}]"
        ));
    }
    let ea = if za.is_finite() {
        super::special::erf(za * INV_SQRT_2)
    } else if za.is_sign_negative() {
        -1.0
    } else {
        1.0
    };
    let eb = if zb.is_finite() {
        super::special::erf(zb * INV_SQRT_2)
    } else if zb.is_sign_positive() {
        1.0
    } else {
        -1.0
    };
    let diff = eb - ea;
    let mut out = Vec::with_capacity(n);
    if diff > 1e-10 {
        for _ in 0..n {
            let u = rng.uniform();
            let target = (ea + u * diff).clamp(-1.0 + 1e-15, 1.0 - 1e-15);
            let z = std::f64::consts::SQRT_2 * erf_inv(target);
            out.push(z.clamp(za, zb));
        }
        return Ok(out);
    }
    if za.is_finite() && za >= 0.0 {
        let lam = za.max(1e-6);
        let span = zb - za;
        let mut iter = 0usize;
        let limit = n.saturating_mul(10_000).max(100_000);
        while out.len() < n {
            iter += 1;
            if iter > limit {
                return Err("truncated normal right-tail sampler exceeded iteration limit".into());
            }
            let u = rng.uniform();
            let s = if span.is_finite() {
                -(1.0 + u * (-lam * span).exp_m1()).ln() / lam
            } else {
                -(1.0 - u).max(1e-300).ln() / lam
            };
            if rng.uniform() <= (-0.5 * s * s).exp() {
                out.push((za + s).clamp(za, zb));
            }
        }
        return Ok(out);
    }
    if zb.is_finite() && zb <= 0.0 {
        let lam = (-zb).max(1e-6);
        let span = zb - za;
        let mut iter = 0usize;
        let limit = n.saturating_mul(10_000).max(100_000);
        while out.len() < n {
            iter += 1;
            if iter > limit {
                return Err("truncated normal left-tail sampler exceeded iteration limit".into());
            }
            let u = rng.uniform();
            let s = if span.is_finite() {
                -(1.0 + u * (-lam * span).exp_m1()).ln() / lam
            } else {
                -(1.0 - u).max(1e-300).ln() / lam
            };
            if rng.uniform() <= (-0.5 * s * s).exp() {
                out.push((zb - s).clamp(za, zb));
            }
        }
        return Ok(out);
    }
    Err(format!(
        "truncated normal sampler could not cover interval [{za}, {zb}]"
    ))
}

// ----------------------------------------------------------------------------
// 19. Lognormal (RooLognormal)
// ----------------------------------------------------------------------------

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

    #[inline]
    fn resolve_mu_sigma(&self, m0: f64, k: f64) -> Result<(f64, f64, f64, f64), String> {
        if !m0.is_finite() || !k.is_finite() {
            return Err(format!("Lognormal non-finite parameters m0={m0}, k={k}"));
        }
        if self.use_standard_parametrization {
            if k <= 0.0 {
                return Err(format!("Lognormal standard sigma k must be > 0, got {k}"));
            }
            Ok((m0, k, 1.0, 1.0))
        } else {
            if m0 <= 0.0 {
                return Err(format!("Lognormal median m0 must be > 0, got {m0}"));
            }
            if k <= 0.0 {
                return Err(format!("Lognormal shape k must be > 0, got {k}"));
            }
            let ln_k = k.ln();
            let sigma = ln_k.abs();
            if !sigma.is_finite() || sigma <= 0.0 {
                return Err(format!("Lognormal shape k must not equal 1.0, got {k}"));
            }
            let dmu_dm0 = 1.0 / m0;
            let dsig_dk = if ln_k > 0.0 { 1.0 / k } else { -1.0 / k };
            Ok((m0.ln(), sigma, dmu_dm0, dsig_dk))
        }
    }

    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        if !xv.is_finite() || xv <= 0.0 {
            return 0.0;
        }
        let m0 = self.m0.eval_at(x, params);
        let k = self.k.eval_at(x, params);
        let Ok((mu, sigma, dmu_dm0, dsig_dk)) = self.resolve_mu_sigma(m0, k) else {
            return 0.0;
        };
        let inv_s = 1.0 / sigma;
        let z = (xv.ln() - mu) * inv_s;
        let val = (-0.5 * z * z).exp() / (SQRT_2PI * sigma * xv);
        if !grad_out.is_empty() && val > 0.0 && val.is_finite() {
            let d_mu = val * z * inv_s;
            let d_sigma = val * (z * z - 1.0) * inv_s;
            self.m0.accum_grad_at(x, params, d_mu * dmu_dm0, grad_out);
            self.k.accum_grad_at(x, params, d_sigma * dsig_dk, grad_out);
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
        let k = self.k.eval_at(cond_x, params);
        let (mu, sigma, dmu_dm0, dsig_dk) = self.resolve_mu_sigma(m0, k)?;
        if hi <= 0.0 {
            return Ok(0.0);
        }
        let inv_s = 1.0 / sigma;
        let z_hi = (hi.ln() - mu) * inv_s;
        let z_lo = if lo <= 0.0 {
            f64::NEG_INFINITY
        } else {
            (lo.ln() - mu) * inv_s
        };
        let erf_lo = if z_lo.is_finite() {
            z_lo * INV_SQRT_2
        } else {
            f64::NEG_INFINITY
        };
        let z_val = 0.5 * erf_diff_ext(erf_lo, z_hi * INV_SQRT_2);
        if !grad_out.is_empty() {
            let phi_hi = (-0.5 * z_hi * z_hi).exp() / SQRT_2PI;
            let (phi_lo, z_phi_lo) = if z_lo.is_finite() {
                let p = (-0.5 * z_lo * z_lo).exp() / SQRT_2PI;
                (p, z_lo * p)
            } else {
                (0.0, 0.0)
            };
            let d_mu = (phi_lo - phi_hi) * inv_s;
            let d_sigma = (z_phi_lo - z_hi * phi_hi) * inv_s;
            self.m0
                .accum_grad_at(cond_x, params, d_mu * dmu_dm0, grad_out);
            self.k
                .accum_grad_at(cond_x, params, d_sigma * dsig_dk, grad_out);
        }
        Ok(z_val)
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
        if hi <= 0.0 {
            return Err(format!(
                "Lognormal sampling requires hi > 0, got [{lo}, {hi}]"
            ));
        }
        let m0 = self.m0.eval_at(cond_x, params);
        let k = self.k.eval_at(cond_x, params);
        let (mu, sigma, _, _) = self.resolve_mu_sigma(m0, k)?;
        let z_hi = (hi.ln() - mu) / sigma;
        let z_lo = if lo <= 0.0 {
            f64::NEG_INFINITY
        } else {
            (lo.ln() - mu) / sigma
        };
        let zs = sample_truncated_std_normal(z_lo, z_hi, n, rng)?;
        let a = lo.max(0.0);
        Ok(zs
            .into_iter()
            .map(|z| (mu + sigma * z).exp().clamp(a, hi))
            .collect())
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.m0.collect_params(out);
        self.k.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.m0.collect_obs(out);
        self.k.collect_obs(out);
    }

    pub fn hints(&self, cond_x: &[f64], params: &[f64]) -> Vec<f64> {
        let m0 = self.m0.eval_at(cond_x, params);
        let k = self.k.eval_at(cond_x, params);
        let Ok((mu, sigma, _, _)) = self.resolve_mu_sigma(m0, k) else {
            return Vec::new();
        };
        let mode = (mu - sigma * sigma).exp();
        let med = mu.exp();
        vec![
            (mu - 3.0 * sigma).exp(),
            mode,
            med,
            (mu + sigma).exp(),
            (mu + 3.0 * sigma).exp(),
        ]
    }
}

// ----------------------------------------------------------------------------
// 20. Novosibirsk (RooNovosibirsk)
// ----------------------------------------------------------------------------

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
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        let pk = self.peak.eval_at(x, params);
        let w = self.width.eval_at(x, params);
        let t = self.tail.eval_at(x, params);
        if !xv.is_finite() || !pk.is_finite() || !w.is_finite() || w <= 0.0 || !t.is_finite() {
            return 0.0;
        }
        let inv_w = 1.0 / w;
        let d = (xv - pk) * inv_w;
        let Some((u, du_dd, du_dt)) = novo_u_and_derivs(d, t) else {
            return 0.0;
        };
        let (_, _, s0, ds0_dt) = novo_sigma0_and_ratio(t);
        let val = (-0.5 * (u * u + s0 * s0)).exp();
        if !grad_out.is_empty() && val > 0.0 && val.is_finite() {
            let dg_dpk = val * u * du_dd * inv_w;
            let dg_dw = val * u * du_dd * d * inv_w;
            let dg_dt = val * (-u * du_dt - s0 * ds0_dt);
            self.peak.accum_grad_at(x, params, dg_dpk, grad_out);
            self.width.accum_grad_at(x, params, dg_dw, grad_out);
            self.tail.accum_grad_at(x, params, dg_dt, grad_out);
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
        let pk = self.peak.eval_at(cond_x, params);
        let w = self.width.eval_at(cond_x, params);
        let t = self.tail.eval_at(cond_x, params);
        if !pk.is_finite() || !w.is_finite() || w <= 0.0 || !t.is_finite() {
            return Err(format!(
                "Novosibirsk invalid parameters peak={pk}, width={w}, tail={t}"
            ));
        }
        let inv_w = 1.0 / w;
        let d_lo = (lo - pk) * inv_w;
        let d_hi = (hi - pk) * inv_w;
        let (r, dr_dt, s0, ds0_dt) = novo_sigma0_and_ratio(t);

        let lo_u = novo_u_and_derivs(d_lo, t);
        let hi_u = novo_u_and_derivs(d_hi, t);

        // If neither endpoint is inside support (q <= 0 at both), the entire interval is outside support
        // since q(x) = 1 - t*(x - pk)/w is monotone in x.
        if lo_u.is_none() && hi_u.is_none() {
            return Ok(0.0);
        }

        let (s_lo, e_lo, g_lo, ds_lo_dt) = match lo_u {
            Some((u, _, du_dt)) => {
                let s = u - s0;
                let e = (-0.5 * s * s).exp();
                let g = (-0.5 * (u * u + s0 * s0)).exp();
                (s, e, g, du_dt - ds0_dt)
            }
            // q(lo) <= 0 with q(hi) > 0 only happens when t < 0 (s0 < 0), where u -> +inf as q -> 0+.
            None => (f64::INFINITY, 0.0, 0.0, 0.0),
        };
        let (s_hi, e_hi, g_hi, ds_hi_dt) = match hi_u {
            Some((u, _, du_dt)) => {
                let s = u - s0;
                let e = (-0.5 * s * s).exp();
                let g = (-0.5 * (u * u + s0 * s0)).exp();
                (s, e, g, du_dt - ds0_dt)
            }
            // q(hi) <= 0 with q(lo) > 0 only happens when t > 0 (s0 > 0), where u -> -inf as q -> 0+.
            None => (f64::NEG_INFINITY, 0.0, 0.0, 0.0),
        };

        let erf_hi = if s_hi.is_finite() {
            s_hi * INV_SQRT_2
        } else {
            s_hi
        };
        let erf_lo = if s_lo.is_finite() {
            s_lo * INV_SQRT_2
        } else {
            s_lo
        };
        let e_int = SQRT_PI_OVER_2 * erf_diff_ext(erf_hi, erf_lo);
        let z = w * r * e_int;
        if !grad_out.is_empty() {
            let dz_dpk = g_lo - g_hi;
            let dz_dw = z * inv_w + d_lo * g_lo - d_hi * g_hi;
            let dz_dt = w * dr_dt * e_int + w * r * (e_lo * ds_lo_dt - e_hi * ds_hi_dt);
            self.peak.accum_grad_at(cond_x, params, dz_dpk, grad_out);
            self.width.accum_grad_at(cond_x, params, dz_dw, grad_out);
            self.tail.accum_grad_at(cond_x, params, dz_dt, grad_out);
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
        let pk = self.peak.eval_at(cond_x, params);
        let w = self.width.eval_at(cond_x, params);
        let t = self.tail.eval_at(cond_x, params);
        if !pk.is_finite() || !w.is_finite() || w <= 0.0 || !t.is_finite() {
            return Err(format!(
                "Novosibirsk invalid parameters peak={pk}, width={w}, tail={t}"
            ));
        }
        let d_lo = (lo - pk) / w;
        let d_hi = (hi - pk) / w;
        let (_, _, s0, _) = novo_sigma0_and_ratio(t);
        let lo_u = novo_u_and_derivs(d_lo, t);
        let hi_u = novo_u_and_derivs(d_hi, t);
        if lo_u.is_none() && hi_u.is_none() {
            return Err("Novosibirsk has zero support on sampling interval".into());
        }
        let s_lo = lo_u.map_or(f64::INFINITY, |(u, _, _)| u - s0);
        let s_hi = hi_u.map_or(f64::NEG_INFINITY, |(u, _, _)| u - s0);
        let zs = sample_truncated_std_normal(s_hi, s_lo, n, rng)?;
        let mut out = Vec::with_capacity(n);
        if t.abs() <= 1e-8 {
            for z in zs {
                // s = u - s0 ≈ -d -> x = pk - w * z
                out.push((pk - w * z).clamp(lo, hi));
            }
        } else {
            for z in zs {
                let u = z + s0;
                let q = (s0 * u).exp();
                let xv = pk + (w / t) * (1.0 - q);
                out.push(xv.clamp(lo, hi));
            }
        }
        Ok(out)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.peak.collect_params(out);
        self.width.collect_params(out);
        self.tail.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.peak.collect_obs(out);
        self.width.collect_obs(out);
        self.tail.collect_obs(out);
    }

    pub fn hints(&self, cond_x: &[f64], params: &[f64]) -> Vec<f64> {
        let pk = self.peak.eval_at(cond_x, params);
        let w = self.width.eval_at(cond_x, params).abs();
        if !pk.is_finite() || !w.is_finite() || w <= 0.0 {
            return Vec::new();
        }
        vec![pk - 3.0 * w, pk - w, pk, pk + w, pk + 3.0 * w]
    }
}

// ----------------------------------------------------------------------------
// 21. Johnson S_U (RooJohnson)
// ----------------------------------------------------------------------------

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

    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        if !xv.is_finite() || xv < self.mass_threshold {
            return 0.0;
        }
        let mu = self.mu.eval_at(x, params);
        let lam = self.lambda.eval_at(x, params);
        let gam = self.gamma.eval_at(x, params);
        let del = self.delta.eval_at(x, params);
        if !mu.is_finite()
            || !lam.is_finite()
            || lam <= 0.0
            || !gam.is_finite()
            || !del.is_finite()
            || del <= 0.0
        {
            return 0.0;
        }
        let inv_lam = 1.0 / lam;
        let y = (xv - mu) * inv_lam;
        let r2 = 1.0 + y * y;
        let r = r2.sqrt();
        let s = y.asinh();
        let z = gam + del * s;
        let val = (del * inv_lam / (SQRT_2PI * r)) * (-0.5 * z * z).exp();
        if !grad_out.is_empty() && val > 0.0 && val.is_finite() {
            let dln_dy = -y / r2 - z * del / r;
            let d_mu = val * (-inv_lam * dln_dy);
            let d_lam = val * (-inv_lam - y * inv_lam * dln_dy);
            let d_gam = -val * z;
            let d_del = val * (1.0 / del - z * s);
            self.mu.accum_grad_at(x, params, d_mu, grad_out);
            self.lambda.accum_grad_at(x, params, d_lam, grad_out);
            self.gamma.accum_grad_at(x, params, d_gam, grad_out);
            self.delta.accum_grad_at(x, params, d_del, grad_out);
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
        let mu = self.mu.eval_at(cond_x, params);
        let lam = self.lambda.eval_at(cond_x, params);
        let gam = self.gamma.eval_at(cond_x, params);
        let del = self.delta.eval_at(cond_x, params);
        if !mu.is_finite()
            || !lam.is_finite()
            || lam <= 0.0
            || !gam.is_finite()
            || !del.is_finite()
            || del <= 0.0
        {
            return Err(format!(
                "Johnson invalid parameters mu={mu}, lambda={lam}, gamma={gam}, delta={del}"
            ));
        }
        let a = lo.max(self.mass_threshold);
        if a >= hi {
            return Ok(0.0);
        }
        let inv_lam = 1.0 / lam;
        let ya = (a - mu) * inv_lam;
        let yb = (hi - mu) * inv_lam;
        let sa = ya.asinh();
        let sb = yb.asinh();
        let za = gam + del * sa;
        let zb = gam + del * sb;
        let z_int = 0.5 * erf_diff(za * INV_SQRT_2, zb * INV_SQRT_2);
        if !grad_out.is_empty() {
            let ra = (1.0 + ya * ya).sqrt();
            let rb = (1.0 + yb * yb).sqrt();
            let phi_a = (-0.5 * za * za).exp() / SQRT_2PI;
            let phi_b = (-0.5 * zb * zb).exp() / SQRT_2PI;
            // d(z_e)/dmu = -del / (lam * r_e), d(z_e)/dlam = -del * y_e / (lam * r_e)
            // d(z_e)/dgam = 1, d(z_e)/ddel = s_e
            let d_mu = (phi_b * (-del * inv_lam / rb)) - (phi_a * (-del * inv_lam / ra));
            let d_lam = (phi_b * (-del * yb * inv_lam / rb)) - (phi_a * (-del * ya * inv_lam / ra));
            let d_gam = phi_b - phi_a;
            let d_del = phi_b * sb - phi_a * sa;
            self.mu.accum_grad_at(cond_x, params, d_mu, grad_out);
            self.lambda.accum_grad_at(cond_x, params, d_lam, grad_out);
            self.gamma.accum_grad_at(cond_x, params, d_gam, grad_out);
            self.delta.accum_grad_at(cond_x, params, d_del, grad_out);
        }
        Ok(z_int)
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
        let a = lo.max(self.mass_threshold);
        if a >= hi {
            return Err("Johnson has zero support on sampling interval".into());
        }
        let mu = self.mu.eval_at(cond_x, params);
        let lam = self.lambda.eval_at(cond_x, params);
        let gam = self.gamma.eval_at(cond_x, params);
        let del = self.delta.eval_at(cond_x, params);
        if !mu.is_finite()
            || !lam.is_finite()
            || lam <= 0.0
            || !gam.is_finite()
            || !del.is_finite()
            || del <= 0.0
        {
            return Err(format!(
                "Johnson invalid parameters mu={mu}, lambda={lam}, gamma={gam}, delta={del}"
            ));
        }
        let za = gam + del * ((a - mu) / lam).asinh();
        let zb = gam + del * ((hi - mu) / lam).asinh();
        let zs = sample_truncated_std_normal(za, zb, n, rng)?;
        Ok(zs
            .into_iter()
            .map(|z| (mu + lam * ((z - gam) / del).sinh()).clamp(a, hi))
            .collect())
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.mu.collect_params(out);
        self.lambda.collect_params(out);
        self.gamma.collect_params(out);
        self.delta.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.mu.collect_obs(out);
        self.lambda.collect_obs(out);
        self.gamma.collect_obs(out);
        self.delta.collect_obs(out);
    }

    pub fn hints(&self, cond_x: &[f64], params: &[f64]) -> Vec<f64> {
        let mu = self.mu.eval_at(cond_x, params);
        let lam = self.lambda.eval_at(cond_x, params).abs();
        let gam = self.gamma.eval_at(cond_x, params);
        let del = self.delta.eval_at(cond_x, params).abs();
        if !mu.is_finite() || !lam.is_finite() || lam <= 0.0 || !gam.is_finite() || del <= 0.0 {
            return Vec::new();
        }
        let med = mu + lam * (-gam / del).sinh();
        let q1 = mu + lam * ((-1.0 - gam) / del).sinh();
        let q3 = mu + lam * ((1.0 - gam) / del).sinh();
        let mut h = vec![q1, med, q3];
        if self.mass_threshold.is_finite() {
            h.push(self.mass_threshold);
        }
        h
    }
}

// ----------------------------------------------------------------------------
// 22. ExpPdf (CMS Combine `HMuMuRooPdfs::RooExpPdf`)
// ----------------------------------------------------------------------------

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

    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        let a1 = self.a1.eval_at(x, params);
        let x0 = self.offset.eval_at(x, params);
        if !xv.is_finite() || !a1.is_finite() || !x0.is_finite() {
            return 0.0;
        }
        let dx = xv - x0;
        let val = (a1 * dx).exp();
        if !grad_out.is_empty() && val.is_finite() {
            self.a1.accum_grad_at(x, params, dx * val, grad_out);
            self.offset.accum_grad_at(x, params, -a1 * val, grad_out);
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
        let a1 = self.a1.eval_at(cond_x, params);
        let x0 = self.offset.eval_at(cond_x, params);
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
        if !grad_out.is_empty() {
            let dx0 = (a1 * u_lo).exp() - (a1 * u_hi).exp();
            self.a1.accum_grad_at(cond_x, params, da1, grad_out);
            self.offset.accum_grad_at(cond_x, params, dx0, grad_out);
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
        let a1 = self.a1.eval_at(cond_x, params);
        if !a1.is_finite() {
            return Err(format!("ExpPdf non-finite slope a1={a1}"));
        }
        Ok(sample_exponential_1d(a1, lo, hi, n, rng))
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.a1.collect_params(out);
        self.offset.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.a1.collect_obs(out);
        self.offset.collect_obs(out);
    }
}

// ----------------------------------------------------------------------------
// 23. PowerLawPdf (CMS Combine `HMuMuRooPdfs::RooPowerLawPdf`)
// ----------------------------------------------------------------------------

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

    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = obs_val(x, self.obs_idx);
        let p = self.exponent.eval_at(x, params);
        let x0 = self.offset.eval_at(x, params);
        if !xv.is_finite() || !p.is_finite() || !x0.is_finite() {
            return 0.0;
        }
        let u = xv - x0;
        if u <= 0.0 {
            return 0.0;
        }
        let ln_u = u.ln();
        let val = (p * ln_u).exp();
        if !grad_out.is_empty() && val.is_finite() {
            self.exponent.accum_grad_at(x, params, val * ln_u, grad_out);
            self.offset.accum_grad_at(x, params, -val * p / u, grad_out);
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
        let p = self.exponent.eval_at(cond_x, params);
        let x0 = self.offset.eval_at(cond_x, params);
        if !p.is_finite() || !x0.is_finite() {
            return Err(format!(
                "PowerLawPdf non-finite parameters exponent={p}, offset={x0}"
            ));
        }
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
        if !grad_out.is_empty() {
            // By Leibniz rule on int_{lo-x0}^{hi-x0} u^p du: dZ/dx0 = u_lo^p - u_hi^p.
            let dx0 = (p * ln_lo).exp() - (p * ln_hi).exp();
            self.exponent.accum_grad_at(cond_x, params, dp, grad_out);
            self.offset.accum_grad_at(cond_x, params, dx0, grad_out);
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
        let p = self.exponent.eval_at(cond_x, params);
        let x0 = self.offset.eval_at(cond_x, params);
        if !p.is_finite() || !x0.is_finite() {
            return Err(format!(
                "PowerLawPdf non-finite parameters exponent={p}, offset={x0}"
            ));
        }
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
        Ok(out)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.exponent.collect_params(out);
        self.offset.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.exponent.collect_obs(out);
        self.offset.collect_obs(out);
    }
}
