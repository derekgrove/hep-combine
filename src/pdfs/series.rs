//! Densities that are sums over a variable number of coefficients: [`SumExp`], [`Bernstein`],
//! [`Chebychev`], [`Laurent`] and [`Dijet`]; and the parameterless [`Uniform`].

use super::analytic::steep_exponential;
use super::leaf::{domain_1d, LeafPdf};
use super::special::{
    adaptive_integrate_vec, exp_integral_and_deriv, gauss_legendre_32, QuadConfig,
};
use super::{value_or_nan, with_small_buf, ParamRef};
use crate::fit::Rng;

/// `start + Σ_k w_k b_k` over pairs of a coefficient and its basis value `b_k`, accumulating the
/// gradient. `weight(c)` is the weight for the coefficient value `c`, and its derivative.
#[inline]
fn weighted_sum<'a>(
    start: f64,
    weight: impl Fn(f64) -> (f64, f64),
    terms: impl Iterator<Item = (&'a ParamRef, f64)>,
    x: &[f64],
    params: &[f64],
    grad_out: &mut [f64],
) -> f64 {
    let mut total = start;
    for (coeff, basis) in terms {
        let (w, dw_dc) = weight(coeff.eval_at(x, params));
        total += w * basis;
        if !grad_out.is_empty() {
            coeff.accum_grad_at(x, params, basis * dw_dc, grad_out);
        }
    }
    total
}

/// [`weighted_sum`] with the coefficients themselves as weights.
#[inline]
fn linear_sum<'a>(
    start: f64,
    terms: impl Iterator<Item = (&'a ParamRef, f64)>,
    x: &[f64],
    params: &[f64],
    grad_out: &mut [f64],
) -> f64 {
    weighted_sum(start, |c| (c, 1.0), terms, x, params, grad_out)
}

/// Reference range of the polynomials of `pdf`.
fn check_range(pdf: &str, x_min: f64, x_max: f64) -> Result<(), String> {
    if !x_min.is_finite() || !x_max.is_finite() || x_max <= x_min {
        return Err(format!("invalid {pdf} range [{x_min}, {x_max}]"));
    }
    Ok(())
}

// ============================================================================
// SumExp
// ============================================================================

/// Sum of exponentials PDF: $g(x) = \sum_k c_k e^{\lambda_k x}$.
#[derive(Debug, Clone, PartialEq)]
pub struct SumExp {
    pub obs_idx: usize,
    /// `(coeff, lambda)` pairs for each exponential term.
    pub terms: Vec<(ParamRef, ParamRef)>,
}

impl SumExp {
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = value_or_nan(x, self.obs_idx);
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
}

impl LeafPdf for SumExp {
    fn obs_idx(&self) -> usize {
        self.obs_idx
    }

    fn features(&self, cond_x: &[f64], domain: &[(f64, f64)], params: &[f64]) -> Vec<(f64, f64)> {
        let range = domain_1d(domain, self.obs_idx).ok();
        let slopes = self
            .terms
            .iter()
            .map(|(_, slope)| slope.eval_at(cond_x, params));
        slopes
            .filter_map(|slope| steep_exponential(slope, range))
            .collect()
    }
}

// ============================================================================
// Bernstein (RooBernstein / RooBernsteinFast)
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
    /// Weight of a coefficient with value `c`, and its derivative.
    #[inline]
    fn weight(&self, c: f64) -> (f64, f64) {
        if self.squared_coeffs {
            (c * c, 2.0 * c)
        } else {
            (c, 1.0)
        }
    }

    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let n_c = self.coeffs.len();
        let xv = value_or_nan(x, self.obs_idx);
        if n_c == 0 || self.x_max <= self.x_min || !xv.is_finite() {
            return 0.0;
        }
        let t = (xv - self.x_min) / (self.x_max - self.x_min);
        with_small_buf::<33, _>(n_c, |basis| {
            bernstein_basis(n_c - 1, t, basis);
            let terms = self.coeffs.iter().zip(basis.iter().copied());
            weighted_sum(0.0, |c| self.weight(c), terms, x, params, grad_out)
        })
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
        check_range("Bernstein", self.x_min, self.x_max)?;
        let span = self.x_max - self.x_min;
        let ua = (lo - self.x_min) / span;
        let ub = (hi - self.x_min) / span;
        let scale = span / n_c as f64;
        let weight = |c| self.weight(c);

        let full_domain = ua.abs() <= 1e-14 && (ub - 1.0).abs() <= 1e-14;
        if full_domain {
            let terms = self.coeffs.iter().map(|coeff| (coeff, scale));
            return Ok(weighted_sum(0.0, weight, terms, cond_x, params, grad_out));
        }

        // Exact subinterval integral using antiderivative:
        // int_0^u B_{k,d}(t) dt = (1 / (d+1)) * sum_{j=k+1}^{d+1} B_{j,d+1}(u)
        let mut ba = vec![0.0_f64; n_c + 1];
        let mut bb = vec![0.0_f64; n_c + 1];
        bernstein_basis(n_c, ua, &mut ba);
        bernstein_basis(n_c, ub, &mut bb);
        // Suffix sums S_k = sum_{j=k+1}^{d+1} (B_{j,d+1}(ub) - B_{j,d+1}(ua))
        let mut suffix = 0.0_f64;
        let terms = (0..n_c).rev().map(|k| {
            suffix += bb[k + 1] - ba[k + 1];
            (&self.coeffs[k], scale * suffix)
        });
        Ok(weighted_sum(0.0, weight, terms, cond_x, params, grad_out))
    }
}

impl LeafPdf for Bernstein {
    fn obs_idx(&self) -> usize {
        self.obs_idx
    }
}

// ============================================================================
// Chebychev (RooChebychev)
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

/// $T_0(u), T_1(u), T_2(u), \dots$
#[inline]
fn chebychev_polynomials(u: f64) -> impl Iterator<Item = f64> {
    let (mut current, mut next) = (1.0, u);
    std::iter::repeat_with(move || {
        let value = current;
        (current, next) = (next, 2.0 * u * next - current);
        value
    })
}

impl Chebychev {
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let xv = value_or_nan(x, self.obs_idx);
        if self.x_max <= self.x_min || !xv.is_finite() {
            return 0.0;
        }
        let mid = 0.5 * (self.x_min + self.x_max);
        let half = 0.5 * (self.x_max - self.x_min);
        let polynomials = chebychev_polynomials((xv - mid) / half).skip(1);
        linear_sum(
            1.0,
            self.coeffs.iter().zip(polynomials),
            x,
            params,
            grad_out,
        )
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        check_range("Chebychev", self.x_min, self.x_max)?;
        let mid = 0.5 * (self.x_min + self.x_max);
        let half = 0.5 * (self.x_max - self.x_min);
        let ua = (lo - mid) / half;
        let ub = (hi - mid) / half;
        // Constant term: int_{lo}^{hi} 1 dx = half * (ub - ua)
        let constant = half * (ub - ua);
        if self.coeffs.is_empty() {
            return Ok(constant);
        }

        // Exact antiderivatives, from T_0..=T_{d+1} at ua and ub:
        // int T_1(u) du = 0.5 * u^2
        // int T_n(u) du = 0.5 * (T_{n+1}(u)/(n+1) - T_{n-1}(u)/(n-1)) for n >= 2
        let d = self.coeffs.len();
        let ta: Vec<f64> = chebychev_polynomials(ua).take(d + 2).collect();
        let tb: Vec<f64> = chebychev_polynomials(ub).take(d + 2).collect();
        let antiderivative =
            |t: &[f64], n: usize| 0.5 * (t[n + 1] / (n + 1) as f64 - t[n - 1] / (n - 1) as f64);
        let terms = self.coeffs.iter().enumerate().map(|(k, coeff)| {
            let integral = if k == 0 {
                half * 0.5 * (ub * ub - ua * ua)
            } else {
                half * (antiderivative(&tb, k + 1) - antiderivative(&ta, k + 1))
            };
            (coeff, integral)
        });
        Ok(linear_sum(constant, terms, cond_x, params, grad_out))
    }
}

impl LeafPdf for Chebychev {
    fn obs_idx(&self) -> usize {
        self.obs_idx
    }
}

// ============================================================================
// Laurent (hep-combine native Laurent series; flashgg uses RooAddPdf of RooPower)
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
        let power = |k: usize| {
            let step = k.div_ceil(2) as f64;
            if k % 2 == 1 {
                4.0 - step
            } else {
                4.0 + step
            }
        };
        (0..order).map(power).collect()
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
        let xv = value_or_nan(x, self.obs_idx);
        if !xv.is_finite() || xv <= 0.0 || self.coeffs.len() != self.powers.len() {
            return 0.0;
        }
        let ln_x = xv.ln();
        let basis = self.powers.iter().map(|&p| (-p * ln_x).exp());
        linear_sum(0.0, self.coeffs.iter().zip(basis), x, params, grad_out)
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
        let (ln_a, ln_b) = (lo.ln(), hi.ln());
        let integrals = self
            .powers
            .iter()
            .map(|&p| exp_integral_and_deriv(1.0 - p, ln_a, ln_b).0);
        let terms = self.coeffs.iter().zip(integrals);
        Ok(linear_sum(0.0, terms, cond_x, params, grad_out))
    }
}

impl LeafPdf for Laurent {
    fn obs_idx(&self) -> usize {
        self.obs_idx
    }
}

// ============================================================================
// Dijet (CMS EXO scouting / dijet family)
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
    /// `g(x)` for the parameter values `pv` (len 2..=5), and
    /// `d ln g / d pv = [ln(1 - u), ln u, ln² u, ...]`.
    #[inline]
    fn eval_raw(x: f64, sqrt_s: f64, pv: &[f64]) -> (f64, [f64; 5]) {
        let mut log_terms = [0.0_f64; 5];
        let u = x / sqrt_s;
        if u <= 0.0 || u >= 1.0 {
            return (0.0, log_terms);
        }
        let lu = u.ln();
        let mut lu_pow = lu;
        log_terms[0] = (-u).ln_1p();
        for term in &mut log_terms[1..pv.len()] {
            *term = lu_pow;
            lu_pow *= lu;
        }
        let exponent: f64 = pv.iter().zip(&log_terms).map(|(p, term)| p * term).sum();
        (exponent.exp(), log_terms)
    }

    fn param_values(&self, x: &[f64], params: &[f64]) -> [f64; 5] {
        let mut pv = [0.0_f64; 5];
        for (slot, param) in pv.iter_mut().zip(&self.params) {
            *slot = param.eval_at(x, params);
        }
        pv
    }

    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let np = self.params.len();
        let xv = value_or_nan(x, self.obs_idx);
        if !(2..=5).contains(&np)
            || self.sqrt_s <= 0.0
            || !self.sqrt_s.is_finite()
            || !xv.is_finite()
        {
            return 0.0;
        }
        let pv = self.param_values(x, params);
        let (val, log_terms) = Self::eval_raw(xv, self.sqrt_s, &pv[..np]);
        if !grad_out.is_empty() && val > 0.0 && val.is_finite() {
            for (param, term) in self.params.iter().zip(&log_terms) {
                param.accum_grad_at(x, params, val * term, grad_out);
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
        let pv = self.param_values(cond_x, params);
        if let Some(k) = pv.iter().position(|v| !v.is_finite()) {
            return Err(format!(
                "Dijet parameter p{} is non-finite: {}",
                k + 1,
                pv[k]
            ));
        }

        // Integrate in log-space t = ln(x) so steeply falling spectra become smooth.
        let n_extra = if grad_out.is_empty() { 0 } else { np };
        let cfg = QuadConfig {
            rtol: 1e-11,
            atol: 1e-13,
            max_depth: 12,
        };
        let (z, ext) = adaptive_integrate_vec(lo.ln(), hi.ln(), n_extra, cfg, &[], |lt, out| {
            let xv = lt.exp();
            let (density, log_terms) = Self::eval_raw(xv, self.sqrt_s, &pv[..np]);
            let val = density * xv; // Jacobian dx/dt = x
            for (slot, term) in out.iter_mut().zip(&log_terms) {
                *slot = val * term;
            }
            val
        })?;
        for (param, &d) in self.params.iter().zip(&ext) {
            param.accum_grad_at(cond_x, params, d, grad_out);
        }
        Ok(z)
    }

    /// Fast 32-pt log-space Gauss–Legendre value-only helper (exposed for diagnostics/benchmarks).
    pub fn integral_gl32(&self, lo: f64, hi: f64, params: &[f64]) -> Result<f64, String> {
        let np = self.params.len();
        if !(2..=5).contains(&np) || lo <= 0.0 || hi >= self.sqrt_s {
            return Err("invalid Dijet configuration for GL32".into());
        }
        let pv = self.param_values(&[], params);
        Ok(gauss_legendre_32(lo.ln(), hi.ln(), |lt| {
            let xv = lt.exp();
            Self::eval_raw(xv, self.sqrt_s, &pv[..np]).0 * xv
        }))
    }
}

impl LeafPdf for Dijet {
    fn obs_idx(&self) -> usize {
        self.obs_idx
    }
}

// ============================================================================
// Uniform (RooUniform)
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

    pub fn eval_unnorm(&self, x: &[f64]) -> f64 {
        let inside = |&oi: &usize| value_or_nan(x, oi).is_finite();
        if self.obs_indices.iter().all(inside) {
            1.0
        } else {
            0.0
        }
    }

    pub fn integral(&self, domain: &[(f64, f64)]) -> Result<f64, String> {
        let mut volume = 1.0_f64;
        for &oi in &self.obs_indices {
            let (lo, hi) = domain_1d(domain, oi)?;
            volume *= hi - lo;
        }
        Ok(volume)
    }

    pub fn sample(
        &self,
        domain: &[(f64, f64)],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<Vec<f64>>, String> {
        let mut out = vec![vec![0.0; n]; domain.len()];
        for &oi in &self.obs_indices {
            out[oi] = Self::sample_1d(domain_1d(domain, oi)?, n, rng);
        }
        Ok(out)
    }

    pub(crate) fn sample_1d((lo, hi): (f64, f64), n: usize, rng: &mut Rng) -> Vec<f64> {
        (0..n).map(|_| lo + rng.uniform() * (hi - lo)).collect()
    }
}
