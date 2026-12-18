//! Pure-Rust (`#![forbid(unsafe_code)]`), zero-dependency iterative Cooley–Tukey radix-2 FFT
//! and 1D numerical convolution PDF (`RooFFTConvPdf`).
//!
//! Convolves any 1D `physics` [`Pdf`] with any 1D `resolution` [`Pdf`] over an observable domain
//! `[lo, hi]` with configurable `buffer_fraction` (default `0.1`, matching RooFit
//! `RooFFTConvPdf::setBufferFraction`), `buffer_strategy` (`Extend`, `Mirror`, `Flat`), and
//! power-of-2 grid size `n_bins` (default `1024`, safely capped at [`MAX_FFT_BINS`] for `EXT-06`).
//! The convolved density is interpolated by a positivity-preserving uniform-grid natural cubic
//! spline with exact $O(1)$ piecewise-quartic integration, exact normalization on `[lo, hi]`,
//! thread-safe memoization, and analytic child-derivative convolution parameter gradients.

use std::f64::consts::PI;
use std::ops::{Add, Mul, Sub};
use std::sync::{Arc, OnceLock, RwLock};

use super::analytic::domain_1d;
use super::{Pdf, PreparedPdf, PreparedScratch, validate_batch_columns};
use crate::fit::Rng;

/// Default power-of-2 FFT grid size matching fast, high-accuracy 1D convolution.
pub const DEFAULT_FFT_BINS: usize = 1024;

/// Minimum allowed power-of-2 FFT grid size for [`FftConvPdf`].
pub const MIN_FFT_BINS: usize = 256;

/// Hard upper bound on FFT grid size (`EXT-06` allocation safety cap: $2^{20} = 1{,}048{,}576$).
pub const MAX_FFT_BINS: usize = 1 << 20;

/// Default total domain buffer fraction (half applied on each side, matching RooFit
/// `RooFFTConvPdf::_bufFrac = 0.1`).
pub const DEFAULT_BUFFER_FRACTION: f64 = 0.1;

/// Hard upper bound on `buffer_fraction` (`EXT-06` safety cap).
pub const MAX_BUFFER_FRACTION: f64 = 100.0;

// ============================================================================
// Complex arithmetic & iterative Cooley-Tukey radix-2 FFT / IFFT
// ============================================================================

/// Minimal double-precision complex number for pure-Rust FFT transforms.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub const fn from_real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    #[inline]
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }
}

impl Add for Complex {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl Sub for Complex {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl Mul for Complex {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

/// Precomputed bit-reversal swap pairs and staged forward twiddle factors for a radix-2 FFT of
/// power-of-two size `n <= MAX_FFT_BINS` (`PDF-11`).
struct FftPlan {
    bitrev_swaps: Vec<(usize, usize)>,
    /// Flattened forward twiddles $e^{-2\pi i k / \text{len}}$ across stages `len = 2, 4, ..., n`.
    /// Stage with `half = len >> 1` starts at offset `half - 1` and has length `half`.
    fwd_twiddles: Vec<Complex>,
}

impl FftPlan {
    fn build(n: usize) -> Self {
        let mut bitrev_swaps = Vec::new();
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while (j & bit) != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                bitrev_swaps.push((i, j));
            }
        }
        let mut fwd_twiddles = Vec::with_capacity(n.saturating_sub(1));
        let mut len = 2usize;
        while len <= n {
            let half = len >> 1;
            let step_angle = -(2.0 * PI) / (len as f64);
            for k in 0..half {
                let (s, c) = (step_angle * (k as f64)).sin_cos();
                fwd_twiddles.push(Complex::new(c, s));
            }
            len <<= 1;
        }
        Self {
            bitrev_swaps,
            fwd_twiddles,
        }
    }
}

/// Process-wide cache of radix-2 FFT plans indexed by `log2(n)` for `0..=20` (`n <= MAX_FFT_BINS`).
static FFT_PLANS: [OnceLock<FftPlan>; 21] = [
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
];

#[inline]
fn fft_plan(n: usize) -> Option<&'static FftPlan> {
    let log2_n = n.trailing_zeros() as usize;
    FFT_PLANS
        .get(log2_n)
        .map(|cell| cell.get_or_init(|| FftPlan::build(n)))
}

/// Core in-place iterative Cooley–Tukey radix-2 decimation-in-time complex FFT using cached
/// bit-reversal swaps and twiddle factors (`PDF-11`).
///
/// `inverse == false` computes $X_k = \sum_{n=0}^{N-1} x_n e^{-2\pi i k n / N}$.
/// `inverse == true` computes $x_n = \frac{1}{N} \sum_{k=0}^{N-1} X_k e^{+2\pi i k n / N}$.
fn fft_radix2_core(buf: &mut [Complex], inverse: bool) -> Result<(), String> {
    let n = buf.len();
    if n == 0 || !n.is_power_of_two() {
        return Err(format!(
            "fft_radix2 requires a non-zero power-of-2 length, got {n}"
        ));
    }
    if n > MAX_FFT_BINS {
        return Err(format!(
            "fft_radix2 length {n} exceeds maximum allowed {MAX_FFT_BINS}"
        ));
    }
    if n == 1 {
        return Ok(());
    }
    let Some(plan) = fft_plan(n) else {
        return Err(format!(
            "fft_radix2 length {n} exceeds cached plan table limit {MAX_FFT_BINS}"
        ));
    };

    for &(i, j) in &plan.bitrev_swaps {
        buf.swap(i, j);
    }

    let mut len = 2usize;
    if !inverse {
        while len <= n {
            let half = len >> 1;
            let tw = &plan.fwd_twiddles[(half - 1)..(len - 1)];
            let mut start = 0usize;
            while start < n {
                for k in 0..half {
                    let u = buf[start + k];
                    let v = buf[start + k + half] * tw[k];
                    buf[start + k] = u + v;
                    buf[start + k + half] = u - v;
                }
                start += len;
            }
            len <<= 1;
        }
    } else {
        while len <= n {
            let half = len >> 1;
            let tw = &plan.fwd_twiddles[(half - 1)..(len - 1)];
            let mut start = 0usize;
            while start < n {
                for k in 0..half {
                    let u = buf[start + k];
                    let v = buf[start + k + half] * tw[k].conj();
                    buf[start + k] = u + v;
                    buf[start + k + half] = u - v;
                }
                start += len;
            }
            len <<= 1;
        }
        let inv_n = 1.0 / (n as f64);
        for c in buf.iter_mut() {
            c.re *= inv_n;
            c.im *= inv_n;
        }
    }
    Ok(())
}

/// In-place forward iterative Cooley–Tukey radix-2 complex FFT:
/// $$X_k = \sum_{n=0}^{N-1} x_n e^{-2\pi i k n / N}.$$
pub fn fft_radix2(buf: &mut [Complex]) -> Result<(), String> {
    fft_radix2_core(buf, false)
}

/// In-place inverse iterative Cooley–Tukey radix-2 complex FFT:
/// $$x_n = \frac{1}{N} \sum_{k=0}^{N-1} X_k e^{+2\pi i k n / N}.$$
pub fn ifft_radix2(buf: &mut [Complex]) -> Result<(), String> {
    fft_radix2_core(buf, true)
}

/// Round a requested bin count up to a safe power of 2 in `[MIN_FFT_BINS, MAX_FFT_BINS]`,
/// rejecting absurdly large counts (`EXT-06`).
pub fn normalize_fft_bins(requested: usize) -> Result<usize, String> {
    if requested > MAX_FFT_BINS {
        return Err(format!(
            "FFT bin count {requested} exceeds maximum allowed limit {MAX_FFT_BINS}"
        ));
    }
    let clamped = requested.max(MIN_FFT_BINS);
    let pow2 = clamped.next_power_of_two();
    if pow2 > MAX_FFT_BINS {
        Ok(MAX_FFT_BINS)
    } else {
        Ok(pow2)
    }
}

// ============================================================================
// RooFFTConvPdf buffer strategy & uniform cubic spline with exact integral
// ============================================================================

/// Buffer filling strategy matching RooFit `RooFFTConvPdf::BufStrat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BufferStrategy {
    /// Evaluate `physics` directly on the extended range `[lo - 0.5*frac*L, hi + 0.5*frac*L]`.
    #[default]
    Extend = 0,
    /// Reflect coordinates outside `[lo, hi]` across the boundaries.
    Mirror = 1,
    /// Clamp coordinates outside `[lo, hi]` to the boundary value.
    Flat = 2,
}

impl BufferStrategy {
    pub fn from_i32(code: i32) -> Self {
        match code {
            1 => Self::Mirror,
            2 => Self::Flat,
            _ => Self::Extend,
        }
    }

    pub fn as_i32(self) -> i32 {
        self as i32
    }

    #[inline]
    fn map_coord(self, x: f64, lo: f64, hi: f64) -> f64 {
        match self {
            Self::Extend => x,
            Self::Flat => x.clamp(lo, hi),
            Self::Mirror => {
                if x >= lo && x <= hi {
                    return x;
                }
                let span = hi - lo;
                if span <= 0.0 {
                    return lo;
                }
                let period = 2.0 * span;
                let mut u = (x - lo).rem_euclid(period);
                if u > span {
                    u = period - u;
                }
                (lo + u).clamp(lo, hi)
            }
        }
    }
}

/// Uniform-grid positivity-preserving cubic spline on `[x0, x0 + n_seg * dx]` with exact $O(1)$
/// evaluation, exact $O(1)$ definite integration, and exact inverse-CDF sampling.
#[derive(Debug, Clone)]
struct UniformCubicSpline {
    x0: f64,
    dx: f64,
    inv_dx: f64,
    /// Normalization domain `[lo, hi]` over which this spline integrates to 1.0.
    lo: f64,
    hi: f64,
    /// Per-segment cubic coefficients `(a, b, c, d)` for `S_i(t) = a + b*t + c*t^2 + d*t^3`, `t in [0, dx]`.
    coeffs: Vec<[f64; 4]>,
    /// Cumulative integrals `cum_int[i] = integral_{x0}^{x0 + i*dx} S(u) du` (length `n_seg + 1`).
    cum_int: Vec<f64>,
}

impl UniformCubicSpline {
    /// Solve the strictly diagonally dominant natural cubic spline tridiagonal system for nodal
    /// slopes `m_i = S'(x_i)` on uniform spacing `dx`.
    fn solve_natural_slopes(ys: &[f64], inv_dx: f64) -> Vec<f64> {
        let n = ys.len();
        let mut c_prime = vec![0.0_f64; n];
        let mut d_prime = vec![0.0_f64; n];

        let rhs0 = 3.0 * (ys[1] - ys[0]) * inv_dx;
        c_prime[0] = 0.5;
        d_prime[0] = 0.5 * rhs0;

        for i in 1..(n - 1) {
            let rhs = 3.0 * (ys[i + 1] - ys[i - 1]) * inv_dx;
            let denom = 4.0 - c_prime[i - 1];
            c_prime[i] = 1.0 / denom;
            d_prime[i] = (rhs - d_prime[i - 1]) / denom;
        }

        let rhs_last = 3.0 * (ys[n - 1] - ys[n - 2]) * inv_dx;
        let denom_last = 2.0 - c_prime[n - 2];
        let mut m = vec![0.0_f64; n];
        m[n - 1] = (rhs_last - d_prime[n - 2]) / denom_last;
        for i in (0..(n - 1)).rev() {
            m[i] = d_prime[i] - c_prime[i] * m[i + 1];
        }
        m
    }

    /// Fit a natural cubic spline (with local monotone slope clamping only if any segment would
    /// dip below zero) to non-negative uniform samples `ys` starting at `x0` with spacing `dx`,
    /// then normalize it so $\int_{\text{lo}}^{\text{hi}} S(x)\,dx = 1$.
    ///
    /// Returns `(normalized_spline, raw_norm)`.
    fn build_normalized(
        x0: f64,
        dx: f64,
        ys: &[f64],
        lo: f64,
        hi: f64,
    ) -> Result<(Self, f64), String> {
        let n = ys.len();
        if n < 2 || !dx.is_finite() || dx <= 0.0 || !x0.is_finite() {
            return Err("UniformCubicSpline requires >= 2 finite uniform knots".into());
        }
        let n_seg = n - 1;
        let inv_dx = 1.0 / dx;

        // 1. Solve strictly diagonally dominant natural cubic spline tridiagonal system.
        let mut m = Self::solve_natural_slopes(ys, inv_dx);

        // 2. Positivity safeguard: clamp slopes to Fritsch-Carlson monotone Hermite ONLY on nodes
        //    touching a zero sample or a segment whose natural cubic would dip below 0.
        let mut need_clamp = vec![false; n];
        for i in 0..n {
            if ys[i] <= 0.0 {
                m[i] = 0.0;
                need_clamp[i] = true;
            }
        }
        for i in 0..n_seg {
            let y0 = ys[i];
            let y1 = ys[i + 1];
            let m0 = m[i];
            let m1 = m[i + 1];
            let delta = (y1 - y0) * inv_dx;
            let c = (3.0 * delta - 2.0 * m0 - m1) * inv_dx;
            let d = (m0 + m1 - 2.0 * delta) * inv_dx * inv_dx;
            if cubic_segment_dips_negative(y0, m0, c, d, dx) {
                need_clamp[i] = true;
                need_clamp[i + 1] = true;
            }
        }
        if need_clamp.iter().any(|&f| f) {
            for i in 0..n {
                if !need_clamp[i] {
                    continue;
                }
                if ys[i] <= 0.0 {
                    m[i] = 0.0;
                    continue;
                }
                if i == 0 {
                    let d0 = (ys[1] - ys[0]) * inv_dx;
                    m[0] = clamp_endpoint_slope(m[0], d0);
                } else if i == n - 1 {
                    let dl = (ys[n - 1] - ys[n - 2]) * inv_dx;
                    m[n - 1] = clamp_endpoint_slope(m[n - 1], dl);
                } else {
                    let dl = (ys[i] - ys[i - 1]) * inv_dx;
                    let dr = (ys[i + 1] - ys[i]) * inv_dx;
                    if dl * dr <= 0.0 {
                        m[i] = 0.0;
                    } else {
                        // Harmonic mean of adjacent secants (Fritsch-Carlson / PCHIP).
                        m[i] = 2.0 * dl * dr / (dl + dr);
                    }
                }
            }
            // Enforce Fritsch-Carlson circle condition alpha^2 + beta^2 <= 9 on clamped segments.
            for i in 0..n_seg {
                if !need_clamp[i] && !need_clamp[i + 1] {
                    continue;
                }
                let delta = (ys[i + 1] - ys[i]) * inv_dx;
                if delta == 0.0 {
                    m[i] = 0.0;
                    m[i + 1] = 0.0;
                } else {
                    let alpha = m[i] / delta;
                    let beta = m[i + 1] / delta;
                    if alpha < 0.0 {
                        m[i] = 0.0;
                    }
                    if beta < 0.0 {
                        m[i + 1] = 0.0;
                    }
                    let a = m[i] / delta;
                    let b = m[i + 1] / delta;
                    let r2 = a * a + b * b;
                    if r2 > 9.0 {
                        let tau = 3.0 / r2.sqrt();
                        m[i] = tau * a * delta;
                        m[i + 1] = tau * b * delta;
                    }
                }
            }
        }

        // 3. Assemble segment coefficients and exact cumulative integrals.
        let mut coeffs = Vec::with_capacity(n_seg);
        let mut cum_int = Vec::with_capacity(n);
        cum_int.push(0.0);
        let mut acc = 0.0_f64;
        for i in 0..n_seg {
            let a = ys[i];
            let b = m[i];
            let delta = (ys[i + 1] - ys[i]) * inv_dx;
            let c = (3.0 * delta - 2.0 * m[i] - m[i + 1]) * inv_dx;
            let d = (m[i] + m[i + 1] - 2.0 * delta) * inv_dx * inv_dx;
            coeffs.push([a, b, c, d]);
            let seg_int = dx * (a + dx * (0.5 * b + dx * (c / 3.0 + dx * (0.25 * d))));
            acc += seg_int;
            cum_int.push(acc);
        }

        let mut spline = Self {
            x0,
            dx,
            inv_dx,
            lo,
            hi,
            coeffs,
            cum_int,
        };

        let norm = spline.integral(lo, hi);
        if !norm.is_finite() || norm <= 0.0 {
            return Err(format!(
                "FftConvPdf convolved density has non-positive integral {norm} on [{lo}, {hi}]"
            ));
        }
        let inv_norm = 1.0 / norm;
        for seg in &mut spline.coeffs {
            seg[0] *= inv_norm;
            seg[1] *= inv_norm;
            seg[2] *= inv_norm;
            seg[3] *= inv_norm;
        }
        for ci in &mut spline.cum_int {
            *ci *= inv_norm;
        }
        Ok((spline, norm))
    }

    /// Build the exact signed derivative spline $\frac{\partial p}{\partial \theta}(x) =
    /// \frac{1}{Z} S_{\text{raw}}'(x) - \frac{dZ}{Z} p(x)$ on the same uniform grid as
    /// `base_norm` (`PDF-11`: no positivity clamping because derivatives are signed).
    fn build_normalized_deriv(
        x0: f64,
        dx: f64,
        dys: &[f64],
        lo: f64,
        hi: f64,
        raw_norm: f64,
        base_norm: &Self,
    ) -> Result<Self, String> {
        let n = dys.len();
        if n < 2 || n - 1 != base_norm.coeffs.len() {
            return Err("UniformCubicSpline derivative knot length mismatch".into());
        }
        let n_seg = n - 1;
        let inv_dx = 1.0 / dx;
        let m = Self::solve_natural_slopes(dys, inv_dx);

        let mut coeffs = Vec::with_capacity(n_seg);
        let mut cum_int = Vec::with_capacity(n);
        cum_int.push(0.0);
        let mut acc = 0.0_f64;
        for i in 0..n_seg {
            let a = dys[i];
            let b = m[i];
            let delta = (dys[i + 1] - dys[i]) * inv_dx;
            let c = (3.0 * delta - 2.0 * m[i] - m[i + 1]) * inv_dx;
            let d = (m[i] + m[i + 1] - 2.0 * delta) * inv_dx * inv_dx;
            coeffs.push([a, b, c, d]);
            let seg_int = dx * (a + dx * (0.5 * b + dx * (c / 3.0 + dx * (0.25 * d))));
            acc += seg_int;
            cum_int.push(acc);
        }

        let mut spline = Self {
            x0,
            dx,
            inv_dx,
            lo,
            hi,
            coeffs,
            cum_int,
        };
        let d_norm = spline.integral_signed(lo, hi);
        let inv_z = 1.0 / raw_norm;
        let dz_over_z = d_norm * inv_z;
        for (seg, base_seg) in spline.coeffs.iter_mut().zip(&base_norm.coeffs) {
            seg[0] = seg[0] * inv_z - dz_over_z * base_seg[0];
            seg[1] = seg[1] * inv_z - dz_over_z * base_seg[1];
            seg[2] = seg[2] * inv_z - dz_over_z * base_seg[2];
            seg[3] = seg[3] * inv_z - dz_over_z * base_seg[3];
        }
        for (ci, &base_ci) in spline.cum_int.iter_mut().zip(&base_norm.cum_int) {
            *ci = *ci * inv_z - dz_over_z * base_ci;
        }
        Ok(spline)
    }

    #[inline]
    fn locate(&self, x: f64) -> (usize, f64) {
        let n_seg = self.coeffs.len();
        let pos = (x - self.x0) * self.inv_dx;
        if pos <= 0.0 {
            (0, 0.0)
        } else if pos >= n_seg as f64 {
            (n_seg - 1, self.dx)
        } else {
            let idx = (pos as usize).min(n_seg - 1);
            let t = (x - (self.x0 + (idx as f64) * self.dx)).clamp(0.0, self.dx);
            (idx, t)
        }
    }

    /// Evaluate the normalized convolved density at `x`.
    #[inline]
    fn eval(&self, x: f64) -> f64 {
        if !x.is_finite() || x < self.lo || x > self.hi {
            return 0.0;
        }
        let (idx, t) = self.locate(x);
        let [a, b, c, d] = self.coeffs[idx];
        let val = a + t * (b + t * (c + t * d));
        if val > 0.0 { val } else { 0.0 }
    }

    /// Evaluate a signed derivative spline at `x` (without clamping negatives to zero).
    #[inline]
    fn eval_signed(&self, x: f64) -> f64 {
        if !x.is_finite() || x < self.lo || x > self.hi {
            return 0.0;
        }
        let (idx, t) = self.locate(x);
        let [a, b, c, d] = self.coeffs[idx];
        a + t * (b + t * (c + t * d))
    }

    /// Exact antiderivative $\int_{x_0}^{x} S(u)\,du$.
    #[inline]
    fn antideriv(&self, x: f64) -> f64 {
        let n_seg = self.coeffs.len();
        let x_end = self.x0 + (n_seg as f64) * self.dx;
        if x <= self.x0 {
            return 0.0;
        }
        if x >= x_end {
            return self.cum_int[n_seg];
        }
        let (idx, t) = self.locate(x);
        let [a, b, c, d] = self.coeffs[idx];
        self.cum_int[idx] + t * (a + t * (0.5 * b + t * (c / 3.0 + t * (0.25 * d))))
    }

    /// Exact definite integral $\int_{a}^{b} S(u)\,du$ clipped to `[lo, hi]`.
    #[inline]
    fn integral(&self, a: f64, b: f64) -> f64 {
        let a_c = a.max(self.lo);
        let b_c = b.min(self.hi);
        if b_c <= a_c {
            return 0.0;
        }
        (self.antideriv(b_c) - self.antideriv(a_c)).max(0.0)
    }

    /// Exact signed definite integral $\int_{a}^{b} S'(u)\,du$ clipped to `[lo, hi]`.
    #[inline]
    fn integral_signed(&self, a: f64, b: f64) -> f64 {
        let a_c = a.max(self.lo);
        let b_c = b.min(self.hi);
        if b_c <= a_c {
            return 0.0;
        }
        self.antideriv(b_c) - self.antideriv(a_c)
    }

    /// Exact inverse-CDF sampling on `[a, b]`.
    fn sample_range(&self, a: f64, b: f64, n: usize, rng: &mut Rng) -> Result<Vec<f64>, String> {
        let a_c = a.max(self.lo);
        let b_c = b.min(self.hi);
        if b_c <= a_c {
            return Err(format!(
                "FftConvPdf sampling interval [{a}, {b}] does not overlap [{}, {}]",
                self.lo, self.hi
            ));
        }
        let f_lo = self.antideriv(a_c);
        let f_hi = self.antideriv(b_c);
        let total = f_hi - f_lo;
        if !total.is_finite() || total <= 0.0 {
            return Err("FftConvPdf has zero probability mass on sampling interval".into());
        }
        let n_seg = self.coeffs.len();
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let target = f_lo + rng.uniform() * total;
            let idx = self
                .cum_int
                .partition_point(|&c| c < target)
                .saturating_sub(1)
                .min(n_seg - 1);
            let [ca, cb, cc, cd] = self.coeffs[idx];
            let base = self.cum_int[idx];
            let rem = (target - base).max(0.0);
            let mut t_lo = 0.0_f64;
            let mut t_hi = self.dx;
            let mut t = 0.5 * self.dx;
            for _ in 0..12 {
                let g = t * (ca + t * (0.5 * cb + t * (cc / 3.0 + t * (0.25 * cd)))) - rem;
                if g < 0.0 {
                    t_lo = t;
                } else {
                    t_hi = t;
                }
                let gp = (ca + t * (cb + t * (cc + t * cd))).max(0.0);
                if g.abs() <= 1e-14 * total || (t_hi - t_lo) <= 1e-13 * self.dx {
                    break;
                }
                let next = if gp > 1e-18 {
                    t - g / gp
                } else {
                    0.5 * (t_lo + t_hi)
                };
                t = if next > t_lo && next < t_hi {
                    next
                } else {
                    0.5 * (t_lo + t_hi)
                };
            }
            let x = (self.x0 + (idx as f64) * self.dx + t).clamp(a_c, b_c);
            out.push(x);
        }
        Ok(out)
    }
}

#[inline]
fn clamp_endpoint_slope(slope: f64, delta: f64) -> f64 {
    if delta == 0.0 || slope * delta <= 0.0 {
        0.0
    } else if slope.abs() > 3.0 * delta.abs() {
        3.0 * delta
    } else {
        slope
    }
}

/// Returns `true` if the cubic `a + b*t + c*t^2 + d*t^3` dips below 0 on `(0, h)`.
#[inline]
fn cubic_segment_dips_negative(a: f64, b: f64, c: f64, d: f64, h: f64) -> bool {
    // Check interior critical points of S'(t) = b + 2*c*t + 3*d*t^2 = 0.
    let eval = |t: f64| a + t * (b + t * (c + t * d));
    let tol = -1e-15 * a.abs().max(1.0);
    if d.abs() > 1e-30 {
        let disc = c * c - 3.0 * b * d;
        if disc >= 0.0 {
            let sd = disc.sqrt();
            for t in [(-c - sd) / (3.0 * d), (-c + sd) / (3.0 * d)] {
                if t > 0.0 && t < h && eval(t) < tol {
                    return true;
                }
            }
        }
    } else if c.abs() > 1e-30 {
        let t = -b / (2.0 * c);
        if t > 0.0 && t < h && eval(t) < tol {
            return true;
        }
    }
    // Also check midpoint defensively.
    eval(0.5 * h) < tol
}

// ============================================================================
// Thread-safe transparent memoization cache for FftConvPdf
// ============================================================================

#[derive(Debug, Clone)]
struct ParamGradSpline {
    param_idx: usize,
    /// Exact analytic normalized derivative spline $\partial p(x; \theta) / \partial \theta_k$.
    deriv: UniformCubicSpline,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CachedFftKey {
    lo_bits: u64,
    hi_bits: u64,
    n_bins: usize,
    buffer_fraction_bits: u64,
    buffer_strategy: u8,
    shift1_bits: u64,
    shift2_bits: u64,
    param_bits: Vec<u64>,
    cond_bits: Vec<u64>,
}

#[derive(Debug, Clone)]
pub(crate) struct CachedFftEntry {
    key: CachedFftKey,
    spline: UniformCubicSpline,
    grad_splines: Option<Vec<ParamGradSpline>>,
}

impl CachedFftEntry {
    /// Evaluate normalized density at `xv` directly from this cached spline (zero lock, zero alloc).
    #[inline]
    pub(crate) fn eval(&self, xv: f64) -> f64 {
        self.spline.eval(xv)
    }

    /// Evaluate normalized density at `xv` and accumulate `scale * grad_theta p(xv)` into `grad_out`.
    #[inline]
    pub(crate) fn eval_scaled_and_accum_grad(
        &self,
        xv: f64,
        scale: f64,
        grad_out: &mut [f64],
    ) -> f64 {
        let p = self.spline.eval(xv);
        if scale != 0.0 && !grad_out.is_empty() {
            if let Some(ref gsplines) = self.grad_splines {
                for gs in gsplines {
                    if let Some(slot) = grad_out.get_mut(gs.param_idx) {
                        *slot += scale * gs.deriv.eval_signed(xv);
                    }
                }
            }
        }
        p
    }
}

struct FftSplineCache {
    inner: Arc<RwLock<Option<Arc<CachedFftEntry>>>>,
}

impl Default for FftSplineCache {
    fn default() -> Self {
        Self {
            inner: Arc::new(RwLock::new(None)),
        }
    }
}

impl Clone for FftSplineCache {
    /// Preserve the warm cached FFT spline snapshot across `Clone` in $O(1)$ via `Arc::clone`
    /// while giving each clone its own lock to avoid cross-clone contention (`PDF-11`).
    fn clone(&self) -> Self {
        let snapshot = match self.inner.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        Self {
            inner: Arc::new(RwLock::new(snapshot)),
        }
    }
}

impl PartialEq for FftSplineCache {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl std::fmt::Debug for FftSplineCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FftSplineCache")
    }
}

// ============================================================================
// FftConvPdf (RooFFTConvPdf)
// ============================================================================

/// Numerical 1D FFT convolution PDF (`RooFFTConvPdf`):
/// $$(f \otimes g)(x) = \frac{1}{Z} \int_{-\infty}^{\infty} f(t)\, g(x - t)\, dt$$
/// normalized on `[lo, hi]`, where `physics` is $f$ and `resolution` is $g$.
#[derive(Debug, Clone, PartialEq)]
pub struct FftConvPdf {
    pub obs_idx: usize,
    pub physics: Box<Pdf>,
    pub resolution: Box<Pdf>,
    /// Total buffer fraction beyond `[lo, hi]` split equally on both sides (`0.5 * frac * L` per
    /// side; default `0.1`, matching `RooFFTConvPdf::_bufFrac`).
    pub buffer_fraction: f64,
    /// Power-of-2 FFT grid size ($\ge 256$, $\le 2^{20}$, default `1024`).
    pub n_bins: usize,
    /// Buffer filling strategy (`Extend`, `Mirror`, or `Flat`).
    pub buffer_strategy: BufferStrategy,
    /// Optional coordinate shift applied when scanning `physics` (`_shift1`, default `0.0`).
    pub shift1: f64,
    /// Optional coordinate shift applied when scanning `resolution` (`_shift2`, default `0.0`).
    pub shift2: f64,
    /// Optional fixed observable domain `[lo, hi]` used when evaluating sub-range integrals.
    pub norm_domain: Option<(f64, f64)>,
    cache: FftSplineCache,
}

impl FftConvPdf {
    /// Construct a 1D FFT convolution PDF with RooFit defaults (`buffer_fraction = 0.1`, `n_bins = 1024`).
    pub fn new(obs_idx: usize, physics: Pdf, resolution: Pdf) -> Self {
        Self {
            obs_idx,
            physics: Box::new(physics),
            resolution: Box::new(resolution),
            buffer_fraction: DEFAULT_BUFFER_FRACTION,
            n_bins: DEFAULT_FFT_BINS,
            buffer_strategy: BufferStrategy::Extend,
            shift1: 0.0,
            shift2: 0.0,
            norm_domain: None,
            cache: FftSplineCache::default(),
        }
    }

    pub fn with_buffer_fraction(mut self, buffer_fraction: f64) -> Self {
        self.buffer_fraction = buffer_fraction;
        self.cache = FftSplineCache::default();
        self
    }

    pub fn with_n_bins(mut self, n_bins: usize) -> Self {
        self.n_bins = n_bins;
        self.cache = FftSplineCache::default();
        self
    }

    pub fn with_buffer_strategy(mut self, buffer_strategy: BufferStrategy) -> Self {
        self.buffer_strategy = buffer_strategy;
        self.cache = FftSplineCache::default();
        self
    }

    pub fn with_shifts(mut self, shift1: f64, shift2: f64) -> Self {
        self.shift1 = shift1;
        self.shift2 = shift2;
        self.cache = FftSplineCache::default();
        self
    }

    pub fn with_norm_domain(mut self, lo: f64, hi: f64) -> Self {
        self.norm_domain = Some((lo, hi));
        self.cache = FftSplineCache::default();
        self
    }

    /// Validate structural parameters (`n_bins`, `buffer_fraction`, `shift1`, `shift2`, `norm_domain`).
    pub fn validate(&self) -> Result<(), String> {
        if self.n_bins < MIN_FFT_BINS || !self.n_bins.is_power_of_two() || self.n_bins > MAX_FFT_BINS
        {
            return Err(format!(
                "FftConvPdf n_bins must be a power of 2 in [{MIN_FFT_BINS}, {MAX_FFT_BINS}], got {}",
                self.n_bins
            ));
        }
        if !self.buffer_fraction.is_finite()
            || self.buffer_fraction < 0.0
            || self.buffer_fraction > MAX_BUFFER_FRACTION
        {
            return Err(format!(
                "FftConvPdf buffer_fraction must be finite in [0, {MAX_BUFFER_FRACTION}], got {}",
                self.buffer_fraction
            ));
        }
        if !self.shift1.is_finite() || !self.shift2.is_finite() {
            return Err(format!(
                "FftConvPdf shifts must be finite, got ({}, {})",
                self.shift1, self.shift2
            ));
        }
        if let Some((lo, hi)) = self.norm_domain {
            if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                return Err(format!(
                    "FftConvPdf norm_domain must satisfy finite lo < hi, got [{lo}, {hi}]"
                ));
            }
        }
        Ok(())
    }

    fn active_param_indices(&self) -> Vec<usize> {
        let mut out = Vec::new();
        self.collect_params(&mut out);
        out.sort_unstable();
        out.dedup();
        out
    }

    pub(crate) fn conditioning_obs_indices(&self) -> Vec<usize> {
        let mut out = Vec::new();
        self.physics.collect_obs(&mut out);
        self.resolution.collect_obs(&mut out);
        out.retain(|&o| o != self.obs_idx);
        out.sort_unstable();
        out.dedup();
        out
    }

    fn make_key(
        &self,
        lo: f64,
        hi: f64,
        active_params: &[usize],
        cond_obs: &[usize],
        cond_x: &[f64],
        params: &[f64],
    ) -> CachedFftKey {
        let param_bits = active_params
            .iter()
            .map(|&idx| params.get(idx).copied().unwrap_or(f64::NAN).to_bits())
            .collect();
        let cond_bits = cond_obs
            .iter()
            .map(|&oi| cond_x.get(oi).copied().unwrap_or(f64::NAN).to_bits())
            .collect();
        CachedFftKey {
            lo_bits: lo.to_bits(),
            hi_bits: hi.to_bits(),
            n_bins: self.n_bins,
            buffer_fraction_bits: self.buffer_fraction.to_bits(),
            buffer_strategy: self.buffer_strategy as u8,
            shift1_bits: self.shift1.to_bits(),
            shift2_bits: self.shift2.to_bits(),
            param_bits,
            cond_bits,
        }
    }

    /// Evaluate a child PDF (and optional parameter gradient) at coordinate `xv` on `self.obs_idx`.
    /// For composite children (`prep = Some(prepared)`), uses the precomputed `PreparedPdf` so
    /// child normalizations are computed ONCE instead of at every FFT grid knot.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_child_point_and_grad(
        child: &Pdf,
        prep: Option<&PreparedPdf<'_>>,
        obs_idx: usize,
        x_buf: &mut [f64],
        xv: f64,
        params: &[f64],
        active_child: &[usize],
        scratch: &mut PreparedScratch,
        grad_scratch: &mut [f64],
    ) -> f64 {
        x_buf[obs_idx] = xv;
        if grad_scratch.is_empty() {
            let v = match prep {
                Some(p) => p.eval(x_buf, scratch).unwrap_or(0.0),
                None => child.eval_unnorm(x_buf, params),
            };
            return if v.is_finite() && v > 0.0 { v } else { 0.0 };
        }
        for &idx in active_child {
            grad_scratch[idx] = 0.0;
        }
        let v = match prep {
            Some(p) => match p.eval_scaled_and_accum_grad(x_buf, 1.0, scratch, grad_scratch) {
                Ok(val) => val,
                Err(_) => {
                    for &idx in active_child {
                        grad_scratch[idx] = 0.0;
                    }
                    0.0
                }
            },
            None => child.eval_unnorm_and_grad(x_buf, params, grad_scratch),
        };
        if v.is_finite() && v > 0.0 {
            v
        } else {
            for &idx in active_child {
                grad_scratch[idx] = 0.0;
            }
            0.0
        }
    }

    /// Build the normalized convolved cubic spline and (when `need_grad == true`) exact analytic
    /// child-derivative convolution splines (`PDF-11`): computes `FFT(f)` and `FFT(g)` ONCE, and
    /// for each active parameter computes `IFFT(FFT(df/dp) * G)` / `IFFT(F * FFT(dg/dp))` instead
    /// of finite differences.
    #[allow(clippy::too_many_arguments)]
    fn build_convolved_entry(
        &self,
        key: CachedFftKey,
        lo: f64,
        hi: f64,
        cond_x: &[f64],
        params: &[f64],
        active_params: &[usize],
        need_grad: bool,
    ) -> Result<CachedFftEntry, String> {
        self.validate()?;
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return Err(format!("FftConvPdf invalid domain [{lo}, {hi}]"));
        }

        let n_params = params.len();
        let active: Vec<usize> = active_params
            .iter()
            .copied()
            .filter(|&idx| idx < n_params)
            .collect();
        for &idx in &active {
            if !params[idx].is_finite() {
                return Err(format!(
                    "FftConvPdf parameter {idx} is non-finite: {}",
                    params[idx]
                ));
            }
        }

        let n = self.n_bins;
        let span = hi - lo;
        let buf_pad = 0.5 * self.buffer_fraction * span;
        let a_buf = lo - buf_pad;
        let b_buf = hi + buf_pad;
        let width = b_buf - a_buf;
        let dx = width / (n as f64);

        let max_obs = self
            .obs_idx
            .max(
                self.conditioning_obs_indices()
                    .into_iter()
                    .max()
                    .unwrap_or(0),
            )
            + 1;
        let mut x_buf = vec![0.0_f64; max_obs];
        for (i, &v) in cond_x.iter().enumerate().take(max_obs) {
            x_buf[i] = v;
        }

        let mut phys_dom = vec![(0.0, 1.0); max_obs];
        phys_dom[self.obs_idx] = (lo, hi);
        let mut res_dom = vec![(0.0, 1.0); max_obs];
        res_dom[self.obs_idx] = (-0.5 * width, 0.5 * width);

        let phys_use_norm = !self.physics.has_constant_norm(max_obs);
        let res_use_norm = !self.resolution.has_constant_norm(max_obs);

        let want_grad = need_grad && !active.is_empty();
        let prep_phys = if phys_use_norm {
            Some(self.physics.prepare(&phys_dom, params, want_grad)?)
        } else {
            None
        };
        let prep_res = if res_use_norm {
            Some(self.resolution.prepare(&res_dom, params, want_grad)?)
        } else {
            None
        };
        let mut prep_scratch = PreparedScratch::new(n_params);
        let phys_active: Vec<usize> = if want_grad {
            let mut p = self.physics.active_params();
            p.retain(|&idx| idx < n_params);
            p
        } else {
            Vec::new()
        };
        let res_active: Vec<usize> = if want_grad {
            let mut r = self.resolution.active_params();
            r.retain(|&idx| idx < n_params);
            r
        } else {
            Vec::new()
        };

        let mut g_scratch = if want_grad {
            vec![0.0_f64; n_params]
        } else {
            Vec::new()
        };

        // 1. Sample physics PDF (and its active derivatives in one pass) on t_j = a_buf + j * dx - shift1.
        let mut f_buf = vec![Complex::default(); n];
        let mut df_grids: Vec<Vec<f64>> = if want_grad && !phys_active.is_empty() {
            vec![vec![0.0_f64; n]; phys_active.len()]
        } else {
            Vec::new()
        };
        for (j, slot) in f_buf.iter_mut().enumerate() {
            let t = a_buf + (j as f64) * dx - self.shift1;
            let t_mapped = self.buffer_strategy.map_coord(t, lo, hi);
            let gs_slice: &mut [f64] = if df_grids.is_empty() {
                &mut []
            } else {
                &mut g_scratch
            };
            let v = Self::eval_child_point_and_grad(
                &self.physics,
                prep_phys.as_ref(),
                self.obs_idx,
                &mut x_buf,
                t_mapped,
                params,
                &phys_active,
                &mut prep_scratch,
                gs_slice,
            );
            *slot = Complex::from_real(v);
            if !df_grids.is_empty() {
                for (s_idx, &pidx) in phys_active.iter().enumerate() {
                    let dv = g_scratch[pidx];
                    df_grids[s_idx][j] = if dv.is_finite() { dv } else { 0.0 };
                }
            }
        }

        // 2. Sample resolution PDF (and its active derivatives in one pass) wrapped around zero.
        let half = n >> 1;
        let mut g_buf = vec![Complex::default(); n];
        let mut dg_grids: Vec<Vec<f64>> = if want_grad && !res_active.is_empty() {
            vec![vec![0.0_f64; n]; res_active.len()]
        } else {
            Vec::new()
        };
        let mut g_scratch_2 = if !dg_grids.is_empty() {
            vec![0.0_f64; n_params]
        } else {
            Vec::new()
        };
        for (k, slot) in g_buf.iter_mut().enumerate() {
            let gs_slice: &mut [f64] = if dg_grids.is_empty() {
                &mut []
            } else {
                &mut g_scratch
            };
            if k < half {
                let u = (k as f64) * dx - self.shift2;
                let v = Self::eval_child_point_and_grad(
                    &self.resolution,
                    prep_res.as_ref(),
                    self.obs_idx,
                    &mut x_buf,
                    u,
                    params,
                    &res_active,
                    &mut prep_scratch,
                    gs_slice,
                );
                *slot = Complex::from_real(v);
                if !dg_grids.is_empty() {
                    for (s_idx, &pidx) in res_active.iter().enumerate() {
                        let dv = g_scratch[pidx];
                        dg_grids[s_idx][k] = if dv.is_finite() { dv } else { 0.0 };
                    }
                }
            } else if k == half {
                let vp = Self::eval_child_point_and_grad(
                    &self.resolution,
                    prep_res.as_ref(),
                    self.obs_idx,
                    &mut x_buf,
                    (half as f64) * dx - self.shift2,
                    params,
                    &res_active,
                    &mut prep_scratch,
                    gs_slice,
                );
                let gs2_slice: &mut [f64] = if dg_grids.is_empty() {
                    &mut []
                } else {
                    &mut g_scratch_2
                };
                let vm = Self::eval_child_point_and_grad(
                    &self.resolution,
                    prep_res.as_ref(),
                    self.obs_idx,
                    &mut x_buf,
                    -(half as f64) * dx - self.shift2,
                    params,
                    &res_active,
                    &mut prep_scratch,
                    gs2_slice,
                );
                *slot = Complex::from_real(0.5 * (vp + vm));
                if !dg_grids.is_empty() {
                    for (s_idx, &pidx) in res_active.iter().enumerate() {
                        let dv = 0.5 * (g_scratch[pidx] + g_scratch_2[pidx]);
                        dg_grids[s_idx][k] = if dv.is_finite() { dv } else { 0.0 };
                    }
                }
            } else {
                let u = ((k as isize - n as isize) as f64) * dx - self.shift2;
                let v = Self::eval_child_point_and_grad(
                    &self.resolution,
                    prep_res.as_ref(),
                    self.obs_idx,
                    &mut x_buf,
                    u,
                    params,
                    &res_active,
                    &mut prep_scratch,
                    gs_slice,
                );
                *slot = Complex::from_real(v);
                if !dg_grids.is_empty() {
                    for (s_idx, &pidx) in res_active.iter().enumerate() {
                        let dv = g_scratch[pidx];
                        dg_grids[s_idx][k] = if dv.is_finite() { dv } else { 0.0 };
                    }
                }
            }
        }

        // 3. Forward FFTs of physics and resolution ONCE.
        fft_radix2(&mut f_buf)?;
        fft_radix2(&mut g_buf)?;

        // 4. Base circular convolution via pointwise product -> IFFT.
        let mut work = vec![Complex::default(); n];
        for i in 0..n {
            work[i] = f_buf[i] * g_buf[i];
        }
        ifft_radix2(&mut work)?;

        let i_lo_raw = ((lo - a_buf) / dx).floor() as isize;
        let i_hi_raw = ((hi - a_buf) / dx).ceil() as isize;

        let (start_idx, n_knots, periodic_end) = if self.buffer_fraction > 0.0 {
            let start = (i_lo_raw - 3).max(0) as usize;
            let end = (i_hi_raw + 3).min((n - 1) as isize) as usize;
            (start, end - start + 1, false)
        } else {
            (0usize, n + 1, true)
        };

        let mut ys = Vec::with_capacity(n_knots);
        let mut pos_mask = Vec::with_capacity(n_knots);
        for m in 0..n_knots {
            let idx = if periodic_end {
                m % n
            } else {
                start_idx + m
            };
            let r = work[idx].re * dx;
            if r.is_finite() && r > 0.0 {
                ys.push(r);
                pos_mask.push(true);
            } else {
                ys.push(0.0);
                pos_mask.push(false);
            }
        }

        let x0 = a_buf + (start_idx as f64) * dx;
        let (spline, raw_norm) = UniformCubicSpline::build_normalized(x0, dx, &ys, lo, hi)?;

        // 5. Analytic child-derivative convolutions (PDF-11): 1 forward + 1 inverse FFT per child
        //    dependency instead of 2 full 3-FFT finite-difference convolutions.
        let grad_splines = if need_grad {
            let mut out = Vec::with_capacity(active.len());
            let mut aux_buf: Vec<Complex> = Vec::new();
            let mut dys = vec![0.0_f64; n_knots];

            for &pidx in &active {
                let p_slot = phys_active.binary_search(&pidx).ok();
                let r_slot = res_active.binary_search(&pidx).ok();
                match (p_slot, r_slot) {
                    (Some(ps), None) => {
                        let grid = &df_grids[ps];
                        for i in 0..n {
                            work[i] = Complex::from_real(grid[i]);
                        }
                        fft_radix2(&mut work)?;
                        for i in 0..n {
                            work[i] = work[i] * g_buf[i];
                        }
                        ifft_radix2(&mut work)?;
                    }
                    (None, Some(rs)) => {
                        let grid = &dg_grids[rs];
                        for i in 0..n {
                            work[i] = Complex::from_real(grid[i]);
                        }
                        fft_radix2(&mut work)?;
                        for i in 0..n {
                            work[i] = f_buf[i] * work[i];
                        }
                        ifft_radix2(&mut work)?;
                    }
                    (Some(ps), Some(rs)) => {
                        if aux_buf.len() != n {
                            aux_buf.resize(n, Complex::default());
                        }
                        let pgrid = &df_grids[ps];
                        let rgrid = &dg_grids[rs];
                        for i in 0..n {
                            work[i] = Complex::from_real(pgrid[i]);
                            aux_buf[i] = Complex::from_real(rgrid[i]);
                        }
                        fft_radix2(&mut work)?;
                        fft_radix2(&mut aux_buf)?;
                        for i in 0..n {
                            work[i] = work[i] * g_buf[i] + f_buf[i] * aux_buf[i];
                        }
                        ifft_radix2(&mut work)?;
                    }
                    (None, None) => continue,
                }

                for m in 0..n_knots {
                    if pos_mask[m] {
                        let idx = if periodic_end {
                            m % n
                        } else {
                            start_idx + m
                        };
                        let dr = work[idx].re * dx;
                        dys[m] = if dr.is_finite() { dr } else { 0.0 };
                    } else {
                        dys[m] = 0.0;
                    }
                }
                let deriv = UniformCubicSpline::build_normalized_deriv(
                    x0, dx, &dys, lo, hi, raw_norm, &spline,
                )?;
                out.push(ParamGradSpline {
                    param_idx: pidx,
                    deriv,
                });
            }
            Some(out)
        } else {
            None
        };

        Ok(CachedFftEntry {
            key,
            spline,
            grad_splines,
        })
    }

    /// Return a shared `Arc<CachedFftEntry>` for `(lo, hi, cond_x, params, need_grad)`,
    /// reusing the cache on hit and updating it on miss (with poisoned-lock recovery).
    pub(crate) fn ensure_cached_entry(
        &self,
        lo: f64,
        hi: f64,
        cond_x: &[f64],
        params: &[f64],
        need_grad: bool,
    ) -> Result<Arc<CachedFftEntry>, String> {
        let active = self.active_param_indices();
        let cond_obs = self.conditioning_obs_indices();
        let key = self.make_key(lo, hi, &active, &cond_obs, cond_x, params);

        // Fast path: shared read lock hit (zero contention across Rayon threads).
        {
            let guard = match self.cache.inner.read() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            if let Some(ref entry) = *guard {
                if entry.key == key && (!need_grad || entry.grad_splines.is_some()) {
                    return Ok(Arc::clone(entry));
                }
            }
        }

        // Slow path: build entry without holding the lock, then populate under a brief write lock.
        let entry = Arc::new(
            self.build_convolved_entry(key, lo, hi, cond_x, params, &active, need_grad)?,
        );
        let mut guard = match self.cache.inner.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        *guard = Some(Arc::clone(&entry));
        Ok(entry)
    }

    /// Execute `f` with a reference to the cached (or freshly built) `CachedFftEntry`.
    fn with_cached<T, F>(
        &self,
        lo: f64,
        hi: f64,
        cond_x: &[f64],
        params: &[f64],
        need_grad: bool,
        f: F,
    ) -> Result<T, String>
    where
        F: FnOnce(&CachedFftEntry) -> Result<T, String>,
    {
        let entry = self.ensure_cached_entry(lo, hi, cond_x, params, need_grad)?;
        f(&entry)
    }

    /// Resolve effective normalization domain `(lo, hi)`: prefers `norm_domain` if set, otherwise
    /// falls back to `domain[self.obs_idx]`.
    #[inline]
    fn resolve_norm_domain(&self, domain: &[(f64, f64)]) -> Result<(f64, f64), String> {
        if let Some((lo, hi)) = self.norm_domain {
            if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                return Err(format!("FftConvPdf invalid norm_domain [{lo}, {hi}]"));
            }
            Ok((lo, hi))
        } else {
            domain_1d(domain, self.obs_idx)
        }
    }

    // ------------------------------------------------------------------------
    // Direct convenience API
    // ------------------------------------------------------------------------

    /// Normalized convolved probability density $p(x; \theta)$ on `domain = (lo, hi)`.
    pub fn density(&self, x: f64, domain: (f64, f64), params: &[f64]) -> Result<f64, String> {
        self.with_cached(domain.0, domain.1, &[], params, false, |entry| {
            Ok(entry.spline.eval(x))
        })
    }

    /// Normalized convolved probability density $p(x; \theta)$ and analytic child-derivative
    /// gradient $\nabla_\theta p(x; \theta)$ accumulated into `grad_out`.
    pub fn density_and_grad(
        &self,
        x: f64,
        domain: (f64, f64),
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let want_grad = !grad_out.is_empty();
        self.with_cached(domain.0, domain.1, &[], params, want_grad, |entry| {
            Ok(entry.eval_scaled_and_accum_grad(x, 1.0, grad_out))
        })
    }

    /// Log normalized convolved density $\ln p(x; \theta)$ and gradient $\nabla_\theta \ln p(x; \theta)$
    /// accumulated into `grad_out`.
    pub fn log_density_and_grad(
        &self,
        x: f64,
        domain: (f64, f64),
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let want_grad = !grad_out.is_empty();
        let mut dg = if want_grad {
            vec![0.0_f64; grad_out.len()]
        } else {
            Vec::new()
        };
        let p = self.density_and_grad(x, domain, params, &mut dg)?;
        if !p.is_finite() || p <= 0.0 {
            return Err(format!(
                "FftConvPdf has non-positive normalized density {p} at x={x}"
            ));
        }
        if want_grad {
            let inv_p = 1.0 / p;
            for (dst, &src) in grad_out.iter_mut().zip(&dg) {
                *dst += src * inv_p;
            }
        }
        Ok(p.ln())
    }

    /// Exact integral $\int_a^b p(x; \theta)\,dx$ of the convolved density normalized on `domain`.
    pub fn integral_on(
        &self,
        a: f64,
        b: f64,
        domain: (f64, f64),
        params: &[f64],
    ) -> Result<f64, String> {
        if !a.is_finite() || !b.is_finite() {
            return Err(format!("FftConvPdf non-finite integral bounds [{a}, {b}]"));
        }
        if b <= a {
            return Ok(0.0);
        }
        self.with_cached(domain.0, domain.1, &[], params, false, |entry| {
            Ok(entry.spline.integral(a, b))
        })
    }

    // ------------------------------------------------------------------------
    // Pdf AST integration methods
    // ------------------------------------------------------------------------

    /// Fallible unnormalized evaluation requiring `norm_domain` to be configured explicitly
    /// (`PDF-11`: never depends on prior cache history or silently returns `0.0`).
    pub fn try_eval_unnorm_and_grad(
        &self,
        x: &[f64],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let Some((lo, hi)) = self.norm_domain else {
            return Err(
                "FftConvPdf::eval_unnorm_and_grad requires norm_domain to be set (use eval_norm_and_grad with an explicit domain)"
                    .into(),
            );
        };
        let xv = x.get(self.obs_idx).copied().unwrap_or(f64::NAN);
        if !xv.is_finite() {
            return Ok(0.0);
        }
        let want_grad = !grad_out.is_empty();
        self.with_cached(lo, hi, x, params, want_grad, |entry| {
            Ok(entry.eval_scaled_and_accum_grad(xv, 1.0, grad_out))
        })
    }

    /// Fallback unnormalized evaluation requiring `norm_domain` to be set.
    ///
    /// Returns `NaN` rather than silently returning `0.0` if `norm_domain` is unset or evaluation
    /// fails (`PDF-11`; use [`Self::try_eval_unnorm_and_grad`] or [`Self::eval_norm_and_grad`] to
    /// inspect the `Err`).
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        self.try_eval_unnorm_and_grad(x, params, grad_out)
            .unwrap_or(f64::NAN)
    }

    /// Exact definite integral over `domain[self.obs_idx]` and gradient.
    ///
    /// When `norm_domain` is set and `domain[self.obs_idx]` is a sub-interval `[a, b]` of
    /// `norm_domain`, returns the exact normalized sub-interval integral and its gradient.
    /// When `[a, b]` equals the normalization domain, returns `1.0` with zero gradient.
    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (a, b) = domain_1d(domain, self.obs_idx)?;
        let (nlo, nhi) = self.resolve_norm_domain(domain)?;
        let full_domain = (a - nlo).abs() <= 1e-12 * (1.0 + nlo.abs())
            && (b - nhi).abs() <= 1e-12 * (1.0 + nhi.abs());
        let want_grad = !grad_out.is_empty() && !full_domain;
        self.with_cached(nlo, nhi, cond_x, params, want_grad, |entry| {
            let val = entry.spline.integral(a, b);
            if want_grad {
                if let Some(ref gsplines) = entry.grad_splines {
                    for gs in gsplines {
                        if let Some(slot) = grad_out.get_mut(gs.param_idx) {
                            *slot += gs.deriv.integral_signed(a, b);
                        }
                    }
                }
            }
            Ok(val)
        })
    }

    /// Evaluate the exact normalized convolved density on `domain[self.obs_idx]` and accumulate
    /// its analytic parameter gradient into `grad_out`.
    pub fn eval_norm_and_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let xv = x.get(self.obs_idx).copied().unwrap_or(f64::NAN);
        if !xv.is_finite() {
            return Ok(0.0);
        }
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let want_grad = !grad_out.is_empty();
        self.with_cached(lo, hi, x, params, want_grad, |entry| {
            Ok(entry.eval_scaled_and_accum_grad(xv, 1.0, grad_out))
        })
    }

    /// Vectorized batch log-likelihood evaluation delegating to [`PreparedPdf`] (`PDF-17`).
    pub fn eval_log_norm_batch(
        &self,
        columns: &[&[f64]],
        domain: &[(f64, f64)],
        params: &[f64],
        weights: Option<&[f64]>,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let n_events = validate_batch_columns(columns, weights)?;
        let prep = PreparedPdf::prepare_fft_conv(self, domain, params, !grad_out.is_empty())?;
        if n_events == 0 {
            return Ok(0.0);
        }
        prep.eval_log_norm_batch(columns, weights, grad_out)
    }

    /// Exact normalized per-bin probabilities and analytic parameter Jacobians over
    /// `edges` (length `n_bins + 1`), building the FFT convolution ONCE on `[edges[0], edges[last]]`.
    pub fn bin_integrals_and_grad(
        &self,
        edges: &[f64],
        params: &[f64],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        let n_bins = edges.len().saturating_sub(1);
        if n_bins == 0 {
            return Err("FftConvPdf bin_integrals_and_grad requires at least 2 edges".into());
        }
        let lo = edges[0];
        let hi = edges[n_bins];
        let n_params = params.len();
        self.with_cached(lo, hi, &[], params, n_params > 0, |entry| {
            let mut probs = Vec::with_capacity(n_bins);
            let mut grads = Vec::with_capacity(n_bins);
            for b in 0..n_bins {
                let a = edges[b];
                let c = edges[b + 1];
                let pb = entry.spline.integral(a, c);
                let mut gb = vec![0.0_f64; n_params];
                if let Some(ref gsplines) = entry.grad_splines {
                    for gs in gsplines {
                        if gs.param_idx < n_params {
                            gb[gs.param_idx] += gs.deriv.integral_signed(a, c);
                        }
                    }
                }
                probs.push(pb);
                grads.push(gb);
            }
            Ok((probs, grads))
        })
    }

    /// Exact inverse-CDF sampling from the convolved spline on `[lo, hi]`.
    pub fn sample_1d(
        &self,
        cond_x: &[f64],
        lo: f64,
        hi: f64,
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<f64>, String> {
        self.with_cached(lo, hi, cond_x, params, false, |entry| {
            entry.spline.sample_range(lo, hi, n, rng)
        })
    }

    /// Combine physics peak centres with $\sqrt{\sigma_{\rm phys}^2 + \sigma_{\rm res}^2}$ so
    /// adaptive Asimov quadrature achieves `< 1e-9` closure.
    pub fn features_at(
        &self,
        obs_idx: usize,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
    ) -> Vec<(f64, f64)> {
        if self.obs_idx != obs_idx {
            return Vec::new();
        }
        let f_phys = self.physics.features_at(obs_idx, cond_x, domain, params);
        let res_dom = if let Some(&(lo, hi)) = domain.get(obs_idx) {
            let mut d = domain.to_vec();
            let half = 0.5 * (hi - lo) * (1.0 + self.buffer_fraction);
            d[obs_idx] = (-half, half);
            d
        } else {
            domain.to_vec()
        };
        let f_res = self.resolution.features_at(obs_idx, cond_x, &res_dom, params);

        let mut out = Vec::new();
        if f_phys.is_empty() {
            for (cr, sr) in f_res {
                let c = cr + self.shift2;
                if c.is_finite() && sr.is_finite() && sr > 0.0 {
                    out.push((c, sr));
                }
            }
            return out;
        }
        if f_res.is_empty() {
            for (cp, sp) in f_phys {
                let c = cp + self.shift1;
                if c.is_finite() && sp.is_finite() && sp > 0.0 {
                    out.push((c, sp));
                }
            }
            return out;
        }
        for &(cp, sp) in &f_phys {
            for &(cr, sr) in &f_res {
                let centre = cp + cr + self.shift1 + self.shift2;
                let scale = sp.hypot(sr);
                if centre.is_finite() && scale.is_finite() && scale > 0.0 {
                    out.push((centre, scale));
                }
            }
        }
        out
    }

    pub fn hints(&self, cond_x: &[f64], domain: &[(f64, f64)], params: &[f64]) -> Vec<f64> {
        let mut out = Vec::new();
        for (c, s) in self.features_at(self.obs_idx, cond_x, domain, params) {
            out.push(c - 3.0 * s);
            out.push(c - s);
            out.push(c);
            out.push(c + s);
            out.push(c + 3.0 * s);
        }
        out
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.physics.collect_params(out);
        self.resolution.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.physics.collect_obs(out);
        self.resolution.collect_obs(out);
    }
}
