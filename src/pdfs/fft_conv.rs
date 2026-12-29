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
use std::sync::{Arc, OnceLock, PoisonError, RwLock};

use super::leaf::{domain_1d, Draws, LeafPdf};
use super::{sorted_unique, zeros_if, Pdf, PreparedPdf, PreparedScratch};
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
static FFT_PLANS: [OnceLock<FftPlan>; 21] = [const { OnceLock::new() }; 21];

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

    if inverse {
        butterflies(buf, plan, Complex::conj);
        let inv_n = 1.0 / (n as f64);
        for c in buf.iter_mut() {
            c.re *= inv_n;
            c.im *= inv_n;
        }
    } else {
        butterflies(buf, plan, |twiddle| twiddle);
    }
    Ok(())
}

/// The stages `len = 2, 4, ..., n` of the transform of the bit-reversed `buf`, with the forward
/// twiddle factors passed through `direction`.
#[inline]
fn butterflies(buf: &mut [Complex], plan: &FftPlan, direction: impl Fn(Complex) -> Complex) {
    let mut len = 2usize;
    while len <= buf.len() {
        let half = len >> 1;
        let twiddles = &plan.fwd_twiddles[(half - 1)..(len - 1)];
        for block in buf.chunks_exact_mut(len) {
            let (even, odd) = block.split_at_mut(half);
            for ((even, odd), &twiddle) in even.iter_mut().zip(odd).zip(twiddles) {
                let u = *even;
                let v = *odd * direction(twiddle);
                *even = u + v;
                *odd = u - v;
            }
        }
        len <<= 1;
    }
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

/// `a + b*t + c*t^2 + d*t^3`.
#[inline]
fn cubic([a, b, c, d]: [f64; 4], t: f64) -> f64 {
    a + t * (b + t * (c + t * d))
}

/// Integral of [`cubic`] over `[0, t]`.
#[inline]
fn cubic_integral([a, b, c, d]: [f64; 4], t: f64) -> f64 {
    t * (a + t * (0.5 * b + t * (c / 3.0 + t * (0.25 * d))))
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

    /// Hermite spline through `ys` with the nodal slopes `m`, not normalized.
    fn from_slopes(x0: f64, dx: f64, ys: &[f64], m: &[f64], (lo, hi): (f64, f64)) -> Self {
        let inv_dx = 1.0 / dx;
        let coeffs: Vec<[f64; 4]> = ys
            .windows(2)
            .zip(m.windows(2))
            .map(|(y, m)| {
                let (c, d) = curvature_coeffs(y, m, inv_dx);
                [y[0], m[0], c, d]
            })
            .collect();
        let mut cum_int = Vec::with_capacity(ys.len());
        cum_int.push(0.0);
        let mut acc = 0.0_f64;
        for &segment in &coeffs {
            acc += cubic_integral(segment, dx);
            cum_int.push(acc);
        }
        Self {
            x0,
            dx,
            inv_dx,
            lo,
            hi,
            coeffs,
            cum_int,
        }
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
        for i in 0..(n - 1) {
            let (c, d) = curvature_coeffs(&ys[i..], &m[i..], inv_dx);
            if cubic_segment_dips_negative([ys[i], m[i], c, d], dx) {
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
            for i in 0..(n - 1) {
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
        let mut spline = Self::from_slopes(x0, dx, ys, &m, (lo, hi));
        let norm = spline.integral(lo, hi);
        if !norm.is_finite() || norm <= 0.0 {
            return Err(format!(
                "FftConvPdf convolved density has non-positive integral {norm} on [{lo}, {hi}]"
            ));
        }
        let inv_norm = 1.0 / norm;
        for seg in &mut spline.coeffs {
            *seg = seg.map(|coeff| coeff * inv_norm);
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
        dys: &[f64],
        raw_norm: f64,
        base_norm: &Self,
    ) -> Result<Self, String> {
        if dys.len() < 2 || dys.len() != base_norm.cum_int.len() {
            return Err("UniformCubicSpline derivative knot length mismatch".into());
        }
        let Self { x0, dx, lo, hi, .. } = *base_norm;
        let m = Self::solve_natural_slopes(dys, 1.0 / dx);
        let mut spline = Self::from_slopes(x0, dx, dys, &m, (lo, hi));
        let inv_z = 1.0 / raw_norm;
        let dz_over_z = spline.integral_signed(lo, hi) * inv_z;
        let coeffs = spline
            .coeffs
            .iter_mut()
            .flatten()
            .chain(&mut spline.cum_int);
        let base_coeffs = base_norm.coeffs.iter().flatten().chain(&base_norm.cum_int);
        for (coeff, &base) in coeffs.zip(base_coeffs) {
            *coeff = *coeff * inv_z - dz_over_z * base;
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
        let val = self.eval_signed(x);
        if val > 0.0 {
            val
        } else {
            0.0
        }
    }

    /// Evaluate a signed derivative spline at `x` (without clamping negatives to zero).
    #[inline]
    fn eval_signed(&self, x: f64) -> f64 {
        if !x.is_finite() || x < self.lo || x > self.hi {
            return 0.0;
        }
        let (idx, t) = self.locate(x);
        cubic(self.coeffs[idx], t)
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
        self.cum_int[idx] + cubic_integral(self.coeffs[idx], t)
    }

    /// Exact definite integral $\int_{a}^{b} S(u)\,du$ clipped to `[lo, hi]`.
    #[inline]
    fn integral(&self, a: f64, b: f64) -> f64 {
        self.integral_signed(a, b).max(0.0)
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
            let segment = self.coeffs[idx];
            let rem = (target - self.cum_int[idx]).max(0.0);
            let mut t_lo = 0.0_f64;
            let mut t_hi = self.dx;
            let mut t = 0.5 * self.dx;
            for _ in 0..12 {
                let g = cubic_integral(segment, t) - rem;
                if g < 0.0 {
                    t_lo = t;
                } else {
                    t_hi = t;
                }
                let gp = cubic(segment, t).max(0.0);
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

/// Coefficients `(c, d)` of the segment between the first two of the uniform samples `ys` with
/// the nodal slopes `m`.
#[inline]
fn curvature_coeffs(ys: &[f64], m: &[f64], inv_dx: f64) -> (f64, f64) {
    let delta = (ys[1] - ys[0]) * inv_dx;
    let c = (3.0 * delta - 2.0 * m[0] - m[1]) * inv_dx;
    let d = (m[0] + m[1] - 2.0 * delta) * inv_dx * inv_dx;
    (c, d)
}

/// Returns `true` if the cubic with the coefficients `[a, b, c, d]` dips below 0 on `(0, h)`.
#[inline]
fn cubic_segment_dips_negative(segment: [f64; 4], h: f64) -> bool {
    // Check interior critical points of S'(t) = b + 2*c*t + 3*d*t^2 = 0.
    let [a, b, c, d] = segment;
    let eval = |t: f64| cubic(segment, t);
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
    /// Accumulate `term(derivative spline)` for every parameter into `grad_out`.
    #[inline]
    fn accum_grad(&self, grad_out: &mut [f64], term: impl Fn(&UniformCubicSpline) -> f64) {
        for spline in self.grad_splines.iter().flatten() {
            if let Some(slot) = grad_out.get_mut(spline.param_idx) {
                *slot += term(&spline.deriv);
            }
        }
    }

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
            self.accum_grad(grad_out, |deriv| scale * deriv.eval_signed(xv));
        }
        p
    }
}

#[derive(Default)]
struct FftSplineCache {
    inner: Arc<RwLock<Option<Arc<CachedFftEntry>>>>,
}

impl FftSplineCache {
    fn get(&self) -> Option<Arc<CachedFftEntry>> {
        let guard = self.inner.read().unwrap_or_else(PoisonError::into_inner);
        guard.clone()
    }

    fn set(&self, entry: Arc<CachedFftEntry>) {
        *self.inner.write().unwrap_or_else(PoisonError::into_inner) = Some(entry);
    }
}

impl Clone for FftSplineCache {
    /// Preserve the warm cached FFT spline snapshot across `Clone` in $O(1)$ via `Arc::clone`
    /// while giving each clone its own lock to avoid cross-clone contention (`PDF-11`).
    fn clone(&self) -> Self {
        Self {
            inner: Arc::new(RwLock::new(self.get())),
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

/// One factor of the convolution on the FFT grid.
struct SampledFactor {
    density: Vec<Complex>,
    /// Derivatives of the density by the parameters `active`, in their order.
    derivs: Vec<Vec<f64>>,
    active: Vec<usize>,
}

/// Evaluates one factor of the convolution as a function of the convolved observable.
struct FactorSampler<'a> {
    pdf: &'a Pdf,
    /// Set if the integral of the factor depends on the parameters or on observables: it is then
    /// computed once instead of at every grid knot.
    prepared: Option<PreparedPdf<'a>>,
    params: &'a [f64],
    obs_idx: usize,
    x: Vec<f64>,
    /// Parameters to differentiate by; empty if no gradient is wanted.
    active: Vec<usize>,
    grad: Vec<f64>,
    scratch: PreparedScratch,
}

impl<'a> FactorSampler<'a> {
    /// `x` holds the observables other than `obs_idx`, `domain` the range of all of them.
    fn new(
        pdf: &'a Pdf,
        obs_idx: usize,
        x: Vec<f64>,
        domain: &'a [(f64, f64)],
        params: &'a [f64],
        want_grad: bool,
    ) -> Result<Self, String> {
        let prepared = if pdf.has_constant_norm(domain.len()) {
            None
        } else {
            Some(pdf.prepare(domain, params, want_grad)?)
        };
        let mut active = if want_grad {
            pdf.active_params()
        } else {
            Vec::new()
        };
        active.retain(|&idx| idx < params.len());
        Ok(Self {
            pdf,
            prepared,
            params,
            obs_idx,
            x,
            grad: zeros_if(!active.is_empty(), params.len()),
            active,
            scratch: PreparedScratch::new(params.len()),
        })
    }

    /// Density at `xv`, zero unless it is positive and finite, and its derivatives in `self.grad`.
    fn eval(&mut self, xv: f64) -> f64 {
        self.x[self.obs_idx] = xv;
        for &idx in &self.active {
            self.grad[idx] = 0.0;
        }
        let density = match &self.prepared {
            Some(prepared) => prepared
                .eval_scaled_and_accum_grad(&self.x, 1.0, &mut self.scratch, &mut self.grad)
                .unwrap_or(0.0),
            None => self
                .pdf
                .eval_unnorm_and_grad(&self.x, self.params, &mut self.grad),
        };
        if density.is_finite() && density > 0.0 {
            return density;
        }
        for &idx in &self.active {
            self.grad[idx] = 0.0;
        }
        0.0
    }

    /// Density and derivatives at `coordinate(k)` for the grid knots `k = 0..n`.
    fn sample(&mut self, n: usize, coordinate: impl Fn(usize) -> f64) -> SampledFactor {
        let mut derivs = vec![vec![0.0_f64; n]; self.active.len()];
        let density = (0..n)
            .map(|k| {
                let density = self.eval(coordinate(k));
                for (grid, &idx) in derivs.iter_mut().zip(&self.active) {
                    grid[k] = self.grad[idx];
                }
                Complex::from_real(density)
            })
            .collect();
        SampledFactor {
            density,
            derivs,
            active: self.active.clone(),
        }
    }
}

#[inline]
fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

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
        self
    }

    pub fn with_n_bins(mut self, n_bins: usize) -> Self {
        self.n_bins = n_bins;
        self
    }

    pub fn with_buffer_strategy(mut self, buffer_strategy: BufferStrategy) -> Self {
        self.buffer_strategy = buffer_strategy;
        self
    }

    pub fn with_shifts(mut self, shift1: f64, shift2: f64) -> Self {
        self.shift1 = shift1;
        self.shift2 = shift2;
        self
    }

    pub fn with_norm_domain(mut self, lo: f64, hi: f64) -> Self {
        self.norm_domain = Some((lo, hi));
        self
    }

    /// Validate structural parameters (`n_bins`, `buffer_fraction`, `shift1`, `shift2`, `norm_domain`).
    pub fn validate(&self) -> Result<(), String> {
        if self.n_bins < MIN_FFT_BINS
            || !self.n_bins.is_power_of_two()
            || self.n_bins > MAX_FFT_BINS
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
        let mut out = self.physics.active_params();
        out.extend(self.resolution.active_params());
        sorted_unique(out)
    }

    pub(crate) fn conditioning_obs_indices(&self) -> Vec<usize> {
        let mut out = Vec::new();
        self.physics.collect_obs(&mut out);
        self.resolution.collect_obs(&mut out);
        out.retain(|&o| o != self.obs_idx);
        sorted_unique(out)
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
        let known_params = || active_params.iter().filter(|&&idx| idx < n_params);
        for &idx in known_params() {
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

        let last_cond_obs = self.conditioning_obs_indices().last().copied();
        let n_obs = self.obs_idx.max(last_cond_obs.unwrap_or(0)) + 1;
        let mut x = vec![0.0_f64; n_obs];
        for (slot, &v) in x.iter_mut().zip(cond_x) {
            *slot = v;
        }
        let domain_with = |range: (f64, f64)| {
            let mut domain = vec![(0.0, 1.0); n_obs];
            domain[self.obs_idx] = range;
            domain
        };

        // 1. Sample physics PDF (and its active derivatives in one pass) on t_j = a_buf + j * dx - shift1.
        let phys_dom = domain_with((lo, hi));
        let mut sampler = FactorSampler::new(
            &self.physics,
            self.obs_idx,
            x.clone(),
            &phys_dom,
            params,
            need_grad,
        )?;
        let mut physics = sampler.sample(n, |j| {
            let t = a_buf + (j as f64) * dx - self.shift1;
            self.buffer_strategy.map_coord(t, lo, hi)
        });

        // 2. Sample resolution PDF (and its active derivatives in one pass) wrapped around zero.
        let res_dom = domain_with((-0.5 * width, 0.5 * width));
        let mut sampler = FactorSampler::new(
            &self.resolution,
            self.obs_idx,
            x,
            &res_dom,
            params,
            need_grad,
        )?;
        let half = n >> 1;
        let at_offset = |offset: f64| offset * dx - self.shift2;
        let mut resolution = sampler.sample(n, |k| {
            at_offset(if k <= half {
                k as f64
            } else {
                k as f64 - n as f64
            })
        });
        // The knot half a period away is reached from both sides.
        let from_below = sampler.eval(at_offset(-(half as f64)));
        let density = &mut resolution.density[half].re;
        *density = 0.5 * (*density + from_below);
        for (grid, &idx) in resolution.derivs.iter_mut().zip(&resolution.active) {
            grid[half] = 0.5 * (grid[half] + sampler.grad[idx]);
        }

        // 3. Forward FFTs of physics and resolution ONCE.
        fft_radix2(&mut physics.density)?;
        fft_radix2(&mut resolution.density)?;

        // 4. Base circular convolution via pointwise product -> IFFT.
        let spectra = physics.density.iter().zip(&resolution.density);
        let mut work: Vec<Complex> = spectra.map(|(&f, &g)| f * g).collect();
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

        let knot_value = |convolution: &[Complex], m: usize| {
            let idx = if periodic_end { m % n } else { start_idx + m };
            finite_or_zero(convolution[idx].re * dx)
        };
        let ys: Vec<f64> = (0..n_knots)
            .map(|m| knot_value(&work, m).max(0.0))
            .collect();

        let x0 = a_buf + (start_idx as f64) * dx;
        let (spline, raw_norm) = UniformCubicSpline::build_normalized(x0, dx, &ys, lo, hi)?;

        // 5. Analytic child-derivative convolutions (PDF-11): 1 forward + 1 inverse FFT per child
        //    dependency instead of 2 full 3-FFT finite-difference convolutions.
        let mut convolved_deriv = |param_idx: usize| -> Result<ParamGradSpline, String> {
            let mut total = vec![Complex::default(); n];
            for (factor, other) in [(&physics, &resolution), (&resolution, &physics)] {
                let Ok(slot) = factor.active.binary_search(&param_idx) else {
                    continue;
                };
                for (dst, &deriv) in work.iter_mut().zip(&factor.derivs[slot]) {
                    *dst = Complex::from_real(finite_or_zero(deriv));
                }
                fft_radix2(&mut work)?;
                for ((dst, &deriv), &spectrum) in total.iter_mut().zip(&work).zip(&other.density) {
                    *dst = *dst + deriv * spectrum;
                }
            }
            ifft_radix2(&mut total)?;
            let dys: Vec<f64> = ys
                .iter()
                .enumerate()
                .map(|(m, &y)| if y > 0.0 { knot_value(&total, m) } else { 0.0 })
                .collect();
            Ok(ParamGradSpline {
                param_idx,
                deriv: UniformCubicSpline::build_normalized_deriv(&dys, raw_norm, &spline)?,
            })
        };
        let grad_splines = if need_grad {
            let derivs = known_params().map(|&idx| convolved_deriv(idx));
            Some(derivs.collect::<Result<_, _>>()?)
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
        if let Some(entry) = self.cache.get() {
            if entry.key == key && (!need_grad || entry.grad_splines.is_some()) {
                return Ok(entry);
            }
        }

        // Slow path: build entry without holding the lock, then populate under a brief write lock.
        let entry =
            Arc::new(self.build_convolved_entry(key, lo, hi, cond_x, params, &active, need_grad)?);
        self.cache.set(Arc::clone(&entry));
        Ok(entry)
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
        self.density_and_grad(x, domain, params, &mut [])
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
        let entry = self.ensure_cached_entry(domain.0, domain.1, &[], params, want_grad)?;
        Ok(entry.eval_scaled_and_accum_grad(x, 1.0, grad_out))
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
        let mut dg = zeros_if(want_grad, grad_out.len());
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
        let entry = self.ensure_cached_entry(domain.0, domain.1, &[], params, false)?;
        Ok(entry.spline.integral(a, b))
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
        let entry = self.ensure_cached_entry(lo, hi, x, params, want_grad)?;
        Ok(entry.eval_scaled_and_accum_grad(xv, 1.0, grad_out))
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
        let entry = self.ensure_cached_entry(nlo, nhi, cond_x, params, want_grad)?;
        if want_grad {
            entry.accum_grad(grad_out, |deriv| deriv.integral_signed(a, b));
        }
        Ok(entry.spline.integral(a, b))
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
        let entry = self.ensure_cached_entry(lo, hi, x, params, want_grad)?;
        Ok(entry.eval_scaled_and_accum_grad(xv, 1.0, grad_out))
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
        let entry = self.ensure_cached_entry(lo, hi, &[], params, n_params > 0)?;
        let bins = edges.windows(2).map(|bin| {
            let mut grad = vec![0.0_f64; n_params];
            entry.accum_grad(&mut grad, |deriv| deriv.integral_signed(bin[0], bin[1]));
            (entry.spline.integral(bin[0], bin[1]), grad)
        });
        Ok(bins.unzip())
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
        let entry = self.ensure_cached_entry(lo, hi, cond_x, params, false)?;
        entry.spline.sample_range(lo, hi, n, rng)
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
        let mut res_dom = domain.to_vec();
        if let Some(range) = res_dom.get_mut(obs_idx) {
            let half = 0.5 * (range.1 - range.0) * (1.0 + self.buffer_fraction);
            *range = (-half, half);
        }
        let f_res = self
            .resolution
            .features_at(obs_idx, cond_x, &res_dom, params);

        // Without features of its own, a factor only shifts those of the other one.
        let sums: Vec<(f64, f64)> = if f_phys.is_empty() {
            f_res.iter().map(|&(c, s)| (c + self.shift2, s)).collect()
        } else if f_res.is_empty() {
            f_phys.iter().map(|&(c, s)| (c + self.shift1, s)).collect()
        } else {
            let pairs = f_phys
                .iter()
                .flat_map(|phys| f_res.iter().map(move |res| (phys, res)));
            pairs
                .map(|(&(cp, sp), &(cr, sr))| (cp + cr + self.shift1 + self.shift2, sp.hypot(sr)))
                .collect()
        };
        let valid = |(c, s): &(f64, f64)| c.is_finite() && s.is_finite() && *s > 0.0;
        sums.into_iter().filter(valid).collect()
    }
}

impl LeafPdf for FftConvPdf {
    fn obs_idx(&self) -> usize {
        self.obs_idx
    }

    fn hints(&self, cond_x: &[f64], params: &[f64]) -> Vec<f64> {
        let features = self.features(cond_x, &[], params).into_iter();
        features
            .flat_map(|(c, s)| [c - 3.0 * s, c - s, c, c + s, c + 3.0 * s])
            .collect()
    }

    fn features(&self, cond_x: &[f64], domain: &[(f64, f64)], params: &[f64]) -> Vec<(f64, f64)> {
        self.features_at(self.obs_idx, cond_x, domain, params)
    }

    fn sample_1d(
        &self,
        cond_x: &[f64],
        (lo, hi): (f64, f64),
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Draws {
        self.sample_1d(cond_x, lo, hi, params, n, rng).map(Some)
    }
}
