//! Pure-Rust (`#![forbid(unsafe_code)]`) differentiable analytic PDF library (`G2.04`) matching
//! CMS Combine / RooFit conventions.
//!
//! # Architecture
//! - [`special`]: pure-Rust Faddeeva $w(z)$ and $w'(z)$, `erf`/`erfc`/`erfcx`, exact steepest-descent
//!   Landau density/derivative/CDF, smooth exponential integrals, and 32/64-pt Gauss–Legendre +
//!   adaptive Gauss–Kronrod G7/K15 quadrature.
//! - [`analytic`]: 14 core 1D analytic PDFs ([`Gaussian`], [`CrystalBall`], [`DoubleCrystalBall`],
//!   [`Voigtian`], [`BreitWigner`], [`Landau`], [`Argus`], [`Exponential`], [`SumExp`], [`PowerLaw`],
//!   [`Bernstein`], [`Chebychev`], [`Laurent`], [`Dijet`]) with closed-form or adaptive normalization
//!   integrals and exact analytic parameter gradients.
//! - [`combinators`]: [`AddPdf`], [`ProdPdf`], [`HistPdf`], and [`ParametricShapeBinPdf`].
//! - `generic`: [`GenericPdf`], formula densities normalized numerically after a peak search.
//! - [`ParamRef`] and [`Pdf`]: composable, `Clone + Debug + Send + Sync` AST with zero-allocation
//!   inner-loop gradient evaluation, fast batch log-likelihood evaluation ([`Pdf::eval_log_norm_batch`]),
//!   exact per-bin integration ([`Pdf::bin_integrals_and_grad`]), and deterministic sampling
//!   ([`Pdf::sample`]).

pub mod analytic;
pub mod combinators;
pub mod fft_conv;
pub(crate) mod generic;
mod params;
mod prepared;
pub mod special;

pub use analytic::{
    Argus, Bernstein, BifurGauss, BreitWigner, Chebychev, CrystalBall, Dijet, DoubleCrystalBall,
    ExpPdf, Exponential, FastVerticalInterpHist2DPdf, Gamma, Gaussian, Johnson, Landau, Laurent,
    Lognormal, ModZPdf, Novosibirsk, Poisson, PowerLaw, PowerLawPdf, SumExp, SumTwoExpPdf, Uniform,
    Voigtian,
};
pub use combinators::{
    AddMode, AddPdf, HistInterpolation, HistPdf, ParametricHistPdf, ParametricShapeBinPdf,
    ProdFactor, ProdPdf, VerticalInterpPdf,
};
pub use fft_conv::{
    fft_radix2, ifft_radix2, normalize_fft_bins, BufferStrategy, Complex, FftConvPdf,
    DEFAULT_BUFFER_FRACTION, DEFAULT_FFT_BINS, MAX_BUFFER_FRACTION, MAX_FFT_BINS, MIN_FFT_BINS,
};

pub use generic::{GenericArg, GenericPdf};
pub use prepared::{PreparedPdf, PreparedScratch};

use std::sync::Arc;

use crate::fit::Rng;
use crate::formula::{Expr, ExprScratch};
use crate::morph::{
    horizontal_morph_grid, moment_morph_1d_combine, Extrapolation, MomentMorphMode, Spline1D,
    Spline1DKind,
};

use analytic::domain_1d;
use params::{match_analytic_leaf, ParamFields, PdfInput};
use special::smooth_step_and_theta_deriv;

/// Gradient buffer of `n` zeros, or an empty one (no allocation) when no gradient is wanted.
#[inline]
pub(crate) fn zeros_if(want_grad: bool, n: usize) -> Vec<f64> {
    if want_grad {
        vec![0.0_f64; n]
    } else {
        Vec::new()
    }
}

/// `indices` in increasing order without duplicates.
pub(crate) fn sorted_unique(mut indices: Vec<usize>) -> Vec<usize> {
    indices.sort_unstable();
    indices.dedup();
    indices
}

/// `z` if it can normalize a density, otherwise an error of `error` followed by the value.
#[inline]
pub(crate) fn positive_norm(z: f64, error: impl std::fmt::Display) -> Result<f64, String> {
    if z.is_finite() && z > 0.0 {
        Ok(z)
    } else {
        Err(format!("{error} {z}"))
    }
}

/// `value / integral`, accumulating its gradient into `grad_out` unless that is empty.
///
/// Each closure accumulates its own gradient into the zeroed buffer it is given. The error for a
/// non-positive integral starts with `error`.
pub(crate) fn normalized_value_and_grad(
    grad_out: &mut [f64],
    error: impl std::fmt::Display,
    value: impl FnOnce(&mut [f64]) -> Result<f64, String>,
    integral: impl FnOnce(&mut [f64]) -> Result<f64, String>,
) -> Result<f64, String> {
    let n = grad_out.len();
    let mut stack = [0.0_f64; 64];
    let mut heap;
    let buffers: &mut [f64] = if 2 * n <= stack.len() {
        &mut stack[..2 * n]
    } else {
        heap = vec![0.0_f64; 2 * n];
        &mut heap
    };
    let (g_val, g_int) = buffers.split_at_mut(n);
    let val = value(g_val)?;
    let z = positive_norm(integral(g_int)?, error)?;
    let p = val / z;
    let inv_z = 1.0 / z;
    for ((dst, dv), dz) in grad_out.iter_mut().zip(g_val).zip(g_int) {
        *dst += (*dv - p * *dz) * inv_z;
    }
    Ok(p)
}

/// Differentiable 1D interpolation curve backing [`ParamRef::Spline1D`] (`RooSpline1D`).
///
/// Matches ROOT / GSL `RooSpline1D` domain semantics: arguments strictly outside the knot range
/// `[x_min, x_max]` evaluate to `NaN` (never silently extrapolated).
#[derive(Debug, Clone, PartialEq)]
pub enum Spline1DCurve {
    /// Smooth cubic / Akima / PCHIP spline backed by [`crate::morph::Spline1D`].
    Spline(Spline1D),
    /// Piecewise-linear interpolation (`RooSpline1D` with `type_ == "LINEAR"`).
    Linear { xs: Vec<f64>, ys: Vec<f64> },
    /// Exact global degree-$(n-1)$ interpolating polynomial (`RooSpline1D` with
    /// `type_ == "POLYNOMIAL"`), represented in Leja-ordered Newton divided-difference form
    /// over normalized coordinates $u = (x - x_{\text{mid}}) / h \in [-1, 1]$ with exact analytic
    /// Horner derivative.
    Polynomial {
        x_min: f64,
        x_max: f64,
        x_mid: f64,
        half_span: f64,
        /// Leja-ordered normalized knot coordinates $u_i \in [-1, 1]$.
        us: Vec<f64>,
        /// Newton divided-difference coefficients matching `us`.
        dd: Vec<f64>,
    },
}

impl Spline1DCurve {
    /// Construct a 1D interpolation curve matching ROOT/Combine `RooSpline1D` algorithm names
    /// (`"CSPLINE"`, `"LINEAR"`, `"AKIMA"`, `"PCHIP"`, `"NOTAKNOT"`, `"POLYNOMIAL"`).
    ///
    /// Periodic variants (`"CSPLINE_PERIODIC"`, `"AKIMA_PERIODIC"`) are rejected explicitly rather
    /// than silently falling back to non-periodic splines.
    pub fn new(xs: &[f64], ys: &[f64], algo: &str) -> Result<Self, String> {
        let n = xs.len();
        if n < 2 || ys.len() != n {
            return Err(format!(
                "Spline1DCurve::new: need >= 2 knots with matching lengths ({n} vs {})",
                ys.len()
            ));
        }
        if xs.iter().any(|v| !v.is_finite()) || ys.iter().any(|v| !v.is_finite()) {
            return Err("Spline1DCurve::new: knots and values must be finite".into());
        }
        for w in xs.windows(2) {
            if w[1] <= w[0] {
                return Err(format!(
                    "Spline1DCurve::new: x-knots must be strictly increasing ({} >= {})",
                    w[0], w[1]
                ));
            }
        }
        let kind_upper = algo.trim().to_ascii_uppercase();
        match kind_upper.as_str() {
            "LINEAR" => Ok(Self::Linear {
                xs: xs.to_vec(),
                ys: ys.to_vec(),
            }),
            "" | "CSPLINE" | "CUBIC" | "CUBIC_NATURAL" => Ok(Self::Spline(
                Spline1D::new(xs, ys, Spline1DKind::CubicNatural)?
                    .with_extrapolation(Extrapolation::Linear),
            )),
            "AKIMA" => Ok(Self::Spline(
                Spline1D::new(xs, ys, Spline1DKind::Akima)?
                    .with_extrapolation(Extrapolation::Linear),
            )),
            "PCHIP" | "MONOTONE" => Ok(Self::Spline(
                Spline1D::new(xs, ys, Spline1DKind::Pchip)?
                    .with_extrapolation(Extrapolation::Linear),
            )),
            "NOTAKNOT" | "CUBIC_NOT_A_KNOT" => Ok(Self::Spline(
                Spline1D::new(xs, ys, Spline1DKind::CubicNotAKnot)?
                    .with_extrapolation(Extrapolation::Linear),
            )),
            "POLYNOMIAL" => {
                // Global degree-(n-1) polynomial interpolation (GSL / RooSpline1D POLYNOMIAL).
                const MAX_POLY_KNOTS: usize = 64;
                if n > MAX_POLY_KNOTS {
                    return Err(format!(
                        "Spline1DCurve::new: POLYNOMIAL interpolation supports at most {MAX_POLY_KNOTS} knots, got {n}"
                    ));
                }
                let x_min = xs[0];
                let x_max = xs[n - 1];
                let x_mid = 0.5 * (x_min + x_max);
                let half_span = 0.5 * (x_max - x_min);
                if !half_span.is_finite() || half_span <= 0.0 {
                    return Err("Spline1DCurve::new: degenerate knot span for POLYNOMIAL".into());
                }
                let u_raw: Vec<f64> = xs.iter().map(|&xv| (xv - x_mid) / half_span).collect();
                // Leja ordering minimizes rounding amplification in Newton divided differences
                // while producing the exact same unique interpolating polynomial.
                let mut used = vec![false; n];
                let mut order = Vec::with_capacity(n);
                order.push(0);
                used[0] = true;
                for _ in 1..n {
                    let mut best_i = None;
                    let mut best_score = f64::NEG_INFINITY;
                    for i in 0..n {
                        if used[i] {
                            continue;
                        }
                        let mut log_prod = 0.0_f64;
                        for &j in &order {
                            log_prod += (u_raw[i] - u_raw[j]).abs().ln();
                        }
                        if log_prod > best_score {
                            best_score = log_prod;
                            best_i = Some(i);
                        }
                    }
                    let chosen = best_i.ok_or_else(|| {
                        "Spline1DCurve::new: failed to construct Leja knot ordering".to_string()
                    })?;
                    used[chosen] = true;
                    order.push(chosen);
                }
                let us: Vec<f64> = order.iter().map(|&i| u_raw[i]).collect();
                let mut dd: Vec<f64> = order.iter().map(|&i| ys[i]).collect();
                for j in 1..n {
                    for i in (j..n).rev() {
                        let denom = us[i] - us[i - j];
                        if denom == 0.0 {
                            return Err(
                                "Spline1DCurve::new: coincident knots in POLYNOMIAL interpolation"
                                    .into(),
                            );
                        }
                        dd[i] = (dd[i] - dd[i - 1]) / denom;
                    }
                }
                if dd.iter().any(|v| !v.is_finite()) {
                    return Err(
                        "Spline1DCurve::new: non-finite divided differences in POLYNOMIAL interpolation"
                            .into(),
                    );
                }
                Ok(Self::Polynomial {
                    x_min,
                    x_max,
                    x_mid,
                    half_span,
                    us,
                    dd,
                })
            }
            "CSPLINE_PERIODIC" | "AKIMA_PERIODIC" => Err(format!(
                "unsupported RooSpline1D periodic interpolation type '{kind_upper}': periodic boundary splines are not implemented"
            )),
            other => Err(format!(
                "unsupported RooSpline1D interpolation type '{other}'"
            )),
        }
    }

    /// Evaluate value $S(x)$, returning `NaN` if `x` is outside `[x_min, x_max]` (matching RooFit/GSL).
    #[inline]
    pub fn eval(&self, x: f64) -> f64 {
        self.eval_and_deriv(x).0
    }

    /// Checked evaluation returning an explicit `Err` when `x` is non-finite or outside `[x_min, x_max]`.
    pub fn try_eval_and_deriv(&self, x: f64) -> Result<(f64, f64), String> {
        let (x_min, x_max) = self.domain();
        if !x.is_finite() || x < x_min || x > x_max {
            return Err(format!(
                "RooSpline1D argument {x} is outside knot domain [{x_min}, {x_max}]"
            ));
        }
        Ok(self.eval_and_deriv(x))
    }

    /// Evaluate both value and exact first derivative `(S(x), S'(x))`.
    /// Returns `(NaN, NaN)` when `x` is non-finite or strictly outside `[x_min, x_max]`
    /// (matching ROOT/GSL `RooSpline1D` out-of-range semantics).
    pub fn eval_and_deriv(&self, x: f64) -> (f64, f64) {
        if !x.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let (x_min, x_max) = self.domain();
        if x < x_min || x > x_max {
            return (f64::NAN, f64::NAN);
        }
        match self {
            Self::Spline(s) => s.eval_and_deriv(x),
            Self::Linear { xs, ys } => {
                let n = xs.len();
                if n < 2 {
                    return (ys.first().copied().unwrap_or(0.0), 0.0);
                }
                let seg = if x <= xs[0] {
                    0
                } else if x >= xs[n - 1] {
                    n - 2
                } else {
                    let pos = xs.partition_point(|&xk| xk <= x);
                    pos.saturating_sub(1).min(n - 2)
                };
                let h = xs[seg + 1] - xs[seg];
                let slope = (ys[seg + 1] - ys[seg]) / h;
                (ys[seg] + slope * (x - xs[seg]), slope)
            }
            Self::Polynomial {
                x_mid,
                half_span,
                us,
                dd,
                ..
            } => {
                let n = dd.len();
                let u = (x - x_mid) / half_span;
                let mut val = dd[n - 1];
                let mut dval_du = 0.0_f64;
                for i in (0..n - 1).rev() {
                    let du = u - us[i];
                    dval_du = dval_du * du + val;
                    val = val * du + dd[i];
                }
                (val, dval_du / half_span)
            }
        }
    }

    /// Knot domain `(x_min, x_max)`.
    pub fn domain(&self) -> (f64, f64) {
        match self {
            Self::Spline(s) => s.domain(),
            Self::Linear { xs, .. } => (
                xs.first().copied().unwrap_or(0.0),
                xs.last().copied().unwrap_or(0.0),
            ),
            Self::Polynomial { x_min, x_max, .. } => (*x_min, *x_max),
        }
    }
}

/// Smooth $C^2$ vertical-morphing bin expression matching CMS Combine `CMSHistFunc` (`QuadLinear`)
/// and `RooParametricHist` morphing:
/// $$v(\theta) = \text{scale} \cdot \max\!\left(\text{floor},\; v_0 + \sum_k \frac{\theta_k}{2}\bigl(\Delta_k + h(\theta_k / s)\,\Sigma_k\bigr)\right)$$
/// where $h(u) = \frac{1}{8} u (3 u^4 - 10 u^2 + 15)$ for $|u| < 1$ and $\operatorname{sgn}(u)$ for $|u| \ge 1$.
#[derive(Debug, Clone, PartialEq)]
pub struct VerticalMorphBin {
    pub nominal: f64,
    /// `(theta_ref, diff = up - down, sum = up + down - 2*nominal)` per active morphing nuisance.
    pub morphs: Vec<(ParamRef, f64, f64)>,
    /// Smooth transition half-width (`vsmooth_par_`, typically `1.0`).
    pub smooth_region: f64,
    /// Lower crop floor before scaling (`1e-9` for `CMSHistFunc`, `0.0` or `-inf` for log-morph).
    pub floor: f64,
    /// Constant multiplier converting density to bin integral (e.g. bin width or `1.0`).
    pub scale: f64,
}

impl VerticalMorphBin {
    /// Bin density before the floor and the scale.
    #[inline]
    fn raw_at(&self, x: &[f64], params: &[f64]) -> f64 {
        let mut v = self.nominal;
        for (theta_ref, diff, sum) in &self.morphs {
            let th = theta_ref.eval_at(x, params);
            let (h, _) = smooth_step_and_theta_deriv(th, self.smooth_region);
            v += 0.5 * th * (diff + h * sum);
        }
        v
    }

    pub fn eval_at(&self, x: &[f64], params: &[f64]) -> f64 {
        self.raw_at(x, params).max(self.floor) * self.scale
    }

    pub fn accum_grad_at(&self, x: &[f64], params: &[f64], adjoint: f64, grad_out: &mut [f64]) {
        let mut scratch = ExprScratch::new();
        self.accum_grad_at_with_scratch(x, params, adjoint, grad_out, &mut scratch);
    }

    pub fn accum_grad_at_with_scratch(
        &self,
        x: &[f64],
        params: &[f64],
        adjoint: f64,
        grad_out: &mut [f64],
        scratch: &mut ExprScratch,
    ) {
        if adjoint == 0.0 || grad_out.is_empty() {
            return;
        }
        let v = self.raw_at(x, params);
        if !v.is_finite() || v <= self.floor {
            return;
        }
        let adj = adjoint * self.scale;
        for (theta_ref, diff, sum) in &self.morphs {
            let th = theta_ref.eval_at(x, params);
            let (_, d_th_h) = smooth_step_and_theta_deriv(th, self.smooth_region);
            let dv_dth = 0.5 * (diff + d_th_h * sum);
            if dv_dth != 0.0 && dv_dth.is_finite() {
                theta_ref.accum_grad_at_with_scratch(x, params, adj * dv_dth, grad_out, scratch);
            }
        }
    }
}

/// Shared 1D horizontal (+ optional vertical) template morphing table backing
/// [`ParamRef::HorizontalMorph`] (`CMSHistFunc` horizontal morphing, `WS-04`).
///
/// Reuses [`crate::morph::horizontal_morph_grid`] (`htype == 1`, CDF-quantile `th1fmorph`) and
/// [`crate::morph::moment_morph_1d`] (`htype == 2`, `RooMomentMorph`), plus nearest-point lookup
/// (`htype == 0`), with exact analytic implicit-function-theorem derivatives with respect to
/// `hmorph` and optional vertical morphing nuisances.
#[derive(Debug, Clone, PartialEq)]
pub struct HorizontalMorphTable {
    /// Strictly increasing bin edges (length `n_bins + 1`).
    pub bin_edges: Vec<f64>,
    /// Horizontal morphing parameter reference (e.g. `MH`).
    pub hmorph: ParamRef,
    /// Strictly increasing grid points matching `templates.len()` (`>= 2`).
    pub hpoints: Vec<f64>,
    /// Per-grid-point nominal bin counts (`templates[hp][b] >= 0`, integral-conserving count units).
    pub templates: Vec<Vec<f64>>,
    /// Optional vertical morphing nuisance parameters (`vmorphs_`).
    pub vmorphs: Vec<ParamRef>,
    /// Optional per-grid-point per-vmorph `(down_counts, up_counts)` templates.
    pub vmorph_templates: Vec<Vec<(Vec<f64>, Vec<f64>)>>,
    /// Horizontal morph mode (`0 = Closest`, `1 = Integral` CDF-quantile, `2 = Moment`).
    pub htype: i32,
    /// Moment morph mode (`0 = Linear`, `1 = NonLinear`, `2 = NonLinearPosFractions`,
    /// `3 = NonLinearLinFractions`, `4 = SineLinear`).
    pub mtype: i32,
    /// Vertical morph mode (`0 = QuadLinear`, `1 = LogQuadLinear`).
    pub vtype: i32,
    /// Vertical smooth half-width (`vsmooth_par_`).
    pub vsmooth_par: f64,
    /// Lower crop floor before scaling (`1e-9` for `CMSHistFunc`).
    pub floor: f64,
    /// Per-bin scale converting counts to output units (e.g. `1.0 / width[b]` or `1.0`).
    pub bin_scales: Vec<f64>,
}

impl HorizontalMorphTable {
    fn moment_mode(&self) -> MomentMorphMode {
        match self.mtype {
            1 => MomentMorphMode::NonLinear,
            2 => MomentMorphMode::NonLinearPosFractions,
            3 => MomentMorphMode::NonLinearLinFractions,
            4 => MomentMorphMode::SineLinear,
            _ => MomentMorphMode::Linear,
        }
    }

    /// Horizontally morph a single template family across `self.hpoints` at `hval`, returning
    /// `(counts, d_counts_dh)`.
    fn morph_horizontal_single(
        &self,
        tpls: &[Vec<f64>],
        hval: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let n_hp = self.hpoints.len();
        if n_hp == 0 || tpls.len() != n_hp {
            return Err("HorizontalMorphTable has empty or mismatched templates".into());
        }
        let nb = self.bin_edges.len().saturating_sub(1);
        if n_hp == 1 || self.htype == 0 {
            // Closest grid point: Combine takes the upper grid point on an exact midpoint tie (`<=`).
            let mut best = 0usize;
            let mut best_dist = (hval - self.hpoints[0]).abs();
            for (k, &hp) in self.hpoints.iter().enumerate().skip(1) {
                let d = (hval - hp).abs();
                if d <= best_dist {
                    best_dist = d;
                    best = k;
                }
            }
            return Ok((tpls[best].clone(), vec![0.0; nb]));
        }
        match self.htype {
            2 => moment_morph_1d_combine(
                &self.bin_edges,
                tpls,
                &self.hpoints,
                hval,
                self.moment_mode(),
            ),
            _ => horizontal_morph_grid(&self.bin_edges, tpls, &self.hpoints, hval),
        }
    }

    /// Combine `CMSHistFunc::updateCache` order of operations:
    /// 1. Horizontally morph nominal and every `(down, up)` variation template in count space.
    /// 2. Convert to output density units (`bin_scales`).
    /// 3. Apply vertical morphing (`QuadLinear` or `LogQuadLinear`) to the horizontally morphed
    ///    `(N, D_k, U_k)` densities, propagating exact analytic derivatives w.r.t. `hval` and
    ///    every vertical nuisance `thetas[k]`.
    #[allow(clippy::type_complexity)]
    fn eval_densities_and_derivs(
        &self,
        hval: f64,
        thetas: &[f64],
        want_grad: bool,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<Vec<f64>>), String> {
        let n_hp = self.hpoints.len();
        if n_hp == 0 || self.templates.len() != n_hp {
            return Err("HorizontalMorphTable has empty or mismatched templates".into());
        }
        let nb = self.bin_edges.len().saturating_sub(1);
        // Horizontally morph a template family to `(density, d density / d hval)` per bin.
        let morph_to_density = |tpls: &[Vec<f64>]| -> Result<(Vec<f64>, Vec<f64>), String> {
            let (counts, dcounts_dh) = self.morph_horizontal_single(tpls, hval)?;
            let to_density = |per_bin: &[f64]| -> Vec<f64> {
                (0..nb)
                    .map(|b| {
                        let scale = self.bin_scales.get(b).copied().unwrap_or(1.0);
                        per_bin.get(b).copied().unwrap_or(0.0) * scale
                    })
                    .collect()
            };
            Ok((to_density(&counts), to_density(&dcounts_dh)))
        };
        let (nom_d, dnom_dh) = morph_to_density(&self.templates)?;

        let n_vm = thetas
            .len()
            .min(self.vmorph_templates.first().map_or(0, Vec::len));
        if n_vm == 0 || self.vmorph_templates.len() != n_hp {
            return Ok((nom_d, dnom_dh, Vec::new()));
        }

        // Horizontally morph each vertical morph's down and up templates first.
        let mut dn_d: Vec<Vec<f64>> = Vec::with_capacity(n_vm);
        let mut ddn_dh: Vec<Vec<f64>> = Vec::with_capacity(n_vm);
        let mut up_d: Vec<Vec<f64>> = Vec::with_capacity(n_vm);
        let mut dup_dh: Vec<Vec<f64>> = Vec::with_capacity(n_vm);
        for k in 0..n_vm {
            let (dn_tpls, up_tpls): (Vec<Vec<f64>>, Vec<Vec<f64>>) = (0..n_hp)
                .map(|hp| match self.vmorph_templates[hp].get(k) {
                    Some((dn, up)) => (dn.clone(), up.clone()),
                    None => (self.templates[hp].clone(), self.templates[hp].clone()),
                })
                .unzip();
            let (dn, ddn) = morph_to_density(&dn_tpls)?;
            let (up, dup) = morph_to_density(&up_tpls)?;
            dn_d.push(dn);
            ddn_dh.push(ddn);
            up_d.push(up);
            dup_dh.push(dup);
        }

        let smooth_pairs: Vec<(f64, f64)> = thetas[..n_vm]
            .iter()
            .map(|&th| smooth_step_and_theta_deriv(th, self.vsmooth_par))
            .collect();
        let zero_rows = || vec![zeros_if(want_grad, nb); if want_grad { n_vm } else { 0 }];
        let mut out = vec![0.0_f64; nb];
        let mut dout_dh = zeros_if(want_grad, nb);
        let mut dout_dth = zero_rows();

        if self.vtype == 1 {
            // LogQuadLinear in density units with sum-of-densities integral conservation
            // (matching Combine `CMSHistFunc::updateCache` `FastTemplate::Integral()`).
            let nom_sum: f64 = nom_d.iter().copied().sum();
            let dnom_sum_dh: f64 = if want_grad {
                dnom_dh.iter().copied().sum()
            } else {
                0.0
            };
            let mut raw = vec![0.0_f64; nb];
            let mut draw_dh = zeros_if(want_grad, nb);
            let mut draw_dth = zero_rows();
            let mut raw_sum = 0.0_f64;
            let mut draw_sum_dh = 0.0_f64;
            let mut draw_sum_dth = zeros_if(want_grad, n_vm);

            for b in 0..nb {
                let n0 = nom_d[b];
                if n0 <= 0.0 {
                    continue;
                }
                let dn0 = dnom_dh[b];
                let mut log_v = n0.ln();
                let mut dlog_dh = if want_grad { dn0 / n0 } else { 0.0 };
                for (k, (&th, &(h, d_th_h))) in thetas[..n_vm].iter().zip(&smooth_pairs).enumerate()
                {
                    let d0 = dn_d[k][b];
                    let u0 = up_d[k][b];
                    let hi = if u0 > 0.0 { (u0 / n0).ln() } else { 0.0 };
                    let lo = if d0 > 0.0 { (d0 / n0).ln() } else { 0.0 };
                    log_v += 0.5 * th * ((hi - lo) + h * (hi + lo));
                    if want_grad {
                        let w_u = 0.5 * th * (1.0 + h);
                        let w_d = 0.5 * th * (h - 1.0);
                        if u0 > 0.0 && w_u != 0.0 {
                            dlog_dh += w_u * (dup_dh[k][b] / u0 - dn0 / n0);
                        }
                        if d0 > 0.0 && w_d != 0.0 {
                            dlog_dh += w_d * (ddn_dh[k][b] / d0 - dn0 / n0);
                        }
                        draw_dth[k][b] = 0.5 * ((hi - lo) + d_th_h * (hi + lo));
                    }
                }
                let eb = log_v.clamp(-700.0, 700.0).exp();
                raw[b] = eb;
                raw_sum += eb;
                if want_grad {
                    let dr = eb * dlog_dh;
                    draw_dh[b] = dr;
                    draw_sum_dh += dr;
                    for k in 0..n_vm {
                        let dt = eb * draw_dth[k][b];
                        draw_dth[k][b] = dt;
                        draw_sum_dth[k] += dt;
                    }
                }
            }

            let scale = if raw_sum > 0.0 {
                nom_sum / raw_sum
            } else {
                1.0
            };
            for b in 0..nb {
                let vb = raw[b] * scale;
                out[b] = vb;
                if want_grad && raw_sum > 0.0 {
                    dout_dh[b] =
                        (draw_dh[b] * nom_sum + raw[b] * dnom_sum_dh - vb * draw_sum_dh) / raw_sum;
                    for k in 0..n_vm {
                        dout_dth[k][b] =
                            (draw_dth[k][b] * nom_sum - vb * draw_sum_dth[k]) / raw_sum;
                    }
                }
            }
        } else {
            // QuadLinear vertical morphing in density units.
            for b in 0..nb {
                let n0 = nom_d[b];
                let mut v = n0;
                let mut dv_dh = if want_grad { dnom_dh[b] } else { 0.0 };
                for (k, (&th, &(h, d_th_h))) in thetas[..n_vm].iter().zip(&smooth_pairs).enumerate()
                {
                    let d0 = dn_d[k][b];
                    let u0 = up_d[k][b];
                    let hi = u0 - n0;
                    let lo = d0 - n0;
                    v += 0.5 * th * ((hi - lo) + h * (hi + lo));
                    if want_grad {
                        let w_u = 0.5 * th * (1.0 + h);
                        let w_d = 0.5 * th * (h - 1.0);
                        dv_dh +=
                            w_u * (dup_dh[k][b] - dnom_dh[b]) + w_d * (ddn_dh[k][b] - dnom_dh[b]);
                        dout_dth[k][b] = 0.5 * ((hi - lo) + d_th_h * (hi + lo));
                    }
                }
                out[b] = v;
                if want_grad {
                    dout_dh[b] = dv_dh;
                }
            }
        }
        Ok((out, dout_dh, dout_dth))
    }

    /// Evaluate bin `bin_idx` value in scaled output units.
    pub fn eval_bin(&self, bin_idx: usize, x: &[f64], params: &[f64]) -> f64 {
        let hval = self.hmorph.eval_at(x, params);
        if !hval.is_finite() {
            return f64::NAN;
        }
        let thetas: Vec<f64> = self.vmorphs.iter().map(|r| r.eval_at(x, params)).collect();
        if thetas.iter().any(|v| !v.is_finite()) {
            return f64::NAN;
        }
        let Ok((dens, _, _)) = self.eval_densities_and_derivs(hval, &thetas, false) else {
            return f64::NAN;
        };
        dens.get(bin_idx).copied().unwrap_or(0.0).max(self.floor)
    }

    /// Accumulate `adjoint * d(bin_value)/d(params)` into `grad_out`.
    pub fn accum_grad_bin(
        &self,
        bin_idx: usize,
        x: &[f64],
        params: &[f64],
        adjoint: f64,
        grad_out: &mut [f64],
    ) {
        if adjoint == 0.0 || grad_out.is_empty() {
            return;
        }
        let hval = self.hmorph.eval_at(x, params);
        if !hval.is_finite() {
            return;
        }
        let thetas: Vec<f64> = self.vmorphs.iter().map(|r| r.eval_at(x, params)).collect();
        if thetas.iter().any(|v| !v.is_finite()) {
            return;
        }
        let Ok((dens, ddens_dh, ddens_dth)) = self.eval_densities_and_derivs(hval, &thetas, true)
        else {
            return;
        };
        let val = dens.get(bin_idx).copied().unwrap_or(0.0);
        if !val.is_finite() || val <= self.floor {
            return;
        }
        let dh = ddens_dh.get(bin_idx).copied().unwrap_or(0.0);
        if dh != 0.0 && dh.is_finite() {
            self.hmorph.accum_grad_at(x, params, adjoint * dh, grad_out);
        }
        for (k, vm_ref) in self.vmorphs.iter().enumerate() {
            if let Some(row) = ddens_dth.get(k) {
                let dv = row.get(bin_idx).copied().unwrap_or(0.0);
                if dv != 0.0 && dv.is_finite() {
                    vm_ref.accum_grad_at(x, params, adjoint * dv, grad_out);
                }
            }
        }
    }
}

/// Binding for a variable slot `@k` inside [`ParamRef::MixedExpr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarBinding {
    /// Global parameter `params[idx]`.
    Param(usize),
    /// Conditioning observable `x[obs_idx]`.
    Obs(usize),
}

impl VarBinding {
    #[inline]
    fn value(self, x: &[f64], params: &[f64]) -> f64 {
        let (values, idx) = match self {
            Self::Param(idx) => (params, idx),
            Self::Obs(idx) => (x, idx),
        };
        value_or_nan(values, idx)
    }
}

/// `values[idx]`, or NaN for an index the caller did not supply.
#[inline]
fn value_or_nan(values: &[f64], idx: usize) -> f64 {
    values.get(idx).copied().unwrap_or(f64::NAN)
}

/// Run `f` on a zeroed buffer of `n` values that only touches the heap above 16 values.
#[inline]
fn with_small_buf<R>(n: usize, f: impl FnOnce(&mut [f64]) -> R) -> R {
    let mut stack_buf = [0.0_f64; 16];
    let mut heap_buf;
    let buf: &mut [f64] = if n <= stack_buf.len() {
        &mut stack_buf[..n]
    } else {
        heap_buf = vec![0.0_f64; n];
        &mut heap_buf
    };
    f(buf)
}

/// Evaluate `expr` with `n_args` arguments, the `k`-th being `arg(k)`.
#[inline]
fn eval_expr(expr: &Expr, n_args: usize, arg: impl Fn(usize) -> f64) -> f64 {
    with_small_buf(n_args, |args| {
        for (k, slot) in args.iter_mut().enumerate() {
            *slot = arg(k);
        }
        expr.eval_value(args)
    })
}

/// Evaluate `expr` at the arguments `arg(k)`, passing every non-zero partial derivative to
/// `chain(k, d expr / d arg_k, scratch)`.
#[inline]
fn for_each_expr_partial(
    expr: &Expr,
    n_args: usize,
    arg: impl Fn(usize) -> f64,
    scratch: &mut ExprScratch,
    mut chain: impl FnMut(usize, f64, &mut ExprScratch),
) -> f64 {
    with_small_buf(n_args, |args| {
        for (k, slot) in args.iter_mut().enumerate() {
            *slot = arg(k);
        }
        with_small_buf(n_args, |partials| {
            let value = expr.eval_grad_into(args, scratch, partials);
            for (k, &partial) in partials.iter().enumerate() {
                if partial != 0.0 {
                    chain(k, partial, scratch);
                }
            }
            value
        })
    })
}

/// Reference to a PDF shape or normalization parameter.
///
/// Supports constants, direct global parameter indices, derived parameter formulas
/// (`mean = MH + dm`, `sigma = s0 * (1 + unc)`), and conditioning observables (`sigma = dm4l`).
#[derive(Debug, Clone, PartialEq)]
pub enum ParamRef {
    /// Constant fixed value.
    Const(f64),
    /// Direct reference to `params[idx]`.
    Param(usize),
    /// Derived parameter expression `expr(@0, @1, ...)` where `@k` binds to `params[indices[k]]`.
    Expr(Expr, Vec<usize>),
    /// Direct reference to a conditioning observable `x[obs_idx]` (e.g. per-event mass error $\sigma_m$).
    Obs(usize),
    /// Expression combining parameters and conditioning observables.
    MixedExpr(Expr, Vec<VarBinding>),
    /// Smooth 1D spline $S(\text{arg})$ backed by [`Spline1DCurve`] (`RooSpline1D`).
    Spline1D(Box<Spline1DCurve>, Box<ParamRef>),
    /// Differentiable `Expr` evaluated over arbitrary child [`ParamRef`]s (enables composing
    /// `Spline1D`, vertical morphs, products, sums, and formulas to arbitrary depth).
    CompositeExpr(Expr, Vec<ParamRef>),
    /// Smooth $C^2$ vertical-morphing bin expression (`CMSHistFunc` / `RooParametricHist`).
    VerticalMorph(Box<VerticalMorphBin>),
    /// Flat clamped sum $\sum_k \max(t_k, \text{min\_val})$ (total bin yield matching
    /// [`ParametricHistPdf`]'s per-bin underflow floor without deep AST nesting).
    SumClamped { terms: Vec<ParamRef>, min_val: f64 },
    /// Quadrature error sum $\sqrt{\sum_k (c_k e_k)^2}$ (`CMSHistErrorPropagator` Barlow-Beeston
    /// total bin MC-stat error, `NaN`-free when all $c_k e_k = 0$).
    QuadSum(Vec<(ParamRef, f64)>),
    /// Horizontal (+ optional vertical) morphed bin entry backed by [`HorizontalMorphTable`]
    /// (`CMSHistFunc` horizontal morphing, `WS-04`).
    HorizontalMorph(Arc<HorizontalMorphTable>, usize),
    /// Differentiable normalization integral ratio
    /// $\frac{\sum_j \int_{N_j} g(x;\theta)\,dx}{\sum_m \int_{D_m} g(x;\theta)\,dx}$
    /// (`WS-08`: `RooExtendPdf::_rangeName` and `RooAddPdf::_refCoefRangeName`).
    PdfIntegralRatio {
        pdf: Box<Pdf>,
        num_ranges: Vec<Vec<(f64, f64)>>,
        den_ranges: Vec<Vec<(f64, f64)>>,
    },
}

impl ParamRef {
    /// Parse and validate a [`ParamRef::Expr`] from formula text and parameter index bindings.
    pub fn from_expr_str(text: &str, param_indices: Vec<usize>) -> Result<Self, String> {
        let expr = crate::formula::parse(text)?;
        expr.check()?;
        if let Some(max_a) = expr.max_arg() {
            if max_a >= param_indices.len() {
                return Err(format!(
                    "ParamRef expression references @{max_a} but only {} parameter indices provided",
                    param_indices.len()
                ));
            }
        }
        Ok(Self::Expr(expr, param_indices))
    }

    /// Whether `f` holds for any direct child expression, stopping at the first one. The PDF of
    /// a [`ParamRef::PdfIntegralRatio`] is not an expression and is not visited.
    fn any_child(&self, f: &mut impl FnMut(&Self) -> bool) -> bool {
        match self {
            Self::Const(_)
            | Self::Param(_)
            | Self::Expr(_, _)
            | Self::Obs(_)
            | Self::MixedExpr(_, _)
            | Self::PdfIntegralRatio { .. } => false,
            Self::Spline1D(_, arg) => f(arg),
            Self::CompositeExpr(_, children) => children.iter().any(f),
            Self::VerticalMorph(vm) => vm.morphs.iter().any(|(r, _, _)| f(r)),
            Self::SumClamped { terms, .. } => terms.iter().any(f),
            Self::QuadSum(terms) => terms.iter().any(|(r, _)| f(r)),
            Self::HorizontalMorph(tbl, _) => f(&tbl.hmorph) || tbl.vmorphs.iter().any(f),
        }
    }

    /// Whether this expression reads an observable index satisfying `pred` (zero heap
    /// allocations). An integral ratio conditioned on any observable counts for every `pred`.
    fn any_obs(&self, pred: &impl Fn(usize) -> bool) -> bool {
        match self {
            Self::Obs(oi) => pred(*oi),
            Self::MixedExpr(_, bindings) => bindings
                .iter()
                .any(|b| matches!(b, VarBinding::Obs(oi) if pred(*oi))),
            Self::PdfIntegralRatio {
                pdf,
                num_ranges,
                den_ranges,
            } => pdf.integral_uses_cond_obs(min_range_dims(num_ranges, den_ranges)),
            _ => self.any_child(&mut |child| child.any_obs(pred)),
        }
    }

    /// Whether this parameter expression depends on any observable coordinate `x[...]`
    /// (zero heap allocations).
    pub fn uses_obs(&self) -> bool {
        self.any_obs(&|_| true)
    }

    /// Whether this parameter expression depends on any observable index other than `target_obs`
    /// (zero heap allocations).
    pub(crate) fn has_obs_other_than(&self, target_obs: usize) -> bool {
        self.any_obs(&|oi| oi != target_obs)
    }

    /// Whether this `ParamRef` is a compound (non-trivial) observable-independent expression
    /// that can be hoisted once per parameter point inside [`PreparedPdf`].
    #[inline]
    pub(crate) fn is_hoistable_compound(&self) -> bool {
        !matches!(self, Self::Const(_) | Self::Param(_)) && !self.uses_obs()
    }

    /// Evaluate a non-observable-dependent parameter reference.
    #[inline]
    pub fn eval(&self, params: &[f64]) -> f64 {
        self.eval_at(&[], params)
    }

    /// Evaluate value and exact sparse gradient `(param_idx, dp/dtheta)` with respect to `params`.
    pub fn eval_grad(&self, params: &[f64]) -> (f64, Vec<(usize, f64)>) {
        match self {
            Self::Const(v) => (*v, Vec::new()),
            Self::Param(i) => (value_or_nan(params, *i), vec![(*i, 1.0)]),
            Self::Expr(expr, indices) => {
                let args: Vec<f64> = indices.iter().map(|&i| value_or_nan(params, i)).collect();
                let (val, g) = expr.eval_grad(&args);
                let sparse = indices.iter().copied().zip(g).collect();
                (val, sparse)
            }
            Self::Obs(_) => (f64::NAN, Vec::new()),
            Self::MixedExpr(expr, bindings) => {
                let args: Vec<f64> = bindings.iter().map(|b| b.value(&[], params)).collect();
                let (val, g) = expr.eval_grad(&args);
                let sparse = bindings
                    .iter()
                    .zip(g)
                    .filter_map(|(b, d)| match b {
                        VarBinding::Param(i) => Some((*i, d)),
                        VarBinding::Obs(_) => None,
                    })
                    .collect();
                (val, sparse)
            }
            Self::Spline1D(_, _)
            | Self::CompositeExpr(_, _)
            | Self::VerticalMorph(_)
            | Self::SumClamped { .. }
            | Self::QuadSum(_)
            | Self::HorizontalMorph(_, _)
            | Self::PdfIntegralRatio { .. } => {
                let val = self.eval_at(&[], params);
                let mut active = Vec::new();
                self.collect_params(&mut active);
                let mut dense = vec![0.0_f64; params.len()];
                self.accum_grad_at(&[], params, 1.0, &mut dense);
                let sparse = sorted_unique(active)
                    .into_iter()
                    .filter_map(|i| dense.get(i).copied().map(|g| (i, g)))
                    .collect();
                (val, sparse)
            }
        }
    }

    /// Evaluate parameter value given event observables `x` and global `params` (zero heap allocations
    /// for `Const`, `Param`, `Obs`, and expressions with up to 16 arguments).
    #[inline]
    pub fn eval_at(&self, x: &[f64], params: &[f64]) -> f64 {
        match self {
            Self::Const(v) => *v,
            Self::Param(i) => value_or_nan(params, *i),
            Self::Obs(oi) => value_or_nan(x, *oi),
            _ => self.eval_compound(x, params),
        }
    }

    /// [`Self::eval_at`] of derived parameters. Kept out of line so that evaluating a constant,
    /// a parameter or an observable costs no more than reading it.
    #[inline(never)]
    fn eval_compound(&self, x: &[f64], params: &[f64]) -> f64 {
        match self {
            Self::Const(_) | Self::Param(_) | Self::Obs(_) => self.eval_at(x, params),
            Self::Expr(expr, indices) => {
                eval_expr(expr, indices.len(), |k| value_or_nan(params, indices[k]))
            }
            Self::MixedExpr(expr, bindings) => {
                eval_expr(expr, bindings.len(), |k| bindings[k].value(x, params))
            }
            Self::Spline1D(curve, arg) => {
                let xv = arg.eval_at(x, params);
                curve.eval(xv)
            }
            Self::CompositeExpr(expr, children) => {
                eval_expr(expr, children.len(), |k| children[k].eval_at(x, params))
            }
            Self::VerticalMorph(vm) => vm.eval_at(x, params),
            Self::SumClamped { terms, min_val } => {
                let mut total = 0.0_f64;
                for t in terms {
                    total += t.eval_at(x, params);
                }
                if total.is_finite() {
                    total.max(*min_val)
                } else {
                    *min_val
                }
            }
            Self::QuadSum(terms) => {
                let mut sum2 = 0.0_f64;
                for (c_ref, err) in terms {
                    let v = c_ref.eval_at(x, params) * (*err);
                    sum2 += v * v;
                }
                sum2.max(0.0).sqrt()
            }
            Self::HorizontalMorph(tbl, bin_idx) => tbl.eval_bin(*bin_idx, x, params),
            Self::PdfIntegralRatio {
                pdf,
                num_ranges,
                den_ranges,
            } => {
                if let Some(ratio) =
                    pdf_integral_ratio_1d_composite(pdf, num_ranges, den_ranges, params, None)
                {
                    return ratio;
                }
                let integral_over = |ranges| sum_of_integrals(pdf, x, ranges, params, &mut []);
                match (integral_over(num_ranges), integral_over(den_ranges)) {
                    (Some(num), Some(den)) if den > 0.0 && den.is_finite() && num.is_finite() => {
                        num / den
                    }
                    _ => f64::NAN,
                }
            }
        }
    }

    /// Accumulate `adjoint * d(param_ref)/d(params)` into `grad_out` (zero allocations for
    /// `Const`, `Param`, and `Obs`).
    #[inline]
    pub fn accum_grad_at(&self, x: &[f64], params: &[f64], adjoint: f64, grad_out: &mut [f64]) {
        self.accum_grad_at_with_scratch(x, params, adjoint, grad_out, &mut ExprScratch::new());
    }

    /// Accumulate `adjoint * d(param_ref)/d(params)` into `grad_out` using a reusable
    /// [`ExprScratch`] workspace so `Expr`, `MixedExpr`, `CompositeExpr`, `Spline1D`,
    /// `VerticalMorph`, `SumClamped`, and `QuadSum` (up to 16 arguments/terms) perform zero
    /// per-event heap allocations.
    #[inline]
    pub fn accum_grad_at_with_scratch(
        &self,
        x: &[f64],
        params: &[f64],
        adjoint: f64,
        grad_out: &mut [f64],
        scratch: &mut ExprScratch,
    ) {
        match self {
            Self::Const(_) | Self::Obs(_) => {}
            Self::Param(i) => {
                if let Some(slot) = grad_out.get_mut(*i) {
                    *slot += adjoint;
                }
            }
            _ => self.accum_compound_grad(x, params, adjoint, grad_out, scratch),
        }
    }

    /// [`Self::accum_grad_at_with_scratch`] of derived parameters, out of line like
    /// [`Self::eval_compound`].
    #[inline(never)]
    fn accum_compound_grad(
        &self,
        x: &[f64],
        params: &[f64],
        adjoint: f64,
        grad_out: &mut [f64],
        scratch: &mut ExprScratch,
    ) {
        if adjoint == 0.0 || grad_out.is_empty() {
            return;
        }
        match self {
            Self::Const(_) | Self::Param(_) | Self::Obs(_) => {
                self.accum_grad_at_with_scratch(x, params, adjoint, grad_out, scratch)
            }
            Self::Expr(expr, indices) => {
                for_each_expr_partial(
                expr,
                indices.len(),
                |k| value_or_nan(params, indices[k]),
                scratch,
                |k, partial, _| {
                    if let Some(slot) = grad_out.get_mut(indices[k]) {
                        *slot += adjoint * partial;
                    }
                },
                );
            }
            Self::MixedExpr(expr, bindings) => {
                for_each_expr_partial(
                expr,
                bindings.len(),
                |k| bindings[k].value(x, params),
                scratch,
                |k, partial, _| {
                    if let VarBinding::Param(idx) = bindings[k] {
                        if let Some(slot) = grad_out.get_mut(idx) {
                            *slot += adjoint * partial;
                        }
                    }
                },
                );
            }
            Self::Spline1D(curve, arg) => {
                let xv = arg.eval_at(x, params);
                let (_, deriv) = curve.eval_and_deriv(xv);
                if deriv != 0.0 && deriv.is_finite() {
                    arg.accum_grad_at_with_scratch(x, params, adjoint * deriv, grad_out, scratch);
                }
            }
            Self::CompositeExpr(expr, children) => {
                for_each_expr_partial(
                expr,
                children.len(),
                |k| children[k].eval_at(x, params),
                scratch,
                |k, partial, scratch| {
                    if partial.is_finite() {
                        let adjoint = adjoint * partial;
                        children[k]
                            .accum_grad_at_with_scratch(x, params, adjoint, grad_out, scratch);
                    }
                },
                );
            }
            Self::VerticalMorph(vm) => {
                vm.accum_grad_at_with_scratch(x, params, adjoint, grad_out, scratch)
            }
            Self::SumClamped { terms, min_val } => {
                let mut total = 0.0_f64;
                for t in terms {
                    total += t.eval_at(x, params);
                }
                if total.is_finite() && total > *min_val {
                    for t in terms {
                        t.accum_grad_at_with_scratch(x, params, adjoint, grad_out, scratch);
                    }
                }
            }
            Self::QuadSum(terms) => with_small_buf(terms.len(), |vals| {
                let mut sum2 = 0.0_f64;
                for (val, (c_ref, err)) in vals.iter_mut().zip(terms) {
                    *val = c_ref.eval_at(x, params);
                    let v = *val * (*err);
                    sum2 += v * v;
                }
                if sum2 > 0.0 && sum2.is_finite() {
                    let inv_s = adjoint / sum2.sqrt();
                    for ((c_ref, err), &c) in terms.iter().zip(vals.iter()) {
                        let fac = inv_s * c * (*err) * (*err);
                        if fac != 0.0 && fac.is_finite() {
                            c_ref.accum_grad_at_with_scratch(x, params, fac, grad_out, scratch);
                        }
                    }
                }
            }),
            Self::HorizontalMorph(tbl, bin_idx) => {
                tbl.accum_grad_bin(*bin_idx, x, params, adjoint, grad_out);
            }
            Self::PdfIntegralRatio {
                pdf,
                num_ranges,
                den_ranges,
            } => {
                if pdf_integral_ratio_1d_composite(
                    pdf,
                    num_ranges,
                    den_ranges,
                    params,
                    Some((adjoint, grad_out)),
                )
                .is_some()
                {
                    return;
                }
                let ng = grad_out.len();
                let mut g_num = vec![0.0_f64; ng];
                let mut g_den = vec![0.0_f64; ng];
                let Some(num) = sum_of_integrals(pdf, x, num_ranges, params, &mut g_num) else {
                    return;
                };
                let Some(den) = sum_of_integrals(pdf, x, den_ranges, params, &mut g_den) else {
                    return;
                };
                if den > 0.0 && den.is_finite() && num.is_finite() {
                    let inv_den = 1.0 / den;
                    accum_ratio_grad(num * inv_den, inv_den, &g_num, &g_den, adjoint, grad_out);
                }
            }
        }
    }

    /// Push all global parameter indices referenced by this parameter expression.
    pub fn collect_params(&self, out: &mut Vec<usize>) {
        match self {
            Self::Param(i) => out.push(*i),
            Self::Expr(_, indices) => out.extend_from_slice(indices),
            Self::MixedExpr(_, bindings) => out.extend(bindings.iter().filter_map(|b| match b {
                VarBinding::Param(i) => Some(*i),
                VarBinding::Obs(_) => None,
            })),
            Self::PdfIntegralRatio { pdf, .. } => pdf.collect_params(out),
            _ => {
                self.any_child(&mut |child| {
                    child.collect_params(out);
                    false
                });
            }
        }
    }

    /// Push all conditioning observable indices referenced by this parameter expression.
    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        match self {
            Self::Obs(oi) => out.push(*oi),
            Self::MixedExpr(_, bindings) => out.extend(bindings.iter().filter_map(|b| match b {
                VarBinding::Param(_) => None,
                VarBinding::Obs(oi) => Some(*oi),
            })),
            Self::PdfIntegralRatio {
                pdf,
                num_ranges,
                den_ranges,
            } => pdf.collect_cond_obs(min_range_dims(num_ranges, den_ranges), out),
            _ => {
                self.any_child(&mut |child| {
                    child.collect_obs(out);
                    false
                });
            }
        }
    }
}

/// Number of observables covered by every integration range of a [`ParamRef::PdfIntegralRatio`].
fn min_range_dims(num_ranges: &[Vec<(f64, f64)>], den_ranges: &[Vec<(f64, f64)>]) -> usize {
    num_ranges
        .iter()
        .chain(den_ranges)
        .map(Vec::len)
        .min()
        .unwrap_or(0)
}

/// Sum of the integrals of `pdf` over `ranges`, accumulating their gradients into `grad_out`;
/// `None` when any of them fails or is not finite.
fn sum_of_integrals(
    pdf: &Pdf,
    x: &[f64],
    ranges: &[Vec<(f64, f64)>],
    params: &[f64],
    grad_out: &mut [f64],
) -> Option<f64> {
    let mut total = 0.0_f64;
    for domain in ranges {
        match pdf.integral_and_grad_at(x, domain, params, grad_out) {
            Ok(v) if v.is_finite() => total += v,
            _ => return None,
        }
    }
    Some(total)
}

/// Accumulate `adjoint * d(num / den)`, skipping zero and non-finite entries.
fn accum_ratio_grad(
    ratio: f64,
    inv_den: f64,
    g_num: &[f64],
    g_den: &[f64],
    adjoint: f64,
    grad_out: &mut [f64],
) {
    for ((dst, dn), dd) in grad_out.iter_mut().zip(g_num).zip(g_den) {
        let dg = (dn - ratio * dd) * inv_den;
        if dg != 0.0 && dg.is_finite() {
            *dst += adjoint * dg;
        }
    }
}

/// Evaluate `int_{num} p / int_{den} p` (and optional gradient accumulation) for 1D self-normalizing
/// PDFs (`Add`, `SumTwoExp`, `FftConv`) by normalizing on the bounding hull of `num_ranges` and
/// `den_ranges` via [`Pdf::range_fraction_and_grad`]. Returns `None` for non-1D, conditional, or
/// standard unnormalized leaf PDFs so callers use the direct integral ratio path.
fn pdf_integral_ratio_1d_composite(
    pdf: &Pdf,
    num_ranges: &[Vec<(f64, f64)>],
    den_ranges: &[Vec<(f64, f64)>],
    params: &[f64],
    grad_accum: Option<(f64, &mut [f64])>,
) -> Option<f64> {
    if !matches!(pdf, Pdf::Add(_) | Pdf::SumTwoExp(_) | Pdf::FftConv(_)) {
        return None;
    }
    if pdf.integral_uses_cond_obs(1) {
        return None;
    }
    if num_ranges.is_empty()
        || den_ranges.is_empty()
        || num_ranges.iter().any(|d| d.len() != 1)
        || den_ranges.iter().any(|d| d.len() != 1)
    {
        return None;
    }
    let num_1d: Vec<(f64, f64)> = num_ranges.iter().map(|d| d[0]).collect();
    let den_1d: Vec<(f64, f64)> = den_ranges.iter().map(|d| d[0]).collect();
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &(a, b) in num_1d.iter().chain(den_1d.iter()) {
        if !a.is_finite() || !b.is_finite() || b <= a {
            return Some(f64::NAN);
        }
        lo = lo.min(a);
        hi = hi.max(b);
    }
    let hull = [(lo, hi)];
    let want_grad = grad_accum.is_some();
    let (num, g_num) = match pdf.range_fraction_and_grad(&hull, &num_1d, params, want_grad) {
        Ok(v) => v,
        Err(_) => return Some(f64::NAN),
    };
    let (den, g_den) = match pdf.range_fraction_and_grad(&hull, &den_1d, params, want_grad) {
        Ok(v) => v,
        Err(_) => return Some(f64::NAN),
    };
    if !num.is_finite() || !den.is_finite() || den <= 0.0 {
        return Some(f64::NAN);
    }
    let inv_den = 1.0 / den;
    let ratio = num * inv_den;
    if let Some((adjoint, grad_out)) = grad_accum {
        accum_ratio_grad(ratio, inv_den, &g_num, &g_den, adjoint, grad_out);
    }
    Some(ratio)
}

/// Composable differentiable probability density function AST matching CMS Combine / RooFit.
#[derive(Debug, Clone, PartialEq)]
pub enum Pdf {
    Gaussian(Gaussian),
    CrystalBall(CrystalBall),
    DoubleCrystalBall(DoubleCrystalBall),
    Voigtian(Voigtian),
    BreitWigner(BreitWigner),
    Landau(Landau),
    Argus(Argus),
    Exponential(Exponential),
    SumExp(SumExp),
    PowerLaw(PowerLaw),
    Bernstein(Bernstein),
    Chebychev(Chebychev),
    Laurent(Laurent),
    Dijet(Dijet),
    BifurGauss(BifurGauss),
    Uniform(Uniform),
    Gamma(Gamma),
    Poisson(Poisson),
    Generic(GenericPdf),
    Hist(HistPdf),
    Add(AddPdf),
    Prod(ProdPdf),
    ParametricShapeBin(ParametricShapeBinPdf),
    ParametricHist(ParametricHistPdf),
    FftConv(Box<FftConvPdf>),
    FastVerticalInterpHist2D(FastVerticalInterpHist2DPdf),
    ModZ(ModZPdf),
    SumTwoExp(SumTwoExpPdf),
    Lognormal(Lognormal),
    Novosibirsk(Novosibirsk),
    Johnson(Johnson),
    ExpPdf(ExpPdf),
    PowerLawPdf(PowerLawPdf),
    VerticalInterp(VerticalInterpPdf),
}

/// [`Pdf::any_input`] for a PDF with one observable and no child PDFs.
fn leaf_any_input<'a, P: ParamFields>(
    obs_idx: usize,
    leaf: &'a P,
    stop: &mut impl FnMut(PdfInput<'a>) -> bool,
) -> bool {
    stop(PdfInput::Obs(obs_idx)) || leaf.any_param(&mut |r| stop(PdfInput::Param(r)))
}

impl Pdf {
    /// Evaluate the unnormalized PDF $g(x; \theta)$ and accumulate $\nabla_\theta g(x; \theta)$
    /// into `grad_out` (pass `&mut []` to skip gradient work).
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        match_analytic_leaf!(self, p => p.eval_unnorm_and_grad(x, params, grad_out), {
            Pdf::Uniform(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Pdf::Generic(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Pdf::Hist(p) => p.eval_unnorm(x),
            Pdf::Add(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Pdf::Prod(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Pdf::ParametricShapeBin(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Pdf::ParametricHist(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Pdf::FftConv(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Pdf::FastVerticalInterpHist2D(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Pdf::ModZ(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Pdf::SumTwoExp(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Pdf::VerticalInterp(p) => p.eval_unnorm_and_grad(x, params, grad_out),
        })
    }

    /// Evaluate the unnormalized PDF $g(x; \theta)$ without computing gradients.
    #[inline]
    pub fn eval_unnorm(&self, x: &[f64], params: &[f64]) -> f64 {
        self.eval_unnorm_and_grad(x, params, &mut [])
    }

    /// Internal normalization integral conditioned on fixed observable values `cond_x`
    /// (used by conditional [`ProdPdf`] factors).
    pub(crate) fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        match_analytic_leaf!(self, p => p.integral_and_grad_at(cond_x, domain, params, grad_out), {
            Pdf::Uniform(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Pdf::Generic(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Pdf::Hist(p) => p.integral(domain),
            Pdf::Add(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Pdf::Prod(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Pdf::ParametricShapeBin(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Pdf::ParametricHist(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Pdf::FftConv(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Pdf::FastVerticalInterpHist2D(p) => {
                p.integral_and_grad_at(cond_x, domain, params, grad_out)
            }
            Pdf::ModZ(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Pdf::SumTwoExp(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Pdf::VerticalInterp(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
        })
    }

    /// Compute the normalization integral $Z(\theta) = \int_{\text{domain}} g(x; \theta)\,dx$ and
    /// accumulate $\nabla_\theta Z(\theta)$ into `grad_out`.
    pub fn integral_and_grad(
        &self,
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        self.integral_and_grad_at(&[], domain, params, grad_out)
    }

    /// Compute the normalization integral $Z(\theta)$ without gradients.
    #[inline]
    pub fn integral(&self, domain: &[(f64, f64)], params: &[f64]) -> Result<f64, String> {
        self.integral_and_grad(domain, params, &mut [])
    }

    /// Evaluate the normalized PDF $p(x; \theta) = g(x; \theta) / Z(\theta)$ and accumulate
    /// $\nabla_\theta p(x; \theta)$ into `grad_out`.
    ///
    /// For [`AddPdf`], [`ProdPdf`], and [`ParametricShapeBinPdf`], follows exact RooFit component
    /// normalization semantics.
    pub fn eval_norm_and_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        match self {
            Self::Add(p) => p.eval_norm_and_grad(x, domain, params, grad_out),
            Self::Prod(p) => p.eval_norm_and_grad(x, domain, params, grad_out),
            Self::ParametricShapeBin(p) => p.eval_norm_and_grad(x, domain, params, grad_out),
            Self::ParametricHist(p) => p.eval_norm_and_grad(x, domain, params, grad_out),
            Self::FftConv(p) => p.eval_norm_and_grad(x, domain, params, grad_out),
            Self::FastVerticalInterpHist2D(p) => p.eval_norm_and_grad(x, domain, params, grad_out),
            Self::ModZ(p) => p.eval_norm_and_grad(x, domain, params, grad_out),
            Self::SumTwoExp(p) => p.eval_norm_and_grad(x, domain, params, grad_out),
            _ => self.eval_leaf_norm_and_grad(x, domain, params, grad_out),
        }
    }

    /// Evaluate normalized PDF conditioned on observables not in `cond_obs` (for conditional [`ProdPdf`]).
    pub(crate) fn eval_norm_conditional_and_grad(
        &self,
        x: &[f64],
        cond_obs: &[usize],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        match self {
            Self::Generic(p) => normalized_value_and_grad(
                grad_out,
                "conditional GenericPdf has non-positive integral",
                |g| Ok(p.eval_unnorm_and_grad(x, params, g)),
                |g| Ok(p.integral_over_obs_and_grad(cond_obs, x, domain, params, g)?),
            ),
            Self::Add(p) => {
                // Conditional mixture: normalize each component over `cond_obs` holding other x fixed.
                let (weights, total_yield) = p.component_weights(x, params)?;
                let n = p.pdfs.len();
                let want_grad = !grad_out.is_empty();
                let mut comp_p = vec![0.0_f64; n];
                let mut total = 0.0_f64;
                let mut scratch = zeros_if(want_grad, grad_out.len());
                for k in 0..n {
                    scratch.fill(0.0);
                    let pk = p.pdfs[k].eval_norm_conditional_and_grad(
                        x,
                        cond_obs,
                        domain,
                        params,
                        &mut scratch,
                    )?;
                    comp_p[k] = pk;
                    total += weights[k] * pk;
                    for (dst, &src) in grad_out.iter_mut().zip(&scratch) {
                        *dst += weights[k] * src;
                    }
                }
                if want_grad {
                    p.accum_coeff_grads(x, params, &comp_p, total, total_yield, grad_out);
                }
                Ok(total)
            }
            Self::FastVerticalInterpHist2D(p) => {
                if p.conditional || (cond_obs.len() == 1 && cond_obs[0] == p.obs_y) {
                    p.eval_x_slice_norm_and_grad(x, domain, params, grad_out)
                } else {
                    p.eval_norm_and_grad(x, domain, params, grad_out)
                }
            }
            Self::FftConv(p) => p.eval_norm_and_grad(x, domain, params, grad_out),
            Self::ModZ(p) => p.eval_norm_and_grad(x, domain, params, grad_out),
            Self::SumTwoExp(p) => p.eval_norm_and_grad(x, domain, params, grad_out),
            _ => {
                // For any 1D analytic PDF whose parameters reference conditioning obs via ParamRef::Obs,
                // `integral_and_grad_at(x, domain, ...)` integrates ONLY over self.obs_idx while keeping x fixed!
                self.eval_leaf_norm_and_grad(x, domain, params, grad_out)
            }
        }
    }

    fn eval_leaf_norm_and_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        normalized_value_and_grad(
            grad_out,
            "PDF has non-positive normalization integral",
            |g| Ok(self.eval_unnorm_and_grad(x, params, g)),
            |g| self.integral_and_grad_at(x, domain, params, g),
        )
    }

    /// Evaluate the normalized PDF $p(x; \theta)$ without gradients.
    #[inline]
    pub fn eval_norm(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
    ) -> Result<f64, String> {
        self.eval_norm_and_grad(x, domain, params, &mut [])
    }

    /// Precompute a per-parameter-point [`PreparedPdf`] evaluator (`PDF-07`, `PDF-15`, `PDF-17`,
    /// `PDF-18`) that hoists all observable-independent normalization integrals, component weights,
    /// binned lookup tables, FFT splines, and morphing factors ONCE outside the event loop.
    pub fn prepare<'a>(
        &'a self,
        domain: &'a [(f64, f64)],
        params: &'a [f64],
        need_grad: bool,
    ) -> Result<PreparedPdf<'a>, String> {
        PreparedPdf::new(self, domain, params, need_grad)
    }

    /// Vectorized batch log-likelihood evaluation for unbinned EML fits:
    /// computes $\sum_{e=0}^{N-1} w_e \ln p(\vec{x}_e; \theta)$ and accumulates
    /// $\nabla_\theta \sum_e w_e \ln p(\vec{x}_e; \theta)$ into `grad_out`.
    ///
    /// Delegates directly to [`PreparedPdf::eval_log_norm_batch`] so there is a single source of
    /// truth for normalization and zero per-event integral recomputation (`PDF-07`, `PDF-17`).
    pub fn eval_log_norm_batch(
        &self,
        columns: &[&[f64]],
        domain: &[(f64, f64)],
        params: &[f64],
        weights: Option<&[f64]>,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let n_events = validate_batch_columns(columns, weights)?;
        let want_grad = !grad_out.is_empty();
        let prep = self.prepare(domain, params, want_grad)?;
        if n_events == 0 {
            return Ok(0.0);
        }
        prep.eval_log_norm_batch(columns, weights, grad_out)
    }

    /// Compute exact normalized per-bin probabilities $p_b(\theta) = \frac{I_b(\theta)}{\sum_j I_j(\theta)}$
    /// and their exact parameter gradients $\partial p_b / \partial\theta_j$ over arbitrary variable
    /// `edges` (length $B + 1$).
    pub fn bin_integrals_and_grad(
        &self,
        edges: &[f64],
        params: &[f64],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        self.bin_integrals_opt_grad(edges, params, true)
    }

    /// Internal per-bin integration supporting optional gradient skipping when `want_grad == false`.
    pub(crate) fn bin_integrals_opt_grad(
        &self,
        edges: &[f64],
        params: &[f64],
        want_grad: bool,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        if edges.len() < 2 {
            return Err("bin_integrals_and_grad requires at least 2 edges".into());
        }
        for w in edges.windows(2) {
            if !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0] {
                return Err(format!(
                    "bin edges must be finite and strictly increasing, got {}..{}",
                    w[0], w[1]
                ));
            }
        }

        if let Self::Generic(g) = self {
            return Ok(g.bin_integrals_opt_grad(edges, params, want_grad)?);
        }
        if let Self::Add(add) = self {
            return add.bin_integrals_and_grad(edges, params);
        }
        if let Self::ParametricHist(ph) = self {
            return ph.bin_integrals_and_grad(edges, params);
        }
        if let Self::FftConv(fc) = self {
            return fc.bin_integrals_and_grad(edges, params);
        }
        if let Self::SumTwoExp(s2e) = self {
            return s2e.bin_integrals_and_grad(edges, params);
        }

        let obs = self.observables();
        if obs.len() != 1 {
            return Err(format!(
                "bin_integrals_and_grad requires a 1D PDF, got {} observables",
                obs.len()
            ));
        }
        let oi = obs[0];
        let n_bins = edges.len() - 1;
        let n_params = params.len();

        let mut raw_i = Vec::with_capacity(n_bins);
        let mut raw_g = if want_grad {
            Vec::with_capacity(n_bins)
        } else {
            Vec::new()
        };
        let mut total_i = 0.0_f64;
        let mut total_g = zeros_if(want_grad, n_params);
        let mut dom = vec![(0.0, 1.0); oi + 1];

        for b in 0..n_bins {
            dom[oi] = (edges[b], edges[b + 1]);
            if want_grad {
                let mut gb = vec![0.0_f64; n_params];
                let ib = self.integral_and_grad(&dom, params, &mut gb)?;
                total_i += ib;
                for j in 0..n_params {
                    total_g[j] += gb[j];
                }
                raw_i.push(ib);
                raw_g.push(gb);
            } else {
                let ib = self.integral_and_grad(&dom, params, &mut [])?;
                total_i += ib;
                raw_i.push(ib);
            }
        }

        if !total_i.is_finite() || total_i <= 0.0 {
            return Err(format!(
                "bin_integrals_and_grad total integral must be > 0, got {total_i}"
            ));
        }
        let inv_tot = 1.0 / total_i;
        let mut probs = Vec::with_capacity(n_bins);
        let mut grads = if want_grad {
            Vec::with_capacity(n_bins)
        } else {
            Vec::new()
        };
        for b in 0..n_bins {
            let pb = raw_i[b] * inv_tot;
            probs.push(pb);
            if want_grad {
                let mut dpb = vec![0.0_f64; n_params];
                for j in 0..n_params {
                    dpb[j] = (raw_g[b][j] - pb * total_g[j]) * inv_tot;
                }
                grads.push(dpb);
            }
        }
        Ok((probs, grads))
    }

    /// Compute the exact normalized acceptance fraction
    /// $f(\theta) = \int_{U} p^{(D)}(x; \theta)\,dx \in [0, 1]$ of this PDF (normalized over
    /// `full_domain` $D$) on a union of disjoint intervals `sub_ranges` $U \subseteq D_0$ along
    /// observable 0 (integrating full `full_domain[1..]` along any higher dimensions), together
    /// with its exact parameter gradient $\nabla_\theta f(\theta)$ when `want_grad` is `true`.
    ///
    /// Works uniformly for ALL PDFs including self-normalizing composites (`AddPdf`, `SumTwoExp`,
    /// `FftConv`, `ParametricHist`, `GenericPdf`) and all analytic/binned leaf PDFs.
    pub fn range_fraction_and_grad(
        &self,
        full_domain: &[(f64, f64)],
        sub_ranges: &[(f64, f64)],
        params: &[f64],
        want_grad: bool,
    ) -> Result<(f64, Vec<f64>), String> {
        if full_domain.is_empty() {
            return Err("range_fraction_and_grad: empty full_domain".into());
        }
        let (d_lo, d_hi) = full_domain[0];
        if !d_lo.is_finite() || !d_hi.is_finite() || d_hi <= d_lo {
            return Err(format!(
                "range_fraction_and_grad: invalid domain[0] = [{d_lo}, {d_hi}]"
            ));
        }

        // Clip sub_ranges to [d_lo, d_hi], sort, and merge overlaps.
        let mut clipped: Vec<(f64, f64)> = Vec::with_capacity(sub_ranges.len());
        for &(a, b) in sub_ranges {
            let lo = a.max(d_lo);
            let hi = b.min(d_hi);
            if lo.is_finite() && hi.is_finite() && hi > lo {
                clipped.push((lo, hi));
            }
        }
        clipped.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mut merged: Vec<(f64, f64)> = Vec::with_capacity(clipped.len());
        for (lo, hi) in clipped {
            if let Some(last) = merged.last_mut() {
                if lo <= last.1 {
                    if hi > last.1 {
                        last.1 = hi;
                    }
                    continue;
                }
            }
            merged.push((lo, hi));
        }

        let n_params = params.len();
        if merged.is_empty() {
            return Ok((0.0, zeros_if(want_grad, n_params)));
        }
        let tol = 1e-12 * (d_hi - d_lo).max(1.0);
        if merged.len() == 1
            && (merged[0].0 - d_lo).abs() <= tol
            && (merged[0].1 - d_hi).abs() <= tol
        {
            return Ok((1.0, zeros_if(want_grad, n_params)));
        }

        // Exact 1D path via bin_integrals_opt_grad: handles AddPdf, SumTwoExp, FftConv,
        // ParametricHist, GenericPdf, HistPdf, and every analytic PDF consistently!
        if full_domain.len() == 1 {
            let mut pts = Vec::with_capacity(2 + 2 * merged.len());
            pts.push(d_lo);
            pts.push(d_hi);
            for &(lo, hi) in &merged {
                pts.push(lo);
                pts.push(hi);
            }
            pts.sort_by(f64::total_cmp);
            let mut edges: Vec<f64> = Vec::with_capacity(pts.len());
            for p in pts {
                if let Some(&prev) = edges.last() {
                    if (p - prev).abs() <= tol {
                        continue;
                    }
                }
                edges.push(p);
            }
            if edges.len() < 2 {
                return Ok((1.0, zeros_if(want_grad, n_params)));
            }
            let (probs, grads) = self.bin_integrals_opt_grad(&edges, params, want_grad)?;
            let mut frac = 0.0_f64;
            let mut grad = zeros_if(want_grad, n_params);
            for b in 0..(edges.len() - 1) {
                let mid = 0.5 * (edges[b] + edges[b + 1]);
                let active = merged.iter().any(|&(lo, hi)| mid >= lo && mid <= hi);
                if active {
                    frac += probs[b];
                    if want_grad {
                        for (dst, &src) in grad.iter_mut().zip(&grads[b]) {
                            *dst += src;
                        }
                    }
                }
            }
            return Ok((frac, grad));
        }

        // Multi-dimensional path (domain.len() >= 2): integrate unnormalized density over
        // each U_m = [lo_m, hi_m] x domain[1..] and divide by full-domain integral Z_D.
        let mut g_full = zeros_if(want_grad, n_params);
        let z_full = self.integral_and_grad(full_domain, params, &mut g_full)?;
        if !z_full.is_finite() || z_full <= 0.0 {
            return Err(format!(
                "range_fraction_and_grad: full-domain integral must be > 0, got {z_full}"
            ));
        }
        let mut z_sub = 0.0_f64;
        let mut g_sub = zeros_if(want_grad, n_params);
        let mut sub_dom = full_domain.to_vec();
        for &(lo, hi) in &merged {
            sub_dom[0] = (lo, hi);
            let zi = self.integral_and_grad(&sub_dom, params, &mut g_sub)?;
            z_sub += zi;
        }
        let inv_full = 1.0 / z_full;
        let frac = z_sub * inv_full;
        let grad = if want_grad {
            (0..n_params)
                .map(|j| (g_sub[j] - frac * g_full[j]) * inv_full)
                .collect()
        } else {
            Vec::new()
        };
        Ok((frac, grad))
    }

    /// Generate `n` independent samples from this PDF on `domain`, deterministic with `rng`.
    ///
    /// Returns `domain.len()` columns of length `n`, where column `obs_idx` contains the sampled
    /// values of observable `obs_idx`.
    pub fn sample(
        &self,
        domain: &[(f64, f64)],
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<Vec<f64>>, String> {
        match self {
            Self::Add(p) => p.sample(domain, params, n, rng),
            Self::Prod(p) => p.sample(domain, params, n, rng),
            Self::Uniform(p) => p.sample(domain, n, rng),
            Self::ParametricShapeBin(p) => p.sample(domain, params, n, rng),
            Self::ParametricHist(p) => p.sample(domain, params, n, rng),
            Self::FastVerticalInterpHist2D(p) => p.sample(domain, params, n, rng),
            _ => {
                let obs = self.observables();
                if obs.len() != 1 {
                    return Err(format!(
                        "direct sampling of non-ProdPdf requires 1D observable, got {} observables",
                        obs.len()
                    ));
                }
                let oi = obs[0];
                let (lo, hi) = domain_1d(domain, oi)?;
                let col = self.sample_1d_at(&[], lo, hi, params, n, rng)?;
                let mut out = vec![vec![0.0; n]; domain.len()];
                out[oi] = col;
                Ok(out)
            }
        }
    }

    /// Sample a 1D PDF on `[lo, hi]` conditioned on fixed values in `cond_x`.
    pub(crate) fn sample_1d_at(
        &self,
        cond_x: &[f64],
        lo: f64,
        hi: f64,
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<f64>, String> {
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return Err(format!("invalid 1D sampling interval [{lo}, {hi}]"));
        }
        match self {
            Self::Gaussian(p) => p.sample_1d(cond_x, lo, hi, params, n, rng),
            Self::BifurGauss(p) => p.sample_1d(cond_x, lo, hi, params, n, rng),
            Self::Uniform(p) => p.sample_1d(lo, hi, n, rng),
            Self::BreitWigner(p) => p.sample_1d(cond_x, lo, hi, params, n, rng),
            Self::Exponential(p) => p.sample_1d(cond_x, lo, hi, params, n, rng),
            Self::PowerLaw(p) => p.sample_1d(cond_x, lo, hi, params, n, rng),
            Self::Lognormal(p) => p.sample_1d(cond_x, lo, hi, params, n, rng),
            Self::Novosibirsk(p) => p.sample_1d(cond_x, lo, hi, params, n, rng),
            Self::Johnson(p) => p.sample_1d(cond_x, lo, hi, params, n, rng),
            Self::ExpPdf(p) => p.sample_1d(cond_x, lo, hi, params, n, rng),
            Self::PowerLawPdf(p) => p.sample_1d(cond_x, lo, hi, params, n, rng),
            Self::Hist(p) => p.sample_1d(lo, hi, n, rng),
            Self::ParametricHist(p) => p.sample_1d(cond_x, lo, hi, params, n, rng),
            Self::FftConv(p) => p.sample_1d(cond_x, lo, hi, params, n, rng),
            Self::SumTwoExp(p) => p.sample_1d(cond_x, lo, hi, params, n, rng),
            _ => {
                let oi = self.primary_1d_obs()?;
                let max_obs = cond_x.len().max(oi + 1);
                let mut x_buf = vec![0.0_f64; max_obs];
                for (i, &v) in cond_x.iter().enumerate() {
                    x_buf[i] = v;
                }
                let hints = self.sampling_hints(cond_x, params);
                sample_1d_rejection(lo, hi, &hints, n, rng, |xv| {
                    x_buf[oi] = xv;
                    match self {
                        Self::ModZ(p) => {
                            let bern_range = Some(p.bernstein_range_or((lo, hi)));
                            p.eval_at_range(&x_buf, params, bern_range, &mut [])
                        }
                        _ => self.eval_unnorm(&x_buf, params),
                    }
                })
            }
        }
    }

    /// The single observable this PDF integrates over by itself, whatever it is conditioned on;
    /// `None` for multi-dimensional, generic, and wrapping kinds.
    pub(crate) fn own_obs(&self) -> Option<usize> {
        match_analytic_leaf!(self, p => Some(p.obs_idx), {
            Pdf::Hist(p) => Some(p.obs_idx),
            Pdf::ParametricHist(p) => Some(p.obs_idx),
            Pdf::FftConv(p) => Some(p.obs_idx),
            Pdf::ModZ(p) => Some(p.obs_idx),
            Pdf::SumTwoExp(p) => Some(p.obs_idx),
            Pdf::VerticalInterp(p) => Some(p.obs_idx),
            Pdf::Uniform(_)
            | Pdf::Generic(_)
            | Pdf::Add(_)
            | Pdf::Prod(_)
            | Pdf::ParametricShapeBin(_)
            | Pdf::FastVerticalInterpHist2D(_) => None,
        })
    }

    /// Primary 1D observable index for leaf PDFs.
    fn primary_1d_obs(&self) -> Result<usize, String> {
        if let Some(obs_idx) = self.own_obs() {
            return Ok(obs_idx);
        }
        match self {
            Self::Uniform(p) => p
                .obs_indices
                .first()
                .copied()
                .ok_or_else(|| "Uniform has no observable indices".to_string()),
            Self::Generic(p) => p
                .bindings
                .iter()
                .find_map(|b| match b {
                    GenericArg::Obs(oi) => Some(*oi),
                    GenericArg::Param(_) => None,
                })
                .ok_or_else(|| "GenericPdf has no observable binding".to_string()),
            Self::ParametricShapeBin(p) => p.validate(),
            Self::Add(p) => p
                .pdfs
                .first()
                .ok_or_else(|| "empty AddPdf".to_string())?
                .primary_1d_obs(),
            Self::Prod(_) => Err("ProdPdf does not have a single primary observable".into()),
            _ => Err(
                "FastVerticalInterpHist2DPdf is 2D and does not have a single primary observable"
                    .into(),
            ),
        }
    }

    /// Peak / breakpoint hints for adaptive quadrature and piecewise-majorant rejection sampling.
    pub(crate) fn sampling_hints(&self, cond_x: &[f64], params: &[f64]) -> Vec<f64> {
        match self {
            Self::Gaussian(p) => p.hints(cond_x, params),
            Self::BifurGauss(p) => p.hints(cond_x, params),
            Self::Gamma(p) => p.hints(cond_x, params),
            Self::Poisson(p) => p.hints(cond_x, params),
            Self::CrystalBall(p) => p.hints(cond_x, params),
            Self::DoubleCrystalBall(p) => p.hints(cond_x, params),
            Self::Voigtian(p) => p.hints(cond_x, params),
            Self::Landau(p) => p.hints(cond_x, params),
            Self::Argus(p) => p.hints(cond_x, params),
            Self::BreitWigner(p) => {
                let mu = p.mean.eval_at(cond_x, params);
                let w = p.width.eval_at(cond_x, params).abs();
                vec![mu - 4.0 * w, mu - w, mu, mu + w, mu + 4.0 * w]
            }
            Self::Hist(p) => p.breakpoints_at(p.obs_idx),
            Self::ParametricHist(p) => p.bin_edges.clone(),
            Self::ParametricShapeBin(p) => p.bin_edges.clone(),
            Self::FftConv(p) => p.hints(cond_x, &[], params),
            Self::ModZ(p) => p.hints(cond_x, params),
            Self::Lognormal(p) => p.hints(cond_x, params),
            Self::Novosibirsk(p) => p.hints(cond_x, params),
            Self::Johnson(p) => p.hints(cond_x, params),
            Self::VerticalInterp(p) => {
                let mut h = p.nominal.sampling_hints(cond_x, params);
                for (_, up, dn) in &p.morphs {
                    h.extend(up.sampling_hints(cond_x, params));
                    h.extend(dn.sampling_hints(cond_x, params));
                }
                h
            }
            Self::FastVerticalInterpHist2D(p) => {
                let mut h = p.x_edges.clone();
                h.extend_from_slice(&p.y_edges);
                h
            }
            Self::Add(p) => p
                .pdfs
                .iter()
                .flat_map(|child| child.sampling_hints(cond_x, params))
                .collect(),
            Self::Prod(p) => p
                .factors
                .iter()
                .flat_map(|f| f.pdf.sampling_hints(cond_x, params))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Recursively extract localized `(centre, scale)` peak / sharp-edge features along observable
    /// index `obs_idx`, recursing through `AddPdf` (all children) and `ProdPdf` (all factors
    /// depending on `obs_idx`).
    pub fn features(&self, obs_idx: usize, params: &[f64]) -> Vec<(f64, f64)> {
        self.features_at(obs_idx, &[], &[], params)
    }

    /// Recursively extract `(centre, scale)` features along named observable `obs_name` given the
    /// channel's ordered `obs_names`.
    pub fn features_by_name(
        &self,
        obs_name: &str,
        obs_names: &[String],
        params: &[f64],
    ) -> Vec<(f64, f64)> {
        let Some(obs_idx) = obs_names.iter().position(|n| n == obs_name) else {
            return Vec::new();
        };
        self.features_at(obs_idx, &[], &[], params)
    }

    /// Recursively extract `(centre, scale)` peak / sharp-edge features along `obs_idx` with
    /// optional conditioning coordinates `cond_x` and integration `domain`.
    pub fn features_at(
        &self,
        obs_idx: usize,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
    ) -> Vec<(f64, f64)> {
        let mut out = Vec::new();
        self.collect_features_at(obs_idx, cond_x, domain, params, &mut out);
        generic::dedup_features(&mut out);
        out
    }

    fn collect_features_at(
        &self,
        obs_idx: usize,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        out: &mut Vec<(f64, f64)>,
    ) {
        let dom_range = domain
            .get(obs_idx)
            .copied()
            .filter(|&(lo, hi)| lo.is_finite() && hi.is_finite() && hi > lo);
        match self {
            Self::Gaussian(p) if p.obs_idx == obs_idx => {
                let mu = p.mean.eval_at(cond_x, params);
                let s = p.sigma.eval_at(cond_x, params).abs();
                if mu.is_finite() && s.is_finite() && s > 0.0 {
                    out.push((mu, s));
                }
            }
            Self::BifurGauss(p) if p.obs_idx == obs_idx => {
                let mu = p.mean.eval_at(cond_x, params);
                let sl = p.sigma_l.eval_at(cond_x, params).abs();
                let sr = p.sigma_r.eval_at(cond_x, params).abs();
                let s = sl.min(sr);
                if mu.is_finite() && s.is_finite() && s > 0.0 {
                    out.push((mu, s));
                }
            }
            Self::Gamma(p) if p.obs_idx == obs_idx => {
                let gamma = p.gamma.eval_at(cond_x, params);
                let beta = p.beta.eval_at(cond_x, params).abs();
                let mu = p.mu.eval_at(cond_x, params);
                if gamma.is_finite()
                    && gamma > 0.0
                    && beta.is_finite()
                    && beta > 0.0
                    && mu.is_finite()
                {
                    let mode = mu + (gamma - 1.0).max(0.0) * beta;
                    let s = beta * gamma.sqrt();
                    if mode.is_finite() && s.is_finite() && s > 0.0 {
                        out.push((mode, s));
                    }
                }
            }
            Self::Poisson(p) if p.obs_idx == obs_idx => {
                let mu = p.mean.eval_at(cond_x, params);
                if mu.is_finite() && mu >= 0.0 {
                    let s = mu.sqrt().max(1.0);
                    out.push((mu, s));
                }
            }
            Self::CrystalBall(p) if p.obs_idx == obs_idx => {
                let mu = p.mean.eval_at(cond_x, params);
                let s = p.sigma.eval_at(cond_x, params).abs();
                if mu.is_finite() && s.is_finite() && s > 0.0 {
                    out.push((mu, s));
                }
            }
            Self::DoubleCrystalBall(p) if p.obs_idx == obs_idx => {
                let mu = p.mean.eval_at(cond_x, params);
                let s = p.sigma.eval_at(cond_x, params).abs();
                if mu.is_finite() && s.is_finite() && s > 0.0 {
                    out.push((mu, s));
                }
            }
            Self::Voigtian(p) if p.obs_idx == obs_idx => {
                let mu = p.mean.eval_at(cond_x, params);
                let w = p.width.eval_at(cond_x, params).abs();
                let s = p.sigma.eval_at(cond_x, params).abs();
                let scale = (s * s + 0.25 * w * w).sqrt();
                if mu.is_finite() && scale.is_finite() && scale > 0.0 {
                    out.push((mu, scale));
                }
            }
            Self::BreitWigner(p) if p.obs_idx == obs_idx => {
                let mu = p.mean.eval_at(cond_x, params);
                let h = 0.5 * p.width.eval_at(cond_x, params).abs();
                if mu.is_finite() && h.is_finite() && h > 0.0 {
                    out.push((mu, h));
                }
            }
            Self::Landau(p) if p.obs_idx == obs_idx => {
                let mpv = p.mpv.eval_at(cond_x, params);
                let s = p.sigma.eval_at(cond_x, params).abs();
                if mpv.is_finite() && s.is_finite() && s > 0.0 {
                    out.push((mpv, s));
                }
            }
            Self::Argus(p) if p.obs_idx == obs_idx => {
                let m0 = p.m0.eval_at(cond_x, params);
                let c = p.c.eval_at(cond_x, params);
                if m0.is_finite() && m0 > 0.0 && c.is_finite() {
                    let s = (m0 / (2.0 * c.abs().max(10.0))).min(0.05 * m0);
                    if s > 0.0 {
                        out.push((m0, s));
                    }
                }
            }
            Self::Exponential(p) if p.obs_idx == obs_idx => {
                if let Some((lo, hi)) = dom_range {
                    let lam = p.lambda.eval_at(cond_x, params);
                    let range = hi - lo;
                    if lam.is_finite() && lam != 0.0 {
                        let s = 1.0 / lam.abs();
                        if s < 0.05 * range {
                            let edge = if lam < 0.0 { lo } else { hi };
                            out.push((edge, s));
                        }
                    }
                }
            }
            Self::SumExp(p) if p.obs_idx == obs_idx => {
                if let Some((lo, hi)) = dom_range {
                    let range = hi - lo;
                    for (_, lam_ref) in &p.terms {
                        let lam = lam_ref.eval_at(cond_x, params);
                        if lam.is_finite() && lam != 0.0 {
                            let s = 1.0 / lam.abs();
                            if s < 0.05 * range {
                                let edge = if lam < 0.0 { lo } else { hi };
                                out.push((edge, s));
                            }
                        }
                    }
                }
            }
            Self::PowerLaw(p) if p.obs_idx == obs_idx => {
                if let Some((lo, hi)) = dom_range {
                    let alpha = p.alpha.eval_at(cond_x, params);
                    let range = hi - lo;
                    if alpha.is_finite() && alpha.abs() > 1.0 {
                        let edge = if alpha < 0.0 { lo } else { hi };
                        let s = edge.abs().max(1e-3 * range) / alpha.abs();
                        if s > 0.0 && s < 0.05 * range {
                            out.push((edge, s));
                        }
                    }
                }
            }
            Self::Lognormal(p) if p.obs_idx == obs_idx => {
                let m0 = p.m0.eval_at(cond_x, params);
                let k = p.k.eval_at(cond_x, params);
                let (mu, sig) = if p.use_standard_parametrization {
                    (m0, k)
                } else if m0 > 0.0 && k > 0.0 {
                    (m0.ln(), k.ln().abs())
                } else {
                    (f64::NAN, f64::NAN)
                };
                if mu.is_finite() && sig.is_finite() && sig > 0.0 {
                    let mode = (mu - sig * sig).exp();
                    let scale = (mode * sig).max(1e-9);
                    if mode.is_finite() && scale.is_finite() {
                        out.push((mode, scale));
                    }
                }
            }
            Self::Novosibirsk(p) if p.obs_idx == obs_idx => {
                let pk = p.peak.eval_at(cond_x, params);
                let w = p.width.eval_at(cond_x, params).abs();
                if pk.is_finite() && w.is_finite() && w > 0.0 {
                    out.push((pk, w));
                }
            }
            Self::Johnson(p) if p.obs_idx == obs_idx => {
                let mu = p.mu.eval_at(cond_x, params);
                let lam = p.lambda.eval_at(cond_x, params).abs();
                let gam = p.gamma.eval_at(cond_x, params);
                let del = p.delta.eval_at(cond_x, params).abs();
                if mu.is_finite() && lam.is_finite() && lam > 0.0 && gam.is_finite() && del > 0.0 {
                    let med = mu + lam * (-gam / del).sinh();
                    let scale = (lam / del).max(1e-9);
                    if med.is_finite() && scale.is_finite() {
                        out.push((med, scale));
                    }
                }
            }
            Self::ExpPdf(p) if p.obs_idx == obs_idx => {
                if let Some((lo, hi)) = dom_range {
                    let lam = p.a1.eval_at(cond_x, params);
                    let range = hi - lo;
                    if lam.is_finite() && lam != 0.0 {
                        let s = 1.0 / lam.abs();
                        if s < 0.05 * range {
                            let edge = if lam < 0.0 { lo } else { hi };
                            out.push((edge, s));
                        }
                    }
                }
            }
            Self::PowerLawPdf(p) if p.obs_idx == obs_idx => {
                if let Some((lo, hi)) = dom_range {
                    let alpha = p.exponent.eval_at(cond_x, params);
                    let x0 = p.offset.eval_at(cond_x, params);
                    let range = hi - lo;
                    if alpha.is_finite() && x0.is_finite() && alpha.abs() > 1.0 {
                        let edge = if alpha < 0.0 { lo } else { hi };
                        let s = (edge - x0).abs().max(1e-3 * range) / alpha.abs();
                        if s > 0.0 && s < 0.05 * range {
                            out.push((edge, s));
                        }
                    }
                }
            }
            Self::VerticalInterp(p) if p.obs_idx == obs_idx => {
                p.nominal
                    .collect_features_at(obs_idx, cond_x, domain, params, out);
                for (_, up, dn) in &p.morphs {
                    up.collect_features_at(obs_idx, cond_x, domain, params, out);
                    dn.collect_features_at(obs_idx, cond_x, domain, params, out);
                }
            }
            Self::Hist(p) => {
                out.extend(p.features_at(obs_idx));
            }
            Self::ParametricHist(p) => {
                out.extend(p.features_at(obs_idx, cond_x, params));
            }
            Self::FftConv(p) => {
                out.extend(p.features_at(obs_idx, cond_x, domain, params));
            }
            Self::FastVerticalInterpHist2D(p) => {
                out.extend(p.features_at(obs_idx, cond_x, params));
            }
            Self::ModZ(p) if p.obs_idx == obs_idx => {
                if let Some((lo, hi)) = dom_range {
                    out.extend(p.features_on(cond_x, lo, hi, params));
                } else {
                    let m = p.m.eval_at(cond_x, params);
                    let w = p.w.eval_at(cond_x, params).abs();
                    if m.is_finite() && w.is_finite() && w > 0.0 {
                        out.push((m, w));
                    }
                }
            }
            Self::SumTwoExp(p) if p.obs_idx == obs_idx => {
                if let Some((lo, hi)) = dom_range {
                    let range = hi - lo;
                    for lam_ref in [&p.a1, &p.a2] {
                        let lam = lam_ref.eval_at(cond_x, params);
                        if lam.is_finite() && lam != 0.0 {
                            let s = 1.0 / lam.abs();
                            if s < 0.05 * range {
                                let edge = if lam < 0.0 { lo } else { hi };
                                out.push((edge, s));
                            }
                        }
                    }
                }
            }
            Self::Generic(p) => {
                let (feats, _) = p.features_and_breakpoints_at(obs_idx, cond_x, domain, params);
                out.extend(feats);
            }
            Self::ParametricShapeBin(p) => {
                if p.pdf.observables().contains(&obs_idx) {
                    p.pdf
                        .collect_features_at(obs_idx, cond_x, domain, params, out);
                }
            }
            Self::Add(p) => {
                for child in &p.pdfs {
                    child.collect_features_at(obs_idx, cond_x, domain, params, out);
                }
            }
            Self::Prod(p) => {
                for f in &p.factors {
                    if f.pdf.observables().contains(&obs_idx) {
                        f.pdf
                            .collect_features_at(obs_idx, cond_x, domain, params, out);
                    }
                }
            }
            _ => {}
        }
    }

    /// Recursively extract exact interior panel breakpoints (junctions, endpoints, histogram bin
    /// edges, piecewise formula thresholds) along observable index `obs_idx`.
    pub(crate) fn breakpoints_at(
        &self,
        obs_idx: usize,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
    ) -> Vec<f64> {
        let mut out = Vec::new();
        self.collect_breakpoints_at(obs_idx, cond_x, domain, params, &mut out);
        out.retain(|v| v.is_finite());
        out.sort_by(f64::total_cmp);
        out.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * (1.0 + b.abs()));
        out
    }

    fn collect_breakpoints_at(
        &self,
        obs_idx: usize,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        out: &mut Vec<f64>,
    ) {
        match self {
            Self::CrystalBall(p) if p.obs_idx == obs_idx => {
                let mu = p.mean.eval_at(cond_x, params);
                let s = p.sigma.eval_at(cond_x, params).abs();
                let a = p.alpha.eval_at(cond_x, params);
                out.push(mu - a * s);
                out.push(mu);
            }
            Self::DoubleCrystalBall(p) if p.obs_idx == obs_idx => {
                let mu = p.mean.eval_at(cond_x, params);
                let s = p.sigma.eval_at(cond_x, params).abs();
                let al = p.alpha_l.eval_at(cond_x, params).abs();
                let ar = p.alpha_r.eval_at(cond_x, params).abs();
                out.push(mu - al * s);
                out.push(mu);
                out.push(mu + ar * s);
            }
            Self::Argus(p) if p.obs_idx == obs_idx => {
                let m0 = p.m0.eval_at(cond_x, params);
                out.push(0.0);
                out.push(m0);
            }
            Self::BifurGauss(p) if p.obs_idx == obs_idx => {
                out.push(p.mean.eval_at(cond_x, params));
            }
            Self::Gamma(p) if p.obs_idx == obs_idx => {
                out.push(p.mu.eval_at(cond_x, params));
            }
            Self::Johnson(p) if p.obs_idx == obs_idx => {
                if p.mass_threshold.is_finite() {
                    out.push(p.mass_threshold);
                }
            }
            Self::Novosibirsk(p) if p.obs_idx == obs_idx => {
                let pk = p.peak.eval_at(cond_x, params);
                let w = p.width.eval_at(cond_x, params);
                let t = p.tail.eval_at(cond_x, params);
                if pk.is_finite() && w.is_finite() && w > 0.0 && t.is_finite() && t.abs() > 1e-12 {
                    out.push(pk + w / t);
                }
            }
            Self::VerticalInterp(p) if p.obs_idx == obs_idx => {
                p.nominal
                    .collect_breakpoints_at(obs_idx, cond_x, domain, params, out);
                for (_, up, dn) in &p.morphs {
                    up.collect_breakpoints_at(obs_idx, cond_x, domain, params, out);
                    dn.collect_breakpoints_at(obs_idx, cond_x, domain, params, out);
                }
            }
            Self::Poisson(p) if p.obs_idx == obs_idx && !p.no_rounding => {
                if let Some(&(lo, hi)) = domain.get(obs_idx) {
                    if lo.is_finite() && hi.is_finite() && hi > lo {
                        let k0 = lo.max(0.0).ceil() as i64;
                        let k1 = hi.floor() as i64;
                        if k1 >= k0 && (k1 - k0) <= 256 {
                            for k in k0..=k1 {
                                out.push(k as f64);
                            }
                        }
                    }
                }
            }
            Self::Hist(p) => {
                out.extend(p.breakpoints_at(obs_idx));
            }
            Self::ParametricHist(p) => {
                out.extend(p.breakpoints_at(obs_idx));
            }
            Self::FastVerticalInterpHist2D(p) => {
                out.extend(p.breakpoints_at(obs_idx));
            }
            Self::ParametricShapeBin(p) => {
                if p.pdf.observables().contains(&obs_idx) {
                    out.extend_from_slice(&p.bin_edges);
                }
            }
            Self::Generic(p) => {
                let (_, bps) = p.features_and_breakpoints_at(obs_idx, cond_x, domain, params);
                out.extend(bps);
            }
            Self::Add(p) => {
                for child in &p.pdfs {
                    child.collect_breakpoints_at(obs_idx, cond_x, domain, params, out);
                }
            }
            Self::Prod(p) => {
                for f in &p.factors {
                    if f.pdf.observables().contains(&obs_idx) {
                        f.pdf
                            .collect_breakpoints_at(obs_idx, cond_x, domain, params, out);
                    }
                }
            }
            _ => {}
        }
    }

    /// Expected total event yield $\sum_k \nu_k$ and gradient if this is an extended [`AddPdf`],
    /// otherwise `None`.
    pub fn expected_events_and_grad(&self, params: &[f64], grad_out: &mut [f64]) -> Option<f64> {
        match self {
            Self::Add(p) => p.expected_events_and_grad(params, grad_out),
            _ => None,
        }
    }

    /// Sorted, deduplicated list of all global parameter indices referenced by this PDF tree.
    ///
    /// Critical for `RooMultiPdf` inactive-parameter freezing and degree-of-freedom counting.
    pub fn active_params(&self) -> Vec<usize> {
        let mut out = Vec::new();
        self.collect_params(&mut out);
        sorted_unique(out)
    }

    /// Number of free shape parameters referenced by this PDF.
    ///
    /// If `is_fixed` is `Some(flags)`, excludes any parameter index `i` with `flags.get(i) == Some(&true)`.
    pub fn n_free_shape_params(&self, is_fixed: Option<&[bool]>) -> usize {
        let active = self.active_params();
        match is_fixed {
            None => active.len(),
            Some(flags) => active
                .into_iter()
                .filter(|&i| !flags.get(i).copied().unwrap_or(false))
                .count(),
        }
    }

    /// Sorted, deduplicated list of all observable indices referenced by this PDF tree.
    pub fn observables(&self) -> Vec<usize> {
        let mut out = Vec::new();
        self.collect_obs(&mut out);
        sorted_unique(out)
    }

    /// Whether this PDF's normalization integral $Z(\theta)$ is independent of per-event
    /// coordinates `x` and satisfies `eval_norm(x) == eval_unnorm(x) / integral(domain)`.
    pub fn has_constant_norm(&self, domain_len: usize) -> bool {
        match_analytic_leaf!(self, p => !p.params_use_obs(), {
            Pdf::ParametricHist(p) => !p.params_use_obs(),
            Pdf::ModZ(p) => p.has_constant_norm(),
            Pdf::Hist(_) | Pdf::Uniform(_) => true,
            Pdf::Add(_) | Pdf::ParametricShapeBin(_) | Pdf::FftConv(_) | Pdf::SumTwoExp(_) => false,
            Pdf::Generic(p) => p.bindings.iter().all(|b| match b {
                GenericArg::Obs(oi) => *oi < domain_len,
                GenericArg::Param(r) => !r.uses_obs(),
            }),
            Pdf::Prod(p) => p
                .factors
                .iter()
                .all(|f| f.conditional_obs.is_none() && f.pdf.has_constant_norm(domain_len)),
            Pdf::FastVerticalInterpHist2D(p) => !p.conditional && !p.morph_params.params_use_obs(),
            Pdf::VerticalInterp(p) => {
                p.nominal.has_constant_norm(domain_len)
                    && p.morphs.iter().all(|(th, up, dn)| {
                        !th.uses_obs()
                            && up.has_constant_norm(domain_len)
                            && dn.has_constant_norm(domain_len)
                    })
            }
        })
    }

    /// Whether `self.integral_and_grad_at(cond_x, domain, params, ..)` for a domain of length
    /// `domain_len` can depend on per-event conditioning coordinates in `cond_x`
    /// (zero heap allocations).
    pub(crate) fn integral_uses_cond_obs(&self, domain_len: usize) -> bool {
        match_analytic_leaf!(self, p => p.params_use_obs(), {
            Pdf::ParametricHist(p) => p.params_use_obs(),
            Pdf::ModZ(p) => p.params_use_obs(),
            Pdf::SumTwoExp(p) => p.params_use_obs(),
            Pdf::Hist(_) | Pdf::Uniform(_) => false,
            Pdf::Generic(p) => p.bindings.iter().any(|b| match b {
                GenericArg::Obs(oi) => *oi >= domain_len,
                GenericArg::Param(r) => r.uses_obs(),
            }),
            Pdf::Add(p) => {
                p.coeffs.params_use_obs()
                    || p.pdfs.iter().any(|c| c.integral_uses_cond_obs(domain_len))
            }
            Pdf::Prod(p) => p.factors.iter().any(|f| {
                f.conditional_obs.is_some() || f.pdf.integral_uses_cond_obs(domain_len)
            }),
            Pdf::ParametricShapeBin(p) => p.pdf.integral_uses_cond_obs(domain_len),
            Pdf::FftConv(p) => {
                p.physics.has_obs_other_than(p.obs_idx)
                    || p.resolution.has_obs_other_than(p.obs_idx)
                    || p.physics.integral_uses_cond_obs(domain_len)
                    || p.resolution.integral_uses_cond_obs(domain_len)
            }
            Pdf::FastVerticalInterpHist2D(p) => p.conditional || p.morph_params.params_use_obs(),
            Pdf::VerticalInterp(p) => {
                p.nominal.integral_uses_cond_obs(domain_len)
                    || p.morphs.iter().any(|(th, up, dn)| {
                        th.uses_obs()
                            || up.integral_uses_cond_obs(domain_len)
                            || dn.integral_uses_cond_obs(domain_len)
                    })
            }
        })
    }

    /// Whether this PDF tree references any observable index other than `target_obs`
    /// (zero heap allocations).
    pub(crate) fn has_obs_other_than(&self, target_obs: usize) -> bool {
        self.any_input(&mut |input| match input {
            PdfInput::Obs(o) => o != target_obs,
            PdfInput::ConditionalObs(_) => false,
            PdfInput::Param(r) => r.has_obs_other_than(target_obs),
        })
    }

    /// Collect all free conditioning observable indices that `self.integral_and_grad_at(cond_x, domain, ..)`
    /// can read from `cond_x` (excluding bound integrated observables).
    pub(crate) fn collect_cond_obs(&self, domain_len: usize, out: &mut Vec<usize>) {
        match_analytic_leaf!(self, p => p.collect_param_obs(out), {
            Pdf::ParametricHist(p) => p.collect_param_obs(out),
            Pdf::ModZ(p) => p.collect_param_obs(out),
            Pdf::SumTwoExp(p) => p.collect_param_obs(out),
            Pdf::Hist(_) | Pdf::Uniform(_) => {}
            Pdf::Generic(p) => {
                for b in &p.bindings {
                    match b {
                        GenericArg::Obs(oi) if *oi >= domain_len => out.push(*oi),
                        GenericArg::Obs(_) => {}
                        GenericArg::Param(r) => r.collect_obs(out),
                    }
                }
            }
            Pdf::Add(p) => {
                p.coeffs.collect_param_obs(out);
                for child in &p.pdfs {
                    child.collect_cond_obs(domain_len, out);
                }
            }
            Pdf::Prod(p) => {
                for f in &p.factors {
                    f.pdf.collect_cond_obs(domain_len, out);
                    if let (Some(cobs), Pdf::Generic(g)) = (&f.conditional_obs, &f.pdf) {
                        out.extend(g.bindings.iter().filter_map(|b| match b {
                            GenericArg::Obs(oi) if !cobs.contains(oi) => Some(*oi),
                            _ => None,
                        }));
                    }
                }
            }
            Pdf::ParametricShapeBin(p) => p.pdf.collect_cond_obs(domain_len, out),
            Pdf::FftConv(p) => out.extend(p.conditioning_obs_indices()),
            Pdf::FastVerticalInterpHist2D(p) => {
                if p.conditional {
                    out.push(p.obs_x);
                }
                p.morph_params.collect_param_obs(out);
            }
            Pdf::VerticalInterp(p) => {
                p.nominal.collect_cond_obs(domain_len, out);
                for (th, up, dn) in &p.morphs {
                    th.collect_obs(out);
                    up.collect_cond_obs(domain_len, out);
                    dn.collect_cond_obs(domain_len, out);
                }
            }
        })
    }

    /// Whether this PDF is a pure analytic leaf whose `eval_norm_and_grad` delegates directly
    /// to `eval_leaf_norm_and_grad` and whose `integral_and_grad_at` evaluates all `ParamRef`s
    /// at fixed `cond_x`.
    fn is_pure_analytic_leaf(&self) -> bool {
        match_analytic_leaf!(self, _ => true, { _ => false })
    }

    /// Visit the observables and parameter expressions of the whole tree until `stop` returns
    /// `true`; returns whether it did (zero heap allocations).
    fn any_input<'a>(&'a self, stop: &mut impl FnMut(PdfInput<'a>) -> bool) -> bool {
        match_analytic_leaf!(self, p => leaf_any_input(p.obs_idx, p, stop), {
            Pdf::ParametricHist(p) => leaf_any_input(p.obs_idx, p, stop),
            Pdf::ModZ(p) => leaf_any_input(p.obs_idx, p, stop),
            Pdf::SumTwoExp(p) => leaf_any_input(p.obs_idx, p, stop),
            Pdf::Hist(p) => stop(PdfInput::Obs(p.obs_idx)),
            Pdf::Uniform(p) => p.obs_indices.iter().any(|&o| stop(PdfInput::Obs(o))),
            Pdf::Generic(p) => p.bindings.iter().any(|b| match b {
                GenericArg::Obs(o) => stop(PdfInput::Obs(*o)),
                GenericArg::Param(r) => stop(PdfInput::Param(r)),
            }),
            Pdf::Add(p) => {
                p.pdfs.iter().any(|child| child.any_input(stop))
                    || p.coeffs.any_param(&mut |r| stop(PdfInput::Param(r)))
            }
            Pdf::Prod(p) => p.factors.iter().any(|f| {
                let mut cond_obs = f.conditional_obs.iter().flatten();
                f.pdf.any_input(stop) || cond_obs.any(|&o| stop(PdfInput::ConditionalObs(o)))
            }),
            Pdf::ParametricShapeBin(p) => p.pdf.any_input(stop),
            Pdf::FftConv(p) => {
                stop(PdfInput::Obs(p.obs_idx))
                    || p.physics.any_input(stop)
                    || p.resolution.any_input(stop)
            }
            Pdf::FastVerticalInterpHist2D(p) => {
                stop(PdfInput::Obs(p.obs_x))
                    || stop(PdfInput::Obs(p.obs_y))
                    || p.morph_params.any_param(&mut |r| stop(PdfInput::Param(r)))
            }
            Pdf::VerticalInterp(p) => {
                stop(PdfInput::Obs(p.obs_idx))
                    || p.nominal.any_input(stop)
                    || p.morphs.iter().any(|(th, up, dn)| {
                        stop(PdfInput::Param(th)) || up.any_input(stop) || dn.any_input(stop)
                    })
            }
        })
    }

    /// Push all global parameter indices referenced by this PDF tree.
    pub(crate) fn collect_params(&self, out: &mut Vec<usize>) {
        self.any_input(&mut |input| {
            if let PdfInput::Param(r) = input {
                r.collect_params(out);
            }
            false
        });
    }

    /// Push all observable indices referenced by this PDF tree.
    pub(crate) fn collect_obs(&self, out: &mut Vec<usize>) {
        self.any_input(&mut |input| {
            match input {
                PdfInput::Obs(o) | PdfInput::ConditionalObs(o) => out.push(o),
                PdfInput::Param(r) => r.collect_obs(out),
            }
            false
        });
    }
}

/// Validate batch event columns and optional weights, returning the event count.
pub(crate) fn validate_batch_columns(
    columns: &[&[f64]],
    weights: Option<&[f64]>,
) -> Result<usize, String> {
    if columns.is_empty() {
        return Err("eval_log_norm_batch requires at least one observable column".into());
    }
    let n = columns[0].len();
    for (c, col) in columns.iter().enumerate().skip(1) {
        if col.len() != n {
            return Err(format!(
                "observable column {c} length ({}) does not match column 0 length ({n})",
                col.len()
            ));
        }
    }
    if let Some(w) = weights {
        if w.len() != n {
            return Err(format!(
                "weights length ({}) does not match event count ({n})",
                w.len()
            ));
        }
    }
    Ok(n)
}

/// Adaptive piecewise-constant majorant rejection sampler for arbitrary 1D non-negative densities.
///
/// Builds an adaptively refined piecewise-constant envelope using interior `hints` and local
/// variation checks, and dynamically tightens/restarts if an unexpected spike ever exceeds the
/// envelope (guaranteeing exact unbiased sampling).
pub(crate) fn sample_1d_rejection<F: FnMut(f64) -> f64>(
    lo: f64,
    hi: f64,
    hints: &[f64],
    n: usize,
    rng: &mut Rng,
    mut f: F,
) -> Result<Vec<f64>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    // 1. Seed grid with 64 uniform intervals + interior hints.
    let n_base = 64usize;
    let mut pts = Vec::with_capacity(n_base + 1 + hints.len());
    for i in 0..=n_base {
        pts.push(lo + (hi - lo) * (i as f64 / n_base as f64));
    }
    for &h in hints {
        if h.is_finite() && h > lo && h < hi {
            pts.push(h);
        }
    }
    pts.sort_by(f64::total_cmp);
    pts.dedup_by(|a, b| (*a - *b).abs() <= 1e-13 * (1.0 + b.abs()));

    // 2. Evaluate 5 probe points per interval and adaptively bisect steep intervals up to 256 bins.
    #[derive(Clone, Copy)]
    struct Bin {
        a: f64,
        b: f64,
        f_min: f64,
        f_max: f64,
        majorant: f64,
    }

    let eval_bin = |a: f64, b: f64, f: &mut F| -> Result<Bin, String> {
        let mut f_min = f64::INFINITY;
        let mut f_max = 0.0_f64;
        for k in 0..=4 {
            let x = a + (b - a) * (0.25 * k as f64);
            let v = f(x);
            if !v.is_finite() {
                return Err(format!("non-finite PDF value {v} at x={x} during sampling"));
            }
            if v < -1e-9 {
                return Err(format!("negative PDF value {v} at x={x} during sampling"));
            }
            let vp = v.max(0.0);
            f_min = f_min.min(vp);
            f_max = f_max.max(vp);
        }
        Ok(Bin {
            a,
            b,
            f_min,
            f_max,
            majorant: f_max,
        })
    };

    let mut bins: Vec<Bin> = Vec::with_capacity(256);
    for w in pts.windows(2) {
        if w[1] > w[0] {
            bins.push(eval_bin(w[0], w[1], &mut f)?);
        }
    }

    let mut global_max = bins.iter().map(|b| b.f_max).fold(0.0_f64, f64::max);
    if global_max <= 0.0 {
        return Err(format!("PDF appears identically zero on [{lo}, {hi}]"));
    }

    // Refine high-contrast bins (sharp peaks) up to 256 total bins.
    for _ in 0..4 {
        if bins.len() >= 256 {
            break;
        }
        let mut next = Vec::with_capacity(bins.len() * 2);
        let mut refined_any = false;
        for bin in &bins {
            let steep = bin.f_max > 2.5 * bin.f_min.max(1e-300)
                && bin.f_max > 1e-6 * global_max
                && next.len() + 2 <= 256;
            if steep {
                let mid = 0.5 * (bin.a + bin.b);
                let b1 = eval_bin(bin.a, mid, &mut f)?;
                let b2 = eval_bin(mid, bin.b, &mut f)?;
                global_max = global_max.max(b1.f_max).max(b2.f_max);
                next.push(b1);
                next.push(b2);
                refined_any = true;
            } else {
                next.push(*bin);
            }
        }
        bins = next;
        if !refined_any {
            break;
        }
    }

    for b in &mut bins {
        b.majorant = 1.15 * b.f_max + 1e-12 * global_max;
    }

    // 3. Rejection loop with exact envelope-bump restart safeguard.
    let mut cum = vec![0.0_f64; bins.len()];
    let mut out = Vec::with_capacity(n);
    let max_restarts = 12usize;
    let max_trials = n.saturating_mul(500).max(50_000);

    for _restart in 0..max_restarts {
        let mut total_area = 0.0_f64;
        for (j, b) in bins.iter().enumerate() {
            total_area += b.majorant * (b.b - b.a);
            cum[j] = total_area;
        }
        if total_area <= 0.0 {
            return Err("sampling envelope has zero total area".into());
        }

        out.clear();
        let mut bumped = false;
        for _ in 0..max_trials {
            if out.len() == n {
                return Ok(out);
            }
            let target = rng.uniform() * total_area;
            let j = cum.partition_point(|&c| c < target).min(bins.len() - 1);
            let b = &mut bins[j];
            let x = b.a + rng.uniform() * (b.b - b.a);
            let fx = f(x);
            if !fx.is_finite() {
                return Err(format!(
                    "non-finite PDF value {fx} at x={x} during sampling"
                ));
            }
            if fx < -1e-9 * global_max.max(1.0) {
                return Err(format!("negative PDF value {fx} at x={x} during sampling"));
            }
            let fpos = fx.max(0.0);
            if fpos > b.majorant {
                // Envelope underestimated an unhinted spike: bump and restart for exactness.
                b.majorant = 1.5 * fpos;
                global_max = global_max.max(fpos);
                bumped = true;
                break;
            }
            if rng.uniform() * b.majorant <= fpos {
                out.push(x);
            }
        }
        if !bumped {
            return Err(format!(
                "rejection sampling exceeded {max_trials} trials (collected {}/{n} samples)",
                out.len()
            ));
        }
    }
    Err("rejection sampling exceeded envelope restart limit".into())
}

// Compile-time thread-safety guarantee for Stage 3B parallel consumers.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync + Clone + std::fmt::Debug>() {}
    fn assert_send_sync_ref<T: Send + Sync>() {}
    assert_send_sync::<ParamRef>();
    assert_send_sync::<Pdf>();
    assert_send_sync_ref::<PreparedPdf<'_>>();
};
