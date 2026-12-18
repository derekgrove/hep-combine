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
//! - [`combinators`]: [`AddPdf`], [`ProdPdf`], [`GenericPdf`], [`HistPdf`], and
//!   [`ParametricShapeBinPdf`].
//! - [`ParamRef`] and [`Pdf`]: composable, `Clone + Debug + Send + Sync` AST with zero-allocation
//!   inner-loop gradient evaluation, fast batch log-likelihood evaluation ([`Pdf::eval_log_norm_batch`]),
//!   exact per-bin integration ([`Pdf::bin_integrals_and_grad`]), and deterministic sampling
//!   ([`Pdf::sample`]).

pub mod analytic;
pub mod combinators;
pub mod fft_conv;
pub mod special;

pub use analytic::{
    Argus, Bernstein, BifurGauss, BreitWigner, Chebychev, CrystalBall, Dijet, DoubleCrystalBall,
    ExpPdf, Exponential, FastVerticalInterpHist2DPdf, Gamma, Gaussian, Johnson, Landau, Laurent,
    Lognormal, ModZPdf, Novosibirsk, Poisson, PowerLaw, PowerLawPdf, SumExp, SumTwoExpPdf, Uniform,
    Voigtian,
};
pub use combinators::{
    AddMode, AddPdf, GenericArg, GenericPdf, HistInterpolation, HistPdf, ParametricHistPdf,
    ParametricShapeBinPdf, ProdFactor, ProdPdf, VerticalInterpPdf,
};
pub use fft_conv::{
    fft_radix2, ifft_radix2, normalize_fft_bins, BufferStrategy, Complex, FftConvPdf,
    DEFAULT_BUFFER_FRACTION, DEFAULT_FFT_BINS, MAX_BUFFER_FRACTION, MAX_FFT_BINS, MIN_FFT_BINS,
};

use std::sync::Arc;

use crate::fit::Rng;
use crate::formula::{Expr, ExprScratch};
use crate::morph::{
    horizontal_morph_grid, moment_morph_1d_combine, Extrapolation, MomentMorphMode, Spline1D,
    Spline1DKind,
};

use analytic::domain_1d;
use combinators::ProdFactorGroup;
use fft_conv::CachedFftEntry;
use special::exp_integral_and_deriv;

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
    #[inline]
    fn smooth_step_and_theta_deriv(theta: f64, smooth_region: f64) -> (f64, f64) {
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
            // d/dtheta [theta * h(theta / s)] = h(u) + u * h'(u).
            (h, h + u * dh)
        }
    }

    pub fn eval_at(&self, x: &[f64], params: &[f64]) -> f64 {
        let mut v = self.nominal;
        for (theta_ref, diff, sum) in &self.morphs {
            let th = theta_ref.eval_at(x, params);
            let (h, _) = Self::smooth_step_and_theta_deriv(th, self.smooth_region);
            v += 0.5 * th * (diff + h * sum);
        }
        v.max(self.floor) * self.scale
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
        let mut v = self.nominal;
        for (theta_ref, diff, sum) in &self.morphs {
            let th = theta_ref.eval_at(x, params);
            let (h, _) = Self::smooth_step_and_theta_deriv(th, self.smooth_region);
            v += 0.5 * th * (diff + h * sum);
        }
        if !v.is_finite() || v <= self.floor {
            return;
        }
        let adj = adjoint * self.scale;
        for (theta_ref, diff, sum) in &self.morphs {
            let th = theta_ref.eval_at(x, params);
            let (_, d_th_h) = Self::smooth_step_and_theta_deriv(th, self.smooth_region);
            let dv_dth = 0.5 * (diff + d_th_h * sum);
            if dv_dth != 0.0 && dv_dth.is_finite() {
                theta_ref.accum_grad_at_with_scratch(x, params, adj * dv_dth, grad_out, scratch);
            }
        }
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        for (theta_ref, _, _) in &self.morphs {
            theta_ref.collect_params(out);
        }
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        for (theta_ref, _, _) in &self.morphs {
            theta_ref.collect_obs(out);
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
        let scale_bin = |b: usize| self.bin_scales.get(b).copied().unwrap_or(1.0);

        let (nom_cnt, dnom_cnt_dh) = self.morph_horizontal_single(&self.templates, hval)?;
        let nom_d: Vec<f64> = (0..nb)
            .map(|b| nom_cnt.get(b).copied().unwrap_or(0.0) * scale_bin(b))
            .collect();
        let dnom_dh: Vec<f64> = (0..nb)
            .map(|b| dnom_cnt_dh.get(b).copied().unwrap_or(0.0) * scale_bin(b))
            .collect();

        let n_vm = thetas.len().min(
            self.vmorph_templates
                .first()
                .map_or(0, Vec::len),
        );
        if n_vm == 0 || self.vmorph_templates.len() != n_hp {
            return Ok((nom_d, dnom_dh, Vec::new()));
        }

        // Horizontally morph each vertical morph's down and up templates first.
        let mut dn_d: Vec<Vec<f64>> = Vec::with_capacity(n_vm);
        let mut ddn_dh: Vec<Vec<f64>> = Vec::with_capacity(n_vm);
        let mut up_d: Vec<Vec<f64>> = Vec::with_capacity(n_vm);
        let mut dup_dh: Vec<Vec<f64>> = Vec::with_capacity(n_vm);
        for k in 0..n_vm {
            let dn_tpls: Vec<Vec<f64>> = (0..n_hp)
                .map(|hp| {
                    self.vmorph_templates[hp]
                        .get(k)
                        .map_or_else(|| self.templates[hp].clone(), |(d, _)| d.clone())
                })
                .collect();
            let up_tpls: Vec<Vec<f64>> = (0..n_hp)
                .map(|hp| {
                    self.vmorph_templates[hp]
                        .get(k)
                        .map_or_else(|| self.templates[hp].clone(), |(_, u)| u.clone())
                })
                .collect();
            let (dc, ddc) = self.morph_horizontal_single(&dn_tpls, hval)?;
            let (uc, duc) = self.morph_horizontal_single(&up_tpls, hval)?;
            dn_d.push(
                (0..nb)
                    .map(|b| dc.get(b).copied().unwrap_or(0.0) * scale_bin(b))
                    .collect(),
            );
            ddn_dh.push(
                (0..nb)
                    .map(|b| ddc.get(b).copied().unwrap_or(0.0) * scale_bin(b))
                    .collect(),
            );
            up_d.push(
                (0..nb)
                    .map(|b| uc.get(b).copied().unwrap_or(0.0) * scale_bin(b))
                    .collect(),
            );
            dup_dh.push(
                (0..nb)
                    .map(|b| duc.get(b).copied().unwrap_or(0.0) * scale_bin(b))
                    .collect(),
            );
        }

        let smooth_pairs: Vec<(f64, f64)> = thetas[..n_vm]
            .iter()
            .map(|&th| VerticalMorphBin::smooth_step_and_theta_deriv(th, self.vsmooth_par))
            .collect();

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
            let mut draw_dh = if want_grad {
                vec![0.0_f64; nb]
            } else {
                Vec::new()
            };
            let mut draw_dth = if want_grad {
                vec![vec![0.0_f64; nb]; n_vm]
            } else {
                Vec::new()
            };
            let mut raw_sum = 0.0_f64;
            let mut draw_sum_dh = 0.0_f64;
            let mut draw_sum_dth = if want_grad {
                vec![0.0_f64; n_vm]
            } else {
                Vec::new()
            };

            for b in 0..nb {
                let n0 = nom_d[b];
                if n0 <= 0.0 {
                    continue;
                }
                let dn0 = dnom_dh[b];
                let mut log_v = n0.ln();
                let mut dlog_dh = if want_grad { dn0 / n0 } else { 0.0 };
                for (k, (&th, &(h, d_th_h))) in
                    thetas[..n_vm].iter().zip(&smooth_pairs).enumerate()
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

            let scale = if raw_sum > 0.0 { nom_sum / raw_sum } else { 1.0 };
            let mut out = vec![0.0_f64; nb];
            let mut dout_dh = if want_grad {
                vec![0.0_f64; nb]
            } else {
                Vec::new()
            };
            let mut dout_dth = if want_grad {
                vec![vec![0.0_f64; nb]; n_vm]
            } else {
                Vec::new()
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
            Ok((out, dout_dh, dout_dth))
        } else {
            // QuadLinear vertical morphing in density units.
            let mut out = vec![0.0_f64; nb];
            let mut dout_dh = if want_grad {
                vec![0.0_f64; nb]
            } else {
                Vec::new()
            };
            let mut dout_dth = if want_grad {
                vec![vec![0.0_f64; nb]; n_vm]
            } else {
                Vec::new()
            };
            for b in 0..nb {
                let n0 = nom_d[b];
                let mut v = n0;
                let mut dv_dh = if want_grad { dnom_dh[b] } else { 0.0 };
                for (k, (&th, &(h, d_th_h))) in
                    thetas[..n_vm].iter().zip(&smooth_pairs).enumerate()
                {
                    let d0 = dn_d[k][b];
                    let u0 = up_d[k][b];
                    let hi = u0 - n0;
                    let lo = d0 - n0;
                    v += 0.5 * th * ((hi - lo) + h * (hi + lo));
                    if want_grad {
                        let w_u = 0.5 * th * (1.0 + h);
                        let w_d = 0.5 * th * (h - 1.0);
                        dv_dh += w_u * (dup_dh[k][b] - dnom_dh[b])
                            + w_d * (ddn_dh[k][b] - dnom_dh[b]);
                        dout_dth[k][b] = 0.5 * ((hi - lo) + d_th_h * (hi + lo));
                    }
                }
                out[b] = v;
                if want_grad {
                    dout_dh[b] = dv_dh;
                }
            }
            Ok((out, dout_dh, dout_dth))
        }
    }

    /// Evaluate bin `bin_idx` value in scaled output units.
    pub fn eval_bin(&self, bin_idx: usize, x: &[f64], params: &[f64]) -> f64 {
        let hval = self.hmorph.eval_at(x, params);
        if !hval.is_finite() {
            return f64::NAN;
        }
        let thetas: Vec<f64> = self
            .vmorphs
            .iter()
            .map(|r| r.eval_at(x, params))
            .collect();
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
        let thetas: Vec<f64> = self
            .vmorphs
            .iter()
            .map(|r| r.eval_at(x, params))
            .collect();
        if thetas.iter().any(|v| !v.is_finite()) {
            return;
        }
        let Ok((dens, ddens_dh, ddens_dth)) =
            self.eval_densities_and_derivs(hval, &thetas, true)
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

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.hmorph.collect_params(out);
        for v in &self.vmorphs {
            v.collect_params(out);
        }
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        self.hmorph.collect_obs(out);
        for v in &self.vmorphs {
            v.collect_obs(out);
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

    /// Whether this parameter expression depends on any observable coordinate `x[...]`
    /// (zero heap allocations).
    pub fn uses_obs(&self) -> bool {
        match self {
            Self::Const(_) | Self::Param(_) | Self::Expr(_, _) => false,
            Self::Obs(_) => true,
            Self::MixedExpr(_, bindings) => bindings
                .iter()
                .any(|b| matches!(b, VarBinding::Obs(_))),
            Self::Spline1D(_, arg) => arg.uses_obs(),
            Self::CompositeExpr(_, children) => children.iter().any(Self::uses_obs),
            Self::VerticalMorph(vm) => vm.morphs.iter().any(|(r, _, _)| r.uses_obs()),
            Self::SumClamped { terms, .. } => terms.iter().any(Self::uses_obs),
            Self::QuadSum(terms) => terms.iter().any(|(r, _)| r.uses_obs()),
            Self::HorizontalMorph(tbl, _) => {
                tbl.hmorph.uses_obs() || tbl.vmorphs.iter().any(Self::uses_obs)
            }
            Self::PdfIntegralRatio {
                pdf,
                num_ranges,
                den_ranges,
            } => {
                let min_dom = num_ranges
                    .iter()
                    .chain(den_ranges.iter())
                    .map(Vec::len)
                    .min()
                    .unwrap_or(0);
                pdf.integral_uses_cond_obs(min_dom)
            }
        }
    }

    /// Whether this parameter expression depends on any observable index other than `target_obs`
    /// (zero heap allocations).
    pub(crate) fn has_obs_other_than(&self, target_obs: usize) -> bool {
        match self {
            Self::Const(_) | Self::Param(_) | Self::Expr(_, _) => false,
            Self::Obs(oi) => *oi != target_obs,
            Self::MixedExpr(_, bindings) => bindings
                .iter()
                .any(|b| matches!(b, VarBinding::Obs(oi) if *oi != target_obs)),
            Self::Spline1D(_, arg) => arg.has_obs_other_than(target_obs),
            Self::CompositeExpr(_, children) => {
                children.iter().any(|c| c.has_obs_other_than(target_obs))
            }
            Self::VerticalMorph(vm) => vm
                .morphs
                .iter()
                .any(|(r, _, _)| r.has_obs_other_than(target_obs)),
            Self::SumClamped { terms, .. } => {
                terms.iter().any(|t| t.has_obs_other_than(target_obs))
            }
            Self::QuadSum(terms) => terms.iter().any(|(r, _)| r.has_obs_other_than(target_obs)),
            Self::HorizontalMorph(tbl, _) => {
                tbl.hmorph.has_obs_other_than(target_obs)
                    || tbl.vmorphs.iter().any(|r| r.has_obs_other_than(target_obs))
            }
            Self::PdfIntegralRatio {
                pdf,
                num_ranges,
                den_ranges,
            } => {
                let min_dom = num_ranges
                    .iter()
                    .chain(den_ranges.iter())
                    .map(Vec::len)
                    .min()
                    .unwrap_or(0);
                pdf.integral_uses_cond_obs(min_dom)
            }
        }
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
            Self::Param(i) => (params.get(*i).copied().unwrap_or(f64::NAN), vec![(*i, 1.0)]),
            Self::Expr(expr, indices) => {
                let args: Vec<f64> = indices
                    .iter()
                    .map(|&i| params.get(i).copied().unwrap_or(f64::NAN))
                    .collect();
                let (val, g) = expr.eval_grad(&args);
                let sparse = indices.iter().copied().zip(g).collect();
                (val, sparse)
            }
            Self::Obs(_) => (f64::NAN, Vec::new()),
            Self::MixedExpr(expr, bindings) => {
                let args: Vec<f64> = bindings
                    .iter()
                    .map(|b| match b {
                        VarBinding::Param(i) => params.get(*i).copied().unwrap_or(f64::NAN),
                        VarBinding::Obs(_) => f64::NAN,
                    })
                    .collect();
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
                active.sort_unstable();
                active.dedup();
                let mut dense = vec![0.0_f64; params.len()];
                self.accum_grad_at(&[], params, 1.0, &mut dense);
                let sparse = active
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
            Self::Param(i) => params.get(*i).copied().unwrap_or(f64::NAN),
            Self::Obs(oi) => x.get(*oi).copied().unwrap_or(f64::NAN),
            Self::Expr(expr, indices) => {
                let n = indices.len();
                let mut stack_buf = [0.0_f64; 16];
                let mut heap_buf;
                let args: &mut [f64] = if n <= stack_buf.len() {
                    &mut stack_buf[..n]
                } else {
                    heap_buf = vec![0.0_f64; n];
                    &mut heap_buf
                };
                for (k, &idx) in indices.iter().enumerate() {
                    args[k] = params.get(idx).copied().unwrap_or(f64::NAN);
                }
                expr.eval_value(args)
            }
            Self::MixedExpr(expr, bindings) => {
                let n = bindings.len();
                let mut stack_buf = [0.0_f64; 16];
                let mut heap_buf;
                let args: &mut [f64] = if n <= stack_buf.len() {
                    &mut stack_buf[..n]
                } else {
                    heap_buf = vec![0.0_f64; n];
                    &mut heap_buf
                };
                for (k, b) in bindings.iter().enumerate() {
                    args[k] = match b {
                        VarBinding::Param(idx) => params.get(*idx).copied().unwrap_or(f64::NAN),
                        VarBinding::Obs(oi) => x.get(*oi).copied().unwrap_or(f64::NAN),
                    };
                }
                expr.eval_value(args)
            }
            Self::Spline1D(curve, arg) => {
                let xv = arg.eval_at(x, params);
                curve.eval(xv)
            }
            Self::CompositeExpr(expr, children) => {
                let n = children.len();
                let mut stack_buf = [0.0_f64; 16];
                let mut heap_buf;
                let args: &mut [f64] = if n <= stack_buf.len() {
                    &mut stack_buf[..n]
                } else {
                    heap_buf = vec![0.0_f64; n];
                    &mut heap_buf
                };
                for (k, c) in children.iter().enumerate() {
                    args[k] = c.eval_at(x, params);
                }
                expr.eval_value(args)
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
                if let Some(ratio) = pdf_integral_ratio_1d_composite(pdf, num_ranges, den_ranges, params, None) {
                    return ratio;
                }
                let mut num = 0.0_f64;
                for dom in num_ranges {
                    match pdf.integral_and_grad_at(x, dom, params, &mut []) {
                        Ok(v) if v.is_finite() => num += v,
                        _ => return f64::NAN,
                    }
                }
                let mut den = 0.0_f64;
                for dom in den_ranges {
                    match pdf.integral_and_grad_at(x, dom, params, &mut []) {
                        Ok(v) if v.is_finite() => den += v,
                        _ => return f64::NAN,
                    }
                }
                if den <= 0.0 || !den.is_finite() || !num.is_finite() {
                    f64::NAN
                } else {
                    num / den
                }
            }
        }
    }

    /// Accumulate `adjoint * d(param_ref)/d(params)` into `grad_out` (zero allocations for
    /// `Const`, `Param`, and `Obs`).
    #[inline]
    pub fn accum_grad_at(&self, x: &[f64], params: &[f64], adjoint: f64, grad_out: &mut [f64]) {
        if adjoint == 0.0 || grad_out.is_empty() {
            return;
        }
        match self {
            Self::Const(_) | Self::Obs(_) => {}
            Self::Param(i) => {
                if let Some(slot) = grad_out.get_mut(*i) {
                    *slot += adjoint;
                }
            }
            _ => {
                let mut scratch = ExprScratch::new();
                self.accum_grad_at_with_scratch(x, params, adjoint, grad_out, &mut scratch);
            }
        }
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
        if adjoint == 0.0 || grad_out.is_empty() {
            return;
        }
        match self {
            Self::Const(_) | Self::Obs(_) => {}
            Self::Param(i) => {
                if let Some(slot) = grad_out.get_mut(*i) {
                    *slot += adjoint;
                }
            }
            Self::Expr(expr, indices) => {
                let n = indices.len();
                let mut stack_args = [0.0_f64; 16];
                let mut heap_args;
                let args: &mut [f64] = if n <= stack_args.len() {
                    &mut stack_args[..n]
                } else {
                    heap_args = vec![0.0_f64; n];
                    &mut heap_args
                };
                for (k, &idx) in indices.iter().enumerate() {
                    args[k] = params.get(idx).copied().unwrap_or(f64::NAN);
                }
                let mut stack_grad = [0.0_f64; 16];
                let mut heap_grad;
                let local_grad: &mut [f64] = if n <= stack_grad.len() {
                    &mut stack_grad[..n]
                } else {
                    heap_grad = vec![0.0_f64; n];
                    &mut heap_grad
                };
                expr.eval_grad_into(args, scratch, local_grad);
                for (&idx, &dg) in indices.iter().zip(local_grad.iter()) {
                    if dg != 0.0 {
                        if let Some(slot) = grad_out.get_mut(idx) {
                            *slot += adjoint * dg;
                        }
                    }
                }
            }
            Self::MixedExpr(expr, bindings) => {
                let n = bindings.len();
                let mut stack_args = [0.0_f64; 16];
                let mut heap_args;
                let args: &mut [f64] = if n <= stack_args.len() {
                    &mut stack_args[..n]
                } else {
                    heap_args = vec![0.0_f64; n];
                    &mut heap_args
                };
                for (k, b) in bindings.iter().enumerate() {
                    args[k] = match b {
                        VarBinding::Param(idx) => params.get(*idx).copied().unwrap_or(f64::NAN),
                        VarBinding::Obs(oi) => x.get(*oi).copied().unwrap_or(f64::NAN),
                    };
                }
                let mut stack_grad = [0.0_f64; 16];
                let mut heap_grad;
                let local_grad: &mut [f64] = if n <= stack_grad.len() {
                    &mut stack_grad[..n]
                } else {
                    heap_grad = vec![0.0_f64; n];
                    &mut heap_grad
                };
                expr.eval_grad_into(args, scratch, local_grad);
                for (b, &dg) in bindings.iter().zip(local_grad.iter()) {
                    if let VarBinding::Param(idx) = b {
                        if dg != 0.0 {
                            if let Some(slot) = grad_out.get_mut(*idx) {
                                *slot += adjoint * dg;
                            }
                        }
                    }
                }
            }
            Self::Spline1D(curve, arg) => {
                let xv = arg.eval_at(x, params);
                let (_, deriv) = curve.eval_and_deriv(xv);
                if deriv != 0.0 && deriv.is_finite() {
                    arg.accum_grad_at_with_scratch(x, params, adjoint * deriv, grad_out, scratch);
                }
            }
            Self::CompositeExpr(expr, children) => {
                let n = children.len();
                let mut stack_args = [0.0_f64; 16];
                let mut heap_args;
                let args: &mut [f64] = if n <= stack_args.len() {
                    &mut stack_args[..n]
                } else {
                    heap_args = vec![0.0_f64; n];
                    &mut heap_args
                };
                for (k, c) in children.iter().enumerate() {
                    args[k] = c.eval_at(x, params);
                }
                let mut stack_grad = [0.0_f64; 16];
                let mut heap_grad;
                let local_grad: &mut [f64] = if n <= stack_grad.len() {
                    &mut stack_grad[..n]
                } else {
                    heap_grad = vec![0.0_f64; n];
                    &mut heap_grad
                };
                expr.eval_grad_into(args, scratch, local_grad);
                for (c, &dg) in children.iter().zip(local_grad.iter()) {
                    if dg != 0.0 && dg.is_finite() {
                        c.accum_grad_at_with_scratch(x, params, adjoint * dg, grad_out, scratch);
                    }
                }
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
            Self::QuadSum(terms) => {
                let n = terms.len();
                let mut stack_vals = [0.0_f64; 16];
                let mut heap_vals;
                let vals: &mut [f64] = if n <= stack_vals.len() {
                    &mut stack_vals[..n]
                } else {
                    heap_vals = vec![0.0_f64; n];
                    &mut heap_vals
                };
                let mut sum2 = 0.0_f64;
                for (k, (c_ref, err)) in terms.iter().enumerate() {
                    let c = c_ref.eval_at(x, params);
                    let v = c * (*err);
                    sum2 += v * v;
                    vals[k] = c;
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
            }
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
                let mut num = 0.0_f64;
                for dom in num_ranges {
                    match pdf.integral_and_grad_at(x, dom, params, &mut g_num) {
                        Ok(v) if v.is_finite() => num += v,
                        _ => return,
                    }
                }
                let mut den = 0.0_f64;
                for dom in den_ranges {
                    match pdf.integral_and_grad_at(x, dom, params, &mut g_den) {
                        Ok(v) if v.is_finite() => den += v,
                        _ => return,
                    }
                }
                if den > 0.0 && den.is_finite() && num.is_finite() {
                    let inv_den = 1.0 / den;
                    let ratio = num * inv_den;
                    for i in 0..ng {
                        let dg = (g_num[i] - ratio * g_den[i]) * inv_den;
                        if dg != 0.0 && dg.is_finite() {
                            grad_out[i] += adjoint * dg;
                        }
                    }
                }
            }
        }
    }

    /// Push all global parameter indices referenced by this parameter expression.
    pub fn collect_params(&self, out: &mut Vec<usize>) {
        match self {
            Self::Const(_) | Self::Obs(_) => {}
            Self::Param(i) => out.push(*i),
            Self::Expr(_, indices) => out.extend_from_slice(indices),
            Self::MixedExpr(_, bindings) => {
                for b in bindings {
                    if let VarBinding::Param(i) = b {
                        out.push(*i);
                    }
                }
            }
            Self::Spline1D(_, arg) => arg.collect_params(out),
            Self::CompositeExpr(_, children) => {
                for c in children {
                    c.collect_params(out);
                }
            }
            Self::VerticalMorph(vm) => vm.collect_params(out),
            Self::SumClamped { terms, .. } => {
                for t in terms {
                    t.collect_params(out);
                }
            }
            Self::QuadSum(terms) => {
                for (c, _) in terms {
                    c.collect_params(out);
                }
            }
            Self::HorizontalMorph(tbl, _) => tbl.collect_params(out),
            Self::PdfIntegralRatio { pdf, .. } => pdf.collect_params(out),
        }
    }

    /// Push all conditioning observable indices referenced by this parameter expression.
    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        match self {
            Self::Const(_) | Self::Param(_) | Self::Expr(_, _) => {}
            Self::Obs(oi) => out.push(*oi),
            Self::MixedExpr(_, bindings) => {
                for b in bindings {
                    if let VarBinding::Obs(oi) = b {
                        out.push(*oi);
                    }
                }
            }
            Self::Spline1D(_, arg) => arg.collect_obs(out),
            Self::CompositeExpr(_, children) => {
                for c in children {
                    c.collect_obs(out);
                }
            }
            Self::VerticalMorph(vm) => vm.collect_obs(out),
            Self::SumClamped { terms, .. } => {
                for t in terms {
                    t.collect_obs(out);
                }
            }
            Self::QuadSum(terms) => {
                for (c, _) in terms {
                    c.collect_obs(out);
                }
            }
            Self::HorizontalMorph(tbl, _) => tbl.collect_obs(out),
            Self::PdfIntegralRatio {
                pdf,
                num_ranges,
                den_ranges,
            } => {
                let min_dom = num_ranges
                    .iter()
                    .chain(den_ranges.iter())
                    .map(Vec::len)
                    .min()
                    .unwrap_or(0);
                pdf.collect_cond_obs(min_dom, out);
            }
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
        let ng = grad_out.len().min(g_num.len()).min(g_den.len());
        for i in 0..ng {
            let dg = (g_num[i] - ratio * g_den[i]) * inv_den;
            if dg != 0.0 && dg.is_finite() {
                grad_out[i] += adjoint * dg;
            }
        }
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

impl Pdf {
    /// Evaluate the unnormalized PDF $g(x; \theta)$ and accumulate $\nabla_\theta g(x; \theta)$
    /// into `grad_out` (pass `&mut []` to skip gradient work).
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        match self {
            Self::Gaussian(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::CrystalBall(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::DoubleCrystalBall(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::Voigtian(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::BreitWigner(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::Landau(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::Argus(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::Exponential(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::SumExp(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::PowerLaw(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::Bernstein(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::Chebychev(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::Laurent(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::Dijet(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::BifurGauss(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::Uniform(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::Gamma(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::Poisson(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::Generic(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::Hist(p) => p.eval_unnorm(x),
            Self::Add(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::Prod(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::ParametricShapeBin(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::ParametricHist(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::FftConv(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::FastVerticalInterpHist2D(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::ModZ(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::SumTwoExp(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::Lognormal(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::Novosibirsk(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::Johnson(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::ExpPdf(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::PowerLawPdf(p) => p.eval_unnorm_and_grad(x, params, grad_out),
            Self::VerticalInterp(p) => p.eval_unnorm_and_grad(x, params, grad_out),
        }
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
        match self {
            Self::Gaussian(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::CrystalBall(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::DoubleCrystalBall(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::Voigtian(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::BreitWigner(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::Landau(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::Argus(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::Exponential(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::SumExp(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::PowerLaw(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::Bernstein(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::Chebychev(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::Laurent(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::Dijet(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::BifurGauss(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::Uniform(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::Gamma(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::Poisson(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::Generic(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::Hist(p) => p.integral(domain),
            Self::Add(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::Prod(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::ParametricShapeBin(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::ParametricHist(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::FftConv(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::FastVerticalInterpHist2D(p) => {
                p.integral_and_grad_at(cond_x, domain, params, grad_out)
            }
            Self::ModZ(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::SumTwoExp(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::Lognormal(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::Novosibirsk(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::Johnson(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::ExpPdf(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::PowerLawPdf(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
            Self::VerticalInterp(p) => p.integral_and_grad_at(cond_x, domain, params, grad_out),
        }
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
            Self::Generic(p) => {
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
                let val = p.eval_unnorm_and_grad(x, params, &mut gx);
                let z = p.integral_over_obs_and_grad(cond_obs, x, domain, params, &mut gz)?;
                if !z.is_finite() || z <= 0.0 {
                    return Err(format!("conditional GenericPdf has non-positive integral {z}"));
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
            Self::Add(p) => {
                // Conditional mixture: normalize each component over `cond_obs` holding other x fixed.
                let (weights, total_yield) = p.component_weights(x, params)?;
                let n = p.pdfs.len();
                let want_grad = !grad_out.is_empty();
                let mut comp_p = vec![0.0_f64; n];
                let mut total = 0.0_f64;
                let mut scratch = if want_grad {
                    vec![0.0_f64; grad_out.len()]
                } else {
                    Vec::new()
                };
                for k in 0..n {
                    let wk = weights[k];
                    if want_grad {
                        scratch.fill(0.0);
                        let pk = p.pdfs[k].eval_norm_conditional_and_grad(
                            x,
                            cond_obs,
                            domain,
                            params,
                            &mut scratch,
                        )?;
                        comp_p[k] = pk;
                        total += wk * pk;
                        for (dst, &src) in grad_out.iter_mut().zip(&scratch) {
                            *dst += wk * src;
                        }
                    } else {
                        let pk = p.pdfs[k].eval_norm_conditional_and_grad(
                            x,
                            cond_obs,
                            domain,
                            params,
                            &mut [],
                        )?;
                        comp_p[k] = pk;
                        total += wk * pk;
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
        let val = self.eval_unnorm_and_grad(x, params, gx);
        let z = self.integral_and_grad_at(x, domain, params, gz)?;
        if !z.is_finite() || z <= 0.0 {
            return Err(format!("PDF has non-positive normalization integral {z}"));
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
            return g.bin_integrals_opt_grad(edges, params, want_grad);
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
        let mut total_g = if want_grad {
            vec![0.0_f64; n_params]
        } else {
            Vec::new()
        };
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
            return Ok((0.0, if want_grad { vec![0.0; n_params] } else { Vec::new() }));
        }
        let tol = 1e-12 * (d_hi - d_lo).max(1.0);
        if merged.len() == 1 && (merged[0].0 - d_lo).abs() <= tol && (merged[0].1 - d_hi).abs() <= tol
        {
            return Ok((1.0, if want_grad { vec![0.0; n_params] } else { Vec::new() }));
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
                return Ok((1.0, if want_grad { vec![0.0; n_params] } else { Vec::new() }));
            }
            let (probs, grads) = self.bin_integrals_opt_grad(&edges, params, want_grad)?;
            let mut frac = 0.0_f64;
            let mut grad = if want_grad {
                vec![0.0_f64; n_params]
            } else {
                Vec::new()
            };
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
        let mut g_full = if want_grad {
            vec![0.0_f64; n_params]
        } else {
            Vec::new()
        };
        let z_full = self.integral_and_grad(full_domain, params, &mut g_full)?;
        if !z_full.is_finite() || z_full <= 0.0 {
            return Err(format!(
                "range_fraction_and_grad: full-domain integral must be > 0, got {z_full}"
            ));
        }
        let mut z_sub = 0.0_f64;
        let mut g_sub = if want_grad {
            vec![0.0_f64; n_params]
        } else {
            Vec::new()
        };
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
            Self::ModZ(p) => {
                let oi = p.obs_idx;
                let max_obs = cond_x.len().max(oi + 1);
                let mut x_buf = vec![0.0_f64; max_obs];
                for (i, &v) in cond_x.iter().enumerate() {
                    x_buf[i] = v;
                }
                let hints = p.hints(cond_x, params);
                let bern_range = match (p.xmin, p.xmax) {
                    (Some(xlo), Some(xhi)) => Some((xlo, xhi)),
                    _ => Some((lo, hi)),
                };
                sample_1d_rejection(lo, hi, &hints, n, rng, |xv| {
                    x_buf[oi] = xv;
                    p.eval_at_range(&x_buf, params, bern_range, &mut [])
                })
            }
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
                    self.eval_unnorm_and_grad(&x_buf, params, &mut [])
                })
            }
        }
    }

    /// Primary 1D observable index for leaf PDFs.
    fn primary_1d_obs(&self) -> Result<usize, String> {
        match self {
            Self::Gaussian(p) => Ok(p.obs_idx),
            Self::CrystalBall(p) => Ok(p.obs_idx),
            Self::DoubleCrystalBall(p) => Ok(p.obs_idx),
            Self::Voigtian(p) => Ok(p.obs_idx),
            Self::BreitWigner(p) => Ok(p.obs_idx),
            Self::Landau(p) => Ok(p.obs_idx),
            Self::Argus(p) => Ok(p.obs_idx),
            Self::Exponential(p) => Ok(p.obs_idx),
            Self::SumExp(p) => Ok(p.obs_idx),
            Self::PowerLaw(p) => Ok(p.obs_idx),
            Self::Bernstein(p) => Ok(p.obs_idx),
            Self::Chebychev(p) => Ok(p.obs_idx),
            Self::Laurent(p) => Ok(p.obs_idx),
            Self::Dijet(p) => Ok(p.obs_idx),
            Self::BifurGauss(p) => Ok(p.obs_idx),
            Self::Uniform(p) => p
                .obs_indices
                .first()
                .copied()
                .ok_or_else(|| "Uniform has no observable indices".to_string()),
            Self::Gamma(p) => Ok(p.obs_idx),
            Self::Poisson(p) => Ok(p.obs_idx),
            Self::Hist(p) => Ok(p.obs_idx),
            Self::ParametricHist(p) => Ok(p.obs_idx),
            Self::FftConv(p) => Ok(p.obs_idx),
            Self::ModZ(p) => Ok(p.obs_idx),
            Self::SumTwoExp(p) => Ok(p.obs_idx),
            Self::Lognormal(p) => Ok(p.obs_idx),
            Self::Novosibirsk(p) => Ok(p.obs_idx),
            Self::Johnson(p) => Ok(p.obs_idx),
            Self::ExpPdf(p) => Ok(p.obs_idx),
            Self::PowerLawPdf(p) => Ok(p.obs_idx),
            Self::VerticalInterp(p) => Ok(p.obs_idx),
            Self::FastVerticalInterpHist2D(_) => Err(
                "FastVerticalInterpHist2DPdf is 2D and does not have a single primary observable"
                    .into(),
            ),
            Self::Generic(p) => {
                for b in &p.bindings {
                    if let GenericArg::Obs(oi) = b {
                        return Ok(*oi);
                    }
                }
                Err("GenericPdf has no observable binding".into())
            }
            Self::ParametricShapeBin(p) => p.validate(),
            Self::Add(p) => p
                .pdfs
                .first()
                .ok_or_else(|| "empty AddPdf".to_string())?
                .primary_1d_obs(),
            Self::Prod(_) => Err("ProdPdf does not have a single primary observable".into()),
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
        combinators::dedup_features(&mut out);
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
                if gamma.is_finite() && gamma > 0.0 && beta.is_finite() && beta > 0.0 && mu.is_finite() {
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
    pub fn expected_events_and_grad(
        &self,
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Option<f64> {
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
        out.sort_unstable();
        out.dedup();
        out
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
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Whether this PDF's normalization integral $Z(\theta)$ is independent of per-event
    /// coordinates `x` and satisfies `eval_norm(x) == eval_unnorm(x) / integral(domain)`.
    pub fn has_constant_norm(&self, domain_len: usize) -> bool {
        match self {
            Self::Add(_) | Self::ParametricShapeBin(_) => false,
            Self::Prod(p) => p.factors.iter().all(|f| {
                f.conditional_obs.is_none() && f.pdf.has_constant_norm(domain_len)
            }),
            Self::Generic(p) => p.bindings.iter().all(|b| match b {
                GenericArg::Obs(oi) => *oi < domain_len,
                GenericArg::Param(r) => !r.uses_obs(),
            }),
            Self::Hist(_) | Self::Uniform(_) => true,
            Self::ParametricHist(p) => p.bin_yields.iter().all(|r| !r.uses_obs()),
            Self::Gaussian(p) => !p.mean.uses_obs() && !p.sigma.uses_obs(),
            Self::BifurGauss(p) => {
                !p.mean.uses_obs() && !p.sigma_l.uses_obs() && !p.sigma_r.uses_obs()
            }
            Self::Gamma(p) => !p.gamma.uses_obs() && !p.beta.uses_obs() && !p.mu.uses_obs(),
            Self::Poisson(p) => !p.mean.uses_obs(),
            Self::CrystalBall(p) => {
                !p.mean.uses_obs()
                    && !p.sigma.uses_obs()
                    && !p.alpha.uses_obs()
                    && !p.n.uses_obs()
            }
            Self::DoubleCrystalBall(p) => {
                !p.mean.uses_obs()
                    && !p.sigma.uses_obs()
                    && !p.alpha_l.uses_obs()
                    && !p.n_l.uses_obs()
                    && !p.alpha_r.uses_obs()
                    && !p.n_r.uses_obs()
            }
            Self::Voigtian(p) => {
                !p.mean.uses_obs() && !p.width.uses_obs() && !p.sigma.uses_obs()
            }
            Self::BreitWigner(p) => !p.mean.uses_obs() && !p.width.uses_obs(),
            Self::Landau(p) => !p.mpv.uses_obs() && !p.sigma.uses_obs(),
            Self::Argus(p) => !p.m0.uses_obs() && !p.c.uses_obs() && !p.p.uses_obs(),
            Self::Exponential(p) => !p.lambda.uses_obs(),
            Self::SumExp(p) => p
                .terms
                .iter()
                .all(|(c, l)| !c.uses_obs() && !l.uses_obs()),
            Self::PowerLaw(p) => !p.alpha.uses_obs(),
            Self::Bernstein(p) => p.coeffs.iter().all(|r| !r.uses_obs()),
            Self::Chebychev(p) => p.coeffs.iter().all(|r| !r.uses_obs()),
            Self::Laurent(p) => p.coeffs.iter().all(|r| !r.uses_obs()),
            Self::Dijet(p) => p.params.iter().all(|r| !r.uses_obs()),
            Self::FftConv(_) | Self::SumTwoExp(_) => false,
            Self::FastVerticalInterpHist2D(p) => {
                !p.conditional && p.morph_params.iter().all(|r| !r.uses_obs())
            }
            Self::ModZ(p) => p.has_constant_norm(),
            Self::Lognormal(p) => !p.m0.uses_obs() && !p.k.uses_obs(),
            Self::Novosibirsk(p) => {
                !p.peak.uses_obs() && !p.width.uses_obs() && !p.tail.uses_obs()
            }
            Self::Johnson(p) => {
                !p.mu.uses_obs()
                    && !p.lambda.uses_obs()
                    && !p.gamma.uses_obs()
                    && !p.delta.uses_obs()
            }
            Self::ExpPdf(p) => !p.a1.uses_obs() && !p.offset.uses_obs(),
            Self::PowerLawPdf(p) => !p.exponent.uses_obs() && !p.offset.uses_obs(),
            Self::VerticalInterp(p) => {
                p.nominal.has_constant_norm(domain_len)
                    && p.morphs.iter().all(|(th, up, dn)| {
                        !th.uses_obs()
                            && up.has_constant_norm(domain_len)
                            && dn.has_constant_norm(domain_len)
                    })
            }
        }
    }

    /// Whether `self.integral_and_grad_at(cond_x, domain, params, ..)` for a domain of length
    /// `domain_len` can depend on per-event conditioning coordinates in `cond_x`
    /// (zero heap allocations).
    pub(crate) fn integral_uses_cond_obs(&self, domain_len: usize) -> bool {
        match self {
            Self::Hist(_) | Self::Uniform(_) => false,
            Self::Gaussian(p) => p.mean.uses_obs() || p.sigma.uses_obs(),
            Self::CrystalBall(p) => {
                p.mean.uses_obs() || p.sigma.uses_obs() || p.alpha.uses_obs() || p.n.uses_obs()
            }
            Self::DoubleCrystalBall(p) => {
                p.mean.uses_obs()
                    || p.sigma.uses_obs()
                    || p.alpha_l.uses_obs()
                    || p.n_l.uses_obs()
                    || p.alpha_r.uses_obs()
                    || p.n_r.uses_obs()
            }
            Self::Voigtian(p) => p.mean.uses_obs() || p.width.uses_obs() || p.sigma.uses_obs(),
            Self::BreitWigner(p) => p.mean.uses_obs() || p.width.uses_obs(),
            Self::Landau(p) => p.mpv.uses_obs() || p.sigma.uses_obs(),
            Self::Argus(p) => p.m0.uses_obs() || p.c.uses_obs() || p.p.uses_obs(),
            Self::Exponential(p) => p.lambda.uses_obs(),
            Self::SumExp(p) => p.terms.iter().any(|(c, l)| c.uses_obs() || l.uses_obs()),
            Self::PowerLaw(p) => p.alpha.uses_obs(),
            Self::Bernstein(p) => p.coeffs.iter().any(ParamRef::uses_obs),
            Self::Chebychev(p) => p.coeffs.iter().any(ParamRef::uses_obs),
            Self::Laurent(p) => p.coeffs.iter().any(ParamRef::uses_obs),
            Self::Dijet(p) => p.params.iter().any(ParamRef::uses_obs),
            Self::BifurGauss(p) => {
                p.mean.uses_obs() || p.sigma_l.uses_obs() || p.sigma_r.uses_obs()
            }
            Self::Gamma(p) => p.gamma.uses_obs() || p.beta.uses_obs() || p.mu.uses_obs(),
            Self::Poisson(p) => p.mean.uses_obs(),
            Self::Generic(p) => p.bindings.iter().any(|b| match b {
                GenericArg::Obs(oi) => *oi >= domain_len,
                GenericArg::Param(r) => r.uses_obs(),
            }),
            Self::Add(p) => {
                p.coeffs.iter().any(ParamRef::uses_obs)
                    || p.pdfs.iter().any(|c| c.integral_uses_cond_obs(domain_len))
            }
            Self::Prod(p) => p.factors.iter().any(|f| {
                f.conditional_obs.is_some() || f.pdf.integral_uses_cond_obs(domain_len)
            }),
            Self::ParametricShapeBin(p) => p.pdf.integral_uses_cond_obs(domain_len),
            Self::ParametricHist(p) => p.bin_yields.iter().any(ParamRef::uses_obs),
            Self::FftConv(p) => {
                p.physics.has_obs_other_than(p.obs_idx)
                    || p.resolution.has_obs_other_than(p.obs_idx)
                    || p.physics.integral_uses_cond_obs(domain_len)
                    || p.resolution.integral_uses_cond_obs(domain_len)
            }
            Self::FastVerticalInterpHist2D(p) => {
                p.conditional || p.morph_params.iter().any(ParamRef::uses_obs)
            }
            Self::ModZ(p) => {
                p.a.uses_obs()
                    || p.b.uses_obs()
                    || p.c.uses_obs()
                    || p.m.uses_obs()
                    || p.w.uses_obs()
                    || p.bern_coeffs.iter().any(ParamRef::uses_obs)
            }
            Self::SumTwoExp(p) => p.a1.uses_obs() || p.a2.uses_obs() || p.f.uses_obs(),
            Self::Lognormal(p) => p.m0.uses_obs() || p.k.uses_obs(),
            Self::Novosibirsk(p) => p.peak.uses_obs() || p.width.uses_obs() || p.tail.uses_obs(),
            Self::Johnson(p) => {
                p.mu.uses_obs()
                    || p.lambda.uses_obs()
                    || p.gamma.uses_obs()
                    || p.delta.uses_obs()
            }
            Self::ExpPdf(p) => p.a1.uses_obs() || p.offset.uses_obs(),
            Self::PowerLawPdf(p) => p.exponent.uses_obs() || p.offset.uses_obs(),
            Self::VerticalInterp(p) => {
                p.nominal.integral_uses_cond_obs(domain_len)
                    || p.morphs.iter().any(|(th, up, dn)| {
                        th.uses_obs()
                            || up.integral_uses_cond_obs(domain_len)
                            || dn.integral_uses_cond_obs(domain_len)
                    })
            }
        }
    }

    /// Whether this PDF tree references any observable index other than `target_obs`
    /// (zero heap allocations).
    pub(crate) fn has_obs_other_than(&self, target_obs: usize) -> bool {
        match self {
            Self::Gaussian(p) => {
                p.obs_idx != target_obs
                    || p.mean.has_obs_other_than(target_obs)
                    || p.sigma.has_obs_other_than(target_obs)
            }
            Self::CrystalBall(p) => {
                p.obs_idx != target_obs
                    || p.mean.has_obs_other_than(target_obs)
                    || p.sigma.has_obs_other_than(target_obs)
                    || p.alpha.has_obs_other_than(target_obs)
                    || p.n.has_obs_other_than(target_obs)
            }
            Self::DoubleCrystalBall(p) => {
                p.obs_idx != target_obs
                    || p.mean.has_obs_other_than(target_obs)
                    || p.sigma.has_obs_other_than(target_obs)
                    || p.alpha_l.has_obs_other_than(target_obs)
                    || p.n_l.has_obs_other_than(target_obs)
                    || p.alpha_r.has_obs_other_than(target_obs)
                    || p.n_r.has_obs_other_than(target_obs)
            }
            Self::Voigtian(p) => {
                p.obs_idx != target_obs
                    || p.mean.has_obs_other_than(target_obs)
                    || p.width.has_obs_other_than(target_obs)
                    || p.sigma.has_obs_other_than(target_obs)
            }
            Self::BreitWigner(p) => {
                p.obs_idx != target_obs
                    || p.mean.has_obs_other_than(target_obs)
                    || p.width.has_obs_other_than(target_obs)
            }
            Self::Landau(p) => {
                p.obs_idx != target_obs
                    || p.mpv.has_obs_other_than(target_obs)
                    || p.sigma.has_obs_other_than(target_obs)
            }
            Self::Argus(p) => {
                p.obs_idx != target_obs
                    || p.m0.has_obs_other_than(target_obs)
                    || p.c.has_obs_other_than(target_obs)
                    || p.p.has_obs_other_than(target_obs)
            }
            Self::Exponential(p) => {
                p.obs_idx != target_obs || p.lambda.has_obs_other_than(target_obs)
            }
            Self::SumExp(p) => {
                p.obs_idx != target_obs
                    || p.terms
                        .iter()
                        .any(|(c, l)| c.has_obs_other_than(target_obs) || l.has_obs_other_than(target_obs))
            }
            Self::PowerLaw(p) => p.obs_idx != target_obs || p.alpha.has_obs_other_than(target_obs),
            Self::Bernstein(p) => {
                p.obs_idx != target_obs || p.coeffs.iter().any(|r| r.has_obs_other_than(target_obs))
            }
            Self::Chebychev(p) => {
                p.obs_idx != target_obs || p.coeffs.iter().any(|r| r.has_obs_other_than(target_obs))
            }
            Self::Laurent(p) => {
                p.obs_idx != target_obs || p.coeffs.iter().any(|r| r.has_obs_other_than(target_obs))
            }
            Self::Dijet(p) => {
                p.obs_idx != target_obs || p.params.iter().any(|r| r.has_obs_other_than(target_obs))
            }
            Self::BifurGauss(p) => {
                p.obs_idx != target_obs
                    || p.mean.has_obs_other_than(target_obs)
                    || p.sigma_l.has_obs_other_than(target_obs)
                    || p.sigma_r.has_obs_other_than(target_obs)
            }
            Self::Uniform(p) => p.obs_indices.iter().any(|&o| o != target_obs),
            Self::Gamma(p) => {
                p.obs_idx != target_obs
                    || p.gamma.has_obs_other_than(target_obs)
                    || p.beta.has_obs_other_than(target_obs)
                    || p.mu.has_obs_other_than(target_obs)
            }
            Self::Poisson(p) => p.obs_idx != target_obs || p.mean.has_obs_other_than(target_obs),
            Self::Generic(p) => p.bindings.iter().any(|b| match b {
                GenericArg::Obs(oi) => *oi != target_obs,
                GenericArg::Param(r) => r.has_obs_other_than(target_obs),
            }),
            Self::Hist(p) => p.obs_idx != target_obs,
            Self::Add(p) => {
                p.coeffs.iter().any(|r| r.has_obs_other_than(target_obs))
                    || p.pdfs.iter().any(|c| c.has_obs_other_than(target_obs))
            }
            Self::Prod(p) => p.factors.iter().any(|f| f.pdf.has_obs_other_than(target_obs)),
            Self::ParametricShapeBin(p) => p.pdf.has_obs_other_than(target_obs),
            Self::ParametricHist(p) => {
                p.obs_idx != target_obs
                    || p.bin_yields
                        .iter()
                        .any(|r| r.has_obs_other_than(target_obs))
            }
            Self::FftConv(p) => {
                p.obs_idx != target_obs
                    || p.physics.has_obs_other_than(target_obs)
                    || p.resolution.has_obs_other_than(target_obs)
            }
            Self::FastVerticalInterpHist2D(p) => {
                p.obs_x != target_obs
                    || p.obs_y != target_obs
                    || p.morph_params
                        .iter()
                        .any(|r| r.has_obs_other_than(target_obs))
            }
            Self::ModZ(p) => {
                p.obs_idx != target_obs
                    || p.a.has_obs_other_than(target_obs)
                    || p.b.has_obs_other_than(target_obs)
                    || p.c.has_obs_other_than(target_obs)
                    || p.m.has_obs_other_than(target_obs)
                    || p.w.has_obs_other_than(target_obs)
                    || p.bern_coeffs
                        .iter()
                        .any(|r| r.has_obs_other_than(target_obs))
            }
            Self::SumTwoExp(p) => {
                p.obs_idx != target_obs
                    || p.a1.has_obs_other_than(target_obs)
                    || p.a2.has_obs_other_than(target_obs)
                    || p.f.has_obs_other_than(target_obs)
            }
            Self::Lognormal(p) => {
                p.obs_idx != target_obs
                    || p.m0.has_obs_other_than(target_obs)
                    || p.k.has_obs_other_than(target_obs)
            }
            Self::Novosibirsk(p) => {
                p.obs_idx != target_obs
                    || p.peak.has_obs_other_than(target_obs)
                    || p.width.has_obs_other_than(target_obs)
                    || p.tail.has_obs_other_than(target_obs)
            }
            Self::Johnson(p) => {
                p.obs_idx != target_obs
                    || p.mu.has_obs_other_than(target_obs)
                    || p.lambda.has_obs_other_than(target_obs)
                    || p.gamma.has_obs_other_than(target_obs)
                    || p.delta.has_obs_other_than(target_obs)
            }
            Self::ExpPdf(p) => {
                p.obs_idx != target_obs
                    || p.a1.has_obs_other_than(target_obs)
                    || p.offset.has_obs_other_than(target_obs)
            }
            Self::PowerLawPdf(p) => {
                p.obs_idx != target_obs
                    || p.exponent.has_obs_other_than(target_obs)
                    || p.offset.has_obs_other_than(target_obs)
            }
            Self::VerticalInterp(p) => {
                p.obs_idx != target_obs
                    || p.nominal.has_obs_other_than(target_obs)
                    || p.morphs.iter().any(|(th, up, dn)| {
                        th.has_obs_other_than(target_obs)
                            || up.has_obs_other_than(target_obs)
                            || dn.has_obs_other_than(target_obs)
                    })
            }
        }
    }

    /// Collect all free conditioning observable indices that `self.integral_and_grad_at(cond_x, domain, ..)`
    /// can read from `cond_x` (excluding bound integrated observables).
    pub(crate) fn collect_cond_obs(&self, domain_len: usize, out: &mut Vec<usize>) {
        match self {
            Self::Hist(_) | Self::Uniform(_) => {}
            Self::Gaussian(p) => {
                p.mean.collect_obs(out);
                p.sigma.collect_obs(out);
            }
            Self::CrystalBall(p) => {
                p.mean.collect_obs(out);
                p.sigma.collect_obs(out);
                p.alpha.collect_obs(out);
                p.n.collect_obs(out);
            }
            Self::DoubleCrystalBall(p) => {
                p.mean.collect_obs(out);
                p.sigma.collect_obs(out);
                p.alpha_l.collect_obs(out);
                p.n_l.collect_obs(out);
                p.alpha_r.collect_obs(out);
                p.n_r.collect_obs(out);
            }
            Self::Voigtian(p) => {
                p.mean.collect_obs(out);
                p.width.collect_obs(out);
                p.sigma.collect_obs(out);
            }
            Self::BreitWigner(p) => {
                p.mean.collect_obs(out);
                p.width.collect_obs(out);
            }
            Self::Landau(p) => {
                p.mpv.collect_obs(out);
                p.sigma.collect_obs(out);
            }
            Self::Argus(p) => {
                p.m0.collect_obs(out);
                p.c.collect_obs(out);
                p.p.collect_obs(out);
            }
            Self::Exponential(p) => p.lambda.collect_obs(out),
            Self::SumExp(p) => {
                for (c, l) in &p.terms {
                    c.collect_obs(out);
                    l.collect_obs(out);
                }
            }
            Self::PowerLaw(p) => p.alpha.collect_obs(out),
            Self::Bernstein(p) => {
                for r in &p.coeffs {
                    r.collect_obs(out);
                }
            }
            Self::Chebychev(p) => {
                for r in &p.coeffs {
                    r.collect_obs(out);
                }
            }
            Self::Laurent(p) => {
                for r in &p.coeffs {
                    r.collect_obs(out);
                }
            }
            Self::Dijet(p) => {
                for r in &p.params {
                    r.collect_obs(out);
                }
            }
            Self::BifurGauss(p) => {
                p.mean.collect_obs(out);
                p.sigma_l.collect_obs(out);
                p.sigma_r.collect_obs(out);
            }
            Self::Gamma(p) => {
                p.gamma.collect_obs(out);
                p.beta.collect_obs(out);
                p.mu.collect_obs(out);
            }
            Self::Poisson(p) => p.mean.collect_obs(out),
            Self::Generic(p) => {
                for b in &p.bindings {
                    match b {
                        GenericArg::Obs(oi) => {
                            if *oi >= domain_len {
                                out.push(*oi);
                            }
                        }
                        GenericArg::Param(r) => r.collect_obs(out),
                    }
                }
            }
            Self::Add(p) => {
                for c in &p.coeffs {
                    c.collect_obs(out);
                }
                for child in &p.pdfs {
                    child.collect_cond_obs(domain_len, out);
                }
            }
            Self::Prod(p) => {
                for f in &p.factors {
                    f.pdf.collect_cond_obs(domain_len, out);
                    if let Some(cobs) = &f.conditional_obs {
                        if let Self::Generic(g) = &f.pdf {
                            for b in &g.bindings {
                                if let GenericArg::Obs(oi) = b {
                                    if !cobs.contains(oi) {
                                        out.push(*oi);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Self::ParametricShapeBin(p) => p.pdf.collect_cond_obs(domain_len, out),
            Self::ParametricHist(p) => {
                for r in &p.bin_yields {
                    r.collect_obs(out);
                }
            }
            Self::FftConv(p) => {
                out.extend(p.conditioning_obs_indices());
            }
            Self::FastVerticalInterpHist2D(p) => {
                if p.conditional {
                    out.push(p.obs_x);
                }
                for r in &p.morph_params {
                    r.collect_obs(out);
                }
            }
            Self::ModZ(p) => {
                p.a.collect_obs(out);
                p.b.collect_obs(out);
                p.c.collect_obs(out);
                p.m.collect_obs(out);
                p.w.collect_obs(out);
                for r in &p.bern_coeffs {
                    r.collect_obs(out);
                }
            }
            Self::SumTwoExp(p) => {
                p.a1.collect_obs(out);
                p.a2.collect_obs(out);
                p.f.collect_obs(out);
            }
            Self::Lognormal(p) => {
                p.m0.collect_obs(out);
                p.k.collect_obs(out);
            }
            Self::Novosibirsk(p) => {
                p.peak.collect_obs(out);
                p.width.collect_obs(out);
                p.tail.collect_obs(out);
            }
            Self::Johnson(p) => {
                p.mu.collect_obs(out);
                p.lambda.collect_obs(out);
                p.gamma.collect_obs(out);
                p.delta.collect_obs(out);
            }
            Self::ExpPdf(p) => {
                p.a1.collect_obs(out);
                p.offset.collect_obs(out);
            }
            Self::PowerLawPdf(p) => {
                p.exponent.collect_obs(out);
                p.offset.collect_obs(out);
            }
            Self::VerticalInterp(p) => {
                p.nominal.collect_cond_obs(domain_len, out);
                for (th, up, dn) in &p.morphs {
                    th.collect_obs(out);
                    up.collect_cond_obs(domain_len, out);
                    dn.collect_cond_obs(domain_len, out);
                }
            }
        }
    }

    /// Whether this PDF is a pure analytic leaf whose `eval_norm_and_grad` delegates directly
    /// to `eval_leaf_norm_and_grad` and whose `integral_and_grad_at` evaluates all `ParamRef`s
    /// at fixed `cond_x`.
    fn is_pure_analytic_leaf(&self) -> bool {
        matches!(
            self,
            Self::Gaussian(_)
                | Self::CrystalBall(_)
                | Self::DoubleCrystalBall(_)
                | Self::Voigtian(_)
                | Self::BreitWigner(_)
                | Self::Landau(_)
                | Self::Argus(_)
                | Self::Exponential(_)
                | Self::SumExp(_)
                | Self::PowerLaw(_)
                | Self::Bernstein(_)
                | Self::Chebychev(_)
                | Self::Laurent(_)
                | Self::Dijet(_)
                | Self::BifurGauss(_)
                | Self::Gamma(_)
                | Self::Poisson(_)
                | Self::Lognormal(_)
                | Self::Novosibirsk(_)
                | Self::Johnson(_)
                | Self::ExpPdf(_)
                | Self::PowerLawPdf(_)
        )
    }

    pub(crate) fn collect_params(&self, out: &mut Vec<usize>) {
        match self {
            Self::Gaussian(p) => p.collect_params(out),
            Self::CrystalBall(p) => p.collect_params(out),
            Self::DoubleCrystalBall(p) => p.collect_params(out),
            Self::Voigtian(p) => p.collect_params(out),
            Self::BreitWigner(p) => p.collect_params(out),
            Self::Landau(p) => p.collect_params(out),
            Self::Argus(p) => p.collect_params(out),
            Self::Exponential(p) => p.collect_params(out),
            Self::SumExp(p) => p.collect_params(out),
            Self::PowerLaw(p) => p.collect_params(out),
            Self::Bernstein(p) => p.collect_params(out),
            Self::Chebychev(p) => p.collect_params(out),
            Self::Laurent(p) => p.collect_params(out),
            Self::Dijet(p) => p.collect_params(out),
            Self::BifurGauss(p) => p.collect_params(out),
            Self::Uniform(_) => {}
            Self::Gamma(p) => p.collect_params(out),
            Self::Poisson(p) => p.collect_params(out),
            Self::Generic(p) => p.collect_params(out),
            Self::Hist(_) => {}
            Self::Add(p) => p.collect_params(out),
            Self::Prod(p) => p.collect_params(out),
            Self::ParametricShapeBin(p) => p.collect_params(out),
            Self::ParametricHist(p) => p.collect_params(out),
            Self::FftConv(p) => p.collect_params(out),
            Self::FastVerticalInterpHist2D(p) => p.collect_params(out),
            Self::ModZ(p) => p.collect_params(out),
            Self::SumTwoExp(p) => p.collect_params(out),
            Self::Lognormal(p) => p.collect_params(out),
            Self::Novosibirsk(p) => p.collect_params(out),
            Self::Johnson(p) => p.collect_params(out),
            Self::ExpPdf(p) => p.collect_params(out),
            Self::PowerLawPdf(p) => p.collect_params(out),
            Self::VerticalInterp(p) => p.collect_params(out),
        }
    }

    pub(crate) fn collect_obs(&self, out: &mut Vec<usize>) {
        match self {
            Self::Gaussian(p) => p.collect_obs(out),
            Self::CrystalBall(p) => p.collect_obs(out),
            Self::DoubleCrystalBall(p) => p.collect_obs(out),
            Self::Voigtian(p) => p.collect_obs(out),
            Self::BreitWigner(p) => p.collect_obs(out),
            Self::Landau(p) => p.collect_obs(out),
            Self::Argus(p) => p.collect_obs(out),
            Self::Exponential(p) => p.collect_obs(out),
            Self::SumExp(p) => p.collect_obs(out),
            Self::PowerLaw(p) => p.collect_obs(out),
            Self::Bernstein(p) => p.collect_obs(out),
            Self::Chebychev(p) => p.collect_obs(out),
            Self::Laurent(p) => p.collect_obs(out),
            Self::Dijet(p) => p.collect_obs(out),
            Self::BifurGauss(p) => p.collect_obs(out),
            Self::Uniform(p) => p.collect_obs(out),
            Self::Gamma(p) => p.collect_obs(out),
            Self::Poisson(p) => p.collect_obs(out),
            Self::Generic(p) => p.collect_obs(out),
            Self::Hist(p) => out.push(p.obs_idx),
            Self::Add(p) => p.collect_obs(out),
            Self::Prod(p) => p.collect_obs(out),
            Self::ParametricShapeBin(p) => p.collect_obs(out),
            Self::ParametricHist(p) => p.collect_obs(out),
            Self::FftConv(p) => p.collect_obs(out),
            Self::FastVerticalInterpHist2D(p) => p.collect_obs(out),
            Self::ModZ(p) => p.collect_obs(out),
            Self::SumTwoExp(p) => p.collect_obs(out),
            Self::Lognormal(p) => p.collect_obs(out),
            Self::Novosibirsk(p) => p.collect_obs(out),
            Self::Johnson(p) => p.collect_obs(out),
            Self::ExpPdf(p) => p.collect_obs(out),
            Self::PowerLawPdf(p) => p.collect_obs(out),
            Self::VerticalInterp(p) => p.collect_obs(out),
        }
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
                return Err(format!("non-finite PDF value {fx} at x={x} during sampling"));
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

// ============================================================================
// Per-Parameter-Point PreparedPdf Evaluator (PDF-07, PDF-15, PDF-17, PDF-18)
// ============================================================================

/// Reusable per-thread / per-chunk scratch buffers for zero-allocation [`PreparedPdf`] evaluation
/// (`PDF-18`).
///
/// Aligned to 128 bytes with an inline 32-parameter buffer for `leaf_grad` so parallel Rayon
/// worker threads never experience cross-core cache-line false sharing on small-parameter models.
#[repr(align(128))]
#[derive(Debug)]
pub struct PreparedScratch {
    leaf_grad_inline: [f64; 32],
    leaf_grad_heap: Vec<f64>,
    frames: Vec<Vec<f64>>,
    prod_vals: Vec<f64>,
    prod_grads: Vec<f64>,
    add_vals: Vec<f64>,
    bern_grad: Vec<f64>,
    expr_scratch: ExprScratch,
    dyn_params: Vec<f64>,
    expr_args: Vec<f64>,
    expr_local_grad: Vec<f64>,
    n_params: usize,
}

impl Default for PreparedScratch {
    fn default() -> Self {
        Self::new(0)
    }
}

impl PreparedScratch {
    /// Allocate scratch buffers sized for a model with `n_params` global parameters.
    pub fn new(n_params: usize) -> Self {
        let leaf_grad_heap = if n_params > 32 {
            vec![0.0_f64; n_params.next_multiple_of(16)]
        } else {
            Vec::new()
        };
        Self {
            leaf_grad_inline: [0.0_f64; 32],
            leaf_grad_heap,
            frames: Vec::new(),
            prod_vals: Vec::new(),
            prod_grads: Vec::new(),
            add_vals: Vec::new(),
            bern_grad: Vec::new(),
            expr_scratch: ExprScratch::new(),
            dyn_params: Vec::new(),
            expr_args: Vec::new(),
            expr_local_grad: Vec::new(),
            n_params,
        }
    }

    #[inline]
    fn leaf_grad_mut(&mut self, len: usize) -> &mut [f64] {
        if self.n_params < len {
            self.n_params = len;
        }
        if len <= self.leaf_grad_inline.len() {
            &mut self.leaf_grad_inline[..len]
        } else {
            if self.leaf_grad_heap.len() < len {
                self.leaf_grad_heap.resize(len.next_multiple_of(16), 0.0);
            }
            &mut self.leaf_grad_heap[..len]
        }
    }

    #[inline]
    fn split_for_generic(
        &mut self,
        len: usize,
    ) -> (&mut [f64], &mut ExprScratch, &mut Vec<f64>, &mut Vec<f64>) {
        if self.n_params < len {
            self.n_params = len;
        }
        let leaf = if len <= self.leaf_grad_inline.len() {
            &mut self.leaf_grad_inline[..len]
        } else {
            if self.leaf_grad_heap.len() < len {
                self.leaf_grad_heap.resize(len.next_multiple_of(16), 0.0);
            }
            &mut self.leaf_grad_heap[..len]
        };
        (
            leaf,
            &mut self.expr_scratch,
            &mut self.expr_args,
            &mut self.expr_local_grad,
        )
    }

    #[inline]
    fn take_frame(&mut self, len: usize) -> Vec<f64> {
        match self.frames.pop() {
            Some(mut f) => {
                if f.len() < len {
                    f.resize(len.next_multiple_of(16), 0.0);
                }
                f
            }
            None => vec![0.0_f64; len.max(self.n_params).next_multiple_of(16)],
        }
    }

    #[inline]
    fn return_frame(&mut self, f: Vec<f64>) {
        self.frames.push(f);
    }
}

/// Sparse global parameter gradient `[(param_idx, d/dtheta_idx)]`.
type SparseGrad = Vec<(usize, f64)>;

/// Extract filtered sparse gradient `(param_idx, dp/dtheta)` for an observable-independent
/// [`ParamRef`] once per parameter point.
fn sparse_param_grad(r: &ParamRef, params: &[f64]) -> SparseGrad {
    let (_, raw) = r.eval_grad(params);
    raw.into_iter()
        .filter(|&(idx, d)| idx < params.len() && d != 0.0 && d.is_finite())
        .collect()
}

/// Evaluate a hoistable non-observable compound [`ParamRef`] with gradient, returning
/// `Some((val, merged_sparse_grad))` iff `val` and all active partial derivatives are finite.
/// Returns `None` on non-finite value/derivative so callers fall back to per-event evaluation.
fn try_hoist_param_grad(r: &ParamRef, params: &[f64]) -> Option<(f64, Vec<(usize, f64)>)> {
    let (val, raw) = r.eval_grad(params);
    if !val.is_finite() {
        return None;
    }
    if raw
        .iter()
        .any(|&(idx, d)| idx < params.len() && !d.is_finite())
    {
        return None;
    }
    let mut sparse: Vec<(usize, f64)> = raw
        .into_iter()
        .filter(|&(idx, d)| idx < params.len() && d != 0.0)
        .collect();
    if sparse.len() > 1 {
        sparse.sort_unstable_by_key(|&(idx, _)| idx);
        let mut write = 0usize;
        for read in 0..sparse.len() {
            let (idx, d) = sparse[read];
            if write > 0 && sparse[write - 1].0 == idx {
                sparse[write - 1].1 += d;
            } else {
                sparse[write] = (idx, d);
                write += 1;
            }
        }
        sparse.truncate(write);
        sparse.retain(|&(_, d)| d != 0.0 && d.is_finite());
    }
    Some((val, sparse))
}

#[inline]
fn accum_sparse(sparse: &[(usize, f64)], adjoint: f64, grad_out: &mut [f64]) {
    if adjoint == 0.0 {
        return;
    }
    for &(idx, dc) in sparse {
        if let Some(slot) = grad_out.get_mut(idx) {
            *slot += adjoint * dc;
        }
    }
}

/// Whether any `ParamRef` owned by a leaf PDF satisfies `pred` (zero allocations).
fn any_leaf_pdf_param(pdf: &Pdf, pred: &impl Fn(&ParamRef) -> bool) -> bool {
    match pdf {
        Pdf::Gaussian(p) => pred(&p.mean) || pred(&p.sigma),
        Pdf::CrystalBall(p) => {
            pred(&p.mean) || pred(&p.sigma) || pred(&p.alpha) || pred(&p.n)
        }
        Pdf::DoubleCrystalBall(p) => {
            pred(&p.mean)
                || pred(&p.sigma)
                || pred(&p.alpha_l)
                || pred(&p.n_l)
                || pred(&p.alpha_r)
                || pred(&p.n_r)
        }
        Pdf::Voigtian(p) => pred(&p.mean) || pred(&p.width) || pred(&p.sigma),
        Pdf::BreitWigner(p) => pred(&p.mean) || pred(&p.width),
        Pdf::Landau(p) => pred(&p.mpv) || pred(&p.sigma),
        Pdf::Argus(p) => pred(&p.m0) || pred(&p.c) || pred(&p.p),
        Pdf::Exponential(p) => pred(&p.lambda),
        Pdf::SumExp(p) => p.terms.iter().any(|(c, l)| pred(c) || pred(l)),
        Pdf::PowerLaw(p) => pred(&p.alpha),
        Pdf::Bernstein(p) => p.coeffs.iter().any(pred),
        Pdf::Chebychev(p) => p.coeffs.iter().any(pred),
        Pdf::Laurent(p) => p.coeffs.iter().any(pred),
        Pdf::Dijet(p) => p.params.iter().any(pred),
        Pdf::BifurGauss(p) => pred(&p.mean) || pred(&p.sigma_l) || pred(&p.sigma_r),
        Pdf::Gamma(p) => pred(&p.gamma) || pred(&p.beta) || pred(&p.mu),
        Pdf::Poisson(p) => pred(&p.mean),
        Pdf::ParametricHist(p) => p.bin_yields.iter().any(pred),
        Pdf::Lognormal(p) => pred(&p.m0) || pred(&p.k),
        Pdf::Novosibirsk(p) => pred(&p.peak) || pred(&p.width) || pred(&p.tail),
        Pdf::Johnson(p) => {
            pred(&p.mu) || pred(&p.lambda) || pred(&p.gamma) || pred(&p.delta)
        }
        Pdf::ExpPdf(p) => pred(&p.a1) || pred(&p.offset),
        Pdf::PowerLawPdf(p) => pred(&p.exponent) || pred(&p.offset),
        Pdf::VerticalInterp(p) => {
            any_leaf_pdf_param(&p.nominal, pred)
                || p.morphs.iter().any(|(th, up, dn)| {
                    pred(th) || any_leaf_pdf_param(up, pred) || any_leaf_pdf_param(dn, pred)
                })
        }
        Pdf::Uniform(_)
        | Pdf::Hist(_)
        | Pdf::Generic(_)
        | Pdf::Add(_)
        | Pdf::Prod(_)
        | Pdf::ParametricShapeBin(_)
        | Pdf::FftConv(_)
        | Pdf::FastVerticalInterpHist2D(_)
        | Pdf::ModZ(_)
        | Pdf::SumTwoExp(_) => false,
    }
}

/// Clone a leaf PDF replacing every `ParamRef` through `map_ref`.
fn map_leaf_pdf_params<'a>(
    pdf: &'a Pdf,
    map_ref: &mut impl FnMut(&'a ParamRef) -> ParamRef,
) -> Option<Pdf> {
    let mapped = match pdf {
        Pdf::Gaussian(p) => Pdf::Gaussian(Gaussian {
            obs_idx: p.obs_idx,
            mean: map_ref(&p.mean),
            sigma: map_ref(&p.sigma),
        }),
        Pdf::CrystalBall(p) => Pdf::CrystalBall(CrystalBall {
            obs_idx: p.obs_idx,
            mean: map_ref(&p.mean),
            sigma: map_ref(&p.sigma),
            alpha: map_ref(&p.alpha),
            n: map_ref(&p.n),
        }),
        Pdf::DoubleCrystalBall(p) => Pdf::DoubleCrystalBall(DoubleCrystalBall {
            obs_idx: p.obs_idx,
            mean: map_ref(&p.mean),
            sigma: map_ref(&p.sigma),
            alpha_l: map_ref(&p.alpha_l),
            n_l: map_ref(&p.n_l),
            alpha_r: map_ref(&p.alpha_r),
            n_r: map_ref(&p.n_r),
        }),
        Pdf::Voigtian(p) => Pdf::Voigtian(Voigtian {
            obs_idx: p.obs_idx,
            mean: map_ref(&p.mean),
            width: map_ref(&p.width),
            sigma: map_ref(&p.sigma),
        }),
        Pdf::BreitWigner(p) => Pdf::BreitWigner(BreitWigner {
            obs_idx: p.obs_idx,
            mean: map_ref(&p.mean),
            width: map_ref(&p.width),
        }),
        Pdf::Landau(p) => Pdf::Landau(Landau {
            obs_idx: p.obs_idx,
            mpv: map_ref(&p.mpv),
            sigma: map_ref(&p.sigma),
        }),
        Pdf::Argus(p) => Pdf::Argus(Argus {
            obs_idx: p.obs_idx,
            m0: map_ref(&p.m0),
            c: map_ref(&p.c),
            p: map_ref(&p.p),
        }),
        Pdf::Exponential(p) => Pdf::Exponential(Exponential {
            obs_idx: p.obs_idx,
            lambda: map_ref(&p.lambda),
        }),
        Pdf::SumExp(p) => Pdf::SumExp(SumExp {
            obs_idx: p.obs_idx,
            terms: p
                .terms
                .iter()
                .map(|(c, l)| (map_ref(c), map_ref(l)))
                .collect(),
        }),
        Pdf::PowerLaw(p) => Pdf::PowerLaw(PowerLaw {
            obs_idx: p.obs_idx,
            alpha: map_ref(&p.alpha),
        }),
        Pdf::Bernstein(p) => Pdf::Bernstein(Bernstein {
            obs_idx: p.obs_idx,
            coeffs: p.coeffs.iter().map(&mut *map_ref).collect(),
            x_min: p.x_min,
            x_max: p.x_max,
            squared_coeffs: p.squared_coeffs,
        }),
        Pdf::Chebychev(p) => Pdf::Chebychev(Chebychev {
            obs_idx: p.obs_idx,
            coeffs: p.coeffs.iter().map(&mut *map_ref).collect(),
            x_min: p.x_min,
            x_max: p.x_max,
        }),
        Pdf::Laurent(p) => Pdf::Laurent(Laurent {
            obs_idx: p.obs_idx,
            coeffs: p.coeffs.iter().map(&mut *map_ref).collect(),
            powers: p.powers.clone(),
        }),
        Pdf::Dijet(p) => Pdf::Dijet(Dijet {
            obs_idx: p.obs_idx,
            sqrt_s: p.sqrt_s,
            params: p.params.iter().map(&mut *map_ref).collect(),
        }),
        Pdf::BifurGauss(p) => Pdf::BifurGauss(BifurGauss {
            obs_idx: p.obs_idx,
            mean: map_ref(&p.mean),
            sigma_l: map_ref(&p.sigma_l),
            sigma_r: map_ref(&p.sigma_r),
        }),
        Pdf::Gamma(p) => Pdf::Gamma(Gamma {
            obs_idx: p.obs_idx,
            gamma: map_ref(&p.gamma),
            beta: map_ref(&p.beta),
            mu: map_ref(&p.mu),
        }),
        Pdf::Poisson(p) => Pdf::Poisson(Poisson {
            obs_idx: p.obs_idx,
            mean: map_ref(&p.mean),
            no_rounding: p.no_rounding,
            protect_negative: p.protect_negative,
        }),
        Pdf::ParametricHist(p) => Pdf::ParametricHist(ParametricHistPdf {
            obs_idx: p.obs_idx,
            bin_edges: p.bin_edges.clone(),
            bin_yields: p.bin_yields.iter().map(&mut *map_ref).collect(),
            min_bin_yield: p.min_bin_yield,
        }),
        Pdf::Lognormal(p) => Pdf::Lognormal(Lognormal {
            obs_idx: p.obs_idx,
            m0: map_ref(&p.m0),
            k: map_ref(&p.k),
            use_standard_parametrization: p.use_standard_parametrization,
        }),
        Pdf::Novosibirsk(p) => Pdf::Novosibirsk(Novosibirsk {
            obs_idx: p.obs_idx,
            peak: map_ref(&p.peak),
            width: map_ref(&p.width),
            tail: map_ref(&p.tail),
        }),
        Pdf::Johnson(p) => Pdf::Johnson(Johnson {
            obs_idx: p.obs_idx,
            mu: map_ref(&p.mu),
            lambda: map_ref(&p.lambda),
            gamma: map_ref(&p.gamma),
            delta: map_ref(&p.delta),
            mass_threshold: p.mass_threshold,
        }),
        Pdf::ExpPdf(p) => Pdf::ExpPdf(ExpPdf {
            obs_idx: p.obs_idx,
            a1: map_ref(&p.a1),
            offset: map_ref(&p.offset),
        }),
        Pdf::PowerLawPdf(p) => Pdf::PowerLawPdf(PowerLawPdf {
            obs_idx: p.obs_idx,
            exponent: map_ref(&p.exponent),
            offset: map_ref(&p.offset),
        }),
        Pdf::VerticalInterp(p) => Pdf::VerticalInterp(VerticalInterpPdf {
            obs_idx: p.obs_idx,
            nominal: Box::new(
                map_leaf_pdf_params(&p.nominal, map_ref).unwrap_or_else(|| (*p.nominal).clone()),
            ),
            morphs: p
                .morphs
                .iter()
                .map(|(th, up, dn)| {
                    (
                        map_ref(th),
                        map_leaf_pdf_params(up, map_ref).unwrap_or_else(|| up.clone()),
                        map_leaf_pdf_params(dn, map_ref).unwrap_or_else(|| dn.clone()),
                    )
                })
                .collect(),
            quadratic_region: p.quadratic_region,
            quadratic_algo: p.quadratic_algo,
            pdf_floor: p.pdf_floor,
        }),
        _ => return None,
    };
    Some(mapped)
}

/// Pre-hoisted constant-norm leaf PDF where compound non-observable `ParamRef`s have been
/// evaluated ONCE per parameter point into `ParamRef::Const(val)` (when `!need_grad` or zero
/// gradient) or virtual parameter slots `ParamRef::Param(n_params + h)` backed by
/// `hoisted_params` and `hoisted_grads`.
struct HoistedLeaf {
    pdf: Box<Pdf>,
    /// Extended parameter slice `[params..., hoisted_val_0, ...]`, or empty if all hoisted
    /// parameters were lowered directly to `ParamRef::Const(val)`.
    hoisted_params: Vec<f64>,
    /// Sparse global parameter gradients `(param_idx, dr/dtheta)` for each virtual slot `h`.
    hoisted_grads: Vec<Vec<(usize, f64)>>,
}

impl HoistedLeaf {
    fn try_build(pdf: &Pdf, params: &[f64], need_grad: bool) -> Option<Self> {
        if !any_leaf_pdf_param(pdf, &ParamRef::is_hoistable_compound) {
            return None;
        }
        // Guard against any raw out-of-bounds parameter indices colliding with virtual slots.
        let n_params = params.len();
        if pdf.active_params().iter().any(|&idx| idx >= n_params) {
            return None;
        }
        let mut hoisted_vals = Vec::new();
        let mut hoisted_grads = Vec::new();
        let mut rewrote_any = false;
        let rewritten = map_leaf_pdf_params(pdf, &mut |r| {
            if !r.is_hoistable_compound() {
                return r.clone();
            }
            if !need_grad {
                let val = r.eval(params);
                if val.is_finite() {
                    rewrote_any = true;
                    ParamRef::Const(val)
                } else {
                    // Non-finite hoisted value -> fall back to per-event evaluation.
                    r.clone()
                }
            } else if let Some((val, sparse)) = try_hoist_param_grad(r, params) {
                rewrote_any = true;
                if sparse.is_empty() {
                    ParamRef::Const(val)
                } else {
                    let slot = n_params + hoisted_vals.len();
                    hoisted_vals.push(val);
                    hoisted_grads.push(sparse);
                    ParamRef::Param(slot)
                }
            } else {
                // Non-finite value or derivative -> fall back to per-event evaluation.
                r.clone()
            }
        })?;
        if !rewrote_any {
            return None;
        }
        let hoisted_params = if hoisted_vals.is_empty() {
            Vec::new()
        } else {
            let mut ext = Vec::with_capacity(n_params + hoisted_vals.len());
            ext.extend_from_slice(params);
            ext.extend_from_slice(&hoisted_vals);
            ext
        };
        Some(Self {
            pdf: Box::new(rewritten),
            hoisted_params,
            hoisted_grads,
        })
    }

    #[inline]
    fn eff_params<'a>(&'a self, base: &'a [f64]) -> &'a [f64] {
        if self.hoisted_params.is_empty() {
            base
        } else {
            &self.hoisted_params
        }
    }
}

/// Virtual parameter slot inside a prepared dynamic analytic leaf PDF (`PreparedKind::DynamicLeaf`).
enum DynamicVirtualSlot<'a> {
    /// Hoisted compound non-observable parameter evaluated once per parameter point.
    Hoisted {
        val: f64,
        grad: Vec<(usize, f64)>,
    },
    /// Observable-dependent (or non-finite fallback) compound parameter evaluated once per event
    /// and differentiated using [`PreparedScratch::expr_scratch`].
    Dynamic(&'a ParamRef),
}

struct PreparedConstNorm {
    z: f64,
    ln_z: f64,
    inv_z: f64,
    z_grad: Vec<f64>,
}

enum PreparedGenericArg<'a> {
    Obs(usize),
    Const(f64),
    Param(usize),
    Hoisted {
        val: f64,
        grad: Vec<(usize, f64)>,
    },
    Dynamic(&'a ParamRef),
}

#[allow(clippy::too_many_arguments)]
fn eval_generic_unnorm(
    pdf: &GenericPdf,
    args: &[PreparedGenericArg<'_>],
    x: &[f64],
    params: &[f64],
    want_grad: bool,
    expr_scratch: &mut ExprScratch,
    expr_args: &mut Vec<f64>,
    expr_local_grad: &mut Vec<f64>,
    grad_out: &mut [f64],
) -> f64 {
    let nb = args.len();
    let mut arg_stack = [0.0_f64; 16];
    let arg_vals: &mut [f64] = if nb <= arg_stack.len() {
        &mut arg_stack[..nb]
    } else {
        expr_args.resize(nb, 0.0);
        &mut expr_args[..nb]
    };
    for (k, b) in args.iter().enumerate() {
        arg_vals[k] = match b {
            PreparedGenericArg::Obs(oi) => x.get(*oi).copied().unwrap_or(f64::NAN),
            PreparedGenericArg::Const(v) => *v,
            PreparedGenericArg::Param(i) => params.get(*i).copied().unwrap_or(f64::NAN),
            PreparedGenericArg::Hoisted { val, .. } => *val,
            PreparedGenericArg::Dynamic(r) => r.eval_at(x, params),
        };
    }
    if !want_grad {
        return pdf.expr.eval_value(arg_vals);
    }
    let mut lg_stack = [0.0_f64; 16];
    let local_grad: &mut [f64] = if nb <= lg_stack.len() {
        &mut lg_stack[..nb]
    } else {
        expr_local_grad.resize(nb, 0.0);
        &mut expr_local_grad[..nb]
    };
    let val = pdf.expr.eval_grad_into(arg_vals, expr_scratch, local_grad);
    for (k, b) in args.iter().enumerate() {
        let dg = local_grad[k];
        if dg == 0.0 || !dg.is_finite() {
            continue;
        }
        match b {
            PreparedGenericArg::Obs(_) | PreparedGenericArg::Const(_) => {}
            PreparedGenericArg::Param(i) => {
                if let Some(slot) = grad_out.get_mut(*i) {
                    *slot += dg;
                }
            }
            PreparedGenericArg::Hoisted { grad, .. } => {
                accum_sparse(grad, dg, grad_out);
            }
            PreparedGenericArg::Dynamic(r) => {
                r.accum_grad_at_with_scratch(x, params, dg, grad_out, expr_scratch);
            }
        }
    }
    val
}

enum PreparedProdFactor<'a> {
    Prepared(Box<PreparedPdf<'a>>),
    Conditional {
        pdf: &'a Pdf,
        cond_obs: &'a [usize],
        active: Vec<usize>,
    },
}

impl<'a> PreparedProdFactor<'a> {
    #[inline]
    fn active_params(&self) -> &[usize] {
        match self {
            Self::Prepared(p) => &p.active,
            Self::Conditional { active, .. } => active,
        }
    }

    #[inline]
    fn eval_and_accum_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        scale: f64,
        scratch: &mut PreparedScratch,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        match self {
            Self::Prepared(p) => p.eval_scaled_and_accum_grad(x, scale, scratch, grad_out),
            Self::Conditional {
                pdf,
                cond_obs,
                active,
            } => {
                if scale == 0.0 || grad_out.is_empty() || active.is_empty() {
                    pdf.eval_norm_conditional_and_grad(x, cond_obs, domain, params, &mut [])
                } else if (scale - 1.0).abs() == 0.0 {
                    pdf.eval_norm_conditional_and_grad(x, cond_obs, domain, params, grad_out)
                } else {
                    let mut frame = scratch.take_frame(grad_out.len());
                    for &idx in active {
                        if idx < frame.len() {
                            frame[idx] = 0.0;
                        }
                    }
                    let res =
                        pdf.eval_norm_conditional_and_grad(x, cond_obs, domain, params, &mut frame);
                    if res.is_ok() {
                        for &idx in active {
                            if idx < grad_out.len() && idx < frame.len() {
                                grad_out[idx] += scale * frame[idx];
                            }
                        }
                    }
                    scratch.return_frame(frame);
                    res
                }
            }
        }
    }
}

enum PreparedOverlapFactor<'a> {
    Normalized(Box<PreparedPdf<'a>>),
    Conditional {
        pdf: &'a Pdf,
        cond_obs: &'a [usize],
        active: Vec<usize>,
    },
    UnnormLeaf {
        pdf: &'a Pdf,
        hoisted: Option<HoistedLeaf>,
        active: Vec<usize>,
    },
}

impl<'a> PreparedOverlapFactor<'a> {
    #[inline]
    fn active_params(&self) -> &[usize] {
        match self {
            Self::Normalized(p) => &p.active,
            Self::Conditional { active, .. } | Self::UnnormLeaf { active, .. } => active,
        }
    }

    #[inline]
    fn eval_and_accum_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        scratch: &mut PreparedScratch,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        match self {
            Self::Normalized(p) => p.eval_scaled_and_accum_grad(x, 1.0, scratch, grad_out),
            Self::Conditional { pdf, cond_obs, .. } => {
                pdf.eval_norm_conditional_and_grad(x, cond_obs, domain, params, grad_out)
            }
            Self::UnnormLeaf {
                pdf,
                hoisted,
                active,
            } => {
                let Some(h) = hoisted else {
                    return Ok(pdf.eval_unnorm_and_grad(x, params, grad_out));
                };
                let eff_params = h.eff_params(params);
                if grad_out.is_empty() || h.hoisted_grads.is_empty() {
                    return Ok(h.pdf.eval_unnorm_and_grad(x, eff_params, grad_out));
                }
                let n_params = params.len();
                let n_hoisted = h.hoisted_grads.len();
                let leaf_grad = scratch.leaf_grad_mut(n_params + n_hoisted);
                for &idx in active {
                    leaf_grad[idx] = 0.0;
                }
                leaf_grad[n_params..(n_params + n_hoisted)].fill(0.0);
                let val = h.pdf.eval_unnorm_and_grad(x, eff_params, leaf_grad);
                for (off, hgrad) in h.hoisted_grads.iter().enumerate() {
                    let adj = leaf_grad[n_params + off];
                    if adj != 0.0 {
                        accum_sparse(hgrad, adj, leaf_grad);
                    }
                }
                for &idx in active {
                    if let Some(dst) = grad_out.get_mut(idx) {
                        *dst += leaf_grad[idx];
                    }
                }
                Ok(val)
            }
        }
    }
}

enum PreparedProdGroup<'a> {
    Single(PreparedProdFactor<'a>),
    OverlapConst {
        factors: Vec<PreparedOverlapFactor<'a>>,
        inv_z: f64,
        z_grad: Vec<f64>,
        active: Vec<usize>,
    },
    OverlapDynamic {
        group: ProdFactorGroup,
        oi: usize,
        active: Vec<usize>,
    },
}

impl<'a> PreparedProdGroup<'a> {
    #[inline]
    fn active_params(&self) -> &[usize] {
        match self {
            Self::Single(f) => f.active_params(),
            Self::OverlapConst { active, .. } | Self::OverlapDynamic { active, .. } => active,
        }
    }
}

enum PreparedKind<'a> {
    /// Constant-norm `Gaussian` with hoisted `(mu, inv_sigma)` and sparse parameter gradients
    /// (zero per-event division, `ParamRef` dispatch, or `leaf_grad` traffic).
    Gaussian {
        obs_idx: usize,
        mu: f64,
        inv_sigma: f64,
        z: f64,
        ln_z: f64,
        inv_z: f64,
        z_grad: Vec<f64>,
        mean_grad: Vec<(usize, f64)>,
        sigma_grad: Vec<(usize, f64)>,
    },
    /// Constant-norm `Exponential` with hoisted `lam` and sparse parameter gradient.
    Exponential {
        obs_idx: usize,
        lam: f64,
        z: f64,
        ln_z: f64,
        inv_z: f64,
        z_grad: Vec<f64>,
        lam_grad: Vec<(usize, f64)>,
    },
    /// Constant-norm leaf PDF: `p(x) = g(x) / Z`, with `(Z, grad Z)` and any compound
    /// non-observable `ParamRef`s precomputed ONCE.
    Leaf {
        pdf: &'a Pdf,
        hoisted: Option<HoistedLeaf>,
        z: f64,
        ln_z: f64,
        inv_z: f64,
        z_grad: Vec<f64>,
    },
    /// Prepared `GenericPdf`: hoists compound non-observable `GenericArg::Param`s and evaluates
    /// `expr` using [`PreparedScratch::expr_scratch`] (`Expr::eval_grad_into`) with zero per-event
    /// heap allocations.
    Generic {
        pdf: &'a GenericPdf,
        args: Vec<PreparedGenericArg<'a>>,
        const_norm: Option<PreparedConstNorm>,
    },
    /// Dynamic (observable-dependent) analytic leaf PDF: hoists compound non-observable
    /// `ParamRef`s once and evaluates/differentiates compound observable-dependent `ParamRef`s
    /// (such as `MixedExpr`) once per event using [`PreparedScratch::expr_scratch`].
    DynamicLeaf {
        rewritten: Box<Pdf>,
        slots: Vec<DynamicVirtualSlot<'a>>,
    },
    /// Mixture `AddPdf` with observable-independent weights (arbitrary nesting depth, `PDF-07`).
    Add {
        mode: AddMode,
        weights: Vec<f64>,
        inv_total_yield: f64,
        f_vals: Vec<f64>,
        pref: Vec<f64>,
        coeff_grads: Vec<Vec<(usize, f64)>>,
        children: Vec<PreparedPdf<'a>>,
    },
    /// `ProdPdf` with pairwise-disjoint normalized observables.
    ProdDisjoint {
        factors: Vec<PreparedProdFactor<'a>>,
    },
    /// `ProdPdf` with overlapping factor groups (precomputing unconditional group integrals ONCE).
    ProdGrouped {
        prod: &'a ProdPdf,
        groups: Vec<PreparedProdGroup<'a>>,
    },
    /// `ParametricShapeBinPdf` (`PDF-15`): precomputed bin densities & Jacobians ($O(\log B)$ lookup).
    ParametricShapeBin {
        obs_idx: usize,
        bin_edges: &'a [f64],
        bin_densities: Vec<f64>,
        bin_grads: Vec<f64>,
    },
    /// `SumTwoExpPdf` with observable-independent parameters: precomputed normalizers ONCE.
    SumTwoExp {
        obs_idx: usize,
        a1: f64,
        a2: f64,
        fv: f64,
        anch1: f64,
        anch2: f64,
        inv_i1: f64,
        inv_i2: f64,
        ratio1: f64,
        ratio2: f64,
        a1_grad: Vec<(usize, f64)>,
        a2_grad: Vec<(usize, f64)>,
        f_grad: Vec<(usize, f64)>,
    },
    /// `ModZPdf` with observable-independent parameters (`PDF-18`: zero per-event allocation).
    ModZ {
        obs_idx: usize,
        a: f64,
        b: f64,
        c: f64,
        m: f64,
        w: f64,
        bern_vals: Vec<f64>,
        bern_range: Option<(f64, f64)>,
        inv_z: f64,
        z_grad: Vec<f64>,
        a_grad: Vec<(usize, f64)>,
        b_grad: Vec<(usize, f64)>,
        c_grad: Vec<(usize, f64)>,
        m_grad: Vec<(usize, f64)>,
        w_grad: Vec<(usize, f64)>,
        bern_grads: Vec<Vec<(usize, f64)>>,
    },
    /// Unconditioned `FftConvPdf`: holds `Arc<CachedFftEntry>` directly (zero per-event locks).
    FftConv {
        obs_idx: usize,
        entry: Arc<CachedFftEntry>,
    },
    /// Unconditional `FastVerticalInterpHist2DPdf`: precomputed morphed 2D bin table & norm.
    FastInterp2D {
        pdf: &'a FastVerticalInterpHist2DPdf,
        factors: Vec<(f64, f64, f64)>,
        u_bins: Vec<f64>,
        above_floor: Vec<bool>,
        inv_z: f64,
        z_grad: Vec<f64>,
        morph_grads: Vec<Vec<(usize, f64)>>,
    },
    /// General per-event fallback (observable-dependent parameters or conditional 2D/FFT PDFs).
    Dynamic { pdf: &'a Pdf },
    /// General fallback when called directly on a struct (`AddPdf` / `FastVerticalInterpHist2DPdf` /
    /// `SumTwoExpPdf` / `FftConvPdf`) whose parameters depend on observables.
    DynamicAdd { add: &'a AddPdf },
    DynamicSumTwoExp { pdf: &'a SumTwoExpPdf },
    DynamicFftConv { pdf: &'a FftConvPdf },
    DynamicFastInterp2D { pdf: &'a FastVerticalInterpHist2DPdf },
}

/// Per-parameter-point precomputed evaluator for any [`Pdf`] AST (`PDF-07`, `PDF-15`, `PDF-17`,
/// `PDF-18`).
///
/// Created once per parameter point via [`Pdf::prepare`]; immutable and `Send + Sync` so Rayon
/// chunks share a single `PreparedPdf` while each worker thread uses its own [`PreparedScratch`].
pub struct PreparedPdf<'a> {
    params: &'a [f64],
    domain: &'a [(f64, f64)],
    active: Vec<usize>,
    kind: PreparedKind<'a>,
}

impl<'a> PreparedPdf<'a> {
    /// Prepare any [`Pdf`] at `(domain, params)` for fast repeated per-event evaluation.
    pub fn new(
        pdf: &'a Pdf,
        domain: &'a [(f64, f64)],
        params: &'a [f64],
        need_grad: bool,
    ) -> Result<Self, String> {
        match pdf {
            Pdf::Gaussian(g) => Self::prepare_gaussian(g, pdf, domain, params, need_grad),
            Pdf::Exponential(e) => Self::prepare_exponential(e, pdf, domain, params, need_grad),
            Pdf::Add(add) => Self::prepare_add(add, domain, params, need_grad),
            Pdf::Prod(prod) => Self::prepare_prod(prod, domain, params, need_grad),
            Pdf::ParametricShapeBin(psb) => {
                Self::prepare_parametric_shape_bin(psb, domain, params, need_grad)
            }
            Pdf::SumTwoExp(s2e) => Self::prepare_sum_two_exp(s2e, domain, params, need_grad),
            Pdf::ModZ(mz) => Self::prepare_mod_z(mz, pdf, domain, params, need_grad),
            Pdf::FftConv(fc) => Self::prepare_fft_conv(fc, domain, params, need_grad),
            Pdf::FastVerticalInterpHist2D(h2) => {
                Self::prepare_fast_interp_2d(h2, domain, params, need_grad)
            }
            Pdf::Generic(g) => Self::prepare_generic(g, pdf, domain, params, need_grad),
            _ => Self::prepare_leaf_or_dynamic(pdf, domain, params, need_grad),
        }
    }

    fn filtered_active(raw: Vec<usize>, n_params: usize) -> Vec<usize> {
        let mut active = raw;
        active.sort_unstable();
        active.dedup();
        active.retain(|&idx| idx < n_params);
        active
    }

    fn prepare_gaussian(
        g: &'a Gaussian,
        pdf: &'a Pdf,
        domain: &'a [(f64, f64)],
        params: &'a [f64],
        need_grad: bool,
    ) -> Result<Self, String> {
        if g.mean.uses_obs() || g.sigma.uses_obs() {
            return Self::prepare_leaf_or_dynamic(pdf, domain, params, need_grad);
        }
        let n_params = params.len();
        let active = Self::filtered_active(pdf.active_params(), n_params);
        let compute_grad = need_grad && !active.is_empty();
        let (mu, mean_grad, sigma, sigma_grad) = if !compute_grad {
            let mu = g.mean.eval(params);
            let sigma = g.sigma.eval(params);
            if !mu.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
                return Self::prepare_leaf_or_dynamic(pdf, domain, params, need_grad);
            }
            (mu, Vec::new(), sigma, Vec::new())
        } else {
            let (Some((mu, mg)), Some((sigma, sg))) = (
                try_hoist_param_grad(&g.mean, params),
                try_hoist_param_grad(&g.sigma, params),
            ) else {
                return Self::prepare_leaf_or_dynamic(pdf, domain, params, need_grad);
            };
            if sigma <= 0.0 {
                return Self::prepare_leaf_or_dynamic(pdf, domain, params, need_grad);
            }
            (mu, mg, sigma, sg)
        };
        let mut z_grad_full = if compute_grad {
            vec![0.0_f64; n_params]
        } else {
            Vec::new()
        };
        let z = g.integral_and_grad_at(&[], domain, params, &mut z_grad_full)?;
        if !z.is_finite() || z <= 0.0 {
            return Err(format!("PDF has non-positive normalization integral {z}"));
        }
        let z_grad = if compute_grad {
            active.iter().map(|&idx| z_grad_full[idx]).collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            params,
            domain,
            active,
            kind: PreparedKind::Gaussian {
                obs_idx: g.obs_idx,
                mu,
                inv_sigma: 1.0 / sigma,
                z,
                ln_z: z.ln(),
                inv_z: 1.0 / z,
                z_grad,
                mean_grad,
                sigma_grad,
            },
        })
    }

    fn prepare_exponential(
        e: &'a Exponential,
        pdf: &'a Pdf,
        domain: &'a [(f64, f64)],
        params: &'a [f64],
        need_grad: bool,
    ) -> Result<Self, String> {
        if e.lambda.uses_obs() {
            return Self::prepare_leaf_or_dynamic(pdf, domain, params, need_grad);
        }
        let n_params = params.len();
        let active = Self::filtered_active(pdf.active_params(), n_params);
        let compute_grad = need_grad && !active.is_empty();
        let (lam, lam_grad) = if !compute_grad {
            let lam = e.lambda.eval(params);
            if !lam.is_finite() {
                return Self::prepare_leaf_or_dynamic(pdf, domain, params, need_grad);
            }
            (lam, Vec::new())
        } else {
            let Some((lam, lg)) = try_hoist_param_grad(&e.lambda, params) else {
                return Self::prepare_leaf_or_dynamic(pdf, domain, params, need_grad);
            };
            (lam, lg)
        };
        let mut z_grad_full = if compute_grad {
            vec![0.0_f64; n_params]
        } else {
            Vec::new()
        };
        let z = e.integral_and_grad_at(&[], domain, params, &mut z_grad_full)?;
        if !z.is_finite() || z <= 0.0 {
            return Err(format!("PDF has non-positive normalization integral {z}"));
        }
        let z_grad = if compute_grad {
            active.iter().map(|&idx| z_grad_full[idx]).collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            params,
            domain,
            active,
            kind: PreparedKind::Exponential {
                obs_idx: e.obs_idx,
                lam,
                z,
                ln_z: z.ln(),
                inv_z: 1.0 / z,
                z_grad,
                lam_grad,
            },
        })
    }

    fn prepare_generic(
        g: &'a GenericPdf,
        pdf: &'a Pdf,
        domain: &'a [(f64, f64)],
        params: &'a [f64],
        need_grad: bool,
    ) -> Result<Self, String> {
        let n_params = params.len();
        let active = Self::filtered_active(pdf.active_params(), n_params);
        let compute_grad = need_grad && !active.is_empty();

        let mut args = Vec::with_capacity(g.bindings.len());
        for b in &g.bindings {
            let pb = match b {
                GenericArg::Obs(oi) => PreparedGenericArg::Obs(*oi),
                GenericArg::Param(r) => match r {
                    ParamRef::Const(v) => PreparedGenericArg::Const(*v),
                    ParamRef::Param(i) => PreparedGenericArg::Param(*i),
                    _ if !r.uses_obs() => {
                        if !compute_grad {
                            let val = r.eval(params);
                            if val.is_finite() {
                                PreparedGenericArg::Const(val)
                            } else {
                                PreparedGenericArg::Dynamic(r)
                            }
                        } else if let Some((val, grad)) = try_hoist_param_grad(r, params) {
                            if grad.is_empty() {
                                PreparedGenericArg::Const(val)
                            } else {
                                PreparedGenericArg::Hoisted { val, grad }
                            }
                        } else {
                            PreparedGenericArg::Dynamic(r)
                        }
                    }
                    _ => PreparedGenericArg::Dynamic(r),
                },
            };
            args.push(pb);
        }

        let const_norm = if pdf.has_constant_norm(domain.len()) {
            let mut z_grad_full = if compute_grad {
                vec![0.0_f64; n_params]
            } else {
                Vec::new()
            };
            let z = pdf.integral_and_grad(domain, params, &mut z_grad_full)?;
            if !z.is_finite() || z <= 0.0 {
                return Err(format!("PDF has non-positive normalization integral {z}"));
            }
            let z_grad = if compute_grad {
                active.iter().map(|&idx| z_grad_full[idx]).collect()
            } else {
                Vec::new()
            };
            Some(PreparedConstNorm {
                z,
                ln_z: z.ln(),
                inv_z: 1.0 / z,
                z_grad,
            })
        } else {
            None
        };

        Ok(Self {
            params,
            domain,
            active,
            kind: PreparedKind::Generic {
                pdf: g,
                args,
                const_norm,
            },
        })
    }

    fn prepare_leaf_or_dynamic(
        pdf: &'a Pdf,
        domain: &'a [(f64, f64)],
        params: &'a [f64],
        need_grad: bool,
    ) -> Result<Self, String> {
        let n_params = params.len();
        let active = Self::filtered_active(pdf.active_params(), n_params);
        let compute_grad = need_grad && !active.is_empty();
        if pdf.has_constant_norm(domain.len()) {
            let mut z_grad_full = if compute_grad {
                vec![0.0_f64; n_params]
            } else {
                Vec::new()
            };
            let z = pdf.integral_and_grad(domain, params, &mut z_grad_full)?;
            if !z.is_finite() || z <= 0.0 {
                return Err(format!("PDF has non-positive normalization integral {z}"));
            }
            let z_grad = if compute_grad {
                active.iter().map(|&idx| z_grad_full[idx]).collect()
            } else {
                Vec::new()
            };
            let hoisted = HoistedLeaf::try_build(pdf, params, compute_grad);
            Ok(Self {
                params,
                domain,
                active,
                kind: PreparedKind::Leaf {
                    pdf,
                    hoisted,
                    z,
                    ln_z: z.ln(),
                    inv_z: 1.0 / z,
                    z_grad,
                },
            })
        } else if pdf.is_pure_analytic_leaf()
            && !pdf.active_params().iter().any(|&idx| idx >= n_params)
            && any_leaf_pdf_param(pdf, &|r| {
                !matches!(r, ParamRef::Const(_) | ParamRef::Param(_) | ParamRef::Obs(_))
            })
        {
            let mut slots = Vec::new();
            if let Some(rewritten) = map_leaf_pdf_params(pdf, &mut |r| match r {
                ParamRef::Const(_) | ParamRef::Param(_) | ParamRef::Obs(_) => r.clone(),
                _ if !r.uses_obs() => {
                    if !compute_grad {
                        let val = r.eval(params);
                        if val.is_finite() {
                            ParamRef::Const(val)
                        } else {
                            let idx = n_params + slots.len();
                            slots.push(DynamicVirtualSlot::Dynamic(r));
                            ParamRef::Param(idx)
                        }
                    } else if let Some((val, grad)) = try_hoist_param_grad(r, params) {
                        if grad.is_empty() {
                            ParamRef::Const(val)
                        } else {
                            let idx = n_params + slots.len();
                            slots.push(DynamicVirtualSlot::Hoisted { val, grad });
                            ParamRef::Param(idx)
                        }
                    } else {
                        let idx = n_params + slots.len();
                        slots.push(DynamicVirtualSlot::Dynamic(r));
                        ParamRef::Param(idx)
                    }
                }
                _ => {
                    let idx = n_params + slots.len();
                    slots.push(DynamicVirtualSlot::Dynamic(r));
                    ParamRef::Param(idx)
                }
            }) {
                return Ok(Self {
                    params,
                    domain,
                    active,
                    kind: PreparedKind::DynamicLeaf {
                        rewritten: Box::new(rewritten),
                        slots,
                    },
                });
            }
            Ok(Self {
                params,
                domain,
                active,
                kind: PreparedKind::Dynamic { pdf },
            })
        } else {
            Ok(Self {
                params,
                domain,
                active,
                kind: PreparedKind::Dynamic { pdf },
            })
        }
    }

    pub(crate) fn prepare_add(
        add: &'a AddPdf,
        domain: &'a [(f64, f64)],
        params: &'a [f64],
        need_grad: bool,
    ) -> Result<Self, String> {
        let mut raw_active = Vec::new();
        add.collect_params(&mut raw_active);
        let active = Self::filtered_active(raw_active, params.len());

        if add.coeffs.iter().any(ParamRef::uses_obs) {
            return Ok(Self {
                params,
                domain,
                active,
                kind: PreparedKind::DynamicAdd { add },
            });
        }

        let (weights, total_yield) = add.component_weights(&[], params)?;
        let n = add.pdfs.len();
        let mut children = Vec::with_capacity(n);
        for child in &add.pdfs {
            children.push(Self::new(child, domain, params, need_grad)?);
        }

        let compute_grad = need_grad && !active.is_empty();
        let coeff_grads = if compute_grad {
            add.coeffs
                .iter()
                .map(|c| sparse_param_grad(c, params))
                .collect()
        } else {
            Vec::new()
        };

        let (f_vals, pref) = if compute_grad
            && matches!(add.mode, AddMode::Fractions { recursive: true })
            && n > 1
        {
            let mut fv = Vec::with_capacity(n - 1);
            let mut pr = Vec::with_capacity(n - 1);
            let mut rem = 1.0_f64;
            for c in &add.coeffs {
                let fk = c.eval_at(&[], params);
                fv.push(fk);
                pr.push(rem);
                rem *= 1.0 - fk;
            }
            (fv, pr)
        } else {
            (Vec::new(), Vec::new())
        };

        let inv_total_yield = total_yield.map_or(0.0, |t| 1.0 / t);
        Ok(Self {
            params,
            domain,
            active,
            kind: PreparedKind::Add {
                mode: add.mode,
                weights,
                inv_total_yield,
                f_vals,
                pref,
                coeff_grads,
                children,
            },
        })
    }

    pub(crate) fn prepare_prod(
        prod: &'a ProdPdf,
        domain: &'a [(f64, f64)],
        params: &'a [f64],
        need_grad: bool,
    ) -> Result<Self, String> {
        let mut raw_active = Vec::new();
        prod.collect_params(&mut raw_active);
        let active = Self::filtered_active(raw_active, params.len());

        let prep_factor = |f: &'a ProdFactor| -> Result<PreparedProdFactor<'a>, String> {
            match &f.conditional_obs {
                None => Ok(PreparedProdFactor::Prepared(Box::new(Self::new(
                    &f.pdf, domain, params, need_grad,
                )?))),
                Some(_) if f.pdf.is_pure_analytic_leaf() => Ok(PreparedProdFactor::Prepared(
                    Box::new(Self::new(&f.pdf, domain, params, need_grad)?),
                )),
                Some(cobs) => Ok(PreparedProdFactor::Conditional {
                    pdf: &f.pdf,
                    cond_obs: cobs.as_slice(),
                    active: Self::filtered_active(f.pdf.active_params(), params.len()),
                }),
            }
        };

        if prod.factors.is_empty() || prod.normalized_obs_disjoint() {
            let mut factors = Vec::with_capacity(prod.factors.len());
            for f in &prod.factors {
                factors.push(prep_factor(f)?);
            }
            return Ok(Self {
                params,
                domain,
                active,
                kind: PreparedKind::ProdDisjoint { factors },
            });
        }

        let groups_raw = prod.factor_groups()?;
        let mut groups = Vec::with_capacity(groups_raw.len());
        for g in groups_raw {
            if g.factor_indices.len() == 1 {
                groups.push(PreparedProdGroup::Single(prep_factor(
                    &prod.factors[g.factor_indices[0]],
                )?));
            } else {
                if g.norm_obs.len() != 1 {
                    return Err(format!(
                        "overlapping ProdPdf evaluation supports 1D shared normalized observable, got {} observables",
                        g.norm_obs.len()
                    ));
                }
                let oi = g.norm_obs[0];
                let mut g_act = Vec::new();
                for &fi in &g.factor_indices {
                    prod.factors[fi].pdf.collect_params(&mut g_act);
                }
                let g_active = Self::filtered_active(g_act, params.len());

                if !g.depends_on_other_obs {
                    let mut ov_factors = Vec::with_capacity(g.factor_indices.len());
                    for &fi in &g.factor_indices {
                        let f = &prod.factors[fi];
                        let is_composite = matches!(
                            &f.pdf,
                            Pdf::Add(_)
                                | Pdf::Prod(_)
                                | Pdf::ParametricShapeBin(_)
                                | Pdf::FftConv(_)
                                | Pdf::SumTwoExp(_)
                                | Pdf::FastVerticalInterpHist2D(_)
                        );
                        if is_composite {
                            match &f.conditional_obs {
                                None => ov_factors.push(PreparedOverlapFactor::Normalized(
                                    Box::new(Self::new(&f.pdf, domain, params, need_grad)?),
                                )),
                                Some(cobs) => ov_factors.push(PreparedOverlapFactor::Conditional {
                                    pdf: &f.pdf,
                                    cond_obs: cobs.as_slice(),
                                    active: Self::filtered_active(
                                        f.pdf.active_params(),
                                        params.len(),
                                    ),
                                }),
                            }
                        } else {
                            let f_active =
                                Self::filtered_active(f.pdf.active_params(), params.len());
                            let hoisted =
                                HoistedLeaf::try_build(&f.pdf, params, need_grad && !f_active.is_empty());
                            ov_factors.push(PreparedOverlapFactor::UnnormLeaf {
                                pdf: &f.pdf,
                                hoisted,
                                active: f_active,
                            });
                        }
                    }

                    let compute_grad = need_grad && !g_active.is_empty();
                    let mut gz_full = if compute_grad {
                        vec![0.0_f64; params.len()]
                    } else {
                        Vec::new()
                    };
                    let z = prod.integrate_group_1d(&g, oi, &[], domain, params, &mut gz_full)?;
                    if !z.is_finite() || z <= 0.0 {
                        return Err(format!("overlapping ProdPdf group has non-positive integral {z}"));
                    }
                    let z_grad = if compute_grad {
                        g_active.iter().map(|&idx| gz_full[idx]).collect()
                    } else {
                        Vec::new()
                    };
                    groups.push(PreparedProdGroup::OverlapConst {
                        factors: ov_factors,
                        inv_z: 1.0 / z,
                        z_grad,
                        active: g_active,
                    });
                } else {
                    groups.push(PreparedProdGroup::OverlapDynamic {
                        group: g,
                        oi,
                        active: g_active,
                    });
                }
            }
        }
        Ok(Self {
            params,
            domain,
            active,
            kind: PreparedKind::ProdGrouped { prod, groups },
        })
    }

    pub(crate) fn prepare_parametric_shape_bin(
        psb: &'a ParametricShapeBinPdf,
        domain: &'a [(f64, f64)],
        params: &'a [f64],
        need_grad: bool,
    ) -> Result<Self, String> {
        let oi = psb.validate()?;
        let (lo, hi) = domain_1d(domain, oi)?;
        let nb = psb.bin_edges.len() - 1;
        let n_params = params.len();
        let active = Self::filtered_active(psb.pdf.active_params(), n_params);
        let compute_grad = need_grad && !active.is_empty();
        let n_act = active.len();

        let full = (lo - psb.bin_edges[0]).abs() <= 1e-12
            && (hi - psb.bin_edges[nb]).abs() <= 1e-12;

        let mut bin_densities = Vec::with_capacity(nb);
        let mut bin_grads = if compute_grad {
            vec![0.0_f64; nb * n_act]
        } else {
            Vec::new()
        };

        if full {
            let (probs, grads) =
                psb.pdf
                    .bin_integrals_opt_grad(&psb.bin_edges, params, compute_grad)?;
            for b in 0..nb {
                let width = psb.bin_edges[b + 1] - psb.bin_edges[b];
                let inv_w = 1.0 / width;
                bin_densities.push(probs[b] * inv_w);
                if compute_grad {
                    let row = &mut bin_grads[b * n_act..(b + 1) * n_act];
                    for (slot, &idx) in active.iter().enumerate() {
                        row[slot] = grads[b][idx] * inv_w;
                    }
                }
            }
        } else {
            // Subrange normalization: precompute all bin integrals & total subrange Z ONCE.
            let mut raw_dens = Vec::with_capacity(nb);
            let mut raw_d_grad = if compute_grad {
                vec![0.0_f64; nb * n_act]
            } else {
                Vec::new()
            };
            let mut total_z = 0.0_f64;
            let mut total_gz = if compute_grad {
                vec![0.0_f64; n_act]
            } else {
                Vec::new()
            };
            let mut dom = vec![(0.0, 1.0); oi + 1];
            let mut g_bin = if compute_grad {
                vec![0.0_f64; n_params]
            } else {
                Vec::new()
            };
            for b in 0..nb {
                let e0 = psb.bin_edges[b];
                let e1 = psb.bin_edges[b + 1];
                let width = e1 - e0;
                let inv_w = 1.0 / width;
                dom[oi] = (e0, e1);
                let ib = if compute_grad {
                    for &idx in &active {
                        g_bin[idx] = 0.0;
                    }
                    psb.pdf.integral_and_grad_at(&[], &dom, params, &mut g_bin)?
                } else {
                    psb.pdf.integral_and_grad_at(&[], &dom, params, &mut [])?
                };
                raw_dens.push(ib * inv_w);
                let a = lo.max(e0);
                let c = hi.min(e1);
                let frac = if c > a { (c - a) * inv_w } else { 0.0 };
                total_z += frac * ib;
                if compute_grad {
                    let row = &mut raw_d_grad[b * n_act..(b + 1) * n_act];
                    for (slot, &idx) in active.iter().enumerate() {
                        let gval = g_bin[idx];
                        row[slot] = gval * inv_w;
                        total_gz[slot] += frac * gval;
                    }
                }
            }
            if !total_z.is_finite() || total_z <= 0.0 {
                return Err(format!("ParametricShapeBinPdf has non-positive integral {total_z}"));
            }
            let inv_z = 1.0 / total_z;
            for b in 0..nb {
                let p = raw_dens[b] * inv_z;
                bin_densities.push(p);
                if compute_grad {
                    let src = &raw_d_grad[b * n_act..(b + 1) * n_act];
                    let dst = &mut bin_grads[b * n_act..(b + 1) * n_act];
                    for slot in 0..n_act {
                        dst[slot] = (src[slot] - p * total_gz[slot]) * inv_z;
                    }
                }
            }
        }

        Ok(Self {
            params,
            domain,
            active,
            kind: PreparedKind::ParametricShapeBin {
                obs_idx: oi,
                bin_edges: &psb.bin_edges,
                bin_densities,
                bin_grads,
            },
        })
    }

    pub(crate) fn prepare_sum_two_exp(
        s2e: &'a SumTwoExpPdf,
        domain: &'a [(f64, f64)],
        params: &'a [f64],
        need_grad: bool,
    ) -> Result<Self, String> {
        let mut raw_active = Vec::new();
        s2e.collect_params(&mut raw_active);
        let active = Self::filtered_active(raw_active, params.len());

        if s2e.a1.uses_obs() || s2e.a2.uses_obs() || s2e.f.uses_obs() {
            return Ok(Self {
                params,
                domain,
                active,
                kind: PreparedKind::DynamicSumTwoExp { pdf: s2e },
            });
        }
        let (lo, hi) = domain_1d(domain, s2e.obs_idx)?;
        let a1 = s2e.a1.eval(params);
        let a2 = s2e.a2.eval(params);
        let fv = s2e.f.eval(params);
        if !a1.is_finite() || !a2.is_finite() || !fv.is_finite() {
            return Err("SumTwoExpPdf has non-finite parameter".into());
        }
        let anch1 = if a1 >= 0.0 { hi } else { lo };
        let anch2 = if a2 >= 0.0 { hi } else { lo };
        let (i1, di1) = exp_integral_and_deriv(a1, lo - anch1, hi - anch1);
        let (i2, di2) = exp_integral_and_deriv(a2, lo - anch2, hi - anch2);
        if !i1.is_finite() || i1 <= 0.0 || !i2.is_finite() || i2 <= 0.0 {
            return Err("SumTwoExpPdf has non-positive exponential integral".into());
        }
        let compute_grad = need_grad && !active.is_empty();
        Ok(Self {
            params,
            domain,
            active,
            kind: PreparedKind::SumTwoExp {
                obs_idx: s2e.obs_idx,
                a1,
                a2,
                fv,
                anch1,
                anch2,
                inv_i1: 1.0 / i1,
                inv_i2: 1.0 / i2,
                ratio1: di1 / i1,
                ratio2: di2 / i2,
                a1_grad: if compute_grad {
                    sparse_param_grad(&s2e.a1, params)
                } else {
                    Vec::new()
                },
                a2_grad: if compute_grad {
                    sparse_param_grad(&s2e.a2, params)
                } else {
                    Vec::new()
                },
                f_grad: if compute_grad {
                    sparse_param_grad(&s2e.f, params)
                } else {
                    Vec::new()
                },
            },
        })
    }

    fn prepare_mod_z(
        mz: &'a ModZPdf,
        pdf: &'a Pdf,
        domain: &'a [(f64, f64)],
        params: &'a [f64],
        need_grad: bool,
    ) -> Result<Self, String> {
        let mut raw_active = Vec::new();
        mz.collect_params(&mut raw_active);
        let active = Self::filtered_active(raw_active, params.len());

        let obs_dep = mz.a.uses_obs()
            || mz.b.uses_obs()
            || mz.c.uses_obs()
            || mz.m.uses_obs()
            || mz.w.uses_obs()
            || mz.bern_coeffs.iter().any(ParamRef::uses_obs);
        if obs_dep {
            return Ok(Self {
                params,
                domain,
                active,
                kind: PreparedKind::Dynamic { pdf },
            });
        }

        let (lo, hi) = domain_1d(domain, mz.obs_idx)?;
        let bern_range = match (mz.xmin, mz.xmax) {
            (Some(xlo), Some(xhi)) => Some((xlo, xhi)),
            _ => Some((lo, hi)),
        };
        let compute_grad = need_grad && !active.is_empty();
        let mut gz_full = if compute_grad {
            vec![0.0_f64; params.len()]
        } else {
            Vec::new()
        };
        let z = mz.integral_and_grad_at(&[], domain, params, &mut gz_full)?;
        if !z.is_finite() || z <= 0.0 {
            return Err(format!("ModZPdf has non-positive normalization integral {z}"));
        }
        let z_grad = if compute_grad {
            active.iter().map(|&idx| gz_full[idx]).collect()
        } else {
            Vec::new()
        };
        let a = mz.a.eval(params);
        let b = mz.b.eval(params);
        let c = mz.c.eval(params);
        let m = mz.m.eval(params);
        let w = mz.w.eval(params);
        let bern_vals: Vec<f64> = mz.bern_coeffs.iter().map(|r| r.eval(params)).collect();
        let (a_grad, b_grad, c_grad, m_grad, w_grad, bern_grads) = if compute_grad {
            (
                sparse_param_grad(&mz.a, params),
                sparse_param_grad(&mz.b, params),
                sparse_param_grad(&mz.c, params),
                sparse_param_grad(&mz.m, params),
                sparse_param_grad(&mz.w, params),
                mz.bern_coeffs
                    .iter()
                    .map(|r| sparse_param_grad(r, params))
                    .collect(),
            )
        } else {
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };
        Ok(Self {
            params,
            domain,
            active,
            kind: PreparedKind::ModZ {
                obs_idx: mz.obs_idx,
                a,
                b,
                c,
                m,
                w,
                bern_vals,
                bern_range,
                inv_z: 1.0 / z,
                z_grad,
                a_grad,
                b_grad,
                c_grad,
                m_grad,
                w_grad,
                bern_grads,
            },
        })
    }

    pub(crate) fn prepare_fft_conv(
        fc: &'a FftConvPdf,
        domain: &'a [(f64, f64)],
        params: &'a [f64],
        need_grad: bool,
    ) -> Result<Self, String> {
        let mut raw_active = Vec::new();
        fc.collect_params(&mut raw_active);
        let active = Self::filtered_active(raw_active, params.len());

        if !fc.conditioning_obs_indices().is_empty() {
            return Ok(Self {
                params,
                domain,
                active,
                kind: PreparedKind::DynamicFftConv { pdf: fc },
            });
        }
        let (lo, hi) = domain_1d(domain, fc.obs_idx)?;
        let compute_grad = need_grad && !active.is_empty();
        let entry = fc.ensure_cached_entry(lo, hi, &[], params, compute_grad)?;
        Ok(Self {
            params,
            domain,
            active,
            kind: PreparedKind::FftConv {
                obs_idx: fc.obs_idx,
                entry,
            },
        })
    }

    pub(crate) fn prepare_fast_interp_2d(
        h2: &'a FastVerticalInterpHist2DPdf,
        domain: &'a [(f64, f64)],
        params: &'a [f64],
        need_grad: bool,
    ) -> Result<Self, String> {
        h2.validate()?;
        let mut raw_active = Vec::new();
        h2.collect_params(&mut raw_active);
        let active = Self::filtered_active(raw_active, params.len());

        if h2.conditional || h2.morph_params.iter().any(ParamRef::uses_obs) {
            return Ok(Self {
                params,
                domain,
                active,
                kind: PreparedKind::DynamicFastInterp2D { pdf: h2 },
            });
        }

        let (x_lo, x_hi) = domain_1d(domain, h2.obs_x)?;
        let (y_lo, y_hi) = domain_1d(domain, h2.obs_y)?;
        let nx = h2.nx();
        let ny = h2.ny();
        let n_bins = nx * ny;
        let factors = h2.eval_morph_factors(&[], params);
        let compute_grad = need_grad && !active.is_empty();
        let mut u_bins = vec![0.0_f64; n_bins];
        let mut above_floor = vec![false; n_bins];
        let mut z = 0.0_f64;
        let mut gz_full = if compute_grad {
            vec![0.0_f64; params.len()]
        } else {
            Vec::new()
        };
        for ix in 0..nx {
            let ox = (h2.x_edges[ix + 1].min(x_hi) - h2.x_edges[ix].max(x_lo)).max(0.0);
            let offs = ix * ny;
            for iy in 0..ny {
                let oy = (h2.y_edges[iy + 1].min(y_hi) - h2.y_edges[iy].max(y_lo)).max(0.0);
                let area = ox * oy;
                let b = offs + iy;
                let ub = h2.eval_bin_unnorm_and_accum(
                    b,
                    &[],
                    params,
                    &factors,
                    area,
                    &mut gz_full,
                );
                u_bins[b] = ub;
                if h2.smooth_algo < 0 {
                    above_floor[b] = ub > 0.0 && ub.is_finite();
                } else {
                    let mut raw = h2.nominal[b];
                    for (k, &(half_th, h, _)) in factors.iter().enumerate() {
                        raw += half_th * (h2.morph_diffs[k][b] + h * h2.morph_sums[k][b]);
                    }
                    above_floor[b] = raw.is_finite() && raw > h2.min_bin_density;
                }
                z += ub * area;
            }
        }
        if !z.is_finite() || z <= 0.0 {
            return Err(format!(
                "FastVerticalInterpHist2DPdf has non-positive 2D integral {z}"
            ));
        }
        let z_grad = if compute_grad {
            active.iter().map(|&idx| gz_full[idx]).collect()
        } else {
            Vec::new()
        };
        let morph_grads = if compute_grad {
            h2.morph_params
                .iter()
                .map(|r| sparse_param_grad(r, params))
                .collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            params,
            domain,
            active,
            kind: PreparedKind::FastInterp2D {
                pdf: h2,
                factors,
                u_bins,
                above_floor,
                inv_z: 1.0 / z,
                z_grad,
                morph_grads,
            },
        })
    }

    /// Sorted, deduplicated active global parameter indices (`< params.len()`).
    #[inline]
    pub fn active_params(&self) -> &[usize] {
        &self.active
    }

    /// Evaluate the exact normalized density $p(x; \theta)$ without computing gradients.
    #[inline]
    pub fn eval(&self, x: &[f64], scratch: &mut PreparedScratch) -> Result<f64, String> {
        match &self.kind {
            PreparedKind::Gaussian {
                obs_idx,
                mu,
                inv_sigma,
                inv_z,
                ..
            } => {
                let xv = x.get(*obs_idx).copied().unwrap_or(f64::NAN);
                if !xv.is_finite() {
                    return Ok(0.0);
                }
                let t = (xv - *mu) * (*inv_sigma);
                Ok((-0.5 * t * t).exp() * (*inv_z))
            }
            PreparedKind::Exponential {
                obs_idx,
                lam,
                inv_z,
                ..
            } => {
                let xv = x.get(*obs_idx).copied().unwrap_or(f64::NAN);
                if !xv.is_finite() {
                    return Ok(0.0);
                }
                Ok((*lam * xv).exp() * (*inv_z))
            }
            _ => self.eval_scaled_and_accum_grad_other(x, 0.0, false, scratch, &mut []),
        }
    }

    /// Evaluate the exact normalized density $p(x; \theta)$ in a single pass and accumulate
    /// `scale * \nabla_\theta p(x; \theta)` into `grad_out` (skipped when `scale == 0.0` or
    /// `grad_out.is_empty()`).
    #[inline]
    pub fn eval_scaled_and_accum_grad(
        &self,
        x: &[f64],
        scale: f64,
        scratch: &mut PreparedScratch,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let want_grad = scale != 0.0 && !grad_out.is_empty() && !self.active.is_empty();
        match &self.kind {
            PreparedKind::Gaussian {
                obs_idx,
                mu,
                inv_sigma,
                inv_z,
                z_grad,
                mean_grad,
                sigma_grad,
                ..
            } => {
                let xv = x.get(*obs_idx).copied().unwrap_or(f64::NAN);
                if !xv.is_finite() {
                    return Ok(0.0);
                }
                let t = (xv - *mu) * (*inv_sigma);
                let val = (-0.5 * t * t).exp();
                let p = val * (*inv_z);
                if want_grad {
                    let fac = scale * (*inv_z);
                    if val > 0.0 {
                        let t_inv_s = t * (*inv_sigma);
                        accum_sparse(mean_grad, fac * val * t_inv_s, grad_out);
                        accum_sparse(sigma_grad, fac * val * t * t_inv_s, grad_out);
                    }
                    let z_fac = fac * p;
                    for (slot, &idx) in self.active.iter().enumerate() {
                        if let Some(dst) = grad_out.get_mut(idx) {
                            *dst -= z_fac * z_grad[slot];
                        }
                    }
                }
                Ok(p)
            }
            PreparedKind::Exponential {
                obs_idx,
                lam,
                inv_z,
                z_grad,
                lam_grad,
                ..
            } => {
                let xv = x.get(*obs_idx).copied().unwrap_or(f64::NAN);
                if !xv.is_finite() {
                    return Ok(0.0);
                }
                let val = (*lam * xv).exp();
                let p = val * (*inv_z);
                if want_grad {
                    let fac = scale * (*inv_z);
                    if val.is_finite() {
                        accum_sparse(lam_grad, fac * xv * val, grad_out);
                    }
                    let z_fac = fac * p;
                    for (slot, &idx) in self.active.iter().enumerate() {
                        if let Some(dst) = grad_out.get_mut(idx) {
                            *dst -= z_fac * z_grad[slot];
                        }
                    }
                }
                Ok(p)
            }
            _ => self.eval_scaled_and_accum_grad_other(x, scale, want_grad, scratch, grad_out),
        }
    }

    fn eval_scaled_and_accum_grad_other(
        &self,
        x: &[f64],
        scale: f64,
        want_grad: bool,
        scratch: &mut PreparedScratch,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        match &self.kind {
            PreparedKind::Gaussian { .. } | PreparedKind::Exponential { .. } => {
                self.eval_scaled_and_accum_grad(x, scale, scratch, grad_out)
            }
            PreparedKind::Leaf {
                pdf,
                hoisted,
                inv_z,
                z_grad,
                ..
            } => {
                let (eff_pdf, eff_params, hoisted_grads): (&Pdf, &[f64], &[SparseGrad]) =
                    match hoisted {
                        Some(h) => (&h.pdf, h.eff_params(self.params), &h.hoisted_grads),
                        None => (pdf, self.params, &[]),
                    };
                if !want_grad {
                    return Ok(eff_pdf.eval_unnorm_and_grad(x, eff_params, &mut []) * (*inv_z));
                }
                let n_params = self.params.len();
                let n_hoisted = hoisted_grads.len();
                let leaf_grad = scratch.leaf_grad_mut(n_params + n_hoisted);
                for &idx in &self.active {
                    leaf_grad[idx] = 0.0;
                }
                leaf_grad[n_params..(n_params + n_hoisted)].fill(0.0);
                let g = eff_pdf.eval_unnorm_and_grad(x, eff_params, leaf_grad);
                for (off, hgrad) in hoisted_grads.iter().enumerate() {
                    let adj = leaf_grad[n_params + off];
                    if adj != 0.0 {
                        accum_sparse(hgrad, adj, leaf_grad);
                    }
                }
                let p = g * (*inv_z);
                let fac = scale * (*inv_z);
                for (slot, &idx) in self.active.iter().enumerate() {
                    if let Some(dst) = grad_out.get_mut(idx) {
                        *dst += fac * (leaf_grad[idx] - p * z_grad[slot]);
                    }
                }
                Ok(p)
            }
            PreparedKind::Generic {
                pdf,
                args,
                const_norm,
            } => {
                if let Some(cn) = const_norm {
                    if !want_grad {
                        let PreparedScratch {
                            expr_scratch,
                            expr_args,
                            expr_local_grad,
                            ..
                        } = scratch;
                        let g = eval_generic_unnorm(
                            pdf,
                            args,
                            x,
                            self.params,
                            false,
                            expr_scratch,
                            expr_args,
                            expr_local_grad,
                            &mut [],
                        );
                        return Ok(g * cn.inv_z);
                    }
                    let (leaf_grad, expr_scratch, expr_args, expr_local_grad) =
                        scratch.split_for_generic(self.params.len());
                    for &idx in &self.active {
                        leaf_grad[idx] = 0.0;
                    }
                    let g = eval_generic_unnorm(
                        pdf,
                        args,
                        x,
                        self.params,
                        true,
                        expr_scratch,
                        expr_args,
                        expr_local_grad,
                        leaf_grad,
                    );
                    let p = g * cn.inv_z;
                    let fac = scale * cn.inv_z;
                    for (slot, &idx) in self.active.iter().enumerate() {
                        if let Some(dst) = grad_out.get_mut(idx) {
                            *dst += fac * (leaf_grad[idx] - p * cn.z_grad[slot]);
                        }
                    }
                    Ok(p)
                } else if !want_grad {
                    let PreparedScratch {
                        expr_scratch,
                        expr_args,
                        expr_local_grad,
                        ..
                    } = scratch;
                    let val = eval_generic_unnorm(
                        pdf,
                        args,
                        x,
                        self.params,
                        false,
                        expr_scratch,
                        expr_args,
                        expr_local_grad,
                        &mut [],
                    );
                    let z = pdf.integral_and_grad_at(x, self.domain, self.params, &mut [])?;
                    if !z.is_finite() || z <= 0.0 {
                        return Err(format!("PDF has non-positive normalization integral {z}"));
                    }
                    Ok(val / z)
                } else {
                    let mut gx = scratch.take_frame(self.params.len());
                    let mut gz = scratch.take_frame(self.params.len());
                    for &idx in &self.active {
                        gx[idx] = 0.0;
                        gz[idx] = 0.0;
                    }
                    let val = eval_generic_unnorm(
                        pdf,
                        args,
                        x,
                        self.params,
                        true,
                        &mut scratch.expr_scratch,
                        &mut scratch.expr_args,
                        &mut scratch.expr_local_grad,
                        &mut gx,
                    );
                    let z = match pdf.integral_and_grad_at(x, self.domain, self.params, &mut gz) {
                        Ok(zv) if zv.is_finite() && zv > 0.0 => zv,
                        Ok(zv) => {
                            scratch.return_frame(gx);
                            scratch.return_frame(gz);
                            return Err(format!("PDF has non-positive normalization integral {zv}"));
                        }
                        Err(e) => {
                            scratch.return_frame(gx);
                            scratch.return_frame(gz);
                            return Err(e);
                        }
                    };
                    let p = val / z;
                    let fac = scale / z;
                    for &idx in &self.active {
                        if let Some(dst) = grad_out.get_mut(idx) {
                            *dst += fac * (gx[idx] - p * gz[idx]);
                        }
                    }
                    scratch.return_frame(gx);
                    scratch.return_frame(gz);
                    Ok(p)
                }
            }
            PreparedKind::DynamicLeaf { rewritten, slots } => {
                let n_params = self.params.len();
                let total_len = n_params + slots.len();
                if scratch.dyn_params.len() < total_len {
                    scratch.dyn_params.resize(total_len, 0.0);
                }
                for &idx in &self.active {
                    scratch.dyn_params[idx] = self.params[idx];
                }
                for (off, slot) in slots.iter().enumerate() {
                    scratch.dyn_params[n_params + off] = match slot {
                        DynamicVirtualSlot::Hoisted { val, .. } => *val,
                        DynamicVirtualSlot::Dynamic(r) => r.eval_at(x, self.params),
                    };
                }
                if !want_grad {
                    let eff_params = &scratch.dyn_params[..total_len];
                    let val = rewritten.eval_unnorm_and_grad(x, eff_params, &mut []);
                    let z = rewritten.integral_and_grad_at(x, self.domain, eff_params, &mut [])?;
                    if !z.is_finite() || z <= 0.0 {
                        return Err(format!("PDF has non-positive normalization integral {z}"));
                    }
                    return Ok(val / z);
                }
                let mut gx = scratch.take_frame(total_len);
                let mut gz = scratch.take_frame(total_len);
                for &idx in &self.active {
                    gx[idx] = 0.0;
                    gz[idx] = 0.0;
                }
                for s in n_params..total_len {
                    gx[s] = 0.0;
                    gz[s] = 0.0;
                }
                let val = rewritten.eval_unnorm_and_grad(x, &scratch.dyn_params[..total_len], &mut gx);
                let z = match rewritten.integral_and_grad_at(
                    x,
                    self.domain,
                    &scratch.dyn_params[..total_len],
                    &mut gz,
                ) {
                    Ok(zv) if zv.is_finite() && zv > 0.0 => zv,
                    Ok(zv) => {
                        scratch.return_frame(gx);
                        scratch.return_frame(gz);
                        return Err(format!("PDF has non-positive normalization integral {zv}"));
                    }
                    Err(e) => {
                        scratch.return_frame(gx);
                        scratch.return_frame(gz);
                        return Err(e);
                    }
                };
                let p = val / z;
                let fac = scale / z;
                for &idx in &self.active {
                    if let Some(dst) = grad_out.get_mut(idx) {
                        *dst += fac * (gx[idx] - p * gz[idx]);
                    }
                }
                for (off, slot) in slots.iter().enumerate() {
                    let adj = fac * (gx[n_params + off] - p * gz[n_params + off]);
                    if adj != 0.0 {
                        match slot {
                            DynamicVirtualSlot::Hoisted { grad, .. } => {
                                accum_sparse(grad, adj, grad_out);
                            }
                            DynamicVirtualSlot::Dynamic(r) => {
                                r.accum_grad_at_with_scratch(
                                    x,
                                    self.params,
                                    adj,
                                    grad_out,
                                    &mut scratch.expr_scratch,
                                );
                            }
                        }
                    }
                }
                scratch.return_frame(gx);
                scratch.return_frame(gz);
                Ok(p)
            }
            PreparedKind::Add {
                mode,
                weights,
                inv_total_yield,
                f_vals,
                pref,
                coeff_grads,
                children,
            } => {
                let n = children.len();
                let mut stack_p = [0.0_f64; 16];
                let use_stack = n <= stack_p.len();
                let add_base = scratch.add_vals.len();
                if !use_stack {
                    scratch.add_vals.resize(add_base + n, 0.0);
                }

                let mut total = 0.0_f64;
                for k in 0..n {
                    let wk = weights[k];
                    let child_scale = if want_grad { scale * wk } else { 0.0 };
                    let pk_res = children[k].eval_scaled_and_accum_grad(
                        x,
                        child_scale,
                        scratch,
                        grad_out,
                    );
                    let pk = match pk_res {
                        Ok(v) => v,
                        Err(e) => {
                            if !use_stack {
                                scratch.add_vals.truncate(add_base);
                            }
                            return Err(e);
                        }
                    };
                    if use_stack {
                        stack_p[k] = pk;
                    } else {
                        scratch.add_vals[add_base + k] = pk;
                    }
                    total += wk * pk;
                }

                if want_grad {
                    let comp_p: &[f64] = if use_stack {
                        &stack_p[..n]
                    } else {
                        &scratch.add_vals[add_base..add_base + n]
                    };
                    match mode {
                        AddMode::Fractions { recursive: false } => {
                            let v_last = comp_p[n - 1];
                            for (cg, &vk) in coeff_grads.iter().zip(comp_p.iter().take(n - 1)) {
                                accum_sparse(cg, scale * (vk - v_last), grad_out);
                            }
                        }
                        AddMode::Fractions { recursive: true } => {
                            if n > 1 {
                                let mut r_next = comp_p[n - 1];
                                for k in (0..(n - 1)).rev() {
                                    let df = scale * pref[k] * (comp_p[k] - r_next);
                                    accum_sparse(&coeff_grads[k], df, grad_out);
                                    r_next = f_vals[k] * comp_p[k] + (1.0 - f_vals[k]) * r_next;
                                }
                            }
                        }
                        AddMode::Extended => {
                            let s_inv_tot = scale * (*inv_total_yield);
                            for (cg, &vk) in coeff_grads.iter().zip(comp_p.iter()) {
                                accum_sparse(cg, s_inv_tot * (vk - total), grad_out);
                            }
                        }
                    }
                }
                if !use_stack {
                    scratch.add_vals.truncate(add_base);
                }
                Ok(total)
            }
            PreparedKind::ProdDisjoint { factors } => {
                let m = factors.len();
                if m == 0 {
                    return Ok(1.0);
                }
                if m == 1 {
                    return factors[0].eval_and_accum_grad(
                        x,
                        self.domain,
                        self.params,
                        if want_grad { scale } else { 0.0 },
                        scratch,
                        grad_out,
                    );
                }
                if !want_grad {
                    let mut prod = 1.0_f64;
                    for f in factors {
                        prod *= f.eval_and_accum_grad(
                            x,
                            self.domain,
                            self.params,
                            0.0,
                            scratch,
                            &mut [],
                        )?;
                    }
                    return Ok(prod);
                }

                let val_base = scratch.prod_vals.len();
                let grad_base = scratch.prod_grads.len();
                let mut factor_grad_lens = [0usize; 16];
                let mut heap_lens = Vec::new();
                if m > factor_grad_lens.len() {
                    heap_lens.resize(m, 0);
                }

                for (i, f) in factors.iter().enumerate() {
                    let f_act = f.active_params();
                    let p_i = if f_act.is_empty() {
                        f.eval_and_accum_grad(x, self.domain, self.params, 0.0, scratch, &mut [])
                    } else {
                        let mut frame = scratch.take_frame(self.params.len());
                        for &idx in f_act {
                            frame[idx] = 0.0;
                        }
                        let res = f.eval_and_accum_grad(
                            x,
                            self.domain,
                            self.params,
                            1.0,
                            scratch,
                            &mut frame,
                        );
                        if res.is_ok() {
                            for &idx in f_act {
                                scratch.prod_grads.push(frame[idx]);
                            }
                        }
                        scratch.return_frame(frame);
                        res
                    };
                    let val = match p_i {
                        Ok(v) => v,
                        Err(e) => {
                            scratch.prod_vals.truncate(val_base);
                            scratch.prod_grads.truncate(grad_base);
                            return Err(e);
                        }
                    };
                    scratch.prod_vals.push(val);
                    if m <= factor_grad_lens.len() {
                        factor_grad_lens[i] = f_act.len();
                    } else {
                        heap_lens[i] = f_act.len();
                    }
                }

                // Exact prefix/suffix product rule without 0/0 division.
                let mut pref_stack = [1.0_f64; 16];
                let mut pref_heap;
                let pref: &mut [f64] = if m <= pref_stack.len() {
                    &mut pref_stack[..m]
                } else {
                    pref_heap = vec![1.0_f64; m];
                    &mut pref_heap
                };
                for i in 1..m {
                    pref[i] = pref[i - 1] * scratch.prod_vals[val_base + i - 1];
                }
                let mut suff = 1.0_f64;
                let mut cursor = scratch.prod_grads.len();
                for i in (0..m).rev() {
                    let k_len = if m <= factor_grad_lens.len() {
                        factor_grad_lens[i]
                    } else {
                        heap_lens[i]
                    };
                    cursor -= k_len;
                    let other = scale * pref[i] * suff;
                    if other != 0.0 && k_len > 0 {
                        let f_act = factors[i].active_params();
                        for (slot, &idx) in f_act.iter().enumerate() {
                            if let Some(dst) = grad_out.get_mut(idx) {
                                *dst += other * scratch.prod_grads[cursor + slot];
                            }
                        }
                    }
                    suff *= scratch.prod_vals[val_base + i];
                }
                scratch.prod_vals.truncate(val_base);
                scratch.prod_grads.truncate(grad_base);
                Ok(suff)
            }
            PreparedKind::ProdGrouped { prod, groups } => {
                let m = groups.len();
                if m == 0 {
                    return Ok(1.0);
                }
                if !want_grad {
                    let mut total = 1.0_f64;
                    for g in groups {
                        total *= self.eval_prod_group(prod, g, x, 0.0, scratch, &mut [])?;
                    }
                    return Ok(total);
                }
                if m == 1 {
                    return self.eval_prod_group(prod, &groups[0], x, scale, scratch, grad_out);
                }

                let val_base = scratch.prod_vals.len();
                let grad_base = scratch.prod_grads.len();
                let mut g_lens = Vec::with_capacity(m);
                for g in groups {
                    let g_act = g.active_params();
                    let p_g = if g_act.is_empty() {
                        self.eval_prod_group(prod, g, x, 0.0, scratch, &mut [])
                    } else {
                        let mut frame = scratch.take_frame(self.params.len());
                        for &idx in g_act {
                            frame[idx] = 0.0;
                        }
                        let res = self.eval_prod_group(prod, g, x, 1.0, scratch, &mut frame);
                        if res.is_ok() {
                            for &idx in g_act {
                                scratch.prod_grads.push(frame[idx]);
                            }
                        }
                        scratch.return_frame(frame);
                        res
                    };
                    let val = match p_g {
                        Ok(v) => v,
                        Err(e) => {
                            scratch.prod_vals.truncate(val_base);
                            scratch.prod_grads.truncate(grad_base);
                            return Err(e);
                        }
                    };
                    scratch.prod_vals.push(val);
                    g_lens.push(g_act.len());
                }

                let mut pref = vec![1.0_f64; m];
                for i in 1..m {
                    pref[i] = pref[i - 1] * scratch.prod_vals[val_base + i - 1];
                }
                let mut suff = 1.0_f64;
                let mut cursor = scratch.prod_grads.len();
                for i in (0..m).rev() {
                    let k_len = g_lens[i];
                    cursor -= k_len;
                    let other = scale * pref[i] * suff;
                    if other != 0.0 && k_len > 0 {
                        let g_act = groups[i].active_params();
                        for (slot, &idx) in g_act.iter().enumerate() {
                            if let Some(dst) = grad_out.get_mut(idx) {
                                *dst += other * scratch.prod_grads[cursor + slot];
                            }
                        }
                    }
                    suff *= scratch.prod_vals[val_base + i];
                }
                scratch.prod_vals.truncate(val_base);
                scratch.prod_grads.truncate(grad_base);
                Ok(suff)
            }
            PreparedKind::ParametricShapeBin {
                obs_idx,
                bin_edges,
                bin_densities,
                bin_grads,
            } => {
                let nb = bin_densities.len();
                let xv = x.get(*obs_idx).copied().unwrap_or(f64::NAN);
                if !xv.is_finite() || xv < bin_edges[0] || xv > bin_edges[nb] {
                    return Ok(0.0);
                }
                let pos = bin_edges.partition_point(|&e| e <= xv);
                let b = if pos == 0 { 0 } else { (pos - 1).min(nb - 1) };
                if want_grad {
                    let n_act = self.active.len();
                    let row = &bin_grads[b * n_act..(b + 1) * n_act];
                    for (slot, &idx) in self.active.iter().enumerate() {
                        if let Some(dst) = grad_out.get_mut(idx) {
                            *dst += scale * row[slot];
                        }
                    }
                }
                Ok(bin_densities[b])
            }
            PreparedKind::SumTwoExp {
                obs_idx,
                a1,
                a2,
                fv,
                anch1,
                anch2,
                inv_i1,
                inv_i2,
                ratio1,
                ratio2,
                a1_grad,
                a2_grad,
                f_grad,
            } => {
                let xv = x.get(*obs_idx).copied().unwrap_or(f64::NAN);
                if !xv.is_finite() {
                    return Err("SumTwoExpPdf encountered non-finite observable".into());
                }
                let t1 = xv - *anch1;
                let t2 = xv - *anch2;
                let p1 = (*a1 * t1).exp() * (*inv_i1);
                let p2 = (*a2 * t2).exp() * (*inv_i2);
                let p = *fv * p1 + (1.0 - *fv) * p2;
                if want_grad {
                    accum_sparse(a1_grad, scale * (*fv) * p1 * (t1 - *ratio1), grad_out);
                    accum_sparse(
                        a2_grad,
                        scale * (1.0 - *fv) * p2 * (t2 - *ratio2),
                        grad_out,
                    );
                    accum_sparse(f_grad, scale * (p1 - p2), grad_out);
                }
                Ok(p)
            }
            PreparedKind::ModZ {
                obs_idx,
                a,
                b,
                c,
                m,
                w,
                bern_vals,
                bern_range,
                inv_z,
                z_grad,
                a_grad,
                b_grad,
                c_grad,
                m_grad,
                w_grad,
                bern_grads,
            } => {
                let xv = x.get(*obs_idx).copied().unwrap_or(f64::NAN);
                let nb = bern_vals.len();
                if want_grad && scratch.bern_grad.len() < nb {
                    scratch.bern_grad.resize(nb, 0.0);
                }
                let bg_slice: &mut [f64] = if want_grad {
                    &mut scratch.bern_grad[..nb]
                } else {
                    &mut []
                };
                let (val, [da, db, dc, dm, dw]) = ModZPdf::eval_core(
                    xv,
                    *a,
                    *b,
                    *c,
                    *m,
                    *w,
                    bern_vals,
                    *bern_range,
                    want_grad,
                    bg_slice,
                );
                let p = val * (*inv_z);
                if want_grad {
                    let fac = scale * (*inv_z);
                    accum_sparse(a_grad, fac * da, grad_out);
                    accum_sparse(b_grad, fac * db, grad_out);
                    accum_sparse(c_grad, fac * dc, grad_out);
                    accum_sparse(m_grad, fac * dm, grad_out);
                    accum_sparse(w_grad, fac * dw, grad_out);
                    for (bg_sparse, &dbi) in bern_grads.iter().zip(bg_slice.iter()) {
                        accum_sparse(bg_sparse, fac * dbi, grad_out);
                    }
                    let z_fac = fac * p;
                    for (slot, &idx) in self.active.iter().enumerate() {
                        if let Some(dst) = grad_out.get_mut(idx) {
                            *dst -= z_fac * z_grad[slot];
                        }
                    }
                }
                Ok(p)
            }
            PreparedKind::FftConv { obs_idx, entry } => {
                let xv = x.get(*obs_idx).copied().unwrap_or(f64::NAN);
                if !xv.is_finite() {
                    return Ok(0.0);
                }
                if want_grad {
                    Ok(entry.eval_scaled_and_accum_grad(xv, scale, grad_out))
                } else {
                    Ok(entry.eval(xv))
                }
            }
            PreparedKind::FastInterp2D {
                pdf,
                factors,
                u_bins,
                above_floor,
                inv_z,
                z_grad,
                morph_grads,
            } => {
                let xv = x.get(pdf.obs_x).copied().unwrap_or(f64::NAN);
                let yv = x.get(pdf.obs_y).copied().unwrap_or(f64::NAN);
                let (Some(ix), Some(iy)) = (
                    FastVerticalInterpHist2DPdf::find_axis_bin(&pdf.x_edges, xv),
                    FastVerticalInterpHist2DPdf::find_axis_bin(&pdf.y_edges, yv),
                ) else {
                    return Ok(0.0);
                };
                let b = ix * pdf.ny() + iy;
                let u = u_bins[b];
                let p = u * (*inv_z);
                if want_grad {
                    let fac = scale * (*inv_z);
                    if above_floor[b] {
                        if pdf.smooth_algo < 0 {
                            let fac_u = fac * u;
                            for (k, &(_, _, d_th_h)) in factors.iter().enumerate() {
                                let dl_dth = 0.5
                                    * (pdf.morph_diffs[k][b] + d_th_h * pdf.morph_sums[k][b]);
                                if dl_dth != 0.0 && dl_dth.is_finite() {
                                    accum_sparse(&morph_grads[k], fac_u * dl_dth, grad_out);
                                }
                            }
                        } else {
                            for (k, &(_, _, d_th_h)) in factors.iter().enumerate() {
                                let dv_dth = 0.5
                                    * (pdf.morph_diffs[k][b] + d_th_h * pdf.morph_sums[k][b]);
                                if dv_dth != 0.0 && dv_dth.is_finite() {
                                    accum_sparse(&morph_grads[k], fac * dv_dth, grad_out);
                                }
                            }
                        }
                    }
                    let z_fac = fac * p;
                    for (slot, &idx) in self.active.iter().enumerate() {
                        if let Some(dst) = grad_out.get_mut(idx) {
                            *dst -= z_fac * z_grad[slot];
                        }
                    }
                }
                Ok(p)
            }
            PreparedKind::Dynamic { pdf } => {
                self.eval_dynamic_helper(
                    want_grad,
                    scale,
                    scratch,
                    grad_out,
                    |g| pdf.eval_norm_and_grad(x, self.domain, self.params, g),
                )
            }
            PreparedKind::DynamicAdd { add } => {
                self.eval_dynamic_helper(
                    want_grad,
                    scale,
                    scratch,
                    grad_out,
                    |g| add.eval_norm_and_grad(x, self.domain, self.params, g),
                )
            }
            PreparedKind::DynamicSumTwoExp { pdf } => {
                self.eval_dynamic_helper(
                    want_grad,
                    scale,
                    scratch,
                    grad_out,
                    |g| pdf.eval_norm_and_grad(x, self.domain, self.params, g),
                )
            }
            PreparedKind::DynamicFftConv { pdf } => {
                self.eval_dynamic_helper(
                    want_grad,
                    scale,
                    scratch,
                    grad_out,
                    |g| pdf.eval_norm_and_grad(x, self.domain, self.params, g),
                )
            }
            PreparedKind::DynamicFastInterp2D { pdf } => {
                self.eval_dynamic_helper(
                    want_grad,
                    scale,
                    scratch,
                    grad_out,
                    |g| pdf.eval_norm_and_grad(x, self.domain, self.params, g),
                )
            }
        }
    }

    fn eval_dynamic_helper<F>(
        &self,
        want_grad: bool,
        scale: f64,
        scratch: &mut PreparedScratch,
        grad_out: &mut [f64],
        f: F,
    ) -> Result<f64, String>
    where
        F: FnOnce(&mut [f64]) -> Result<f64, String>,
    {
        if !want_grad {
            return f(&mut []);
        }
        if (scale - 1.0).abs() == 0.0 {
            return f(grad_out);
        }
        let mut frame = scratch.take_frame(self.params.len());
        for &idx in &self.active {
            frame[idx] = 0.0;
        }
        let res = f(&mut frame);
        if res.is_ok() {
            for &idx in &self.active {
                if let Some(dst) = grad_out.get_mut(idx) {
                    *dst += scale * frame[idx];
                }
            }
        }
        scratch.return_frame(frame);
        res
    }

    fn eval_prod_group(
        &self,
        prod: &ProdPdf,
        group: &PreparedProdGroup<'a>,
        x: &[f64],
        scale: f64,
        scratch: &mut PreparedScratch,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let want_grad = scale != 0.0 && !grad_out.is_empty();
        match group {
            PreparedProdGroup::Single(f) => {
                f.eval_and_accum_grad(x, self.domain, self.params, scale, scratch, grad_out)
            }
            PreparedProdGroup::OverlapConst {
                factors,
                inv_z,
                z_grad,
                active,
            } => {
                let m = factors.len();
                let do_grad = want_grad && !active.is_empty();
                if !do_grad {
                    let mut val = 1.0_f64;
                    for f in factors {
                        val *= f.eval_and_accum_grad(
                            x,
                            self.domain,
                            self.params,
                            scratch,
                            &mut [],
                        )?;
                    }
                    return Ok(val * (*inv_z));
                }

                let val_base = scratch.prod_vals.len();
                let grad_base = scratch.prod_grads.len();
                let mut f_lens = Vec::with_capacity(m);
                for f in factors {
                    let f_act = f.active_params();
                    let v_res = if f_act.is_empty() {
                        f.eval_and_accum_grad(x, self.domain, self.params, scratch, &mut [])
                    } else {
                        let mut frame = scratch.take_frame(self.params.len());
                        for &idx in f_act {
                            frame[idx] = 0.0;
                        }
                        let res = f.eval_and_accum_grad(
                            x,
                            self.domain,
                            self.params,
                            scratch,
                            &mut frame,
                        );
                        if res.is_ok() {
                            for &idx in f_act {
                                scratch.prod_grads.push(frame[idx]);
                            }
                        }
                        scratch.return_frame(frame);
                        res
                    };
                    let v = match v_res {
                        Ok(val) => val,
                        Err(e) => {
                            scratch.prod_vals.truncate(val_base);
                            scratch.prod_grads.truncate(grad_base);
                            return Err(e);
                        }
                    };
                    scratch.prod_vals.push(v);
                    f_lens.push(f_act.len());
                }

                let mut pref = vec![1.0_f64; m];
                for i in 1..m {
                    pref[i] = pref[i - 1] * scratch.prod_vals[val_base + i - 1];
                }
                let mut suff = 1.0_f64;
                let mut cursor = scratch.prod_grads.len();
                let fac = scale * (*inv_z);
                for i in (0..m).rev() {
                    let k_len = f_lens[i];
                    cursor -= k_len;
                    let other = fac * pref[i] * suff;
                    if other != 0.0 && k_len > 0 {
                        let f_act = factors[i].active_params();
                        for (slot, &idx) in f_act.iter().enumerate() {
                            if let Some(dst) = grad_out.get_mut(idx) {
                                *dst += other * scratch.prod_grads[cursor + slot];
                            }
                        }
                    }
                    suff *= scratch.prod_vals[val_base + i];
                }
                scratch.prod_vals.truncate(val_base);
                scratch.prod_grads.truncate(grad_base);
                let p = suff * (*inv_z);
                let z_fac = fac * p;
                for (slot, &idx) in active.iter().enumerate() {
                    if let Some(dst) = grad_out.get_mut(idx) {
                        *dst -= z_fac * z_grad[slot];
                    }
                }
                Ok(p)
            }
            PreparedProdGroup::OverlapDynamic { group, oi, active } => {
                let do_grad = want_grad && !active.is_empty();
                if !do_grad {
                    let val = prod.eval_group_unnorm_and_grad(
                        group,
                        x,
                        self.domain,
                        self.params,
                        &mut [],
                    )?;
                    let z = prod.integrate_group_1d(
                        group,
                        *oi,
                        x,
                        self.domain,
                        self.params,
                        &mut [],
                    )?;
                    if !z.is_finite() || z <= 0.0 {
                        return Err(format!("overlapping ProdPdf group has non-positive integral {z}"));
                    }
                    return Ok(val / z);
                }
                let mut gx = scratch.take_frame(self.params.len());
                let mut gz = scratch.take_frame(self.params.len());
                for &idx in active {
                    gx[idx] = 0.0;
                    gz[idx] = 0.0;
                }
                let val_res = prod.eval_group_unnorm_and_grad(
                    group,
                    x,
                    self.domain,
                    self.params,
                    &mut gx,
                );
                let z_res = match val_res {
                    Ok(_) => prod.integrate_group_1d(
                        group,
                        *oi,
                        x,
                        self.domain,
                        self.params,
                        &mut gz,
                    ),
                    Err(e) => {
                        scratch.return_frame(gx);
                        scratch.return_frame(gz);
                        return Err(e);
                    }
                };
                let (val, z) = match (val_res, z_res) {
                    (Ok(v), Ok(zv)) => (v, zv),
                    (_, Err(e)) | (Err(e), _) => {
                        scratch.return_frame(gx);
                        scratch.return_frame(gz);
                        return Err(e);
                    }
                };
                if !z.is_finite() || z <= 0.0 {
                    scratch.return_frame(gx);
                    scratch.return_frame(gz);
                    return Err(format!("overlapping ProdPdf group has non-positive integral {z}"));
                }
                let p = val / z;
                let fac = scale / z;
                for &idx in active {
                    if let Some(dst) = grad_out.get_mut(idx) {
                        *dst += fac * (gx[idx] - p * gz[idx]);
                    }
                }
                scratch.return_frame(gx);
                scratch.return_frame(gz);
                Ok(p)
            }
        }
    }

    /// Single-source-of-truth batch log-likelihood evaluator backing [`Pdf::eval_log_norm_batch`]
    /// (`PDF-07`, `PDF-17`, `PDF-18`).
    pub fn eval_log_norm_batch(
        &self,
        columns: &[&[f64]],
        weights: Option<&[f64]>,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let n_events = validate_batch_columns(columns, weights)?;
        if n_events == 0 {
            return Ok(0.0);
        }
        let want_grad = !grad_out.is_empty() && !self.active.is_empty();
        let mut x_buf = vec![0.0_f64; columns.len()];
        let mut scratch = PreparedScratch::new(self.params.len());

        // Fast specialized single-pass loops for constant-norm Gaussian and Exponential
        // (defer grad Z subtraction until once after the event loop).
        if let PreparedKind::Gaussian {
            obs_idx,
            mu,
            inv_sigma,
            z,
            ln_z,
            z_grad,
            mean_grad,
            sigma_grad,
            ..
        } = &self.kind
        {
            let Some(&col) = columns.get(*obs_idx) else {
                return Err("non-positive unnormalized PDF value 0 at event 0".into());
            };
            let mut total_ll = 0.0_f64;
            let mut sum_w = 0.0_f64;
            for (e, &xv) in col.iter().enumerate() {
                let we = weights.map_or(1.0, |w| w[e]);
                if !xv.is_finite() {
                    return Err(format!("non-positive unnormalized PDF value 0 at event {e}"));
                }
                let t = (xv - *mu) * (*inv_sigma);
                let g = (-0.5 * t * t).exp();
                if !g.is_finite() || g <= 0.0 {
                    return Err(format!(
                        "non-positive unnormalized PDF value {g} at event {e}"
                    ));
                }
                total_ll += we * (-0.5 * t * t - *ln_z);
                sum_w += we;
                if want_grad && we != 0.0 {
                    let t_inv_s = t * (*inv_sigma);
                    accum_sparse(mean_grad, we * t_inv_s, grad_out);
                    accum_sparse(sigma_grad, we * t * t_inv_s, grad_out);
                }
            }
            if want_grad {
                let fac = sum_w / *z;
                for (slot, &idx) in self.active.iter().enumerate() {
                    if let Some(dst) = grad_out.get_mut(idx) {
                        *dst -= fac * z_grad[slot];
                    }
                }
            }
            return Ok(total_ll);
        }

        if let PreparedKind::Exponential {
            obs_idx,
            lam,
            z,
            ln_z,
            z_grad,
            lam_grad,
            ..
        } = &self.kind
        {
            let Some(&col) = columns.get(*obs_idx) else {
                return Err("non-positive unnormalized PDF value 0 at event 0".into());
            };
            let mut total_ll = 0.0_f64;
            let mut sum_w = 0.0_f64;
            for (e, &xv) in col.iter().enumerate() {
                let we = weights.map_or(1.0, |w| w[e]);
                if !xv.is_finite() {
                    return Err(format!("non-positive unnormalized PDF value 0 at event {e}"));
                }
                let lx = *lam * xv;
                let g = lx.exp();
                if !g.is_finite() || g <= 0.0 {
                    return Err(format!(
                        "non-positive unnormalized PDF value {g} at event {e}"
                    ));
                }
                total_ll += we * (lx - *ln_z);
                sum_w += we;
                if want_grad && we != 0.0 {
                    accum_sparse(lam_grad, we * xv, grad_out);
                }
            }
            if want_grad {
                let fac = sum_w / *z;
                for (slot, &idx) in self.active.iter().enumerate() {
                    if let Some(dst) = grad_out.get_mut(idx) {
                        *dst -= fac * z_grad[slot];
                    }
                }
            }
            return Ok(total_ll);
        }

        // Fast specialized single-pass loop for constant-norm leaf PDFs (defers grad Z subtraction
        // until once after the event loop).
        if let PreparedKind::Leaf {
            pdf,
            hoisted,
            z,
            ln_z,
            z_grad,
            ..
        } = &self.kind
        {
            let (eff_pdf, eff_params, hoisted_grads): (&Pdf, &[f64], &[SparseGrad]) =
                match hoisted {
                    Some(h) => (&h.pdf, h.eff_params(self.params), &h.hoisted_grads),
                    None => (pdf, self.params, &[]),
                };
            let n_params = self.params.len();
            let n_hoisted = hoisted_grads.len();
            let mut total_ll = 0.0_f64;
            let mut sum_w = 0.0_f64;
            for e in 0..n_events {
                let we = weights.map_or(1.0, |w| w[e]);
                for (c, col) in columns.iter().enumerate() {
                    x_buf[c] = col[e];
                }
                if want_grad && we != 0.0 {
                    let leaf_grad = scratch.leaf_grad_mut(n_params + n_hoisted);
                    for &idx in &self.active {
                        leaf_grad[idx] = 0.0;
                    }
                    leaf_grad[n_params..(n_params + n_hoisted)].fill(0.0);
                    let g = eff_pdf.eval_unnorm_and_grad(&x_buf, eff_params, leaf_grad);
                    if !g.is_finite() || g <= 0.0 {
                        return Err(format!(
                            "non-positive unnormalized PDF value {g} at event {e}"
                        ));
                    }
                    for (off, hgrad) in hoisted_grads.iter().enumerate() {
                        let adj = leaf_grad[n_params + off];
                        if adj != 0.0 {
                            accum_sparse(hgrad, adj, leaf_grad);
                        }
                    }
                    total_ll += we * (g.ln() - *ln_z);
                    sum_w += we;
                    let fac = we / g;
                    for &idx in &self.active {
                        if let Some(dst) = grad_out.get_mut(idx) {
                            *dst += fac * leaf_grad[idx];
                        }
                    }
                } else {
                    let g = eff_pdf.eval_unnorm_and_grad(&x_buf, eff_params, &mut []);
                    if !g.is_finite() || g <= 0.0 {
                        return Err(format!(
                            "non-positive unnormalized PDF value {g} at event {e}"
                        ));
                    }
                    total_ll += we * (g.ln() - *ln_z);
                    sum_w += we;
                }
            }
            if want_grad {
                let fac = sum_w / *z;
                for (slot, &idx) in self.active.iter().enumerate() {
                    if let Some(dst) = grad_out.get_mut(idx) {
                        *dst -= fac * z_grad[slot];
                    }
                }
            }
            return Ok(total_ll);
        }

        // Fast specialized single-pass loop for constant-norm GenericPdf (zero per-event allocs).
        if let PreparedKind::Generic {
            pdf,
            args,
            const_norm: Some(cn),
        } = &self.kind
        {
            let mut total_ll = 0.0_f64;
            let mut sum_w = 0.0_f64;
            for e in 0..n_events {
                let we = weights.map_or(1.0, |w| w[e]);
                for (c, col) in columns.iter().enumerate() {
                    x_buf[c] = col[e];
                }
                if want_grad && we != 0.0 {
                    let (leaf_grad, expr_scratch, expr_args, expr_local_grad) =
                        scratch.split_for_generic(self.params.len());
                    for &idx in &self.active {
                        leaf_grad[idx] = 0.0;
                    }
                    let g = eval_generic_unnorm(
                        pdf,
                        args,
                        &x_buf,
                        self.params,
                        true,
                        expr_scratch,
                        expr_args,
                        expr_local_grad,
                        leaf_grad,
                    );
                    if !g.is_finite() || g <= 0.0 {
                        return Err(format!(
                            "non-positive unnormalized PDF value {g} at event {e}"
                        ));
                    }
                    total_ll += we * (g.ln() - cn.ln_z);
                    sum_w += we;
                    let fac = we / g;
                    for &idx in &self.active {
                        if let Some(dst) = grad_out.get_mut(idx) {
                            *dst += fac * leaf_grad[idx];
                        }
                    }
                } else {
                    let PreparedScratch {
                        expr_scratch,
                        expr_args,
                        expr_local_grad,
                        ..
                    } = &mut scratch;
                    let g = eval_generic_unnorm(
                        pdf,
                        args,
                        &x_buf,
                        self.params,
                        false,
                        expr_scratch,
                        expr_args,
                        expr_local_grad,
                        &mut [],
                    );
                    if !g.is_finite() || g <= 0.0 {
                        return Err(format!(
                            "non-positive unnormalized PDF value {g} at event {e}"
                        ));
                    }
                    total_ll += we * (g.ln() - cn.ln_z);
                    sum_w += we;
                }
            }
            if want_grad {
                let fac = sum_w / cn.z;
                for (slot, &idx) in self.active.iter().enumerate() {
                    if let Some(dst) = grad_out.get_mut(idx) {
                        *dst -= fac * cn.z_grad[slot];
                    }
                }
            }
            return Ok(total_ll);
        }

        // General single-pass loop for Add, nested Add, Prod, ParametricShapeBin, SumTwoExp, ModZ,
        // FftConv, FastVerticalInterpHist2D, and Dynamic PDFs.
        let mut total_ll = 0.0_f64;
        let mut ev_grad = if want_grad {
            vec![0.0_f64; self.params.len()]
        } else {
            Vec::new()
        };
        for e in 0..n_events {
            let we = weights.map_or(1.0, |w| w[e]);
            for (c, col) in columns.iter().enumerate() {
                x_buf[c] = col[e];
            }
            if want_grad && we != 0.0 {
                for &idx in &self.active {
                    ev_grad[idx] = 0.0;
                }
                let p =
                    self.eval_scaled_and_accum_grad(&x_buf, 1.0, &mut scratch, &mut ev_grad)?;
                if !p.is_finite() || p <= 0.0 {
                    return Err(format!("non-positive normalized PDF value {p} at event {e}"));
                }
                total_ll += we * p.ln();
                let fac = we / p;
                for &idx in &self.active {
                    if let Some(dst) = grad_out.get_mut(idx) {
                        *dst += fac * ev_grad[idx];
                    }
                }
            } else {
                let p = self.eval(&x_buf, &mut scratch)?;
                if !p.is_finite() || p <= 0.0 {
                    return Err(format!("non-positive normalized PDF value {p} at event {e}"));
                }
                total_ll += we * p.ln();
            }
        }
        Ok(total_ll)
    }
}

// Compile-time thread-safety guarantee for Stage 3B parallel consumers.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync + Clone + std::fmt::Debug>() {}
    fn assert_send_sync_ref<T: Send + Sync>() {}
    assert_send_sync::<ParamRef>();
    assert_send_sync::<Pdf>();
    assert_send_sync_ref::<PreparedPdf<'_>>();
};
