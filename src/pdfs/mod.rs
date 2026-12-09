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
    Exponential, FastVerticalInterpHist2DPdf, Gamma, Gaussian, Landau, Laurent, ModZPdf, Poisson,
    PowerLaw, SumExp, SumTwoExpPdf, Uniform, Voigtian,
};
pub use combinators::{
    AddMode, AddPdf, GenericArg, GenericPdf, HistInterpolation, HistPdf, ParametricHistPdf,
    ParametricShapeBinPdf, ProdFactor, ProdPdf,
};
pub use fft_conv::{
    fft_radix2, ifft_radix2, normalize_fft_bins, BufferStrategy, Complex, FftConvPdf,
    DEFAULT_BUFFER_FRACTION, DEFAULT_FFT_BINS, MAX_BUFFER_FRACTION, MAX_FFT_BINS, MIN_FFT_BINS,
};

use crate::fit::Rng;
use crate::formula::Expr;
use crate::morph::{Extrapolation, Spline1D, Spline1DKind};

use analytic::domain_1d;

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
                theta_ref.accum_grad_at(x, params, adj * dv_dth, grad_out);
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

    /// Whether this parameter expression depends on any observable coordinate `x[...]`.
    pub fn uses_obs(&self) -> bool {
        let mut obs = Vec::new();
        self.collect_obs(&mut obs);
        !obs.is_empty()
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
            | Self::QuadSum(_) => {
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
                let (_, local_grad) = expr.eval_grad(args);
                for (&idx, &dg) in indices.iter().zip(&local_grad) {
                    if dg != 0.0 {
                        if let Some(slot) = grad_out.get_mut(idx) {
                            *slot += adjoint * dg;
                        }
                    }
                }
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
                let (_, local_grad) = expr.eval_grad(args);
                for (b, &dg) in bindings.iter().zip(&local_grad) {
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
                    arg.accum_grad_at(x, params, adjoint * deriv, grad_out);
                }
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
                let (_, local_grad) = expr.eval_grad(args);
                for (c, &dg) in children.iter().zip(&local_grad) {
                    if dg != 0.0 && dg.is_finite() {
                        c.accum_grad_at(x, params, adjoint * dg, grad_out);
                    }
                }
            }
            Self::VerticalMorph(vm) => vm.accum_grad_at(x, params, adjoint, grad_out),
            Self::SumClamped { terms, min_val } => {
                let mut total = 0.0_f64;
                for t in terms {
                    total += t.eval_at(x, params);
                }
                if total.is_finite() && total > *min_val {
                    for t in terms {
                        t.accum_grad_at(x, params, adjoint, grad_out);
                    }
                }
            }
            Self::QuadSum(terms) => {
                let mut vals = Vec::with_capacity(terms.len());
                let mut sum2 = 0.0_f64;
                for (c_ref, err) in terms {
                    let c = c_ref.eval_at(x, params);
                    let v = c * (*err);
                    sum2 += v * v;
                    vals.push(c);
                }
                if sum2 > 0.0 && sum2.is_finite() {
                    let inv_s = adjoint / sum2.sqrt();
                    for ((c_ref, err), c) in terms.iter().zip(vals) {
                        let fac = inv_s * c * (*err) * (*err);
                        if fac != 0.0 && fac.is_finite() {
                            c_ref.accum_grad_at(x, params, fac, grad_out);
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
        }
    }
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
            return Err(format!("PDF has non-positive normalization integral {z}"));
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

    /// Vectorized batch log-likelihood evaluation for unbinned EML fits:
    /// computes $\sum_{e=0}^{N-1} w_e \ln p(\vec{x}_e; \theta)$ and accumulates
    /// $\nabla_\theta \sum_e w_e \ln p(\vec{x}_e; \theta)$ into `grad_out`.
    ///
    /// Normalization integrals $Z(\theta)$ and $\nabla_\theta Z(\theta)$ are computed **ONCE**
    /// outside the event loop!
    pub fn eval_log_norm_batch(
        &self,
        columns: &[&[f64]],
        domain: &[(f64, f64)],
        params: &[f64],
        weights: Option<&[f64]>,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        match self {
            Self::Add(p) => p.eval_log_norm_batch(columns, domain, params, weights, grad_out),
            Self::Prod(p) => p.eval_log_norm_batch(columns, domain, params, weights, grad_out),
            Self::ParametricShapeBin(p) => {
                p.eval_log_norm_batch(columns, domain, params, weights, grad_out)
            }
            Self::ParametricHist(p) => {
                p.eval_log_norm_batch(columns, domain, params, weights, grad_out)
            }
            Self::FftConv(p) => p.eval_log_norm_batch(columns, domain, params, weights, grad_out),
            Self::FastVerticalInterpHist2D(p) => {
                p.eval_log_norm_batch(columns, domain, params, weights, grad_out)
            }
            Self::SumTwoExp(p) => p.eval_log_norm_batch(columns, domain, params, weights, grad_out),
            Self::ModZ(p) if !p.bern_coeffs.is_empty() && (p.xmin.is_none() || p.xmax.is_none()) => {
                let n_events = validate_batch_columns(columns, weights)?;
                if n_events == 0 {
                    return Ok(0.0);
                }
                let (lo, hi) = domain_1d(domain, p.obs_idx)?;
                let want_grad = !grad_out.is_empty();
                let mut z_grad = if want_grad {
                    vec![0.0_f64; grad_out.len()]
                } else {
                    Vec::new()
                };
                let z = p.integral_and_grad_at(&[], domain, params, &mut z_grad)?;
                if !z.is_finite() || z <= 0.0 {
                    return Err(format!("ModZPdf has non-positive normalization integral {z}"));
                }
                let ln_z = z.ln();
                let mut total_ll = 0.0_f64;
                let mut sum_w = 0.0_f64;
                let mut x_buf = vec![0.0_f64; columns.len()];
                let mut g_scratch = if want_grad {
                    vec![0.0_f64; grad_out.len()]
                } else {
                    Vec::new()
                };
                for e in 0..n_events {
                    let we = weights.map_or(1.0, |w| w[e]);
                    for (c, col) in columns.iter().enumerate() {
                        x_buf[c] = col[e];
                    }
                    g_scratch.fill(0.0);
                    let g = p.eval_at_range(&x_buf, params, Some((lo, hi)), &mut g_scratch);
                    if !g.is_finite() || g <= 0.0 {
                        return Err(format!("non-positive ModZPdf value {g} at event {e}"));
                    }
                    total_ll += we * (g.ln() - ln_z);
                    sum_w += we;
                    if want_grad {
                        let fac = we / g;
                        for (dst, &src) in grad_out.iter_mut().zip(&g_scratch) {
                            *dst += fac * src;
                        }
                    }
                }
                if want_grad {
                    let fac = sum_w / z;
                    for (dst, &zg) in grad_out.iter_mut().zip(&z_grad) {
                        *dst -= fac * zg;
                    }
                }
                Ok(total_ll)
            }
            _ => {
                let n_events = validate_batch_columns(columns, weights)?;
                if n_events == 0 {
                    return Ok(0.0);
                }
                let want_grad = !grad_out.is_empty();
                let mut z_grad = if want_grad {
                    vec![0.0_f64; grad_out.len()]
                } else {
                    Vec::new()
                };
                let z = self.integral_and_grad(domain, params, &mut z_grad)?;
                if !z.is_finite() || z <= 0.0 {
                    return Err(format!("PDF has non-positive normalization integral {z}"));
                }
                let ln_z = z.ln();
                let mut total_ll = 0.0_f64;
                let mut sum_w = 0.0_f64;
                let mut x_buf = vec![0.0_f64; columns.len()];
                let mut g_scratch = if want_grad {
                    vec![0.0_f64; grad_out.len()]
                } else {
                    Vec::new()
                };

                for e in 0..n_events {
                    let we = weights.map_or(1.0, |w| w[e]);
                    for (c, col) in columns.iter().enumerate() {
                        x_buf[c] = col[e];
                    }
                    if want_grad {
                        g_scratch.fill(0.0);
                        let g = self.eval_unnorm_and_grad(&x_buf, params, &mut g_scratch);
                        if !g.is_finite() || g <= 0.0 {
                            return Err(format!(
                                "non-positive unnormalized PDF value {g} at event {e}"
                            ));
                        }
                        total_ll += we * (g.ln() - ln_z);
                        sum_w += we;
                        let fac = we / g;
                        for (dst, &src) in grad_out.iter_mut().zip(&g_scratch) {
                            *dst += fac * src;
                        }
                    } else {
                        let g = self.eval_unnorm_and_grad(&x_buf, params, &mut []);
                        if !g.is_finite() || g <= 0.0 {
                            return Err(format!(
                                "non-positive unnormalized PDF value {g} at event {e}"
                            ));
                        }
                        total_ll += we * (g.ln() - ln_z);
                    }
                }
                if want_grad {
                    let fac = sum_w / z;
                    for (dst, &zg) in grad_out.iter_mut().zip(&z_grad) {
                        *dst -= fac * zg;
                    }
                }
                Ok(total_ll)
            }
        }
    }

    /// Compute exact normalized per-bin probabilities $p_b(\theta) = \frac{I_b(\theta)}{\sum_j I_j(\theta)}$
    /// and their exact parameter gradients $\partial p_b / \partial\theta_j$ over arbitrary variable
    /// `edges` (length $B + 1$).
    pub fn bin_integrals_and_grad(
        &self,
        edges: &[f64],
        params: &[f64],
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
        let mut raw_g = Vec::with_capacity(n_bins);
        let mut total_i = 0.0_f64;
        let mut total_g = vec![0.0_f64; n_params];
        let mut dom = vec![(0.0, 1.0); oi + 1];

        for b in 0..n_bins {
            dom[oi] = (edges[b], edges[b + 1]);
            let mut gb = vec![0.0_f64; n_params];
            let ib = self.integral_and_grad(&dom, params, &mut gb)?;
            total_i += ib;
            for j in 0..n_params {
                total_g[j] += gb[j];
            }
            raw_i.push(ib);
            raw_g.push(gb);
        }

        if !total_i.is_finite() || total_i <= 0.0 {
            return Err(format!(
                "bin_integrals_and_grad total integral must be > 0, got {total_i}"
            ));
        }
        let inv_tot = 1.0 / total_i;
        let mut probs = Vec::with_capacity(n_bins);
        let mut grads = Vec::with_capacity(n_bins);
        for b in 0..n_bins {
            let pb = raw_i[b] * inv_tot;
            let mut dpb = vec![0.0_f64; n_params];
            for j in 0..n_params {
                dpb[j] = (raw_g[b][j] - pb * total_g[j]) * inv_tot;
            }
            probs.push(pb);
            grads.push(dpb);
        }
        Ok((probs, grads))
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
        }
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

// Compile-time thread-safety guarantee for Stage 3B parallel consumers.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync + Clone + std::fmt::Debug>() {}
    assert_send_sync::<ParamRef>();
    assert_send_sync::<Pdf>();
};
