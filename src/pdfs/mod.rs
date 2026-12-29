//! Pure-Rust (`#![forbid(unsafe_code)]`) differentiable analytic PDF library (`G2.04`) matching
//! CMS Combine / RooFit conventions.
//!
//! # Architecture
//! - [`special`]: pure-Rust Faddeeva $w(z)$ and $w'(z)$, `erf`/`erfc`/`erfcx`, exact steepest-descent
//!   Landau density/derivative/CDF, smooth exponential integrals, and 32/64-pt Gauss–Legendre +
//!   adaptive Gauss–Kronrod G7/K15 quadrature.
//! - [`analytic`]: 1D densities with a fixed number of parameters ([`Gaussian`], [`CrystalBall`],
//!   [`Voigtian`], [`Exponential`], ...), as functions of the parameter values that `leaf` chains
//!   to the global parameters, with closed-form or adaptive normalization integrals.
//! - `series`: sums over coefficients ([`SumExp`], [`Bernstein`], [`Chebychev`], [`Laurent`],
//!   [`Dijet`]) and [`Uniform`].
//! - `hist2d`: [`FastVerticalInterpHist2DPdf`].
//! - `binned`: [`HistPdf`], [`ParametricShapeBinPdf`] and [`ParametricHistPdf`].
//! - [`combinators`]: [`AddPdf`], [`ProdPdf`] and [`VerticalInterpPdf`].
//! - `generic`: [`GenericPdf`], formula densities normalized numerically after a peak search.
//! - [`ParamRef`]: parameters as expressions, including interpolated curves (`curve`) and morphed
//!   template bins (`template_morph`).
//! - [`Pdf`]: composable, `Clone + Debug + Send + Sync` AST with zero-allocation
//!   inner-loop gradient evaluation, fast batch log-likelihood evaluation ([`Pdf::eval_log_norm_batch`]),
//!   exact per-bin integration ([`Pdf::bin_integrals_and_grad`]), and deterministic sampling
//!   ([`Pdf::sample`]).

pub mod analytic;
mod binned;
pub mod combinators;
mod curve;
pub mod fft_conv;
pub(crate) mod generic;
mod hist2d;
mod leaf;
mod param_ref;
mod params;
mod prepared;
mod series;
pub mod special;
mod template_morph;

pub use analytic::{
    Argus, BifurGauss, BreitWigner, CrystalBall, DoubleCrystalBall, ExpPdf, Exponential, Gamma,
    Gaussian, Johnson, Landau, Lognormal, ModZPdf, Novosibirsk, Poisson, PowerLaw, PowerLawPdf,
    SumTwoExpPdf, Voigtian,
};
pub use binned::{HistInterpolation, HistPdf, ParametricHistPdf, ParametricShapeBinPdf};
pub use combinators::{AddMode, AddPdf, ProdFactor, ProdPdf, VerticalInterpPdf};
pub use curve::Spline1DCurve;
pub use fft_conv::{
    fft_radix2, ifft_radix2, normalize_fft_bins, BufferStrategy, Complex, FftConvPdf,
    DEFAULT_BUFFER_FRACTION, DEFAULT_FFT_BINS, MAX_BUFFER_FRACTION, MAX_FFT_BINS, MIN_FFT_BINS,
};
pub use generic::{GenericArg, GenericPdf};
pub use hist2d::FastVerticalInterpHist2DPdf;
pub use param_ref::{ParamRef, VarBinding};
pub use prepared::{PreparedPdf, PreparedScratch};
pub use series::{Bernstein, Chebychev, Dijet, Laurent, SumExp, Uniform};
pub use template_morph::{HorizontalMorphTable, VerticalMorphBin};

use crate::fit::Rng;

use binned::{check_increasing, normalized_bins};
use leaf::{domain_1d, LeafPdf};
use params::{match_analytic_leaf, ParamFields, PdfInput};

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

/// `dst += factor * src`, elementwise.
#[inline]
pub(crate) fn add_scaled(dst: &mut [f64], factor: f64, src: &[f64]) {
    for (dst, &src) in dst.iter_mut().zip(src) {
        *dst += factor * src;
    }
}

/// A gradient over many parameters that depends on few of them, so that quadrature only has to
/// carry those.
pub(crate) struct ActiveGrad {
    /// Sorted indices of the parameters that matter.
    active: Vec<usize>,
    /// Gradient in all parameters; only the `active` entries are ever non-zero.
    full: Vec<f64>,
}

impl ActiveGrad {
    /// For the parameters `indices` that are below `n_params` (0: no gradient is wanted).
    pub(crate) fn new(mut indices: Vec<usize>, n_params: usize) -> Self {
        indices.retain(|&idx| idx < n_params);
        Self {
            active: sorted_unique(indices),
            full: vec![0.0_f64; n_params],
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.active.len()
    }

    /// Run `eval` on a zeroed gradient in all parameters and write its active entries to `out`.
    #[inline]
    pub(crate) fn gather(&mut self, out: &mut [f64], eval: impl FnOnce(&mut [f64]) -> f64) -> f64 {
        for &idx in &self.active {
            self.full[idx] = 0.0;
        }
        let value = eval(&mut self.full);
        for (slot, &idx) in out.iter_mut().zip(&self.active) {
            *slot = self.full[idx];
        }
        value
    }

    /// Accumulate the active entries `gathered` into a gradient in all parameters.
    pub(crate) fn scatter(&self, gathered: &[f64], grad_out: &mut [f64]) {
        for (&idx, &d) in self.active.iter().zip(gathered) {
            grad_out[idx] += d;
        }
    }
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
    with_small_buf::<64, _>(2 * grad_out.len(), |buffers| {
        let (g_val, g_int) = buffers.split_at_mut(grad_out.len());
        let val = value(g_val)?;
        let z = positive_norm(integral(g_int)?, error)?;
        let p = val / z;
        let inv_z = 1.0 / z;
        for ((dst, dv), dz) in grad_out.iter_mut().zip(g_val).zip(g_int) {
            *dst += (*dv - p * *dz) * inv_z;
        }
        Ok(p)
    })
}

/// `values[idx]`, or NaN for an index the caller did not supply.
#[inline]
fn value_or_nan(values: &[f64], idx: usize) -> f64 {
    values.get(idx).copied().unwrap_or(f64::NAN)
}

/// Run `f` on a zeroed buffer of `n` values that only touches the heap above `STACK` values.
#[inline]
fn with_small_buf<const STACK: usize, R>(n: usize, f: impl FnOnce(&mut [f64]) -> R) -> R {
    let mut stack_buf = [0.0_f64; STACK];
    let mut heap_buf;
    let buf: &mut [f64] = if n <= stack_buf.len() {
        &mut stack_buf[..n]
    } else {
        heap_buf = vec![0.0_f64; n];
        &mut heap_buf
    };
    f(buf)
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
            Pdf::Uniform(p) => p.eval_unnorm(x),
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
            Pdf::Uniform(p) => p.integral(domain),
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
                p.mix_normalized(x, params, grad_out, |pdf, g| {
                    pdf.eval_norm_conditional_and_grad(x, cond_obs, domain, params, g)
                })
            }
            Self::FastVerticalInterpHist2D(p) => {
                if p.conditional || (cond_obs.len() == 1 && cond_obs[0] == p.obs_y) {
                    p.eval_x_slice_norm_and_grad(x, domain, params, grad_out)
                } else {
                    p.eval_norm_and_grad(x, domain, params, grad_out)
                }
            }
            Self::FftConv(_) | Self::ModZ(_) | Self::SumTwoExp(_) => {
                self.eval_norm_and_grad(x, domain, params, grad_out)
            }
            // For any 1D analytic PDF whose parameters reference conditioning obs via ParamRef::Obs,
            // `integral_and_grad_at(x, domain, ...)` integrates ONLY over self.obs_idx while keeping x fixed!
            _ => self.eval_leaf_norm_and_grad(x, domain, params, grad_out),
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
        check_increasing("bin edges", edges)?;

        match self {
            Self::Generic(p) => return Ok(p.bin_integrals_opt_grad(edges, params, want_grad)?),
            Self::Add(p) => return p.bin_integrals_and_grad(edges, params),
            Self::ParametricHist(p) => return p.bin_integrals_and_grad(edges, params),
            Self::FftConv(p) => return p.bin_integrals_and_grad(edges, params),
            Self::SumTwoExp(p) => return p.bin_integrals_and_grad(edges, params),
            _ => {}
        }

        let obs = self.observables();
        let [oi] = *obs else {
            return Err(format!(
                "bin_integrals_and_grad requires a 1D PDF, got {} observables",
                obs.len()
            ));
        };
        let mut dom = vec![(0.0, 1.0); oi + 1];
        normalized_bins(
            edges.len() - 1,
            params.len(),
            want_grad,
            "bin_integrals_and_grad total integral must be > 0, got",
            |b, grad| {
                dom[oi] = (edges[b], edges[b + 1]);
                self.integral_and_grad(&dom, params, grad)
            },
        )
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

        let merged = merge_ranges(sub_ranges, d_lo, d_hi);
        let mut grad = zeros_if(want_grad, params.len());
        let tol = 1e-12 * (d_hi - d_lo).max(1.0);
        match merged[..] {
            [] => return Ok((0.0, grad)),
            [(lo, hi)] if (lo - d_lo).abs() <= tol && (hi - d_hi).abs() <= tol => {
                return Ok((1.0, grad));
            }
            _ => {}
        }

        // Exact 1D path via bin_integrals_opt_grad: handles AddPdf, SumTwoExp, FftConv,
        // ParametricHist, GenericPdf, HistPdf, and every analytic PDF consistently!
        if full_domain.len() == 1 {
            let ends = merged.iter().flat_map(|&(lo, hi)| [lo, hi]);
            let mut edges: Vec<f64> = [d_lo, d_hi].into_iter().chain(ends).collect();
            edges.sort_by(f64::total_cmp);
            edges.dedup_by(|p, prev| (*p - *prev).abs() <= tol);
            if edges.len() < 2 {
                return Ok((1.0, grad));
            }
            let (probs, grads) = self.bin_integrals_opt_grad(&edges, params, want_grad)?;
            let mut frac = 0.0_f64;
            for (b, bin) in edges.windows(2).enumerate() {
                let mid = 0.5 * (bin[0] + bin[1]);
                if merged.iter().any(|&(lo, hi)| mid >= lo && mid <= hi) {
                    frac += probs[b];
                    if want_grad {
                        add_scaled(&mut grad, 1.0, &grads[b]);
                    }
                }
            }
            return Ok((frac, grad));
        }

        // Multi-dimensional path (domain.len() >= 2): integrate unnormalized density over
        // each U_m = [lo_m, hi_m] x domain[1..] and divide by full-domain integral Z_D.
        let mut g_full = zeros_if(want_grad, params.len());
        let z_full = self.integral_and_grad(full_domain, params, &mut g_full)?;
        if !z_full.is_finite() || z_full <= 0.0 {
            return Err(format!(
                "range_fraction_and_grad: full-domain integral must be > 0, got {z_full}"
            ));
        }
        let mut z_sub = 0.0_f64;
        let mut sub_dom = full_domain.to_vec();
        for &(lo, hi) in &merged {
            sub_dom[0] = (lo, hi);
            z_sub += self.integral_and_grad(&sub_dom, params, &mut grad)?;
        }
        let inv_full = 1.0 / z_full;
        let frac = z_sub * inv_full;
        for (d_sub, d_full) in grad.iter_mut().zip(&g_full) {
            *d_sub = (*d_sub - frac * d_full) * inv_full;
        }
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
        if let Self::Uniform(_) = self {
            return Ok(Uniform::sample_1d((lo, hi), n, rng));
        }
        if let Some(leaf) = self.as_leaf() {
            if let Some(draws) = leaf.sample_1d(cond_x, (lo, hi), params, n, rng)? {
                return Ok(draws);
            }
        }
        let oi = self.primary_1d_obs()?;
        let mut x_buf = cond_x.to_vec();
        x_buf.resize(cond_x.len().max(oi + 1), 0.0);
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

    /// The density itself for the kinds in a single observable that do not contain other
    /// components of the tree.
    fn as_leaf(&self) -> Option<&dyn LeafPdf> {
        match_analytic_leaf!(self, p => Some(p), {
            Pdf::Hist(p) => Some(p),
            Pdf::ParametricHist(p) => Some(p),
            Pdf::FftConv(p) => Some(p.as_ref()),
            Pdf::ModZ(p) => Some(p),
            Pdf::SumTwoExp(p) => Some(p),
            _ => None,
        })
    }

    /// The single observable this PDF integrates over by itself, whatever it is conditioned on;
    /// `None` for multi-dimensional, generic, and wrapping kinds.
    pub(crate) fn own_obs(&self) -> Option<usize> {
        match self {
            Self::VerticalInterp(p) => Some(p.obs_idx),
            _ => self.as_leaf().map(LeafPdf::obs_idx),
        }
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
        if let Some(leaf) = self.as_leaf() {
            return leaf.hints(cond_x, params);
        }
        match self {
            Self::ParametricShapeBin(p) => p.bin_edges.clone(),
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
        if let Some(leaf) = self.as_leaf() {
            if leaf.obs_idx() == obs_idx {
                out.extend(leaf.features(cond_x, domain, params));
            }
            return;
        }
        match self {
            Self::VerticalInterp(p) if p.obs_idx == obs_idx => {
                p.nominal
                    .collect_features_at(obs_idx, cond_x, domain, params, out);
                for (_, up, dn) in &p.morphs {
                    up.collect_features_at(obs_idx, cond_x, domain, params, out);
                    dn.collect_features_at(obs_idx, cond_x, domain, params, out);
                }
            }
            Self::FastVerticalInterpHist2D(p) => {
                out.extend(p.features_at(obs_idx, cond_x, params));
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
        if let Some(leaf) = self.as_leaf() {
            if leaf.obs_idx() == obs_idx {
                out.extend(leaf.breakpoints(cond_x, domain, params));
            }
            return;
        }
        match self {
            Self::VerticalInterp(p) if p.obs_idx == obs_idx => {
                p.nominal
                    .collect_breakpoints_at(obs_idx, cond_x, domain, params, out);
                for (_, up, dn) in &p.morphs {
                    up.collect_breakpoints_at(obs_idx, cond_x, domain, params, out);
                    dn.collect_breakpoints_at(obs_idx, cond_x, domain, params, out);
                }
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

/// `ranges` clipped to `[d_lo, d_hi]`, in increasing order, with overlapping ones joined.
fn merge_ranges(ranges: &[(f64, f64)], d_lo: f64, d_hi: f64) -> Vec<(f64, f64)> {
    let clipped = ranges.iter().map(|&(a, b)| (a.max(d_lo), b.min(d_hi)));
    let mut clipped: Vec<(f64, f64)> = clipped.filter(|(lo, hi)| hi > lo).collect();
    clipped.sort_by(|x, y| x.0.total_cmp(&y.0));
    clipped.dedup_by(|next, joined| {
        let overlaps = next.0 <= joined.1;
        if overlaps {
            joined.1 = joined.1.max(next.1);
        }
        overlaps
    });
    clipped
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
