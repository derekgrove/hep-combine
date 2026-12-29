//! Per-parameter-point evaluator [`PreparedPdf`] (`PDF-07`, `PDF-15`, `PDF-17`, `PDF-18`): everything
//! that does not depend on the event is computed once, and events are then evaluated without heap
//! allocations.

use std::sync::Arc;

use super::binned::find_bin;
use super::combinators::ProdFactorGroup;
use super::fft_conv::CachedFftEntry;
use super::leaf::domain_1d;
use super::params::{match_analytic_leaf, ParamFields};
use super::special::exp_integral_and_deriv;
use super::{
    positive_norm, sorted_unique, validate_batch_columns, value_or_nan, zeros_if, AddMode, AddPdf,
    Exponential, FastVerticalInterpHist2DPdf, GenericArg, GenericPdf, ModZPdf, ParamRef,
    ParametricShapeBinPdf, Pdf, ProdFactor, ProdPdf, SumTwoExpPdf, VerticalInterpPdf,
};
use crate::formula::ExprScratch;

const NORM_ERROR: &str = "PDF has non-positive normalization integral";

/// Reusable per-thread / per-chunk scratch buffers for zero-allocation [`PreparedPdf`] evaluation
/// (`PDF-18`).
///
/// Aligned to 128 bytes with an inline 32-parameter buffer for `leaf_grad` so parallel Rayon
/// worker threads never experience cross-core cache-line false sharing on small-parameter models.
#[repr(align(128))]
#[derive(Debug)]
pub struct PreparedScratch {
    leaf_grad: LeafGrad,
    formula: FormulaBuffers,
    /// Idle gradient buffers handed out by [`Self::with_frame`].
    frames: Vec<Vec<f64>>,
    /// `(value, product of the factors before it)` for every open product, outermost first.
    factor_vals: Vec<(f64, f64)>,
    /// Active-parameter gradients of the factors in `factor_vals`.
    factor_grads: Vec<f64>,
    /// Component densities of every open mixture, outermost first.
    mixture_vals: Vec<f64>,
    bern_grad: Vec<f64>,
    dyn_params: Vec<f64>,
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
        let mut leaf_grad = LeafGrad {
            inline: [0.0_f64; 32],
            heap: Vec::new(),
        };
        leaf_grad.get(n_params);
        Self {
            leaf_grad,
            formula: FormulaBuffers::default(),
            frames: Vec::new(),
            factor_vals: Vec::new(),
            factor_grads: Vec::new(),
            mixture_vals: Vec::new(),
            bern_grad: Vec::new(),
            dyn_params: Vec::new(),
            n_params,
        }
    }

    /// Run `f` with a gradient buffer of at least `len` values whose `active` entries are zero.
    #[inline]
    fn with_frame<R>(
        &mut self,
        len: usize,
        active: &[usize],
        f: impl FnOnce(&mut Self, &mut [f64]) -> R,
    ) -> R {
        let mut frame = self.frames.pop().unwrap_or_default();
        if frame.len() < len {
            frame.resize(len.max(self.n_params).next_multiple_of(16), 0.0);
        }
        for &idx in active {
            frame[idx] = 0.0;
        }
        let result = f(self, &mut frame);
        self.frames.push(frame);
        result
    }
}

/// Gradient buffer of one leaf PDF, on the heap only above 32 entries.
#[derive(Debug)]
struct LeafGrad {
    inline: [f64; 32],
    heap: Vec<f64>,
}

impl LeafGrad {
    #[inline]
    fn get(&mut self, len: usize) -> &mut [f64] {
        if len <= self.inline.len() {
            return &mut self.inline[..len];
        }
        if self.heap.len() < len {
            self.heap.resize(len.next_multiple_of(16), 0.0);
        }
        &mut self.heap[..len]
    }
}

/// Buffers for evaluating and differentiating formulas.
#[derive(Debug, Default)]
struct FormulaBuffers {
    tape: ExprScratch,
    /// Argument values and partial derivatives of formulas with more than 16 arguments.
    args: Vec<f64>,
    partials: Vec<f64>,
}

/// The first `n` values of `stack` if there are that many, otherwise of `heap`.
#[inline]
fn stack_or_heap<'b>(n: usize, stack: &'b mut [f64; 16], heap: &'b mut Vec<f64>) -> &'b mut [f64] {
    if n <= stack.len() {
        &mut stack[..n]
    } else {
        heap.resize(n, 0.0);
        heap
    }
}

/// Sparse global parameter gradient `[(param_idx, d/dtheta_idx)]`.
type SparseGrad = Vec<(usize, f64)>;

/// Filtered sparse gradient `(param_idx, dp/dtheta)` of an observable-independent [`ParamRef`];
/// empty when no gradient is wanted.
fn sparse_param_grad(want_grad: bool, r: &ParamRef, params: &[f64]) -> SparseGrad {
    if !want_grad {
        return Vec::new();
    }
    let (_, raw) = r.eval_grad(params);
    raw.into_iter()
        .filter(|&(idx, d)| idx < params.len() && d != 0.0 && d.is_finite())
        .collect()
}

/// Evaluate a [`ParamRef`] once for all events, with its merged sparse gradient (empty unless
/// `want_grad`). `None` if it reads an observable, or if its value or an active partial
/// derivative is not finite; callers then evaluate it per event.
fn try_hoist(want_grad: bool, r: &ParamRef, params: &[f64]) -> Option<(f64, SparseGrad)> {
    if r.uses_obs() {
        return None;
    }
    if !want_grad {
        let val = r.eval(params);
        return val.is_finite().then(|| (val, Vec::new()));
    }
    let (val, mut sparse) = r.eval_grad(params);
    sparse.retain(|&(idx, _)| idx < params.len());
    if !val.is_finite() || sparse.iter().any(|&(_, d)| !d.is_finite()) {
        return None;
    }
    sparse.retain(|&(_, d)| d != 0.0);
    if sparse.len() > 1 {
        sparse.sort_unstable_by_key(|&(idx, _)| idx);
        sparse.dedup_by(|later, first| {
            let same_param = later.0 == first.0;
            if same_param {
                first.1 += later.1;
            }
            same_param
        });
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

/// A parameter reference at a fixed parameter point.
enum PreparedParam<'a> {
    Obs(usize),
    Const(f64),
    Param(usize),
    /// Compound observable-independent expression, evaluated once.
    Hoisted {
        val: f64,
        grad: SparseGrad,
    },
    /// Expression evaluated per event: it reads an observable, or could not be hoisted because
    /// its value or gradient is not finite.
    PerEvent(&'a ParamRef),
}

impl<'a> PreparedParam<'a> {
    fn new(want_grad: bool, r: &'a ParamRef, params: &[f64]) -> Self {
        match r {
            ParamRef::Obs(oi) => Self::Obs(*oi),
            ParamRef::Const(v) => Self::Const(*v),
            ParamRef::Param(i) => Self::Param(*i),
            _ => match try_hoist(want_grad, r, params) {
                Some((val, grad)) if grad.is_empty() => Self::Const(val),
                Some((val, grad)) => Self::Hoisted { val, grad },
                None => Self::PerEvent(r),
            },
        }
    }

    #[inline]
    fn value(&self, x: &[f64], params: &[f64]) -> f64 {
        match self {
            Self::Obs(oi) => value_or_nan(x, *oi),
            Self::Const(v) => *v,
            Self::Param(i) => value_or_nan(params, *i),
            Self::Hoisted { val, .. } => *val,
            Self::PerEvent(r) => r.eval_at(x, params),
        }
    }

    #[inline]
    fn accum_grad(
        &self,
        x: &[f64],
        params: &[f64],
        adjoint: f64,
        grad_out: &mut [f64],
        tape: &mut ExprScratch,
    ) {
        match self {
            Self::Obs(_) | Self::Const(_) => {}
            Self::Param(i) => {
                if let Some(slot) = grad_out.get_mut(*i) {
                    *slot += adjoint;
                }
            }
            Self::Hoisted { grad, .. } => accum_sparse(grad, adjoint, grad_out),
            Self::PerEvent(r) => {
                r.accum_grad_at_with_scratch(x, params, adjoint, grad_out, tape);
            }
        }
    }
}

/// Observable-independent normalization integral at the prepared parameter point.
struct ConstNorm {
    z: f64,
    ln_z: f64,
    inv_z: f64,
    /// Gradient of `z` in the order of the active parameters.
    z_grad: Vec<f64>,
}

impl ConstNorm {
    /// Evaluate `integral`, which accumulates its gradient into the buffer it is given; the error
    /// for a non-positive integral starts with `error`.
    fn new(
        at: &ParamPoint<'_, '_>,
        error: &str,
        integral: impl FnOnce(&mut [f64]) -> Result<f64, String>,
    ) -> Result<Self, String> {
        let mut dense_grad = zeros_if(at.want_grad, at.params.len());
        let z = positive_norm(integral(&mut dense_grad)?, error)?;
        let z_grad = if at.want_grad {
            at.active.iter().map(|&idx| dense_grad[idx]).collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            z,
            ln_z: z.ln(),
            inv_z: 1.0 / z,
            z_grad,
        })
    }

    /// Subtract `factor * grad(z)` from `grad_out`.
    #[inline]
    fn subtract_grad(&self, active: &[usize], factor: f64, grad_out: &mut [f64]) {
        for (slot, &idx) in active.iter().enumerate() {
            if let Some(dst) = grad_out.get_mut(idx) {
                *dst -= factor * self.z_grad[slot];
            }
        }
    }
}

/// `GenericPdf` with prepared arguments, evaluated without per-event heap allocations.
struct PreparedGeneric<'a> {
    pdf: &'a GenericPdf,
    args: Vec<PreparedParam<'a>>,
}

impl PreparedGeneric<'_> {
    /// Unnormalized value; accumulates its gradient into `grad_out` unless that is empty.
    fn eval_unnorm(
        &self,
        x: &[f64],
        params: &[f64],
        buffers: &mut FormulaBuffers,
        grad_out: &mut [f64],
    ) -> f64 {
        let n_args = self.args.len();
        let mut arg_stack = [0.0_f64; 16];
        let arg_vals = stack_or_heap(n_args, &mut arg_stack, &mut buffers.args);
        for (val, arg) in arg_vals.iter_mut().zip(&self.args) {
            *val = arg.value(x, params);
        }
        if grad_out.is_empty() {
            return self.pdf.expr.eval_value(arg_vals);
        }
        let mut partial_stack = [0.0_f64; 16];
        let partials = stack_or_heap(n_args, &mut partial_stack, &mut buffers.partials);
        let tape = &mut buffers.tape;
        let val = self.pdf.expr.eval_grad_into(arg_vals, tape, partials);
        for (arg, &partial) in self.args.iter().zip(partials.iter()) {
            if partial != 0.0 && partial.is_finite() {
                arg.accum_grad(x, params, partial, grad_out, tape);
            }
        }
        val
    }
}

/// Whether any `ParamRef` owned by a leaf PDF satisfies `pred` (zero allocations).
fn any_leaf_pdf_param(pdf: &Pdf, pred: &mut impl FnMut(&ParamRef) -> bool) -> bool {
    match_analytic_leaf!(pdf, p => p.any_param(pred), {
        Pdf::ParametricHist(p) => p.any_param(pred),
        Pdf::VerticalInterp(p) => {
            any_leaf_pdf_param(&p.nominal, pred)
                || p.morphs.iter().any(|(th, up, dn)| {
                    pred(th) || any_leaf_pdf_param(up, pred) || any_leaf_pdf_param(dn, pred)
                })
        }
        _ => false,
    })
}

/// Clone a leaf PDF replacing every `ParamRef` through `map_ref`.
fn map_leaf_pdf_params<'a>(
    pdf: &'a Pdf,
    map_ref: &mut impl FnMut(&'a ParamRef) -> ParamRef,
) -> Option<Pdf> {
    match_analytic_leaf!(pdf, p => Some(p.map_params(map_ref).into()), {
        Pdf::ParametricHist(p) => Some(Pdf::ParametricHist(p.map_params(map_ref))),
        Pdf::VerticalInterp(p) => {
            let map_child = |child: &'a Pdf, map_ref: &mut _| {
                map_leaf_pdf_params(child, map_ref).unwrap_or_else(|| child.clone())
            };
            Some(Pdf::VerticalInterp(VerticalInterpPdf {
                obs_idx: p.obs_idx,
                nominal: Box::new(map_child(&p.nominal, map_ref)),
                morphs: p
                    .morphs
                    .iter()
                    .map(|(th, up, dn)| {
                        (map_ref(th), map_child(up, map_ref), map_child(dn, map_ref))
                    })
                    .collect(),
                quadratic_region: p.quadratic_region,
                quadratic_algo: p.quadratic_algo,
                pdf_floor: p.pdf_floor,
            }))
        }
        _ => None,
    })
}

/// Leaf PDF whose compound observable-independent `ParamRef`s have been evaluated once.
struct PreparedLeaf<'a> {
    pdf: &'a Pdf,
    params: &'a [f64],
    /// Replaces `pdf` and `params` if there were any.
    hoisted: Option<Box<HoistedLeaf>>,
}

/// Leaf PDF whose compound `ParamRef`s became constants, or, when they carry a gradient, extra
/// parameters appended to `params`.
struct HoistedLeaf {
    pdf: Pdf,
    params: Vec<f64>,
    /// Gradient of each appended parameter with respect to the global parameters.
    grads: Vec<SparseGrad>,
}

impl HoistedLeaf {
    /// `None` when there is nothing to hoist.
    fn new(want_grad: bool, pdf: &Pdf, params: &[f64]) -> Option<Self> {
        if !any_leaf_pdf_param(pdf, &mut ParamRef::is_hoistable_compound)
            || references_unknown_param(pdf, params.len())
        {
            return None;
        }
        let mut hoisted_params = params.to_vec();
        let mut grads = Vec::new();
        let pdf = map_leaf_pdf_params(
            pdf,
            &mut |r| match PreparedParam::new(want_grad, r, params) {
                PreparedParam::Const(val) => ParamRef::Const(val),
                PreparedParam::Hoisted { val, grad } => {
                    hoisted_params.push(val);
                    grads.push(grad);
                    ParamRef::Param(hoisted_params.len() - 1)
                }
                PreparedParam::Obs(_) | PreparedParam::Param(_) | PreparedParam::PerEvent(_) => {
                    r.clone()
                }
            },
        )?;
        Some(Self {
            pdf,
            params: hoisted_params,
            grads,
        })
    }
}

impl<'a> PreparedLeaf<'a> {
    fn new(want_grad: bool, pdf: &'a Pdf, params: &'a [f64]) -> Self {
        Self {
            pdf,
            params,
            hoisted: HoistedLeaf::new(want_grad, pdf, params).map(Box::new),
        }
    }

    #[inline]
    fn eval_unnorm(&self, x: &[f64]) -> f64 {
        match &self.hoisted {
            None => self.pdf.eval_unnorm(x, self.params),
            Some(hoisted) => hoisted.pdf.eval_unnorm(x, &hoisted.params),
        }
    }

    /// Unnormalized value, and its gradient at the `active` global parameter indices.
    #[inline]
    fn eval_unnorm_and_grad<'b>(
        &self,
        x: &[f64],
        active: &[usize],
        buffer: &'b mut LeafGrad,
    ) -> (f64, &'b [f64]) {
        let n_params = self.params.len();
        let (pdf, params) = match &self.hoisted {
            None => (self.pdf, self.params),
            Some(hoisted) => (&hoisted.pdf, hoisted.params.as_slice()),
        };
        let leaf_grad = buffer.get(params.len());
        for &idx in active {
            leaf_grad[idx] = 0.0;
        }
        leaf_grad[n_params..].fill(0.0);
        let val = pdf.eval_unnorm_and_grad(x, params, leaf_grad);
        if let Some(hoisted) = &self.hoisted {
            for (off, grad) in hoisted.grads.iter().enumerate() {
                accum_sparse(grad, leaf_grad[n_params + off], leaf_grad);
            }
        }
        (val, leaf_grad)
    }
}

/// Whether `pdf` references a parameter index beyond the `n_params` known ones, which would
/// collide with parameters appended by hoisting.
fn references_unknown_param(pdf: &Pdf, n_params: usize) -> bool {
    pdf.active_params()
        .last()
        .is_some_and(|&idx| idx >= n_params)
}

/// One factor of a prepared product.
enum PreparedFactor<'a> {
    /// Normalized on its own.
    Normalized(Box<PreparedPdf<'a>>),
    /// Normalized over `cond_obs` only, at the event's other observables.
    Conditional {
        pdf: &'a Pdf,
        cond_obs: &'a [usize],
        active: Vec<usize>,
    },
    /// Unnormalized member of an overlapping group, which is normalized as a whole.
    Unnormalized {
        leaf: PreparedLeaf<'a>,
        active: Vec<usize>,
    },
    /// Group of factors sharing one normalized observable, with a constant group integral.
    OverlapConst {
        factors: Vec<PreparedFactor<'a>>,
        norm: ConstNorm,
        active: Vec<usize>,
    },
    /// Group of factors sharing one normalized observable, integrated per event.
    OverlapDynamic {
        prod: &'a ProdPdf,
        group: ProdFactorGroup,
        obs_idx: usize,
        active: Vec<usize>,
    },
}

impl PreparedFactor<'_> {
    #[inline]
    fn active_params(&self) -> &[usize] {
        match self {
            Self::Normalized(p) => &p.active,
            Self::Conditional { active, .. }
            | Self::Unnormalized { active, .. }
            | Self::OverlapConst { active, .. }
            | Self::OverlapDynamic { active, .. } => active,
        }
    }
}

/// `AddPdf` with observable-independent weights.
struct PreparedMixture<'a> {
    mode: AddMode,
    weights: Vec<f64>,
    inv_total_yield: f64,
    /// Recursive fractions only: `(f_k, prod_{j<k} (1 - f_j))`.
    recursive_fracs: Vec<(f64, f64)>,
    coeff_grads: Vec<SparseGrad>,
    children: Vec<PreparedPdf<'a>>,
}

/// One exponential of a `SumTwoExpPdf`, normalized on the domain without overflow by measuring
/// `x` from the domain edge where it is largest.
struct NormalizedExp {
    slope: f64,
    anchor: f64,
    inv_integral: f64,
    /// `d ln(integral) / d slope`.
    dln_integral: f64,
    slope_grad: SparseGrad,
}

impl NormalizedExp {
    /// Density at `x` and `d ln(density) / d slope`.
    #[inline]
    fn density_and_dln(&self, x: f64) -> (f64, f64) {
        let t = x - self.anchor;
        let density = (self.slope * t).exp() * self.inv_integral;
        (density, t - self.dln_integral)
    }
}

enum PreparedKind<'a> {
    /// Constant-norm `Gaussian` with hoisted `(mu, inv_sigma)` and sparse parameter gradients
    /// (zero per-event division, `ParamRef` dispatch, or `leaf_grad` traffic).
    Gaussian {
        obs_idx: usize,
        mu: f64,
        inv_sigma: f64,
        norm: ConstNorm,
        mean_grad: SparseGrad,
        sigma_grad: SparseGrad,
    },
    /// Constant-norm `Exponential` with hoisted `lam` and sparse parameter gradient.
    Exponential {
        obs_idx: usize,
        lam: f64,
        norm: ConstNorm,
        lam_grad: SparseGrad,
    },
    /// Constant-norm leaf PDF: `p(x) = g(x) / Z`.
    Leaf {
        leaf: PreparedLeaf<'a>,
        norm: ConstNorm,
    },
    /// `GenericPdf`, normalized once or, if `norm` is `None`, per event.
    Generic {
        generic: PreparedGeneric<'a>,
        norm: Option<ConstNorm>,
    },
    /// Observable-dependent analytic leaf PDF whose compound `ParamRef`s became the extra
    /// parameters `slots`, evaluated and differentiated once per event instead of inside every
    /// integrand call.
    DynamicLeaf {
        rewritten: Box<Pdf>,
        slots: Vec<PreparedParam<'a>>,
    },
    /// Mixture `AddPdf` with observable-independent weights (arbitrary nesting depth, `PDF-07`).
    Add(PreparedMixture<'a>),
    /// `ProdPdf` as a product of independently normalized factors or factor groups.
    Prod(Vec<PreparedFactor<'a>>),
    /// `ParametricShapeBinPdf` (`PDF-15`): precomputed bin densities & Jacobians ($O(\log B)$ lookup).
    ParametricShapeBin {
        obs_idx: usize,
        bin_edges: &'a [f64],
        bin_densities: Vec<f64>,
        /// Row-major `[bin][active parameter]`.
        bin_grads: Vec<f64>,
    },
    /// `SumTwoExpPdf` with observable-independent parameters: precomputed normalizers ONCE.
    SumTwoExp {
        obs_idx: usize,
        terms: [NormalizedExp; 2],
        frac: f64,
        frac_grad: SparseGrad,
    },
    /// `ModZPdf` with observable-independent parameters (`PDF-18`: zero per-event allocation).
    ModZ {
        obs_idx: usize,
        shape: [f64; 5],
        shape_grads: [SparseGrad; 5],
        bern_vals: Vec<f64>,
        bern_range: Option<(f64, f64)>,
        bern_grads: Vec<SparseGrad>,
        norm: ConstNorm,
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
        norm: ConstNorm,
        morph_grads: Vec<SparseGrad>,
    },
    /// General per-event fallback (observable-dependent parameters or conditional 2D/FFT PDFs).
    Dynamic(&'a Pdf),
}

/// Inputs shared by the preparation of every PDF kind.
struct ParamPoint<'a, 'b> {
    domain: &'a [(f64, f64)],
    params: &'a [f64],
    /// Known parameters the PDF being prepared depends on.
    active: &'b [usize],
    /// Whether gradients were asked for and there is any parameter to differentiate by.
    want_grad: bool,
}

/// Known parameters `pdf` depends on, sorted.
fn known_active_params(pdf: &Pdf, n_params: usize) -> Vec<usize> {
    let mut active = pdf.active_params();
    active.retain(|&idx| idx < n_params);
    active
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
        let active = known_active_params(pdf, params.len());
        let at = ParamPoint {
            domain,
            params,
            active: &active,
            want_grad: need_grad && !active.is_empty(),
        };
        let kind = match pdf {
            Pdf::Gaussian(_) | Pdf::Exponential(_) => match Self::prepare_closed_form(pdf, &at)? {
                Some(kind) => kind,
                None => Self::prepare_leaf(pdf, &at)?,
            },
            Pdf::Add(add) => Self::prepare_add(add, pdf, &at)?,
            Pdf::Prod(prod) => PreparedKind::Prod(Self::prepare_prod(prod, &at)?),
            Pdf::ParametricShapeBin(psb) => Self::prepare_parametric_shape_bin(psb, &at)?,
            Pdf::SumTwoExp(s2e) => Self::prepare_sum_two_exp(s2e, pdf, &at)?,
            Pdf::ModZ(mz) => Self::prepare_mod_z(mz, pdf, &at)?,
            Pdf::FftConv(fc) if fc.conditioning_obs_indices().is_empty() => {
                let (lo, hi) = domain_1d(domain, fc.obs_idx)?;
                PreparedKind::FftConv {
                    obs_idx: fc.obs_idx,
                    entry: fc.ensure_cached_entry(lo, hi, &[], params, at.want_grad)?,
                }
            }
            Pdf::FftConv(_) => PreparedKind::Dynamic(pdf),
            Pdf::FastVerticalInterpHist2D(h2) => Self::prepare_fast_interp_2d(h2, pdf, &at)?,
            Pdf::Generic(g) => Self::prepare_generic(g, pdf, &at)?,
            _ => Self::prepare_leaf(pdf, &at)?,
        };
        Ok(Self {
            params,
            domain,
            active,
            kind,
        })
    }

    /// Constant normalization integral of a whole PDF.
    fn const_norm(pdf: &Pdf, at: &ParamPoint<'_, '_>) -> Result<ConstNorm, String> {
        ConstNorm::new(at, NORM_ERROR, |g| {
            pdf.integral_and_grad(at.domain, at.params, g)
        })
    }

    /// Specialized `Gaussian` and `Exponential`; `None` if a parameter has to be evaluated per
    /// event or is invalid.
    fn prepare_closed_form(
        pdf: &'a Pdf,
        at: &ParamPoint<'a, '_>,
    ) -> Result<Option<PreparedKind<'a>>, String> {
        let hoist = |r| try_hoist(at.want_grad, r, at.params);
        match pdf {
            Pdf::Gaussian(g) => {
                let (Some((mu, mean_grad)), Some((sigma, sigma_grad))) =
                    (hoist(&g.mean), hoist(&g.sigma))
                else {
                    return Ok(None);
                };
                if sigma <= 0.0 {
                    return Ok(None);
                }
                Ok(Some(PreparedKind::Gaussian {
                    obs_idx: g.obs_idx,
                    mu,
                    inv_sigma: 1.0 / sigma,
                    norm: Self::const_norm(pdf, at)?,
                    mean_grad,
                    sigma_grad,
                }))
            }
            Pdf::Exponential(Exponential { obs_idx, lambda }) => {
                let Some((lam, lam_grad)) = hoist(lambda) else {
                    return Ok(None);
                };
                Ok(Some(PreparedKind::Exponential {
                    obs_idx: *obs_idx,
                    lam,
                    norm: Self::const_norm(pdf, at)?,
                    lam_grad,
                }))
            }
            _ => Ok(None),
        }
    }

    fn prepare_generic(
        g: &'a GenericPdf,
        pdf: &'a Pdf,
        at: &ParamPoint<'a, '_>,
    ) -> Result<PreparedKind<'a>, String> {
        let args = g
            .bindings
            .iter()
            .map(|b| match b {
                GenericArg::Obs(oi) => PreparedParam::Obs(*oi),
                GenericArg::Param(r) => PreparedParam::new(at.want_grad, r, at.params),
            })
            .collect();
        let norm = if pdf.has_constant_norm(at.domain.len()) {
            Some(Self::const_norm(pdf, at)?)
        } else {
            None
        };
        Ok(PreparedKind::Generic {
            generic: PreparedGeneric { pdf: g, args },
            norm,
        })
    }

    fn prepare_leaf(pdf: &'a Pdf, at: &ParamPoint<'a, '_>) -> Result<PreparedKind<'a>, String> {
        if pdf.has_constant_norm(at.domain.len()) {
            return Ok(PreparedKind::Leaf {
                norm: Self::const_norm(pdf, at)?,
                leaf: PreparedLeaf::new(at.want_grad, pdf, at.params),
            });
        }
        let is_compound = |r: &ParamRef| {
            !matches!(
                r,
                ParamRef::Const(_) | ParamRef::Param(_) | ParamRef::Obs(_)
            )
        };
        if !pdf.is_pure_analytic_leaf()
            || references_unknown_param(pdf, at.params.len())
            || !any_leaf_pdf_param(pdf, &mut { is_compound })
        {
            return Ok(PreparedKind::Dynamic(pdf));
        }
        let mut slots = Vec::new();
        let rewritten = map_leaf_pdf_params(pdf, &mut |r| match PreparedParam::new(
            at.want_grad,
            r,
            at.params,
        ) {
            PreparedParam::Const(val) => ParamRef::Const(val),
            slot @ (PreparedParam::Hoisted { .. } | PreparedParam::PerEvent(_)) => {
                slots.push(slot);
                ParamRef::Param(at.params.len() + slots.len() - 1)
            }
            PreparedParam::Obs(_) | PreparedParam::Param(_) => r.clone(),
        });
        Ok(match rewritten {
            Some(rewritten) => PreparedKind::DynamicLeaf {
                rewritten: Box::new(rewritten),
                slots,
            },
            None => PreparedKind::Dynamic(pdf),
        })
    }

    fn prepare_add(
        add: &'a AddPdf,
        pdf: &'a Pdf,
        at: &ParamPoint<'a, '_>,
    ) -> Result<PreparedKind<'a>, String> {
        if add.coeffs.params_use_obs() {
            return Ok(PreparedKind::Dynamic(pdf));
        }
        let (weights, total_yield) = add.component_weights(&[], at.params)?;
        let children = add
            .pdfs
            .iter()
            .map(|child| Self::new(child, at.domain, at.params, at.want_grad))
            .collect::<Result<_, _>>()?;
        let coeff_grads = add
            .coeffs
            .iter()
            .map(|c| sparse_param_grad(at.want_grad, c, at.params))
            .collect();
        let mut recursive_fracs = Vec::new();
        if matches!(add.mode, AddMode::Fractions { recursive: true }) {
            let mut remainder = 1.0_f64;
            for c in &add.coeffs {
                let frac = c.eval(at.params);
                recursive_fracs.push((frac, remainder));
                remainder *= 1.0 - frac;
            }
        }
        Ok(PreparedKind::Add(PreparedMixture {
            mode: add.mode,
            weights,
            inv_total_yield: total_yield.map_or(0.0, |t| 1.0 / t),
            recursive_fracs,
            coeff_grads,
            children,
        }))
    }

    fn prepare_prod(
        prod: &'a ProdPdf,
        at: &ParamPoint<'a, '_>,
    ) -> Result<Vec<PreparedFactor<'a>>, String> {
        let normalized = |pdf| -> Result<PreparedFactor<'a>, String> {
            let prepared = Self::new(pdf, at.domain, at.params, at.want_grad)?;
            Ok(PreparedFactor::Normalized(Box::new(prepared)))
        };
        let conditional = |pdf, cond_obs| PreparedFactor::Conditional {
            pdf,
            cond_obs,
            active: known_active_params(pdf, at.params.len()),
        };
        let standalone_factor = |f: &'a ProdFactor| match &f.conditional_obs {
            Some(cond_obs) if !f.pdf.is_pure_analytic_leaf() => Ok(conditional(&f.pdf, cond_obs)),
            _ => normalized(&f.pdf),
        };
        let group_factor = |f: &'a ProdFactor| {
            let is_composite = matches!(
                &f.pdf,
                Pdf::Add(_)
                    | Pdf::Prod(_)
                    | Pdf::ParametricShapeBin(_)
                    | Pdf::FftConv(_)
                    | Pdf::SumTwoExp(_)
                    | Pdf::FastVerticalInterpHist2D(_)
            );
            match &f.conditional_obs {
                None if is_composite => normalized(&f.pdf),
                Some(cond_obs) if is_composite => Ok(conditional(&f.pdf, cond_obs)),
                _ => {
                    let active = known_active_params(&f.pdf, at.params.len());
                    let want_grad = at.want_grad && !active.is_empty();
                    let leaf = PreparedLeaf::new(want_grad, &f.pdf, at.params);
                    Ok(PreparedFactor::Unnormalized { leaf, active })
                }
            }
        };

        if prod.factors.is_empty() || prod.normalized_obs_disjoint() {
            return prod.factors.iter().map(standalone_factor).collect();
        }
        let prepare_group = |group: ProdFactorGroup| {
            if let [only] = group.factor_indices[..] {
                return standalone_factor(&prod.factors[only]);
            }
            let &[obs_idx] = &group.norm_obs[..] else {
                return Err(format!(
                    "overlapping ProdPdf evaluation supports 1D shared normalized observable, got {} observables",
                    group.norm_obs.len()
                ));
            };
            let members = || group.factor_indices.iter().map(|&fi| &prod.factors[fi]);
            let mut active = Vec::new();
            for f in members() {
                active.extend(known_active_params(&f.pdf, at.params.len()));
            }
            let active = sorted_unique(active);
            if group.depends_on_other_obs {
                return Ok(PreparedFactor::OverlapDynamic {
                    prod,
                    group,
                    obs_idx,
                    active,
                });
            }
            let factors = members().map(group_factor).collect::<Result<_, _>>()?;
            let group_at = ParamPoint {
                domain: at.domain,
                params: at.params,
                active: &active,
                want_grad: at.want_grad && !active.is_empty(),
            };
            let norm = ConstNorm::new(&group_at, OVERLAP_NORM_ERROR, |g| {
                prod.integrate_group_1d(&group, obs_idx, &[], at.domain, at.params, g)
            })?;
            Ok(PreparedFactor::OverlapConst {
                factors,
                norm,
                active,
            })
        };
        prod.factor_groups()?
            .into_iter()
            .map(prepare_group)
            .collect()
    }

    fn prepare_parametric_shape_bin(
        psb: &'a ParametricShapeBinPdf,
        at: &ParamPoint<'a, '_>,
    ) -> Result<PreparedKind<'a>, String> {
        let oi = psb.validate()?;
        let (lo, hi) = domain_1d(at.domain, oi)?;
        let edges = &psb.bin_edges[..];
        let nb = edges.len() - 1;
        let n_act = at.active.len();
        let mut bin_densities = Vec::with_capacity(nb);
        let mut bin_grads = zeros_if(at.want_grad, nb * n_act);
        let mut push_bin = |b: usize, inv_width: f64, integral: f64, grad: &[f64]| {
            bin_densities.push(integral * inv_width);
            if at.want_grad {
                let row = &mut bin_grads[b * n_act..(b + 1) * n_act];
                for (dst, &idx) in row.iter_mut().zip(at.active) {
                    *dst = grad[idx] * inv_width;
                }
            }
        };

        if (lo - edges[0]).abs() <= 1e-12 && (hi - edges[nb]).abs() <= 1e-12 {
            let (probs, grads) = psb
                .pdf
                .bin_integrals_opt_grad(edges, at.params, at.want_grad)?;
            for (b, &prob) in probs.iter().enumerate() {
                let inv_width = 1.0 / (edges[b + 1] - edges[b]);
                push_bin(b, inv_width, prob, grads.get(b).map_or(&[], Vec::as_slice));
            }
        } else {
            // Subrange normalization: precompute all bin integrals & total subrange Z ONCE.
            let mut total_z = 0.0_f64;
            let mut total_gz = zeros_if(at.want_grad, n_act);
            let mut dom = vec![(0.0, 1.0); oi + 1];
            let mut g_bin = zeros_if(at.want_grad, at.params.len());
            for b in 0..nb {
                let (e0, e1) = (edges[b], edges[b + 1]);
                let inv_width = 1.0 / (e1 - e0);
                dom[oi] = (e0, e1);
                g_bin.fill(0.0);
                let integral = psb
                    .pdf
                    .integral_and_grad_at(&[], &dom, at.params, &mut g_bin)?;
                push_bin(b, inv_width, integral, &g_bin);
                let (a, c) = (lo.max(e0), hi.min(e1));
                let frac = if c > a { (c - a) * inv_width } else { 0.0 };
                total_z += frac * integral;
                for (dst, &idx) in total_gz.iter_mut().zip(at.active) {
                    *dst += frac * g_bin[idx];
                }
            }
            positive_norm(total_z, "ParametricShapeBinPdf has non-positive integral")?;
            let inv_z = 1.0 / total_z;
            for (b, density) in bin_densities.iter_mut().enumerate() {
                *density *= inv_z;
                if at.want_grad {
                    let row = &mut bin_grads[b * n_act..(b + 1) * n_act];
                    for (dst, total) in row.iter_mut().zip(&total_gz) {
                        *dst = (*dst - *density * total) * inv_z;
                    }
                }
            }
        }
        Ok(PreparedKind::ParametricShapeBin {
            obs_idx: oi,
            bin_edges: edges,
            bin_densities,
            bin_grads,
        })
    }

    fn prepare_sum_two_exp(
        s2e: &'a SumTwoExpPdf,
        pdf: &'a Pdf,
        at: &ParamPoint<'a, '_>,
    ) -> Result<PreparedKind<'a>, String> {
        if s2e.params_use_obs() {
            return Ok(PreparedKind::Dynamic(pdf));
        }
        let (lo, hi) = domain_1d(at.domain, s2e.obs_idx)?;
        let frac = s2e.f.eval(at.params);
        let slope_refs = [&s2e.a1, &s2e.a2];
        let slopes = slope_refs.map(|r| r.eval(at.params));
        if !slopes.iter().all(|a| a.is_finite()) || !frac.is_finite() {
            return Err("SumTwoExpPdf has non-finite parameter".into());
        }
        let integrals = slopes.map(|slope| {
            let anchor = if slope >= 0.0 { hi } else { lo };
            let (integral, deriv) = exp_integral_and_deriv(slope, lo - anchor, hi - anchor);
            (anchor, integral, deriv)
        });
        if !integrals.iter().all(|&(_, i, _)| i.is_finite() && i > 0.0) {
            return Err("SumTwoExpPdf has non-positive exponential integral".into());
        }
        let term = |k: usize| {
            let (anchor, integral, deriv) = integrals[k];
            NormalizedExp {
                slope: slopes[k],
                anchor,
                inv_integral: 1.0 / integral,
                dln_integral: deriv / integral,
                slope_grad: sparse_param_grad(at.want_grad, slope_refs[k], at.params),
            }
        };
        Ok(PreparedKind::SumTwoExp {
            obs_idx: s2e.obs_idx,
            terms: [term(0), term(1)],
            frac,
            frac_grad: sparse_param_grad(at.want_grad, &s2e.f, at.params),
        })
    }

    fn prepare_mod_z(
        mz: &'a ModZPdf,
        pdf: &'a Pdf,
        at: &ParamPoint<'a, '_>,
    ) -> Result<PreparedKind<'a>, String> {
        if mz.params_use_obs() {
            return Ok(PreparedKind::Dynamic(pdf));
        }
        let bern_range = mz.bernstein_range_or(domain_1d(at.domain, mz.obs_idx)?);
        let norm = ConstNorm::new(at, ModZPdf::NORM_ERROR, |g| {
            mz.integral_and_grad_at(&[], at.domain, at.params, g)
        })?;
        let sparse_grad = |r: &ParamRef| sparse_param_grad(at.want_grad, r, at.params);
        Ok(PreparedKind::ModZ {
            obs_idx: mz.obs_idx,
            shape: mz.shape_refs().map(|r| r.eval(at.params)),
            shape_grads: mz.shape_refs().map(sparse_grad),
            bern_vals: mz.bern_coeffs.iter().map(|r| r.eval(at.params)).collect(),
            bern_range: Some(bern_range),
            bern_grads: mz.bern_coeffs.iter().map(sparse_grad).collect(),
            norm,
        })
    }

    fn prepare_fast_interp_2d(
        h2: &'a FastVerticalInterpHist2DPdf,
        pdf: &'a Pdf,
        at: &ParamPoint<'a, '_>,
    ) -> Result<PreparedKind<'a>, String> {
        h2.validate()?;
        if h2.conditional || h2.morph_params.params_use_obs() {
            return Ok(PreparedKind::Dynamic(pdf));
        }
        let (x_lo, x_hi) = domain_1d(at.domain, h2.obs_x)?;
        let (y_lo, y_hi) = domain_1d(at.domain, h2.obs_y)?;
        let (nx, ny) = (h2.nx(), h2.ny());
        let factors = h2.eval_morph_factors(&[], at.params);
        let mut u_bins = vec![0.0_f64; nx * ny];
        let mut above_floor = vec![false; nx * ny];
        let error = "FastVerticalInterpHist2DPdf has non-positive 2D integral";
        let norm = ConstNorm::new(at, error, |g| {
            let mut z = 0.0_f64;
            for ix in 0..nx {
                let ox = (h2.x_edges[ix + 1].min(x_hi) - h2.x_edges[ix].max(x_lo)).max(0.0);
                for iy in 0..ny {
                    let oy = (h2.y_edges[iy + 1].min(y_hi) - h2.y_edges[iy].max(y_lo)).max(0.0);
                    let area = ox * oy;
                    let b = ix * ny + iy;
                    let u = h2.eval_bin_unnorm_and_accum(b, &[], at.params, &factors, area, g);
                    u_bins[b] = u;
                    above_floor[b] = if h2.smooth_algo < 0 {
                        u > 0.0 && u.is_finite()
                    } else {
                        let raw = h2.morphed_bin(h2.nominal[b], b, &factors);
                        raw.is_finite() && raw > h2.min_bin_density
                    };
                    z += u * area;
                }
            }
            Ok(z)
        })?;
        let sparse_grad = |r| sparse_param_grad(at.want_grad, r, at.params);
        Ok(PreparedKind::FastInterp2D {
            pdf: h2,
            factors,
            u_bins,
            above_floor,
            norm,
            morph_grads: h2.morph_params.iter().map(sparse_grad).collect(),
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
        self.eval_scaled_and_accum_grad(x, 0.0, scratch, &mut [])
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
                norm,
                mean_grad,
                sigma_grad,
            } => {
                let xv = value_or_nan(x, *obs_idx);
                if !xv.is_finite() {
                    return Ok(0.0);
                }
                let t = (xv - mu) * inv_sigma;
                let val = (-0.5 * t * t).exp();
                let p = val * norm.inv_z;
                if want_grad {
                    let fac = scale * norm.inv_z;
                    if val > 0.0 {
                        let t_inv_s = t * inv_sigma;
                        accum_sparse(mean_grad, fac * val * t_inv_s, grad_out);
                        accum_sparse(sigma_grad, fac * val * t * t_inv_s, grad_out);
                    }
                    norm.subtract_grad(&self.active, fac * p, grad_out);
                }
                Ok(p)
            }
            PreparedKind::Exponential {
                obs_idx,
                lam,
                norm,
                lam_grad,
            } => {
                let xv = value_or_nan(x, *obs_idx);
                if !xv.is_finite() {
                    return Ok(0.0);
                }
                let val = (lam * xv).exp();
                let p = val * norm.inv_z;
                if want_grad {
                    let fac = scale * norm.inv_z;
                    if val.is_finite() {
                        accum_sparse(lam_grad, fac * xv * val, grad_out);
                    }
                    norm.subtract_grad(&self.active, fac * p, grad_out);
                }
                Ok(p)
            }
            _ => self.eval_scaled_and_accum_grad_other(x, scale, want_grad, scratch, grad_out),
        }
    }

    /// The kinds that are too large to inline into the callers of
    /// [`Self::eval_scaled_and_accum_grad`].
    fn eval_scaled_and_accum_grad_other(
        &self,
        x: &[f64],
        scale: f64,
        want_grad: bool,
        scratch: &mut PreparedScratch,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        // `scale * grad(g / Z)` for a leaf value `g` with gradient `leaf_grad`.
        let accum_leaf = |norm: &ConstNorm, p: f64, leaf_grad: &[f64], grad_out: &mut [f64]| {
            let fac = scale * norm.inv_z;
            for (slot, &idx) in self.active.iter().enumerate() {
                if let Some(dst) = grad_out.get_mut(idx) {
                    *dst += fac * (leaf_grad[idx] - p * norm.z_grad[slot]);
                }
            }
        };
        match &self.kind {
            PreparedKind::Gaussian { .. } | PreparedKind::Exponential { .. } => {
                self.eval_scaled_and_accum_grad(x, scale, scratch, grad_out)
            }
            PreparedKind::Leaf { leaf, norm } => {
                if !want_grad {
                    return Ok(leaf.eval_unnorm(x) * norm.inv_z);
                }
                let (g, leaf_grad) =
                    leaf.eval_unnorm_and_grad(x, &self.active, &mut scratch.leaf_grad);
                let p = g * norm.inv_z;
                accum_leaf(norm, p, leaf_grad, grad_out);
                Ok(p)
            }
            PreparedKind::Generic {
                generic,
                norm: Some(norm),
            } => {
                let formula = &mut scratch.formula;
                if !want_grad {
                    return Ok(generic.eval_unnorm(x, self.params, formula, &mut []) * norm.inv_z);
                }
                let leaf_grad = scratch.leaf_grad.get(self.params.len());
                for &idx in &self.active {
                    leaf_grad[idx] = 0.0;
                }
                let p = generic.eval_unnorm(x, self.params, formula, leaf_grad) * norm.inv_z;
                accum_leaf(norm, p, leaf_grad, grad_out);
                Ok(p)
            }
            PreparedKind::Add(mixture) => {
                Self::eval_mixture(mixture, x, scale, want_grad, scratch, grad_out)
            }
            PreparedKind::Prod(factors) => {
                self.eval_product(factors, x, scale, want_grad, scratch, grad_out)
            }
            PreparedKind::ParametricShapeBin {
                obs_idx,
                bin_edges,
                bin_densities,
                bin_grads,
            } => {
                let Some(b) = find_bin(bin_edges, value_or_nan(x, *obs_idx)) else {
                    return Ok(0.0);
                };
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
                terms: [term1, term2],
                frac,
                frac_grad,
            } => {
                let xv = value_or_nan(x, *obs_idx);
                if !xv.is_finite() {
                    return Err("SumTwoExpPdf encountered non-finite observable".into());
                }
                let (p1, dln1) = term1.density_and_dln(xv);
                let (p2, dln2) = term2.density_and_dln(xv);
                if want_grad {
                    accum_sparse(&term1.slope_grad, scale * frac * p1 * dln1, grad_out);
                    accum_sparse(
                        &term2.slope_grad,
                        scale * (1.0 - frac) * p2 * dln2,
                        grad_out,
                    );
                    accum_sparse(frac_grad, scale * (p1 - p2), grad_out);
                }
                Ok(frac * p1 + (1.0 - frac) * p2)
            }
            PreparedKind::ModZ {
                obs_idx,
                shape,
                shape_grads,
                bern_vals,
                bern_range,
                bern_grads,
                norm,
            } => {
                let d_bern = &mut scratch.bern_grad;
                d_bern.resize(if want_grad { bern_vals.len() } else { 0 }, 0.0);
                let xv = value_or_nan(x, *obs_idx);
                let (val, d_shape) =
                    ModZPdf::eval_core(xv, *shape, bern_vals, *bern_range, want_grad, d_bern);
                let p = val * norm.inv_z;
                if want_grad {
                    let fac = scale * norm.inv_z;
                    for (grad, d) in shape_grads.iter().zip(d_shape) {
                        accum_sparse(grad, fac * d, grad_out);
                    }
                    for (grad, d) in bern_grads.iter().zip(d_bern.iter()) {
                        accum_sparse(grad, fac * d, grad_out);
                    }
                    norm.subtract_grad(&self.active, fac * p, grad_out);
                }
                Ok(p)
            }
            PreparedKind::FftConv { obs_idx, entry } => {
                let xv = value_or_nan(x, *obs_idx);
                Ok(if !xv.is_finite() {
                    0.0
                } else if want_grad {
                    entry.eval_scaled_and_accum_grad(xv, scale, grad_out)
                } else {
                    entry.eval(xv)
                })
            }
            PreparedKind::FastInterp2D {
                pdf,
                factors,
                u_bins,
                above_floor,
                norm,
                morph_grads,
            } => {
                let Some((ix, iy)) = pdf.find_bin(x) else {
                    return Ok(0.0);
                };
                let b = ix * pdf.ny() + iy;
                let u = u_bins[b];
                let p = u * norm.inv_z;
                if want_grad {
                    let fac = scale * norm.inv_z;
                    if above_floor[b] {
                        // The log-additive morph differentiates ln(u).
                        let adjoint = if pdf.smooth_algo < 0 { fac * u } else { fac };
                        for (k, grad) in morph_grads.iter().enumerate() {
                            let deriv = pdf.dbin_dtheta(k, b, factors[k]);
                            if deriv != 0.0 && deriv.is_finite() {
                                accum_sparse(grad, adjoint * deriv, grad_out);
                            }
                        }
                    }
                    norm.subtract_grad(&self.active, fac * p, grad_out);
                }
                Ok(p)
            }
            PreparedKind::Generic { norm: None, .. }
            | PreparedKind::DynamicLeaf { .. }
            | PreparedKind::Dynamic(_) => {
                self.eval_with_event_norm(x, scale, want_grad, scratch, grad_out)
            }
        }
    }

    /// [`Self::eval_scaled_and_accum_grad`] of the kinds normalized anew for every event.
    #[inline(never)]
    fn eval_with_event_norm(
        &self,
        x: &[f64],
        scale: f64,
        want_grad: bool,
        scratch: &mut PreparedScratch,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        match &self.kind {
            PreparedKind::Generic {
                generic,
                norm: None,
            } => self.eval_over_integral(
                (&self.active, &[]),
                NORM_ERROR,
                x,
                want_grad.then_some(scale),
                scratch,
                grad_out,
                |formula, gx| Ok(generic.eval_unnorm(x, self.params, formula, gx)),
                |gz| {
                    generic
                        .pdf
                        .integral_and_grad_at(x, self.domain, self.params, gz)
                },
            ),
            PreparedKind::DynamicLeaf { rewritten, slots } => {
                let n_params = self.params.len();
                let mut params = std::mem::take(&mut scratch.dyn_params);
                params.resize(n_params + slots.len(), 0.0);
                for &idx in &self.active {
                    params[idx] = self.params[idx];
                }
                for (dst, slot) in params[n_params..].iter_mut().zip(slots) {
                    *dst = slot.value(x, self.params);
                }
                let result = self.eval_over_integral(
                    (&self.active, slots),
                    NORM_ERROR,
                    x,
                    want_grad.then_some(scale),
                    scratch,
                    grad_out,
                    |_, gx| Ok(rewritten.eval_unnorm_and_grad(x, &params, gx)),
                    |gz| rewritten.integral_and_grad_at(x, self.domain, &params, gz),
                );
                scratch.dyn_params = params;
                result
            }
            PreparedKind::Dynamic(pdf) => {
                self.eval_scaled(&self.active, scale, want_grad, scratch, grad_out, |g| {
                    pdf.eval_norm_and_grad(x, self.domain, self.params, g)
                })
            }
            _ => self.eval_scaled_and_accum_grad(x, scale, scratch, grad_out),
        }
    }

    /// Call `eval`, which accumulates its own gradient, and accumulate `scale` times that gradient.
    #[inline(never)]
    fn eval_scaled(
        &self,
        active: &[usize],
        scale: f64,
        want_grad: bool,
        scratch: &mut PreparedScratch,
        grad_out: &mut [f64],
        eval: impl FnOnce(&mut [f64]) -> Result<f64, String>,
    ) -> Result<f64, String> {
        if !want_grad {
            return eval(&mut []);
        }
        if scale == 1.0 {
            return eval(grad_out);
        }
        scratch.with_frame(self.params.len(), active, |_, frame| {
            let val = eval(frame)?;
            for &idx in active {
                if let Some(dst) = grad_out.get_mut(idx) {
                    *dst += scale * frame[idx];
                }
            }
            Ok(val)
        })
    }

    /// `value / integral` where both depend on the event, accumulating `scale` times the gradient
    /// if `scale` is given.
    ///
    /// The gradients the closures accumulate are indexed by global parameter, followed by the
    /// parameters `slots`, which are then expanded into global parameters.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn eval_over_integral(
        &self,
        (active, slots): (&[usize], &[PreparedParam<'_>]),
        error: &str,
        x: &[f64],
        scale: Option<f64>,
        scratch: &mut PreparedScratch,
        grad_out: &mut [f64],
        value: impl FnOnce(&mut FormulaBuffers, &mut [f64]) -> Result<f64, String>,
        integral: impl FnOnce(&mut [f64]) -> Result<f64, String>,
    ) -> Result<f64, String> {
        let Some(scale) = scale else {
            let val = value(&mut scratch.formula, &mut [])?;
            return Ok(val / positive_norm(integral(&mut [])?, error)?);
        };
        let n_params = self.params.len();
        let len = n_params + slots.len();
        scratch.with_frame(len, active, |scratch, gx| {
            scratch.with_frame(len, active, |scratch, gz| {
                gx[n_params..len].fill(0.0);
                gz[n_params..len].fill(0.0);
                let val = value(&mut scratch.formula, gx)?;
                let z = positive_norm(integral(gz)?, error)?;
                let p = val / z;
                let fac = scale / z;
                for &idx in active {
                    if let Some(dst) = grad_out.get_mut(idx) {
                        *dst += fac * (gx[idx] - p * gz[idx]);
                    }
                }
                for (off, slot) in slots.iter().enumerate() {
                    let adjoint = fac * (gx[n_params + off] - p * gz[n_params + off]);
                    if adjoint != 0.0 {
                        let tape = &mut scratch.formula.tape;
                        slot.accum_grad(x, self.params, adjoint, grad_out, tape);
                    }
                }
                Ok(p)
            })
        })
    }

    fn eval_mixture(
        mixture: &PreparedMixture<'a>,
        x: &[f64],
        scale: f64,
        want_grad: bool,
        scratch: &mut PreparedScratch,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let base = scratch.mixture_vals.len();
        let mut total = 0.0_f64;
        for (child, &weight) in mixture.children.iter().zip(&mixture.weights) {
            let child_scale = if want_grad { scale * weight } else { 0.0 };
            let evaluated = child.eval_scaled_and_accum_grad(x, child_scale, scratch, grad_out);
            let Ok(p) = evaluated else {
                scratch.mixture_vals.truncate(base);
                return evaluated;
            };
            if want_grad {
                scratch.mixture_vals.push(p);
            }
            total += weight * p;
        }
        let densities = &scratch.mixture_vals[base..];
        if let (true, Some((&last, others))) = (want_grad, densities.split_last()) {
            match mixture.mode {
                AddMode::Fractions { recursive: false } => {
                    for (grad, p) in mixture.coeff_grads.iter().zip(others) {
                        accum_sparse(grad, scale * (p - last), grad_out);
                    }
                }
                AddMode::Fractions { recursive: true } => {
                    // Mixture of the components after the current one.
                    let mut rest = last;
                    for (k, p) in others.iter().enumerate().rev() {
                        let (frac, remainder) = mixture.recursive_fracs[k];
                        let adjoint = scale * remainder * (p - rest);
                        accum_sparse(&mixture.coeff_grads[k], adjoint, grad_out);
                        rest = frac * p + (1.0 - frac) * rest;
                    }
                }
                AddMode::Extended => {
                    let scale = scale * mixture.inv_total_yield;
                    for (grad, p) in mixture.coeff_grads.iter().zip(densities) {
                        accum_sparse(grad, scale * (p - total), grad_out);
                    }
                }
            }
        }
        scratch.mixture_vals.truncate(base);
        Ok(total)
    }

    /// Product of `factors`, accumulating `scale` times its gradient by prefix and suffix
    /// products (exact also where a factor is zero).
    fn eval_product(
        &self,
        factors: &[PreparedFactor<'a>],
        x: &[f64],
        scale: f64,
        want_grad: bool,
        scratch: &mut PreparedScratch,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        if !want_grad {
            let mut product = 1.0_f64;
            for f in factors {
                product *= self.eval_factor(f, x, 0.0, scratch, &mut [])?;
            }
            return Ok(product);
        }
        if let [only] = factors {
            return self.eval_factor(only, x, scale, scratch, grad_out);
        }
        let vals_base = scratch.factor_vals.len();
        let grads_base = scratch.factor_grads.len();
        let evaluated = self.push_factor_values(factors, x, scratch);
        // Product of the factors after the current one, in the end of all factors.
        let mut after = 1.0_f64;
        if evaluated.is_ok() {
            let mut grads_end = scratch.factor_grads.len();
            for (k, f) in factors.iter().enumerate().rev() {
                let (val, before) = scratch.factor_vals[vals_base + k];
                let active = f.active_params();
                let grads = &scratch.factor_grads[grads_end - active.len()..grads_end];
                grads_end -= active.len();
                let others = scale * before * after;
                if others != 0.0 {
                    for (&idx, d) in active.iter().zip(grads) {
                        if let Some(dst) = grad_out.get_mut(idx) {
                            *dst += others * d;
                        }
                    }
                }
                after *= val;
            }
        }
        scratch.factor_vals.truncate(vals_base);
        scratch.factor_grads.truncate(grads_base);
        evaluated.map(|()| after)
    }

    /// Push value, preceding product and gradient of every factor onto the scratch stacks.
    fn push_factor_values(
        &self,
        factors: &[PreparedFactor<'a>],
        x: &[f64],
        scratch: &mut PreparedScratch,
    ) -> Result<(), String> {
        let mut before = 1.0_f64;
        for f in factors {
            let active = f.active_params();
            let val = if active.is_empty() {
                self.eval_factor(f, x, 0.0, scratch, &mut [])?
            } else {
                scratch.with_frame(self.params.len(), active, |scratch, frame| {
                    let val = self.eval_factor(f, x, 1.0, scratch, frame)?;
                    let grads = active.iter().map(|&idx| frame[idx]);
                    scratch.factor_grads.extend(grads);
                    Ok::<f64, String>(val)
                })?
            };
            scratch.factor_vals.push((val, before));
            before *= val;
        }
        Ok(())
    }

    #[inline]
    fn eval_factor(
        &self,
        factor: &PreparedFactor<'a>,
        x: &[f64],
        scale: f64,
        scratch: &mut PreparedScratch,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        match factor {
            PreparedFactor::Normalized(p) => {
                p.eval_scaled_and_accum_grad(x, scale, scratch, grad_out)
            }
            _ => self.eval_joint_factor(factor, x, scale, scratch, grad_out),
        }
    }

    /// [`Self::eval_factor`] of conditional and overlapping factors, out of line to keep the
    /// loop over independent factors small.
    #[inline(never)]
    fn eval_joint_factor(
        &self,
        factor: &PreparedFactor<'a>,
        x: &[f64],
        scale: f64,
        scratch: &mut PreparedScratch,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let active = factor.active_params();
        let want_grad = scale != 0.0 && !grad_out.is_empty() && !active.is_empty();
        match factor {
            PreparedFactor::Normalized(_) => self.eval_factor(factor, x, scale, scratch, grad_out),
            PreparedFactor::Conditional { pdf, cond_obs, .. } => {
                self.eval_scaled(active, scale, want_grad, scratch, grad_out, |g| {
                    pdf.eval_norm_conditional_and_grad(x, cond_obs, self.domain, self.params, g)
                })
            }
            PreparedFactor::Unnormalized { leaf, .. } => {
                if !want_grad {
                    return Ok(leaf.eval_unnorm(x));
                }
                let (val, leaf_grad) = leaf.eval_unnorm_and_grad(x, active, &mut scratch.leaf_grad);
                for &idx in active {
                    if let Some(dst) = grad_out.get_mut(idx) {
                        *dst += scale * leaf_grad[idx];
                    }
                }
                Ok(val)
            }
            PreparedFactor::OverlapConst { factors, norm, .. } => {
                let fac = scale * norm.inv_z;
                let val = self.eval_product(factors, x, fac, want_grad, scratch, grad_out)?;
                let p = val * norm.inv_z;
                if want_grad {
                    norm.subtract_grad(active, fac * p, grad_out);
                }
                Ok(p)
            }
            PreparedFactor::OverlapDynamic {
                prod,
                group,
                obs_idx,
                ..
            } => self.eval_over_integral(
                (active, &[]),
                OVERLAP_NORM_ERROR,
                x,
                want_grad.then_some(scale),
                scratch,
                grad_out,
                |_, gx| prod.eval_group_unnorm_and_grad(group, x, self.domain, self.params, gx),
                |gz| prod.integrate_group_1d(group, *obs_idx, x, self.domain, self.params, gz),
            ),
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
        let read_event = |x_buf: &mut [f64], e: usize| {
            for (dst, col) in x_buf.iter_mut().zip(columns) {
                *dst = col[e];
            }
        };
        let column = |obs_idx: usize| columns.get(obs_idx).copied().unwrap_or(&[]);
        let accum_active = |factor: f64, src: &[f64], grad_out: &mut [f64]| {
            for &idx in &self.active {
                if let Some(dst) = grad_out.get_mut(idx) {
                    *dst += factor * src[idx];
                }
            }
        };

        match &self.kind {
            PreparedKind::Gaussian {
                obs_idx,
                mu,
                inv_sigma,
                norm,
                mean_grad,
                sigma_grad,
            } => {
                let col = column(*obs_idx);
                self.const_norm_batch(norm, n_events, weights, grad_out, |e, grad_weight, grad| {
                    let xv = value_or_nan(col, e);
                    if !xv.is_finite() {
                        return Err(0.0);
                    }
                    let t = (xv - mu) * inv_sigma;
                    let ln_g = -0.5 * t * t;
                    positive_density(ln_g.exp())?;
                    if grad_weight != 0.0 {
                        let t_inv_s = t * inv_sigma;
                        accum_sparse(mean_grad, grad_weight * t_inv_s, grad);
                        accum_sparse(sigma_grad, grad_weight * t * t_inv_s, grad);
                    }
                    Ok(ln_g)
                })
            }
            PreparedKind::Exponential {
                obs_idx,
                lam,
                norm,
                lam_grad,
            } => {
                let col = column(*obs_idx);
                self.const_norm_batch(norm, n_events, weights, grad_out, |e, grad_weight, grad| {
                    let xv = value_or_nan(col, e);
                    if !xv.is_finite() {
                        return Err(0.0);
                    }
                    let ln_g = lam * xv;
                    positive_density(ln_g.exp())?;
                    if grad_weight != 0.0 {
                        accum_sparse(lam_grad, grad_weight * xv, grad);
                    }
                    Ok(ln_g)
                })
            }
            PreparedKind::Leaf { leaf, norm } => {
                self.const_norm_batch(norm, n_events, weights, grad_out, |e, grad_weight, grad| {
                    read_event(&mut x_buf, e);
                    if grad_weight == 0.0 {
                        return Ok(positive_density(leaf.eval_unnorm(&x_buf))?.ln());
                    }
                    let (g, leaf_grad) =
                        leaf.eval_unnorm_and_grad(&x_buf, &self.active, &mut scratch.leaf_grad);
                    let g = positive_density(g)?;
                    accum_active(grad_weight / g, leaf_grad, grad);
                    Ok(g.ln())
                })
            }
            PreparedKind::Generic {
                generic,
                norm: Some(norm),
            } => {
                self.const_norm_batch(norm, n_events, weights, grad_out, |e, grad_weight, grad| {
                    read_event(&mut x_buf, e);
                    let formula = &mut scratch.formula;
                    if grad_weight == 0.0 {
                        let g = generic.eval_unnorm(&x_buf, self.params, formula, &mut []);
                        return Ok(positive_density(g)?.ln());
                    }
                    let leaf_grad = scratch.leaf_grad.get(self.params.len());
                    for &idx in &self.active {
                        leaf_grad[idx] = 0.0;
                    }
                    let g = generic.eval_unnorm(&x_buf, self.params, formula, leaf_grad);
                    let g = positive_density(g)?;
                    accum_active(grad_weight / g, leaf_grad, grad);
                    Ok(g.ln())
                })
            }
            _ => {
                let mut total_ll = 0.0_f64;
                let mut ev_grad = zeros_if(want_grad, self.params.len());
                for e in 0..n_events {
                    let we = weights.map_or(1.0, |w| w[e]);
                    let event_wants_grad = want_grad && we != 0.0;
                    let ev_grad: &mut [f64] = if event_wants_grad {
                        &mut ev_grad
                    } else {
                        &mut []
                    };
                    if event_wants_grad {
                        for &idx in &self.active {
                            ev_grad[idx] = 0.0;
                        }
                    }
                    read_event(&mut x_buf, e);
                    let p = self.eval_scaled_and_accum_grad(&x_buf, 1.0, &mut scratch, ev_grad)?;
                    if !p.is_finite() || p <= 0.0 {
                        return Err(format!(
                            "non-positive normalized PDF value {p} at event {e}"
                        ));
                    }
                    total_ll += we * p.ln();
                    if event_wants_grad {
                        accum_active(we / p, ev_grad, grad_out);
                    }
                }
                Ok(total_ll)
            }
        }
    }

    /// Weighted sum of `ln g - ln Z` over the events, subtracting the gradient of `ln Z` once
    /// after the event loop.
    ///
    /// `event(e, weight, grad_out)` returns `ln g` or the invalid density `g`, and accumulates
    /// `weight * grad(ln g)`; the weight it gets is zero when no gradient is wanted.
    #[inline]
    fn const_norm_batch(
        &self,
        norm: &ConstNorm,
        n_events: usize,
        weights: Option<&[f64]>,
        grad_out: &mut [f64],
        mut event: impl FnMut(usize, f64, &mut [f64]) -> Result<f64, f64>,
    ) -> Result<f64, String> {
        let want_grad = !grad_out.is_empty() && !self.active.is_empty();
        let mut total_ll = 0.0_f64;
        let mut sum_w = 0.0_f64;
        for e in 0..n_events {
            let we = weights.map_or(1.0, |w| w[e]);
            let grad_weight = if want_grad { we } else { 0.0 };
            let ln_g = event(e, grad_weight, grad_out)
                .map_err(|g| format!("non-positive unnormalized PDF value {g} at event {e}"))?;
            total_ll += we * (ln_g - norm.ln_z);
            sum_w += we;
        }
        if want_grad {
            norm.subtract_grad(&self.active, sum_w / norm.z, grad_out);
        }
        Ok(total_ll)
    }
}

const OVERLAP_NORM_ERROR: &str = "overlapping ProdPdf group has non-positive integral";

/// `g` if it can enter a logarithm, otherwise `Err(g)`.
#[inline]
fn positive_density(g: f64) -> Result<f64, f64> {
    if g.is_finite() && g > 0.0 {
        Ok(g)
    } else {
        Err(g)
    }
}
