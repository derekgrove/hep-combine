//! [`ParamRef`]: a PDF parameter as an expression of the model parameters and of observables.

use std::sync::Arc;

use super::{
    sorted_unique, value_or_nan, with_small_buf, HorizontalMorphTable, Pdf, Spline1DCurve,
    VerticalMorphBin,
};
use crate::formula::{Expr, ExprScratch};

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

/// Evaluate `expr` with `n_args` arguments, the `k`-th being `arg(k)`.
#[inline]
pub(super) fn eval_expr(expr: &Expr, n_args: usize, arg: impl Fn(usize) -> f64) -> f64 {
    with_small_buf::<16, _>(n_args, |args| {
        for (k, slot) in args.iter_mut().enumerate() {
            *slot = arg(k);
        }
        expr.eval_value(args)
    })
}

/// Evaluate `expr` at the arguments `arg(k)`, passing every non-zero partial derivative to
/// `chain(k, d expr / d arg_k, scratch)`.
#[inline]
pub(super) fn for_each_expr_partial(
    expr: &Expr,
    n_args: usize,
    arg: impl Fn(usize) -> f64,
    scratch: &mut ExprScratch,
    mut chain: impl FnMut(usize, f64, &mut ExprScratch),
) -> f64 {
    with_small_buf::<16, _>(n_args, |args| {
        for (k, slot) in args.iter_mut().enumerate() {
            *slot = arg(k);
        }
        with_small_buf::<16, _>(n_args, |partials| {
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
    /// [`ParametricHistPdf`](super::ParametricHistPdf)'s per-bin underflow floor without deep AST nesting).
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
                sum2.sqrt()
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
        if !self.accum_direct_grad(adjoint, grad_out) {
            // Made here, since even an empty workspace costs more than the direct case.
            self.accum_compound_grad(x, params, adjoint, grad_out, &mut ExprScratch::new());
        }
    }

    /// Accumulate the gradient of a constant, an observable or a parameter; `false` for the
    /// derived parameters.
    #[inline]
    fn accum_direct_grad(&self, adjoint: f64, grad_out: &mut [f64]) -> bool {
        match self {
            Self::Const(_) | Self::Obs(_) => true,
            Self::Param(i) => {
                if let Some(slot) = grad_out.get_mut(*i) {
                    *slot += adjoint;
                }
                true
            }
            _ => false,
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
        if !self.accum_direct_grad(adjoint, grad_out) {
            self.accum_compound_grad(x, params, adjoint, grad_out, scratch);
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
            Self::QuadSum(terms) => with_small_buf::<16, _>(terms.len(), |vals| {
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
