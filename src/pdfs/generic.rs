//! `RooGenericPdf`: arbitrary differentiable [`crate::formula::Expr`] densities, with the peak
//! search that makes their numeric normalization safe.

use crate::error::{EngineError, EngineResult};
use crate::formula::{Expr, ExprScratch};

use super::analytic::domain_1d;
use super::special::{
    adaptive_integrate_vec_typed, adaptive_integrate_vec_typed_min_panels,
    graded_mesh_edges_params, QuadConfig, QuadError,
};
use super::{eval_expr, for_each_expr_partial, sorted_unique, value_or_nan, ParamRef};

pub(super) fn quad_error_to_engine(err: QuadError, context: String) -> EngineError {
    match err {
        QuadError::SubintervalLimitExceeded { rtol, .. } => {
            EngineError::subinterval_limit(rtol, format!("{context}: {err}"))
        }
        QuadError::NonFiniteIntegrand { .. } => {
            EngineError::non_finite("", format!("{context}: {err}"))
        }
        QuadError::InvalidBounds { .. } => {
            EngineError::out_of_domain("", format!("{context}: {err}"))
        }
    }
}

/// Argument binding for positional slot `@k` in [`GenericPdf`].
#[derive(Debug, Clone, PartialEq)]
pub enum GenericArg {
    /// Observable `x[obs_idx]`.
    Obs(usize),
    /// Parameter reference (`Const`, `Param`, `Expr`, etc.).
    Param(ParamRef),
}

/// Arbitrary differentiable expression PDF (`RooGenericPdf`) backed by [`crate::formula::Expr`].
///
/// **Dimensional limit:** Numeric normalization integration supports at most 2 integrated
/// observables (higher-dimensional `GenericPdf` integrals return an explicit `Err`).
#[derive(Debug, Clone, PartialEq)]
pub struct GenericPdf {
    pub expr: Expr,
    /// Positional bindings for `@0`, `@1`, ... in `expr`.
    pub bindings: Vec<GenericArg>,
}

impl GenericPdf {
    /// Construct and validate a [`GenericPdf`] from an expression string and positional bindings.
    pub fn from_str(formula: &str, bindings: Vec<GenericArg>) -> Result<Self, String> {
        let expr = crate::formula::parse(formula)?;
        expr.check()?;
        if let Some(max_a) = expr.max_arg() {
            if max_a >= bindings.len() {
                return Err(format!(
                    "GenericPdf formula references @{max_a} but only {} bindings were provided",
                    bindings.len()
                ));
            }
        }
        Ok(Self { expr, bindings })
    }

    /// Evaluate the expression and accumulate parameter derivatives into `grad_out`.
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        self.eval_with_tape(x, params, grad_out, &mut ExprScratch::new())
    }

    fn eval_with_tape(
        &self,
        x: &[f64],
        params: &[f64],
        grad_out: &mut [f64],
        tape: &mut ExprScratch,
    ) -> f64 {
        let n_args = self.bindings.len();
        let arg = |k: usize| match &self.bindings[k] {
            GenericArg::Obs(oi) => value_or_nan(x, *oi),
            GenericArg::Param(p) => p.eval_at(x, params),
        };
        if grad_out.is_empty() {
            return eval_expr(&self.expr, n_args, arg);
        }
        for_each_expr_partial(&self.expr, n_args, arg, tape, |k, partial, tape| {
            if let GenericArg::Param(p) = &self.bindings[k] {
                if partial.is_finite() {
                    p.accum_grad_at_with_scratch(x, params, partial, grad_out, tape);
                }
            }
        })
    }

    /// Inspect the formula AST (and optionally probe numerically when `domain` and all other
    /// observables are available) to detect localized `(centre, scale)` peak features and
    /// piecewise breakpoints along observable `obs_idx`.
    pub(crate) fn features_and_breakpoints_at(
        &self,
        obs_idx: usize,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
    ) -> (Vec<(f64, f64)>, Vec<f64>) {
        let mut slots = Vec::new();
        let mut args = Vec::with_capacity(self.bindings.len());
        for (k, b) in self.bindings.iter().enumerate() {
            let depends = match b {
                GenericArg::Obs(oi) => *oi == obs_idx,
                GenericArg::Param(p) => {
                    let mut p_obs = Vec::new();
                    p.collect_obs(&mut p_obs);
                    p_obs.contains(&obs_idx)
                }
            };
            if depends {
                slots.push(k);
            }
            args.push(match b {
                _ if depends => f64::NAN,
                GenericArg::Obs(oi) => value_or_nan(cond_x, *oi),
                GenericArg::Param(p) => p.eval_at(cond_x, params),
            });
        }
        if slots.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let others_known = (0..args.len()).all(|k| slots.contains(&k) || args[k].is_finite());

        let mut features: Vec<(f64, f64)> = Vec::new();
        let mut breakpoints: Vec<f64> = Vec::new();
        let formula = ObsFormula {
            slots: &slots,
            args: &args,
        };
        formula.collect_features(&self.expr, &mut features, &mut breakpoints);

        let range = domain
            .get(obs_idx)
            .copied()
            .filter(|&(lo, hi)| lo.is_finite() && hi.is_finite() && hi > lo);
        if let (Some((lo, hi)), true) = (range, others_known) {
            let mut x_buf = vec![0.0_f64; domain.len().max(cond_x.len()).max(obs_idx + 1)];
            x_buf[..cond_x.len()].copy_from_slice(cond_x);
            let mut eval_at = |xv: f64| -> f64 {
                x_buf[obs_idx] = xv;
                self.eval_unnorm_and_grad(&x_buf, params, &mut [])
            };
            tighten_feature_widths(&mut features, lo, hi, &mut eval_at);
            let n_scan = if domain.len() <= 1 { 4096 } else { 256 };
            add_scanned_peaks(&mut features, lo, hi, n_scan, &mut eval_at);
        }

        dedup_features(&mut features);
        breakpoints.retain(|v| v.is_finite());
        breakpoints.sort_by(f64::total_cmp);
        breakpoints.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * (1.0 + b.abs()));
        (features, breakpoints)
    }

    /// Integrate this `GenericPdf` over the specified observable indices `integrate_obs`
    /// (treating all other observables in `cond_x` as fixed).
    ///
    /// Quadrature failures keep their [`EngineError`] kind, without any string-matched control
    /// flow (`PDF-16`, `ARCH-04`).
    pub fn integral_over_obs_and_grad(
        &self,
        integrate_obs: &[usize],
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> EngineResult<f64> {
        self.expr
            .check()
            .map_err(|e| EngineError::invalid_argument("GenericPdf", e))?;
        let n_obs = domain
            .len()
            .max(cond_x.len())
            .max(integrate_obs.iter().map(|&oi| oi + 1).max().unwrap_or(0));
        let bounds =
            |oi| domain_1d(domain, oi).map_err(|e| EngineError::out_of_domain("GenericPdf", e));

        let (z, grad, active) = match *integrate_obs {
            [] => {
                // Constant over observables -> evaluate directly at cond_x
                let z = self.eval_unnorm_and_grad(cond_x, params, grad_out);
                return positive_integral(z, "", format_args!(""));
            }
            [oi] => {
                let (lo, hi) = bounds(oi)?;
                // Minimum 64 uniform panels + graded AST/probe features and purely relative tolerance
                // (atol = 0.0) so narrow peaks never slip between nodes and normalization is strictly
                // invariant under rescaling the formula by any positive constant.
                let (feats, bps) = self.features_and_breakpoints_at(oi, cond_x, domain, params);
                let edges = graded_mesh_edges_params(lo, hi, 64, &feats, &bps, 0.5, 12.0, 1.4);
                let mut density = Integrand::new(self, cond_x, n_obs, params, grad_out.len());
                let n_active = density.active.len();
                let (z, grad) = integrate_strictly(lo, hi, n_active, &edges, 4, |xv, out| {
                    density.x[oi] = xv;
                    density.eval(out)
                })
                .map_err(|e| {
                    quad_error_to_engine(
                        e,
                        format!(
                            "GenericPdf 1D quadrature failed to converge within strict rtol <= 1e-8 on [{lo}, {hi}]"
                        ),
                    )
                })?;
                positive_integral(z, "1D ", format_args!(" on [{lo}, {hi}]"))?;
                (z, grad, density.active)
            }
            [o0, o1] => {
                let (lo0, hi0) = bounds(o0)?;
                let (lo1, hi1) = bounds(o1)?;
                // Adaptive outer GK15 over o0 (with AST feature grading + 16 uniform base panels)
                // and adaptive inner GK15 over o1 (with AST + conditional feature grading).
                // Both use purely relative tolerance (atol = 0.0) for strict scale invariance.
                let (feats0, bps0) = self.features_and_breakpoints_at(o0, cond_x, domain, params);
                let edges0 = graded_mesh_edges_params(lo0, hi0, 16, &feats0, &bps0, 1.0, 10.0, 1.5);
                let mut density = Integrand::new(self, cond_x, n_obs, params, grad_out.len());
                let n_active = density.active.len();
                let mut inner_err: Option<EngineError> = None;
                let inner_integral = |x0: f64, outer_out: &mut [f64]| {
                    density.x[o0] = x0;
                    let (feats1, bps1) =
                        self.features_and_breakpoints_at(o1, &density.x, domain, params);
                    let edges1 =
                        graded_mesh_edges_params(lo1, hi1, 16, &feats1, &bps1, 1.0, 10.0, 1.5);
                    let inner = adaptive_integrate_vec_typed(
                        lo1,
                        hi1,
                        n_active,
                        relative_tolerance(1e-10, 14),
                        &edges1,
                        |x1, inner_out| {
                            density.x[o1] = x1;
                            density.eval(inner_out)
                        },
                    );
                    match inner {
                        Ok((iz, ig)) => {
                            outer_out.copy_from_slice(&ig);
                            iz
                        }
                        Err(e) => {
                            inner_err.get_or_insert_with(|| {
                                quad_error_to_engine(
                                    e,
                                    format!("GenericPdf 2D inner quadrature on [{lo1}, {hi1}]"),
                                )
                            });
                            f64::NAN
                        }
                    }
                };
                let outer = adaptive_integrate_vec_typed(
                    lo0,
                    hi0,
                    n_active,
                    relative_tolerance(1e-9, 12),
                    &edges0,
                    inner_integral,
                );
                if let Some(e) = inner_err {
                    return Err(e);
                }
                let (z, grad) = outer.map_err(|e| {
                    quad_error_to_engine(
                        e,
                        format!("GenericPdf 2D outer quadrature on [{lo0}, {hi0}]"),
                    )
                })?;
                positive_integral(
                    z,
                    "2D ",
                    format_args!(" on [{lo0}, {hi0}] x [{lo1}, {hi1}]"),
                )?;
                (z, grad, density.active)
            }
            _ => {
                return Err(EngineError::unsupported(
                    "GenericPdf >2D numeric integration",
                    format!(
                        "GenericPdf numeric integration supports up to 2 observables, got {}",
                        integrate_obs.len()
                    ),
                ))
            }
        };
        for (&idx, &g) in active.iter().zip(&grad) {
            grad_out[idx] += g;
        }
        Ok(z)
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let obs = self.observables();
        Ok(self.integral_over_obs_and_grad(&obs, cond_x, domain, params, grad_out)?)
    }

    /// Fast per-bin normalized probabilities and, with `want_grad`, exact parameter Jacobians over
    /// `edges` (`PDF-04`): runs ONE global feature & breakpoint scan over `[edges[0], edges[last]]`,
    /// builds ONE graded mesh, partitions interior mesh points by bin, and integrates each bin
    /// over active parameters only while preserving `PDF-16` strict tolerance (`rtol <= 1e-8`).
    /// The caller, [`super::Pdf::bin_integrals_opt_grad`], has checked `edges`.
    pub(crate) fn bin_integrals_opt_grad(
        &self,
        edges: &[f64],
        params: &[f64],
        want_grad: bool,
    ) -> EngineResult<(Vec<f64>, Vec<Vec<f64>>)> {
        self.expr
            .check()
            .map_err(|e| EngineError::invalid_argument("GenericPdf", e))?;

        let obs = self.observables();
        let [oi] = *obs else {
            return Err(EngineError::unsupported(
                "GenericPdf non-1D bin_integrals_and_grad",
                format!(
                    "GenericPdf bin_integrals_and_grad requires a 1D PDF, got {} observables",
                    obs.len()
                ),
            ));
        };
        let n_params = params.len();

        // Run ONE global feature + breakpoint scan over the entire observable range [edges[0], edges[last]].
        let (lo_all, hi_all) = (edges[0], edges[edges.len() - 1]);
        let mut full_dom = vec![(0.0, 1.0); oi + 1];
        full_dom[oi] = (lo_all, hi_all);
        let (feats, bps) = self.features_and_breakpoints_at(oi, &[], &full_dom, params);
        let mesh = graded_mesh_edges_params(lo_all, hi_all, 64, &feats, &bps, 0.5, 12.0, 1.4);

        let mut density = Integrand::new(
            self,
            &[],
            oi + 1,
            params,
            if want_grad { n_params } else { 0 },
        );
        let any_param_uses_obs = self
            .bindings
            .iter()
            .any(|b| matches!(b, GenericArg::Param(p) if p.uses_obs()));
        // `chain[j]` lists the (active slot, factor) pairs that turn the integral of the `j`-th
        // integrated derivative into parameter derivatives.
        let mut chain: Vec<Vec<(usize, f64)>> = Vec::new();
        let bins = if any_param_uses_obs {
            chain.extend((0..density.active.len()).map(|slot| vec![(slot, 1.0)]));
            integrate_bins(edges, &mesh, chain.len(), |xv, out| {
                density.x[oi] = xv;
                density.eval(out)
            })?
        } else {
            // The parameters are the same for all `x`: evaluate them once and integrate the
            // derivatives in the formula arguments only.
            let mut args = vec![0.0_f64; self.bindings.len()];
            let mut obs_slots = Vec::new();
            let mut grad_slots = Vec::new();
            for (k, b) in self.bindings.iter().enumerate() {
                let GenericArg::Param(p) = b else {
                    obs_slots.push(k);
                    continue;
                };
                if density.active.is_empty() {
                    args[k] = p.eval_at(&[], params);
                    continue;
                }
                let (val, sparse) = p.eval_grad(params);
                args[k] = val;
                let factors: Vec<(usize, f64)> = sparse
                    .into_iter()
                    .filter(|&(_, dp)| dp != 0.0 && dp.is_finite())
                    .filter_map(|(idx, dp)| Some((density.active.binary_search(&idx).ok()?, dp)))
                    .collect();
                if !factors.is_empty() {
                    grad_slots.push(k);
                    chain.push(factors);
                }
            }
            let mut partials = vec![0.0_f64; args.len()];
            integrate_bins(edges, &mesh, chain.len(), |xv, out| {
                for &s in &obs_slots {
                    args[s] = xv;
                }
                if out.is_empty() {
                    return self.expr.eval_value(&args);
                }
                let tape = &mut density.tape;
                let val = self.expr.eval_grad_into(&args, tape, &mut partials);
                for (slot, &k) in out.iter_mut().zip(&grad_slots) {
                    let partial = partials[k];
                    *slot = if partial.is_finite() { partial } else { 0.0 };
                }
                val
            })?
        };

        let active = &density.active;
        let n_active = active.len();
        let mut total = 0.0_f64;
        let mut total_grad = vec![0.0_f64; n_active];
        let mut bin_grads = vec![0.0_f64; bins.len() * n_active];
        for (b, (integral, derivs)) in bins.iter().enumerate() {
            total += integral;
            let row = &mut bin_grads[b * n_active..(b + 1) * n_active];
            for (&deriv, factors) in derivs.iter().zip(&chain) {
                if deriv != 0.0 {
                    for &(slot, factor) in factors {
                        let contrib = deriv * factor;
                        row[slot] += contrib;
                        total_grad[slot] += contrib;
                    }
                }
            }
        }
        if !total.is_finite() || total <= 0.0 {
            return Err(EngineError::non_finite(
                "GenericPdf",
                format!("bin_integrals_and_grad total integral must be > 0, got {total}"),
            ));
        }

        let inv_tot = 1.0 / total;
        let probs: Vec<f64> = bins
            .iter()
            .map(|(integral, _)| integral * inv_tot)
            .collect();
        let mut grads = Vec::new();
        if want_grad {
            grads = vec![vec![0.0_f64; n_params]; bins.len()];
            for (b, (grad, &prob)) in grads.iter_mut().zip(&probs).enumerate() {
                let row = &bin_grads[b * n_active..(b + 1) * n_active];
                for (slot, &idx) in active.iter().enumerate() {
                    grad[idx] = (row[slot] - prob * total_grad[slot]) * inv_tot;
                }
            }
        }
        Ok((probs, grads))
    }

    /// Sorted parameter indices below `n_params` the PDF depends on.
    fn active_params_below(&self, n_params: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for b in &self.bindings {
            if let GenericArg::Param(p) = b {
                p.collect_params(&mut out);
            }
        }
        out.retain(|&idx| idx < n_params);
        sorted_unique(out)
    }

    /// Sorted observable indices the PDF depends on.
    fn observables(&self) -> Vec<usize> {
        let mut out = Vec::new();
        for b in &self.bindings {
            match b {
                GenericArg::Obs(oi) => out.push(*oi),
                GenericArg::Param(p) => p.collect_obs(&mut out),
            }
        }
        sorted_unique(out)
    }
}

// ============================================================================
// Numeric normalization
// ============================================================================

/// The density at a movable point `x`, with its derivatives in the parameters it depends on.
struct Integrand<'a> {
    pdf: &'a GenericPdf,
    params: &'a [f64],
    x: Vec<f64>,
    /// Sorted indices of the parameters to differentiate in; empty for values only.
    active: Vec<usize>,
    /// Gradient in all parameters; only the `active` entries are ever non-zero.
    full_grad: Vec<f64>,
    tape: ExprScratch,
}

impl<'a> Integrand<'a> {
    /// Starts at `cond_x` in an `n_obs`-dimensional space; differentiates in `params[..n_grad]`.
    fn new(
        pdf: &'a GenericPdf,
        cond_x: &[f64],
        n_obs: usize,
        params: &'a [f64],
        n_grad: usize,
    ) -> Self {
        let mut x = vec![0.0_f64; n_obs];
        x[..cond_x.len()].copy_from_slice(cond_x);
        let active = pdf.active_params_below(n_grad);
        let full_grad = vec![0.0_f64; if active.is_empty() { 0 } else { n_grad }];
        Self {
            pdf,
            params,
            x,
            active,
            full_grad,
            tape: ExprScratch::new(),
        }
    }

    /// Density at `self.x`; writes the derivatives in the `active` parameters to `out`.
    fn eval(&mut self, out: &mut [f64]) -> f64 {
        for &idx in &self.active {
            self.full_grad[idx] = 0.0;
        }
        let (params, tape) = (self.params, &mut self.tape);
        let value = self
            .pdf
            .eval_with_tape(&self.x, params, &mut self.full_grad, tape);
        for (slot, &idx) in out.iter_mut().zip(&self.active) {
            *slot = self.full_grad[idx];
        }
        value
    }
}

/// Purely relative tolerance: strictly invariant under rescaling the integrand.
fn relative_tolerance(rtol: f64, max_depth: usize) -> QuadConfig {
    QuadConfig {
        rtol,
        atol: 0.0,
        max_depth,
    }
}

fn positive_integral(z: f64, prefix: &str, region: std::fmt::Arguments) -> EngineResult<f64> {
    if !z.is_finite() || z <= 0.0 {
        return Err(EngineError::non_finite(
            "GenericPdf",
            format!("{prefix}normalization integral is non-positive or non-finite ({z}){region}"),
        ));
    }
    Ok(z)
}

/// Integrate at a tight relative tolerance first (1e-10); if an algebraically expanded formula
/// has irreducible IEEE-754 cancellation jitter on the feature-graded mesh, allow bounded
/// relaxation only up to strict tolerance 1e-8 (never silently to 1e-6 or 1e-4, `PDF-16`).
fn integrate_strictly(
    lo: f64,
    hi: f64,
    n_extra: usize,
    breakpoints: &[f64],
    min_panels: usize,
    mut f: impl FnMut(f64, &mut [f64]) -> f64,
) -> Result<(f64, Vec<f64>), QuadError> {
    let mut attempt = |rtol, max_depth| {
        adaptive_integrate_vec_typed_min_panels(
            lo,
            hi,
            n_extra,
            relative_tolerance(rtol, max_depth),
            breakpoints,
            min_panels,
            &mut f,
        )
    };
    let mut result = attempt(1e-10, 20);
    for rtol in [1e-9, 1e-8] {
        if !matches!(result, Err(QuadError::SubintervalLimitExceeded { .. })) {
            break;
        }
        result = attempt(rtol, 18);
    }
    result
}

/// Integral of `f` and of its `n_extra` derivatives over every bin, each split at the points of
/// the sorted `mesh` inside it.
fn integrate_bins(
    edges: &[f64],
    mesh: &[f64],
    n_extra: usize,
    mut f: impl FnMut(f64, &mut [f64]) -> f64,
) -> EngineResult<Vec<(f64, Vec<f64>)>> {
    let mut bins = Vec::with_capacity(edges.len() - 1);
    for (b, w) in edges.windows(2).enumerate() {
        let (lo, hi) = (w[0], w[1]);
        let first = mesh.partition_point(|&x| x <= lo);
        let end = mesh.partition_point(|&x| x < hi).max(first);
        let bin = integrate_strictly(lo, hi, n_extra, &mesh[first..end], 1, &mut f).map_err(|e| {
            quad_error_to_engine(
                e,
                format!(
                    "GenericPdf bin {b} quadrature failed to converge within strict rtol <= 1e-8 on [{lo}, {hi}]"
                ),
            )
        })?;
        if !bin.0.is_finite() {
            return Err(EngineError::non_finite(
                "GenericPdf",
                format!("bin {b} integral is non-finite ({}) on [{lo}, {hi}]", bin.0),
            ));
        }
        bins.push(bin);
    }
    Ok(bins)
}

// ============================================================================
// Peak search in the formula text
// ============================================================================

/// A formula seen as a function of one observable `x`.
struct ObsFormula<'a> {
    /// Argument slots that depend on `x`.
    slots: &'a [usize],
    /// Values of all other arguments.
    args: &'a [f64],
}

/// `slope * f(inner_slope * x + inner_intercept) + intercept`, with `f` the logarithm or the
/// square root.
struct Transformed {
    is_log: bool,
    slope: f64,
    intercept: f64,
    inner_slope: f64,
    inner_intercept: f64,
}

impl Transformed {
    /// Localized `(centre, local_scale)` where the expression crosses zero (e.g. log-normal
    /// `(log(x) - log(mu)) / sigma` or sqrt-Gaussian `(sqrt(x) - c) / s`).
    fn zero_crossing(&self) -> Option<(f64, f64)> {
        if !self.slope.is_finite() || !self.intercept.is_finite() || self.slope == 0.0 {
            return None;
        }
        let target = -self.intercept / self.slope;
        let slope = self.inner_slope * self.slope;
        let (u, scale) = if self.is_log {
            if !target.is_finite() || target.abs() > 700.0 {
                return None;
            }
            let u = target.exp();
            (u, (u / slope).abs())
        } else {
            if !target.is_finite() || target < 0.0 {
                return None;
            }
            (target * target, (2.0 * target / slope).abs().max(1e-12))
        };
        let c = (u - self.inner_intercept) / self.inner_slope;
        (c.is_finite() && scale.is_finite() && scale > 0.0).then_some((c, scale))
    }
}

impl ObsFormula<'_> {
    fn depends_on_x(&self, expr: &Expr) -> bool {
        matches!(expr, Expr::Arg(k) if self.slots.contains(k))
            || expr.any_child(&mut |child| self.depends_on_x(child))
    }

    /// The value of `expr` if it does not depend on `x`.
    fn constant(&self, expr: &Expr) -> Option<f64> {
        (!self.depends_on_x(expr)).then(|| expr.eval_value(self.args))
    }

    /// Whether `expr` is a constant exponent 2.
    fn is_square(&self, exponent: &Expr) -> bool {
        self.constant(exponent)
            .is_some_and(|p| (p - 2.0).abs() <= 1e-12)
    }

    /// Coefficients `[a, b, c]` of `expr = a * x^2 + b * x + c`, if it is a polynomial in `x`
    /// that never exceeds `max_degree` (1 or 2) on the way.
    fn polynomial(&self, expr: &Expr, max_degree: usize) -> Option<[f64; 3]> {
        if let Some(v) = self.constant(expr) {
            return v.is_finite().then_some([0.0, 0.0, v]);
        }
        match expr {
            Expr::Arg(_) => Some([0.0, 1.0, 0.0]),
            Expr::Neg(a) => self.polynomial(a, max_degree).map(|p| p.map(|c| -c)),
            Expr::Binary('^', base, exp) if max_degree == 2 && self.is_square(exp) => {
                let [a, b, c] = self.polynomial(base, max_degree)?;
                (a == 0.0).then_some([b * b, 2.0 * b * c, c * c])
            }
            Expr::Binary(op, left, right) if *op != '^' => {
                let [a1, b1, c1] = self.polynomial(left, max_degree)?;
                let [a2, b2, c2] = self.polynomial(right, max_degree)?;
                let left_is_const = a1 == 0.0 && b1 == 0.0;
                let right_is_const = a2 == 0.0 && b2 == 0.0;
                match op {
                    '+' => Some([a1 + a2, b1 + b2, c1 + c2]),
                    '-' => Some([a1 - a2, b1 - b2, c1 - c2]),
                    '*' if left_is_const => Some([c1 * a2, c1 * b2, c1 * c2]),
                    '*' if right_is_const => Some([a1 * c2, b1 * c2, c1 * c2]),
                    '*' if max_degree == 2 && a1 == 0.0 && a2 == 0.0 => {
                        Some([b1 * b2, b1 * c2 + c1 * b2, c1 * c2])
                    }
                    '/' if right_is_const && c2 != 0.0 => Some([a1 / c2, b1 / c2, c1 / c2]),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// `Some((slope, intercept))` if `expr` is affine, `slope * x + intercept`.
    fn affine(&self, expr: &Expr) -> Option<(f64, f64)> {
        let [_, slope, intercept] = self.polynomial(expr, 1)?;
        Some((slope, intercept))
    }

    /// Match a squared affine expression `(slope * x + intercept)^2` (possibly negated or
    /// multiplied by a constant), returning `Some((centre, effective_slope_sq))` where the
    /// expression is `± effective_slope_sq * (x - centre)^2`.
    fn squared_affine(&self, expr: &Expr) -> Option<(f64, f64)> {
        let positive_constant = |e: &Expr| {
            self.constant(e)
                .map(f64::abs)
                .filter(|k| k.is_finite() && *k > 0.0)
        };
        match expr {
            Expr::Neg(inner) => self.squared_affine(inner),
            Expr::Binary('^', base, exp) if self.is_square(exp) => {
                let (s, b) = self.affine(base)?;
                (s.is_finite() && b.is_finite() && s != 0.0).then_some((-b / s, s * s))
            }
            Expr::Binary('*', a, b) => {
                if let (Some((sa, ba)), Some((sb, bb))) = (self.affine(a), self.affine(b)) {
                    if sa != 0.0 && sb != 0.0 {
                        let ca = -ba / sa;
                        let cb = -bb / sb;
                        if (ca - cb).abs() <= 1e-12 * (1.0 + ca.abs()) {
                            return Some((0.5 * (ca + cb), (sa * sb).abs()));
                        }
                    }
                }
                [(a, b), (b, a)].into_iter().find_map(|(factor, inner)| {
                    let k = positive_constant(factor)?;
                    let (c, s2) = self.squared_affine(inner)?;
                    Some((c, k * s2))
                })
            }
            Expr::Binary('/', a, b) => {
                let d = positive_constant(b)?;
                let (c, s2) = self.squared_affine(a)?;
                Some((c, s2 / d))
            }
            _ => None,
        }
    }

    /// Match `slope * f(lin(x)) + intercept` where `f` is `log`/`ln` or `sqrt` and `lin(x)` is
    /// affine.
    fn transformed(&self, expr: &Expr) -> Option<Transformed> {
        // `rescale` maps the (slope, intercept) of `inner` to those of `expr`.
        let rescaled = |inner: &Expr, rescale: &dyn Fn(f64, f64) -> (f64, f64)| {
            let t = self.transformed(inner)?;
            let (slope, intercept) = rescale(t.slope, t.intercept);
            Some(Transformed {
                slope,
                intercept,
                ..t
            })
        };
        match expr {
            Expr::Call(name, args) if args.len() == 1 => {
                let is_log = match name.as_str() {
                    "log" | "ln" => true,
                    "sqrt" => false,
                    _ => return None,
                };
                let (inner_slope, inner_intercept) = self.affine(&args[0])?;
                let is_localized =
                    inner_slope != 0.0 && inner_slope.is_finite() && inner_intercept.is_finite();
                is_localized.then_some(Transformed {
                    is_log,
                    slope: 1.0,
                    intercept: 0.0,
                    inner_slope,
                    inner_intercept,
                })
            }
            Expr::Neg(a) => rescaled(a, &|s, c| (-s, -c)),
            Expr::Binary(op, a, b) => match (op, self.constant(a), self.constant(b)) {
                ('+', Some(v), _) => rescaled(b, &|s, c| (s, c + v)),
                ('+', _, Some(v)) => rescaled(a, &|s, c| (s, c + v)),
                ('-', Some(v), _) => rescaled(b, &|s, c| (-s, v - c)),
                ('-', _, Some(v)) => rescaled(a, &|s, c| (s, c - v)),
                ('*', Some(v), _) => rescaled(b, &|s, c| (s * v, c * v)),
                ('*', _, Some(v)) => rescaled(a, &|s, c| (s * v, c * v)),
                ('/', _, Some(v)) if v != 0.0 && v.is_finite() => {
                    rescaled(a, &|s, c| (s / v, c / v))
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// Recursively walk `expr` extracting `(centre, scale)` peak features and comparison
    /// breakpoints.
    fn collect_features(
        &self,
        expr: &Expr,
        features: &mut Vec<(f64, f64)>,
        breakpoints: &mut Vec<f64>,
    ) {
        if !self.depends_on_x(expr) {
            return;
        }
        let usable_scale = |s: f64| s.is_finite() && s > 0.0;
        if let Some((slope, intercept)) = self.affine(expr) {
            // Skip bare unshifted/unscaled `x` (slope == 1, intercept == 0).
            let is_bare_x = intercept == 0.0 && (slope.abs() - 1.0).abs() <= 1e-12;
            if slope.is_finite() && intercept.is_finite() && slope != 0.0 && !is_bare_x {
                let c = -intercept / slope;
                let s = 1.0 / slope.abs();
                if c.is_finite() && usable_scale(s) {
                    features.push((c, s));
                }
            }
            return;
        }
        if let Some((c, s2)) = self.squared_affine(expr) {
            let s = 1.0 / s2.sqrt();
            if c.is_finite() && usable_scale(s2) && usable_scale(s) {
                features.push((c, s));
                return;
            }
        }
        // General expanded quadratic `a*x^2 + b*x + c` (e.g. expanded Gaussian exponent or
        // relativistic Breit-Wigner `x^2 - M^2`, `EXT-38`).
        if let Some([a, b, c]) = self.polynomial(expr, 2) {
            if a.is_finite() && b.is_finite() && c.is_finite() && a != 0.0 {
                let vert = -b / (2.0 * a);
                let s_vert = 1.0 / a.abs().sqrt();
                if vert.is_finite() && usable_scale(s_vert) {
                    features.push((vert, s_vert));
                }
                for root in quadratic_roots(a, b, c) {
                    let slope = (2.0 * a * root + b).abs();
                    if root.is_finite() && usable_scale(slope) {
                        features.push((root, 1.0 / slope));
                    }
                }
                return;
            }
        }
        if let Some(feature) = self.transformed(expr).and_then(|t| t.zero_crossing()) {
            features.push(feature);
            return;
        }
        if let Expr::Compare(_, left, right) = expr {
            if let (Some([a1, b1, c1]), Some([a2, b2, c2])) =
                (self.polynomial(left, 2), self.polynomial(right, 2))
            {
                // The comparison switches where the difference of both sides vanishes.
                let (a, b, c) = (a1 - a2, b1 - b2, c1 - c2);
                if a.abs() > 0.0 {
                    breakpoints.extend(quadratic_roots(a, b, c));
                } else if b.abs() > 0.0 {
                    breakpoints.push(-c / b);
                }
                return;
            }
        }
        expr.any_child(&mut |child| {
            self.collect_features(child, features, breakpoints);
            false
        });
    }
}

/// Real roots of `a * x^2 + b * x + c` for `a != 0`; empty if the discriminant is negative or
/// not finite.
fn quadratic_roots(a: f64, b: f64, c: f64) -> impl Iterator<Item = f64> {
    let disc = b * b - 4.0 * a * c;
    let has_roots = disc >= 0.0 && disc.is_finite();
    let sd = disc.sqrt();
    [(-b - sd) / (2.0 * a), (-b + sd) / (2.0 * a)]
        .into_iter()
        .filter(move |_| has_roots)
}

// ============================================================================
// Numeric peak search
// ============================================================================

/// Refine the width of any AST-extracted centre inside `[lo, hi]` whose linear slope gave a
/// coarser scale than the actual peak (e.g. `exp(-1e8*(x-c)^2)` or `1/((x-c)^2 + g^2)`).
fn tighten_feature_widths(
    features: &mut [(f64, f64)],
    lo: f64,
    hi: f64,
    eval_at: &mut impl FnMut(f64) -> f64,
) {
    let range = hi - lo;
    for (c, s) in features {
        if *c < lo || *c > hi {
            continue;
        }
        let fc = eval_at(*c);
        if !fc.is_finite() || fc <= 0.0 {
            continue;
        }
        let half_step = 0.5 * (*s).min(0.25 * range);
        let mut eval_inside = |x: f64| {
            if x >= lo && x <= hi {
                eval_at(x)
            } else {
                0.0
            }
        };
        let fl = eval_inside(*c - half_step);
        let fr = eval_inside(*c + half_step);
        if fl.max(fr) < 0.05 * fc || *s >= 0.05 * range {
            if let Some(hw) = probe_half_width_above(*c, lo, hi, fc, 0.0, eval_at) {
                *s = (*s).min(hw);
            }
        }
    }
}

/// Dense numeric multi-peak scan across `[lo, hi]` in `n_scan` steps, always run (not only when
/// the AST walk finds nothing): retains every distinct local maximum with its estimated half-width
/// (`EXT-38`), so hidden narrow bumps alongside visible wide features or opaque formulas cannot
/// be missed.
fn add_scanned_peaks(
    features: &mut Vec<(f64, f64)>,
    lo: f64,
    hi: f64,
    n_scan: usize,
    eval_at: &mut impl FnMut(f64) -> f64,
) {
    let range = hi - lo;
    let node = |i: usize| lo + range * (i as f64 / n_scan as f64);
    let vals: Vec<f64> = (0..=n_scan)
        .map(|i| finite_or_zero(eval_at(node(i))))
        .collect();
    for (left, mid, right) in prominent_maxima(&vals) {
        let mut best = (node(mid), vals[mid]);
        let base = vals[left].min(vals[right]).max(0.0);
        if left < mid && mid < right {
            best = golden_section_max(node(left), node(right), best, base, eval_at);
        }
        let (best_x, best_v) = best;
        if best_v <= base {
            continue;
        }
        if let Some(hw) = probe_half_width_above(best_x, lo, hi, best_v, base, eval_at) {
            // If an AST-extracted feature already sits on this exact peak, keep the
            // exact AST centre and tighten its scale instead of emitting a duplicate.
            let known = features
                .iter_mut()
                .find(|(c, s)| (best_x - *c).abs() <= 0.25 * (*s).max(hw));
            match known {
                Some((_, s)) => *s = (*s).min(hw),
                None => features.push((best_x, hw)),
            }
        }
    }
}

fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

/// Indices `(left, mid, right)` around the distinct local maxima of `vals` (interior ones and
/// sharp boundary spikes): the up to 32 most prominent, highest first, so that oscillating
/// functions cannot flood the quadrature mesh.
fn prominent_maxima(vals: &[f64]) -> Vec<(usize, usize, usize)> {
    let last = vals.len() - 1;
    let mut peaks: Vec<(f64, usize, usize, usize)> = Vec::new();
    let mut i = 1usize;
    while i < last {
        let v = vals[i];
        if v <= 0.0 || v <= vals[i - 1] {
            i += 1;
            continue;
        }
        let mut plateau_end = i;
        while plateau_end + 1 < last && vals[plateau_end + 1] == v {
            plateau_end += 1;
        }
        let right = vals[plateau_end + 1];
        if v > right {
            let base = vals[i - 1].min(right).max(0.0);
            let prominence = v - base;
            if prominence > 1e-6 * v || base == 0.0 {
                peaks.push((prominence, i - 1, (i + plateau_end) / 2, plateau_end + 1));
            }
        }
        i = plateau_end + 1;
    }
    for (edge, inner) in [(0, 1), (last, last - 1)] {
        let inner_val = vals[inner].max(0.0);
        if vals[edge] > 0.0 && vals[edge] > 4.0 * inner_val {
            let (left, right) = (edge.min(inner), edge.max(inner));
            peaks.push((vals[edge] - inner_val, left, edge, right));
        }
    }
    peaks.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
    peaks.truncate(32);
    peaks
        .into_iter()
        .map(|(_, left, mid, right)| (left, mid, right))
        .collect()
}

/// Sharpen the maximum `best = (x, value)` bracketed by `[a, b]` with 30 golden-section steps.
fn golden_section_max(
    mut a: f64,
    mut b: f64,
    mut best: (f64, f64),
    base: f64,
    eval_at: &mut impl FnMut(f64) -> f64,
) -> (f64, f64) {
    let phi = 0.618_033_988_749_894_9_f64;
    let mut eval_at = |x: f64| finite_or_zero(eval_at(x));
    let mut x1 = b - phi * (b - a);
    let mut x2 = a + phi * (b - a);
    let mut f1 = eval_at(x1);
    let mut f2 = eval_at(x2);
    for _ in 0..30 {
        for (x, f) in [(x1, f1), (x2, f2)] {
            if f > best.1 {
                best = (x, f);
            }
        }
        if f1 <= base && f2 <= base && best.1 > base {
            // Both golden probes landed in the zero/baseline tail of an ultra-narrow
            // peak: shrink the bracket symmetrically around the best point.
            a = 0.5 * (a + best.0);
            b = 0.5 * (b + best.0);
            x1 = b - phi * (b - a);
            x2 = a + phi * (b - a);
            f1 = eval_at(x1);
            f2 = eval_at(x2);
        } else if f1 > f2 {
            b = x2;
            (x2, f2) = (x1, f1);
            x1 = b - phi * (b - a);
            f1 = eval_at(x1);
        } else {
            a = x1;
            (x1, f1) = (x2, f2);
            x2 = a + phi * (b - a);
            f2 = eval_at(x2);
        }
    }
    best
}

/// Geometrically probe outward from a positive peak `f(c) = fc` above local baseline `base_v`
/// to find its approximate half-width.
fn probe_half_width_above(
    c: f64,
    lo: f64,
    hi: f64,
    fc: f64,
    base_v: f64,
    eval_at: &mut impl FnMut(f64) -> f64,
) -> Option<f64> {
    let range = hi - lo;
    let mut delta = 1e-10 * range;
    let max_delta = 0.25 * range;
    let thresh = base_v + 0.5 * (fc - base_v);
    let mut eval_inside = |x: f64| {
        if x >= lo && x <= hi {
            eval_at(x)
        } else {
            base_v
        }
    };
    while delta <= max_delta {
        let vmax = eval_inside(c - delta).max(eval_inside(c + delta));
        if vmax.is_finite() && vmax <= thresh {
            return Some(delta);
        }
        delta *= 2.0;
    }
    None
}

/// Deduplicate `(centre, scale)` feature pairs by merging near-identical centres (keeping the
/// narrower scale).
pub(crate) fn dedup_features(features: &mut Vec<(f64, f64)>) {
    features.retain(|&(c, s)| c.is_finite() && s.is_finite() && s > 0.0);
    features.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut merged: Vec<(f64, f64)> = Vec::with_capacity(features.len());
    for &(c, s) in features.iter() {
        if let Some(last) = merged.last_mut() {
            let c_tol = 1e-9 * (1.0 + last.0.abs().max(c.abs()));
            if (c - last.0).abs() <= c_tol && (s - last.1).abs() <= 0.1 * last.1.min(s) {
                last.1 = last.1.min(s);
                continue;
            }
        }
        merged.push((c, s));
    }
    *features = merged;
}
