//! Composite and non-analytic PDF combinators matching RooFit / CMS Combine:
//! - [`AddPdf`] (`RooAddPdf`: non-recursive fractions, recursive fractions, and extended yield sums)
//! - [`ProdPdf`] (`RooProdPdf`: 2D/3D factorized products, conditional $p(x|y)q(y)$ products, and same-observable products)
//! - [`GenericPdf`] (`RooGenericPdf`: arbitrary differentiable [`crate::formula::Expr`])
//! - [`HistPdf`] (`RooHistPdf`: piecewise-constant and linear-interpolated binned templates)
//! - [`ParametricShapeBinPdf`] (`RooParametricShapeBinPdf`: exact per-bin integration on variable bin edges)

use crate::error::{EngineError, EngineResult};
use crate::fit::Rng;
use crate::formula::Expr;

use super::analytic::domain_1d;
use super::special::{
    adaptive_integrate_vec_typed, adaptive_integrate_vec_typed_min_panels, gauss_legendre_32,
    graded_mesh_edges_params, QuadConfig, QuadError,
};
use super::{ParamRef, Pdf};

fn quad_error_to_engine(err: QuadError, context: String) -> EngineError {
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

// ============================================================================
// 1. GenericPdf (RooGenericPdf)
// ============================================================================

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
        let nb = self.bindings.len();
        let mut stack_args = [0.0_f64; 16];
        let mut heap_args;
        let args: &mut [f64] = if nb <= stack_args.len() {
            &mut stack_args[..nb]
        } else {
            heap_args = vec![0.0_f64; nb];
            &mut heap_args
        };

        for (k, b) in self.bindings.iter().enumerate() {
            args[k] = match b {
                GenericArg::Obs(oi) => x.get(*oi).copied().unwrap_or(f64::NAN),
                GenericArg::Param(p) => p.eval_at(x, params),
            };
        }

        if grad_out.is_empty() {
            return self.expr.eval_value(args);
        }
        let (val, local_grad) = self.expr.eval_grad(args);
        for (k, b) in self.bindings.iter().enumerate() {
            if let GenericArg::Param(p) = b {
                let g = local_grad[k];
                if g != 0.0 && g.is_finite() {
                    p.accum_grad_at(x, params, g, grad_out);
                }
            }
        }
        val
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
        let mut target_slots = Vec::new();
        let mut base_args = Vec::with_capacity(self.bindings.len());
        let mut can_probe = true;
        for (k, b) in self.bindings.iter().enumerate() {
            match b {
                GenericArg::Obs(oi) => {
                    if *oi == obs_idx {
                        target_slots.push(k);
                        base_args.push(f64::NAN);
                    } else {
                        let v = cond_x.get(*oi).copied().unwrap_or(f64::NAN);
                        if !v.is_finite() {
                            can_probe = false;
                        }
                        base_args.push(v);
                    }
                }
                GenericArg::Param(p) => {
                    let mut p_obs = Vec::new();
                    p.collect_obs(&mut p_obs);
                    if p_obs.contains(&obs_idx) {
                        target_slots.push(k);
                        base_args.push(f64::NAN);
                    } else {
                        let v = p.eval_at(cond_x, params);
                        if !v.is_finite() {
                            can_probe = false;
                        }
                        base_args.push(v);
                    }
                }
            }
        }
        if target_slots.is_empty() {
            return (Vec::new(), Vec::new());
        }

        let mut features: Vec<(f64, f64)> = Vec::new();
        let mut breakpoints: Vec<f64> = Vec::new();
        extract_expr_features(
            &self.expr,
            &target_slots,
            &base_args,
            &mut features,
            &mut breakpoints,
        );

        let dom_opt = domain
            .get(obs_idx)
            .copied()
            .filter(|&(lo, hi)| lo.is_finite() && hi.is_finite() && hi > lo);

        if let (Some((lo, hi)), true) = (dom_opt, can_probe) {
            let range = hi - lo;
            let max_obs = domain.len().max(cond_x.len()).max(obs_idx + 1);
            let mut x_buf = vec![0.0_f64; max_obs];
            for (i, &v) in cond_x.iter().enumerate() {
                x_buf[i] = v;
            }
            let mut eval_at = |xv: f64| -> f64 {
                x_buf[obs_idx] = xv;
                self.eval_unnorm_and_grad(&x_buf, params, &mut [])
            };

            // Refine width of any AST-extracted centre inside [lo, hi] whose linear slope gave
            // a coarser scale than the actual peak (e.g. exp(-1e8*(x-c)^2) or 1/((x-c)^2 + g^2)).
            for (c, s) in &mut features {
                if *c >= lo && *c <= hi {
                    let fc = eval_at(*c);
                    if fc.is_finite() && fc > 0.0 {
                        let probe_s = (*s).min(0.25 * range);
                        let fl = if *c - 0.5 * probe_s >= lo {
                            eval_at(*c - 0.5 * probe_s)
                        } else {
                            0.0
                        };
                        let fr = if *c + 0.5 * probe_s <= hi {
                            eval_at(*c + 0.5 * probe_s)
                        } else {
                            0.0
                        };
                        if fl.max(fr) < 0.05 * fc || *s >= 0.05 * range {
                            if let Some(hw) = probe_half_width(*c, lo, hi, fc, &mut eval_at) {
                                if hw < *s {
                                    *s = hw;
                                }
                            }
                        }
                    }
                }
            }

            // Always run a dense numeric multi-peak scan across [lo, hi] (not only when AST
            // walking finds nothing!) and retain every distinct local maximum with its estimated
            // half-width (`EXT-38`), so hidden narrow bumps alongside visible wide features or
            // opaque formulas cannot be missed.
            let n_scan = if domain.len() <= 1 {
                4096usize
            } else {
                256usize
            };
            let mut vals = Vec::with_capacity(n_scan + 1);
            for i in 0..=n_scan {
                let xv = lo + range * (i as f64 / n_scan as f64);
                let v = eval_at(xv);
                vals.push(if v.is_finite() { v } else { 0.0 });
            }

            // Collect all distinct local maxima (interior + sharp boundary spikes).
            let mut peaks: Vec<(f64, usize, usize, usize)> = Vec::new();
            let mut i = 1usize;
            while i < n_scan {
                let v = vals[i];
                if v > 0.0 && v > vals[i - 1] {
                    let mut j = i;
                    while j + 1 < n_scan && vals[j + 1] == v {
                        j += 1;
                    }
                    let v_left = vals[i - 1];
                    let v_right = vals[j + 1];
                    if v > v_right {
                        let base = v_left.min(v_right).max(0.0);
                        let prom = v - base;
                        if prom > 1e-6 * v || base == 0.0 {
                            let center_i = (i + j) / 2;
                            peaks.push((prom, center_i, i - 1, j + 1));
                        }
                    }
                    i = j + 1;
                } else {
                    i += 1;
                }
            }
            if vals[0] > 0.0 && vals[0] > 4.0 * vals[1].max(0.0) {
                peaks.push((vals[0] - vals[1].max(0.0), 0, 0, 1));
            }
            if vals[n_scan] > 0.0 && vals[n_scan] > 4.0 * vals[n_scan - 1].max(0.0) {
                peaks.push((
                    vals[n_scan] - vals[n_scan - 1].max(0.0),
                    n_scan,
                    n_scan - 1,
                    n_scan,
                ));
            }

            // Retain up to 32 most prominent local maxima to prevent oscillating functions
            // from flooding the quadrature mesh while keeping every distinct physical peak.
            peaks.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            peaks.truncate(32);

            let phi = 0.618_033_988_749_894_9_f64;
            for &(_, idx_mid, idx_l, idx_r) in &peaks {
                let mut a = lo + range * (idx_l as f64 / n_scan as f64);
                let mut b = lo + range * (idx_r as f64 / n_scan as f64);
                let mut best_x = lo + range * (idx_mid as f64 / n_scan as f64);
                let mut best_v = vals[idx_mid];
                let base_v = vals[idx_l].min(vals[idx_r]).max(0.0);

                if idx_l < idx_r && idx_mid > idx_l && idx_mid < idx_r {
                    let mut x1 = b - phi * (b - a);
                    let mut x2 = a + phi * (b - a);
                    let mut f1 = eval_at(x1);
                    let mut f2 = eval_at(x2);
                    if !f1.is_finite() {
                        f1 = 0.0;
                    }
                    if !f2.is_finite() {
                        f2 = 0.0;
                    }
                    for _ in 0..30 {
                        if f1 > best_v {
                            best_v = f1;
                            best_x = x1;
                        }
                        if f2 > best_v {
                            best_v = f2;
                            best_x = x2;
                        }
                        if f1 <= base_v && f2 <= base_v && best_v > base_v {
                            // Both golden probes landed in the zero/baseline tail of an ultra-narrow
                            // peak: shrink the bracket symmetrically around `best_x`.
                            a = 0.5 * (a + best_x);
                            b = 0.5 * (b + best_x);
                            x1 = b - phi * (b - a);
                            x2 = a + phi * (b - a);
                            f1 = eval_at(x1);
                            f2 = eval_at(x2);
                            if !f1.is_finite() {
                                f1 = 0.0;
                            }
                            if !f2.is_finite() {
                                f2 = 0.0;
                            }
                        } else if f1 > f2 {
                            b = x2;
                            x2 = x1;
                            f2 = f1;
                            x1 = b - phi * (b - a);
                            f1 = eval_at(x1);
                            if !f1.is_finite() {
                                f1 = 0.0;
                            }
                        } else {
                            a = x1;
                            x1 = x2;
                            f1 = f2;
                            x2 = a + phi * (b - a);
                            f2 = eval_at(x2);
                            if !f2.is_finite() {
                                f2 = 0.0;
                            }
                        }
                    }
                }
                if best_v > base_v {
                    if let Some(hw) =
                        probe_half_width_above(best_x, lo, hi, best_v, base_v, &mut eval_at)
                    {
                        // If an AST-extracted feature already sits on this exact peak, keep the
                        // exact AST centre and tighten its scale instead of emitting a duplicate.
                        if let Some((_, s_existing)) = features
                            .iter_mut()
                            .find(|(c, s)| (best_x - *c).abs() <= 0.25 * (*s).max(hw))
                        {
                            *s_existing = (*s_existing).min(hw);
                        } else {
                            features.push((best_x, hw));
                        }
                    }
                }
            }
        }

        dedup_features(&mut features);
        breakpoints.retain(|v| v.is_finite());
        breakpoints.sort_by(f64::total_cmp);
        breakpoints.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * (1.0 + b.abs()));
        (features, breakpoints)
    }

    /// Integrate this `GenericPdf` over the specified observable indices `integrate_obs`
    /// (treating all other observables in `cond_x` as fixed).
    pub fn integral_over_obs_and_grad(
        &self,
        integrate_obs: &[usize],
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        self.integral_over_obs_and_grad_typed(integrate_obs, cond_x, domain, params, grad_out)
            .map_err(String::from)
    }

    /// Typed variant of [`Self::integral_over_obs_and_grad`] returning [`EngineError::SubintervalLimit`],
    /// [`EngineError::NonFinite`], [`EngineError::OutOfDomain`], or [`EngineError::Unsupported`]
    /// directly via [`QuadError`] without any string-matched control flow (`PDF-16`, `ARCH-04`).
    pub fn integral_over_obs_and_grad_typed(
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
        let want_grad = !grad_out.is_empty();
        let mut active = Vec::new();
        if want_grad {
            self.collect_params(&mut active);
            active.sort_unstable();
            active.dedup();
            active.retain(|&idx| idx < grad_out.len());
        }
        let n_active = active.len();
        let max_obs = domain
            .len()
            .max(cond_x.len())
            .max(integrate_obs.iter().copied().max().map_or(0, |m| m + 1));

        match integrate_obs.len() {
            0 => {
                // Constant over observables -> evaluate directly at cond_x
                let z = self.eval_unnorm_and_grad(cond_x, params, grad_out);
                if !z.is_finite() || z <= 0.0 {
                    return Err(EngineError::non_finite(
                        "GenericPdf",
                        format!("normalization integral is non-positive or non-finite ({z})"),
                    ));
                }
                Ok(z)
            }
            1 => {
                let oi = integrate_obs[0];
                let (lo, hi) = domain_1d(domain, oi)
                    .map_err(|e| EngineError::out_of_domain("GenericPdf", e))?;
                let mut x_buf = vec![0.0_f64; max_obs];
                for (i, &v) in cond_x.iter().enumerate() {
                    x_buf[i] = v;
                }
                let mut full_grad = if want_grad {
                    vec![0.0_f64; grad_out.len()]
                } else {
                    Vec::new()
                };
                // Minimum 64 uniform panels + graded AST/probe features and purely relative tolerance
                // (atol = 0.0) so narrow peaks never slip between nodes and normalization is strictly
                // invariant under rescaling the formula by any positive constant.
                let (feats, bps) = self.features_and_breakpoints_at(oi, cond_x, domain, params);
                let edges = graded_mesh_edges_params(lo, hi, 64, &feats, &bps, 0.5, 12.0, 1.4);
                let mut eval_1d = |xv: f64, out: &mut [f64]| -> f64 {
                    x_buf[oi] = xv;
                    if want_grad {
                        for &idx in &active {
                            full_grad[idx] = 0.0;
                        }
                        let v = self.eval_unnorm_and_grad(&x_buf, params, &mut full_grad);
                        for (slot, &idx) in active.iter().enumerate() {
                            out[slot] = full_grad[idx];
                        }
                        v
                    } else {
                        self.eval_unnorm_and_grad(&x_buf, params, &mut [])
                    }
                };
                // Try tight relative tolerance first (1e-10); if an algebraically expanded formula
                // has irreducible IEEE-754 cancellation jitter on the feature-graded mesh, allow
                // bounded relaxation only up to strict tolerance 1e-8 via typed `QuadError`
                // (never silently relaxing to 1e-6 or 1e-4, PDF-16).
                let mut last_res = adaptive_integrate_vec_typed(
                    lo,
                    hi,
                    n_active,
                    QuadConfig {
                        rtol: 1e-10,
                        atol: 0.0,
                        max_depth: 20,
                    },
                    &edges,
                    &mut eval_1d,
                );
                for &(rtol, max_depth) in &[(1e-9_f64, 18usize), (1e-8_f64, 18usize)] {
                    match &last_res {
                        Err(QuadError::SubintervalLimitExceeded { .. }) => {
                            last_res = adaptive_integrate_vec_typed(
                                lo,
                                hi,
                                n_active,
                                QuadConfig {
                                    rtol,
                                    atol: 0.0,
                                    max_depth,
                                },
                                &edges,
                                &mut eval_1d,
                            );
                        }
                        _ => break,
                    }
                }
                let (z, ext) = last_res.map_err(|e| {
                    quad_error_to_engine(
                        e,
                        format!(
                            "GenericPdf 1D quadrature failed to converge within strict rtol <= 1e-8 on [{lo}, {hi}]"
                        ),
                    )
                })?;
                if !z.is_finite() || z <= 0.0 {
                    return Err(EngineError::non_finite(
                        "GenericPdf",
                        format!(
                            "1D normalization integral is non-positive or non-finite ({z}) on [{lo}, {hi}]"
                        ),
                    ));
                }
                if want_grad {
                    for (slot, &idx) in active.iter().enumerate() {
                        grad_out[idx] += ext[slot];
                    }
                }
                Ok(z)
            }
            2 => {
                let o0 = integrate_obs[0];
                let o1 = integrate_obs[1];
                let (lo0, hi0) = domain_1d(domain, o0)
                    .map_err(|e| EngineError::out_of_domain("GenericPdf", e))?;
                let (lo1, hi1) = domain_1d(domain, o1)
                    .map_err(|e| EngineError::out_of_domain("GenericPdf", e))?;
                let mut x_buf = vec![0.0_f64; max_obs];
                for (i, &v) in cond_x.iter().enumerate() {
                    x_buf[i] = v;
                }
                let mut full_grad = if want_grad {
                    vec![0.0_f64; grad_out.len()]
                } else {
                    Vec::new()
                };
                // Adaptive outer GK15 over o0 (with AST feature grading + 16 uniform base panels)
                // and adaptive inner GK15 over o1 (with AST + conditional feature grading).
                // Both use purely relative tolerance (atol = 0.0) for strict scale invariance.
                let (feats0, bps0) = self.features_and_breakpoints_at(o0, cond_x, domain, params);
                let edges0 = graded_mesh_edges_params(lo0, hi0, 16, &feats0, &bps0, 1.0, 10.0, 1.5);
                let cfg_outer = QuadConfig {
                    rtol: 1e-9,
                    atol: 0.0,
                    max_depth: 12,
                };
                let cfg_inner = QuadConfig {
                    rtol: 1e-10,
                    atol: 0.0,
                    max_depth: 14,
                };
                let mut inner_err: Option<EngineError> = None;
                let res = adaptive_integrate_vec_typed(
                    lo0,
                    hi0,
                    n_active,
                    cfg_outer,
                    &edges0,
                    |x0, outer_out| {
                        x_buf[o0] = x0;
                        let (feats1, bps1) =
                            self.features_and_breakpoints_at(o1, &x_buf, domain, params);
                        let edges1 =
                            graded_mesh_edges_params(lo1, hi1, 16, &feats1, &bps1, 1.0, 10.0, 1.5);
                        match adaptive_integrate_vec_typed(
                            lo1,
                            hi1,
                            n_active,
                            cfg_inner,
                            &edges1,
                            |x1, inner_out| {
                                x_buf[o1] = x1;
                                if want_grad {
                                    for &idx in &active {
                                        full_grad[idx] = 0.0;
                                    }
                                    let v =
                                        self.eval_unnorm_and_grad(&x_buf, params, &mut full_grad);
                                    for (slot, &idx) in active.iter().enumerate() {
                                        inner_out[slot] = full_grad[idx];
                                    }
                                    v
                                } else {
                                    self.eval_unnorm_and_grad(&x_buf, params, &mut [])
                                }
                            },
                        ) {
                            Ok((iz, ig)) => {
                                if want_grad {
                                    outer_out.copy_from_slice(&ig);
                                }
                                iz
                            }
                            Err(e) => {
                                if inner_err.is_none() {
                                    inner_err = Some(quad_error_to_engine(
                                        e,
                                        format!("GenericPdf 2D inner quadrature on [{lo1}, {hi1}]"),
                                    ));
                                }
                                f64::NAN
                            }
                        }
                    },
                );
                if let Some(e) = inner_err {
                    return Err(e);
                }
                let (total_z, total_g) = res.map_err(|e| {
                    quad_error_to_engine(
                        e,
                        format!("GenericPdf 2D outer quadrature on [{lo0}, {hi0}]"),
                    )
                })?;
                if !total_z.is_finite() || total_z <= 0.0 {
                    return Err(EngineError::non_finite(
                        "GenericPdf",
                        format!(
                            "2D normalization integral is non-positive or non-finite ({total_z}) on [{lo0}, {hi0}] x [{lo1}, {hi1}]"
                        ),
                    ));
                }
                if want_grad {
                    for (slot, &idx) in active.iter().enumerate() {
                        grad_out[idx] += total_g[slot];
                    }
                }
                Ok(total_z)
            }
            k => Err(EngineError::unsupported(
                "GenericPdf >2D numeric integration",
                format!("GenericPdf numeric integration supports up to 2 observables, got {k}"),
            )),
        }
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let mut obs = Vec::new();
        self.collect_obs(&mut obs);
        obs.sort_unstable();
        obs.dedup();
        self.integral_over_obs_and_grad(&obs, cond_x, domain, params, grad_out)
    }

    /// Fast per-bin normalized probabilities and exact parameter Jacobians over `edges`
    /// (`PDF-04`): runs ONE global feature & breakpoint scan over `[edges[0], edges[last]]`,
    /// builds ONE graded mesh, partitions interior mesh points by bin, and integrates each bin
    /// over active parameters only while preserving `PDF-16` strict tolerance (`rtol <= 1e-8`).
    pub fn bin_integrals_and_grad(
        &self,
        edges: &[f64],
        params: &[f64],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        self.bin_integrals_opt_grad_typed(edges, params, true)
            .map_err(String::from)
    }

    /// Typed variant of [`Self::bin_integrals_and_grad`] returning [`EngineError::SubintervalLimit`],
    /// [`EngineError::NonFinite`], or [`EngineError::InvalidArgument`] directly (`PDF-16`, `ARCH-04`).
    pub fn bin_integrals_and_grad_typed(
        &self,
        edges: &[f64],
        params: &[f64],
    ) -> EngineResult<(Vec<f64>, Vec<Vec<f64>>)> {
        self.bin_integrals_opt_grad_typed(edges, params, true)
    }

    /// Internal per-bin integration supporting optional gradient skipping when `want_grad == false`.
    pub(crate) fn bin_integrals_opt_grad(
        &self,
        edges: &[f64],
        params: &[f64],
        want_grad: bool,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        self.bin_integrals_opt_grad_typed(edges, params, want_grad)
            .map_err(String::from)
    }

    /// Typed internal per-bin integration returning [`EngineError`] directly.
    pub(crate) fn bin_integrals_opt_grad_typed(
        &self,
        edges: &[f64],
        params: &[f64],
        want_grad: bool,
    ) -> EngineResult<(Vec<f64>, Vec<Vec<f64>>)> {
        if edges.len() < 2 {
            return Err(EngineError::invalid_argument(
                "GenericPdf",
                "bin_integrals_and_grad requires at least 2 edges",
            ));
        }
        for w in edges.windows(2) {
            if !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0] {
                return Err(EngineError::invalid_argument(
                    "GenericPdf",
                    format!(
                        "bin edges must be finite and strictly increasing, got {}..{}",
                        w[0], w[1]
                    ),
                ));
            }
        }
        self.expr
            .check()
            .map_err(|e| EngineError::invalid_argument("GenericPdf", e))?;

        let mut obs = Vec::new();
        self.collect_obs(&mut obs);
        obs.sort_unstable();
        obs.dedup();
        if obs.len() != 1 {
            return Err(EngineError::unsupported(
                "GenericPdf non-1D bin_integrals_and_grad",
                format!(
                    "GenericPdf bin_integrals_and_grad requires a 1D PDF, got {} observables",
                    obs.len()
                ),
            ));
        }
        let oi = obs[0];
        let n_bins = edges.len() - 1;
        let n_params = params.len();
        let compute_grad = want_grad && n_params > 0;

        let mut active = Vec::new();
        if compute_grad {
            self.collect_params(&mut active);
            active.sort_unstable();
            active.dedup();
            active.retain(|&idx| idx < n_params);
        }
        let n_active = active.len();
        let compute_grad = compute_grad && n_active > 0;

        // Run ONE global feature + breakpoint scan over the entire observable range [edges[0], edges[last]].
        let lo_all = edges[0];
        let hi_all = edges[n_bins];
        let mut full_dom = vec![(0.0, 1.0); oi + 1];
        full_dom[oi] = (lo_all, hi_all);
        let (feats, bps) = self.features_and_breakpoints_at(oi, &[], &full_dom, params);
        let global_mesh =
            graded_mesh_edges_params(lo_all, hi_all, 64, &feats, &bps, 0.5, 12.0, 1.4);

        // Check whether all Param bindings are observable-independent so we can hoist their
        // evaluations and integrate only the active binding slots during quadrature.
        let any_param_uses_obs = self.bindings.iter().any(|b| match b {
            GenericArg::Obs(_) => false,
            GenericArg::Param(p) => p.uses_obs(),
        });

        let mut raw_i = Vec::with_capacity(n_bins);
        let mut raw_g = if compute_grad {
            vec![0.0_f64; n_bins * n_active]
        } else {
            Vec::new()
        };
        let mut total_i = 0.0_f64;
        let mut total_g = if compute_grad {
            vec![0.0_f64; n_active]
        } else {
            Vec::new()
        };

        if !any_param_uses_obs {
            let nb = self.bindings.len();
            let mut args = vec![0.0_f64; nb];
            let mut obs_slots = Vec::new();
            let mut active_param_slots: Vec<(usize, Vec<(usize, f64)>)> = Vec::new();

            // Map global param index -> compact active slot index.
            let mut active_pos = vec![usize::MAX; n_params];
            for (slot, &idx) in active.iter().enumerate() {
                active_pos[idx] = slot;
            }

            for (k, b) in self.bindings.iter().enumerate() {
                match b {
                    GenericArg::Obs(_) => {
                        obs_slots.push(k);
                    }
                    GenericArg::Param(p) => {
                        if compute_grad {
                            let (val, sparse) = p.eval_grad(params);
                            args[k] = val;
                            let mut mapped: Vec<(usize, f64)> = Vec::new();
                            for (pidx, dp) in sparse {
                                if pidx < n_params && dp != 0.0 && dp.is_finite() {
                                    let slot = active_pos[pidx];
                                    if slot != usize::MAX {
                                        mapped.push((slot, dp));
                                    }
                                }
                            }
                            if !mapped.is_empty() {
                                active_param_slots.push((k, mapped));
                            }
                        } else {
                            args[k] = p.eval_at(&[], params);
                        }
                    }
                }
            }

            let n_slot_grads = if compute_grad {
                active_param_slots.len()
            } else {
                0
            };
            let mut mesh_ptr = 0usize;

            for b in 0..n_bins {
                let a = edges[b];
                let c = edges[b + 1];
                while mesh_ptr < global_mesh.len() && global_mesh[mesh_ptr] <= a {
                    mesh_ptr += 1;
                }
                let m_start = mesh_ptr;
                while mesh_ptr < global_mesh.len() && global_mesh[mesh_ptr] < c {
                    mesh_ptr += 1;
                }
                let bin_bps = &global_mesh[m_start..mesh_ptr];

                let mut eval_1d = |xv: f64, out: &mut [f64]| -> f64 {
                    for &s in &obs_slots {
                        args[s] = xv;
                    }
                    if n_slot_grads > 0 {
                        let (val, local_grad) = self.expr.eval_grad(&args);
                        for (g_idx, &(arg_slot, _)) in active_param_slots.iter().enumerate() {
                            let lg = local_grad[arg_slot];
                            out[g_idx] = if lg.is_finite() { lg } else { 0.0 };
                        }
                        val
                    } else {
                        self.expr.eval_value(&args)
                    }
                };

                let mut last_res = adaptive_integrate_vec_typed_min_panels(
                    a,
                    c,
                    n_slot_grads,
                    QuadConfig {
                        rtol: 1e-10,
                        atol: 0.0,
                        max_depth: 20,
                    },
                    bin_bps,
                    1,
                    &mut eval_1d,
                );
                for &(rtol, max_depth) in &[(1e-9_f64, 18usize), (1e-8_f64, 18usize)] {
                    match &last_res {
                        Err(QuadError::SubintervalLimitExceeded { .. }) => {
                            last_res = adaptive_integrate_vec_typed_min_panels(
                                a,
                                c,
                                n_slot_grads,
                                QuadConfig {
                                    rtol,
                                    atol: 0.0,
                                    max_depth,
                                },
                                bin_bps,
                                1,
                                &mut eval_1d,
                            );
                        }
                        _ => break,
                    }
                }
                let (ib, ext) = last_res.map_err(|e| {
                    quad_error_to_engine(
                        e,
                        format!(
                            "GenericPdf bin {b} quadrature failed to converge within strict rtol <= 1e-8 on [{a}, {c}]"
                        ),
                    )
                })?;
                if !ib.is_finite() {
                    return Err(EngineError::non_finite(
                        "GenericPdf",
                        format!("bin {b} integral is non-finite ({ib}) on [{a}, {c}]"),
                    ));
                }
                raw_i.push(ib);
                total_i += ib;
                if compute_grad {
                    let row = &mut raw_g[b * n_active..(b + 1) * n_active];
                    for (g_idx, (_, mapped)) in active_param_slots.iter().enumerate() {
                        let d_int = ext[g_idx];
                        if d_int != 0.0 {
                            for &(a_slot, dp) in mapped {
                                let contrib = d_int * dp;
                                row[a_slot] += contrib;
                                total_g[a_slot] += contrib;
                            }
                        }
                    }
                }
            }
        } else {
            // General fallback when a ParamRef inside GenericPdf references the integrated observable.
            let mut x_buf = vec![0.0_f64; oi + 1];
            let mut full_grad = if compute_grad {
                vec![0.0_f64; n_params]
            } else {
                Vec::new()
            };
            let n_extra = if compute_grad { n_active } else { 0 };
            let mut mesh_ptr = 0usize;

            for b in 0..n_bins {
                let a = edges[b];
                let c = edges[b + 1];
                while mesh_ptr < global_mesh.len() && global_mesh[mesh_ptr] <= a {
                    mesh_ptr += 1;
                }
                let m_start = mesh_ptr;
                while mesh_ptr < global_mesh.len() && global_mesh[mesh_ptr] < c {
                    mesh_ptr += 1;
                }
                let bin_bps = &global_mesh[m_start..mesh_ptr];

                let mut eval_1d = |xv: f64, out: &mut [f64]| -> f64 {
                    x_buf[oi] = xv;
                    if compute_grad {
                        for &idx in &active {
                            full_grad[idx] = 0.0;
                        }
                        let v = self.eval_unnorm_and_grad(&x_buf, params, &mut full_grad);
                        for (slot, &idx) in active.iter().enumerate() {
                            out[slot] = full_grad[idx];
                        }
                        v
                    } else {
                        self.eval_unnorm_and_grad(&x_buf, params, &mut [])
                    }
                };

                let mut last_res = adaptive_integrate_vec_typed_min_panels(
                    a,
                    c,
                    n_extra,
                    QuadConfig {
                        rtol: 1e-10,
                        atol: 0.0,
                        max_depth: 20,
                    },
                    bin_bps,
                    1,
                    &mut eval_1d,
                );
                for &(rtol, max_depth) in &[(1e-9_f64, 18usize), (1e-8_f64, 18usize)] {
                    match &last_res {
                        Err(QuadError::SubintervalLimitExceeded { .. }) => {
                            last_res = adaptive_integrate_vec_typed_min_panels(
                                a,
                                c,
                                n_extra,
                                QuadConfig {
                                    rtol,
                                    atol: 0.0,
                                    max_depth,
                                },
                                bin_bps,
                                1,
                                &mut eval_1d,
                            );
                        }
                        _ => break,
                    }
                }
                let (ib, ext) = last_res.map_err(|e| {
                    quad_error_to_engine(
                        e,
                        format!(
                            "GenericPdf bin {b} quadrature failed to converge within strict rtol <= 1e-8 on [{a}, {c}]"
                        ),
                    )
                })?;
                if !ib.is_finite() {
                    return Err(EngineError::non_finite(
                        "GenericPdf",
                        format!("bin {b} integral is non-finite ({ib}) on [{a}, {c}]"),
                    ));
                }
                raw_i.push(ib);
                total_i += ib;
                if compute_grad {
                    let row = &mut raw_g[b * n_active..(b + 1) * n_active];
                    for (slot, &val) in ext.iter().enumerate() {
                        row[slot] = val;
                        total_g[slot] += val;
                    }
                }
            }
        }

        if !total_i.is_finite() || total_i <= 0.0 {
            return Err(EngineError::non_finite(
                "GenericPdf",
                format!("bin_integrals_and_grad total integral must be > 0, got {total_i}"),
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
                if compute_grad {
                    let row = &raw_g[b * n_active..(b + 1) * n_active];
                    for (slot, &idx) in active.iter().enumerate() {
                        dpb[idx] = (row[slot] - pb * total_g[slot]) * inv_tot;
                    }
                }
                grads.push(dpb);
            }
        }
        Ok((probs, grads))
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        for b in &self.bindings {
            if let GenericArg::Param(p) = b {
                p.collect_params(out);
            }
        }
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        for b in &self.bindings {
            match b {
                GenericArg::Obs(oi) => out.push(*oi),
                GenericArg::Param(p) => p.collect_obs(out),
            }
        }
    }
}

/// Check if an [`Expr`] references any positional slot in `slots`.
fn expr_uses_slots(expr: &Expr, slots: &[usize]) -> bool {
    match expr {
        Expr::Number(_) => false,
        Expr::Arg(k) => slots.contains(k),
        Expr::Neg(a) | Expr::Not(a) => expr_uses_slots(a, slots),
        Expr::Binary(_, a, b) | Expr::Compare(_, a, b) | Expr::Logic(_, a, b) => {
            expr_uses_slots(a, slots) || expr_uses_slots(b, slots)
        }
        Expr::Ternary(c, a, b) => {
            expr_uses_slots(c, slots) || expr_uses_slots(a, slots) || expr_uses_slots(b, slots)
        }
        Expr::Call(_, args) => args.iter().any(|a| expr_uses_slots(a, slots)),
    }
}

/// If `expr` is affine `slope * x + intercept` in the observable slots `target_slots` (with all
/// other slots evaluated from `base_args`), returns `Some((slope, intercept))`.
fn linear_in_obs(expr: &Expr, target_slots: &[usize], base_args: &[f64]) -> Option<(f64, f64)> {
    if !expr_uses_slots(expr, target_slots) {
        let v = expr.eval_value(base_args);
        return v.is_finite().then_some((0.0, v));
    }
    match expr {
        Expr::Arg(k) if target_slots.contains(k) => Some((1.0, 0.0)),
        Expr::Neg(a) => linear_in_obs(a, target_slots, base_args).map(|(s, b)| (-s, -b)),
        Expr::Binary('+', a, b) => {
            let (sa, ba) = linear_in_obs(a, target_slots, base_args)?;
            let (sb, bb) = linear_in_obs(b, target_slots, base_args)?;
            Some((sa + sb, ba + bb))
        }
        Expr::Binary('-', a, b) => {
            let (sa, ba) = linear_in_obs(a, target_slots, base_args)?;
            let (sb, bb) = linear_in_obs(b, target_slots, base_args)?;
            Some((sa - sb, ba - bb))
        }
        Expr::Binary('*', a, b) => {
            let (sa, ba) = linear_in_obs(a, target_slots, base_args)?;
            let (sb, bb) = linear_in_obs(b, target_slots, base_args)?;
            if sa == 0.0 {
                Some((ba * sb, ba * bb))
            } else if sb == 0.0 {
                Some((sa * bb, ba * bb))
            } else {
                None
            }
        }
        Expr::Binary('/', a, b) => {
            let (sa, ba) = linear_in_obs(a, target_slots, base_args)?;
            let (sb, bb) = linear_in_obs(b, target_slots, base_args)?;
            if sb == 0.0 && bb != 0.0 {
                Some((sa / bb, ba / bb))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Match a squared affine expression `(slope * x + intercept)^2` (possibly negated or multiplied
/// by a constant), returning `Some((centre, effective_slope_sq))` where the expression is
/// `± effective_slope_sq * (x - centre)^2`.
fn quadratic_in_obs(expr: &Expr, target_slots: &[usize], base_args: &[f64]) -> Option<(f64, f64)> {
    match expr {
        Expr::Neg(inner) => quadratic_in_obs(inner, target_slots, base_args),
        Expr::Binary('^', base, exp) => {
            if !expr_uses_slots(exp, target_slots) {
                let p = exp.eval_value(base_args);
                if (p - 2.0).abs() <= 1e-12 {
                    let (s, b) = linear_in_obs(base, target_slots, base_args)?;
                    if s.is_finite() && b.is_finite() && s != 0.0 {
                        return Some((-b / s, s * s));
                    }
                }
            }
            None
        }
        Expr::Binary('*', a, b) => {
            if let (Some((sa, ba)), Some((sb, bb))) = (
                linear_in_obs(a, target_slots, base_args),
                linear_in_obs(b, target_slots, base_args),
            ) {
                if sa != 0.0 && sb != 0.0 {
                    let ca = -ba / sa;
                    let cb = -bb / sb;
                    if (ca - cb).abs() <= 1e-12 * (1.0 + ca.abs()) {
                        return Some((0.5 * (ca + cb), (sa * sb).abs()));
                    }
                }
            }
            if !expr_uses_slots(a, target_slots) {
                let k = a.eval_value(base_args).abs();
                if k.is_finite() && k > 0.0 {
                    if let Some((c, s2)) = quadratic_in_obs(b, target_slots, base_args) {
                        return Some((c, k * s2));
                    }
                }
            }
            if !expr_uses_slots(b, target_slots) {
                let k = b.eval_value(base_args).abs();
                if k.is_finite() && k > 0.0 {
                    if let Some((c, s2)) = quadratic_in_obs(a, target_slots, base_args) {
                        return Some((c, k * s2));
                    }
                }
            }
            None
        }
        Expr::Binary('/', a, b) => {
            if !expr_uses_slots(b, target_slots) {
                let d = b.eval_value(base_args).abs();
                if d.is_finite() && d > 0.0 {
                    if let Some((c, s2)) = quadratic_in_obs(a, target_slots, base_args) {
                        return Some((c, s2 / d));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// If `expr` is a polynomial of degree <= 2 in the observable slots `target_slots`,
/// `a * x^2 + b * x + c`, returns `Some((a, b, c))`.
fn poly2_in_obs(expr: &Expr, target_slots: &[usize], base_args: &[f64]) -> Option<(f64, f64, f64)> {
    if !expr_uses_slots(expr, target_slots) {
        let v = expr.eval_value(base_args);
        return v.is_finite().then_some((0.0, 0.0, v));
    }
    match expr {
        Expr::Arg(k) if target_slots.contains(k) => Some((0.0, 1.0, 0.0)),
        Expr::Neg(a) => poly2_in_obs(a, target_slots, base_args).map(|(p, q, r)| (-p, -q, -r)),
        Expr::Binary('+', a, b) => {
            let (a1, b1, c1) = poly2_in_obs(a, target_slots, base_args)?;
            let (a2, b2, c2) = poly2_in_obs(b, target_slots, base_args)?;
            Some((a1 + a2, b1 + b2, c1 + c2))
        }
        Expr::Binary('-', a, b) => {
            let (a1, b1, c1) = poly2_in_obs(a, target_slots, base_args)?;
            let (a2, b2, c2) = poly2_in_obs(b, target_slots, base_args)?;
            Some((a1 - a2, b1 - b2, c1 - c2))
        }
        Expr::Binary('*', a, b) => {
            let (a1, b1, c1) = poly2_in_obs(a, target_slots, base_args)?;
            let (a2, b2, c2) = poly2_in_obs(b, target_slots, base_args)?;
            if a1 == 0.0 && a2 == 0.0 {
                Some((b1 * b2, b1 * c2 + c1 * b2, c1 * c2))
            } else if a1 == 0.0 && b1 == 0.0 {
                Some((c1 * a2, c1 * b2, c1 * c2))
            } else if a2 == 0.0 && b2 == 0.0 {
                Some((a1 * c2, b1 * c2, c1 * c2))
            } else {
                None
            }
        }
        Expr::Binary('/', a, b) => {
            let (a1, b1, c1) = poly2_in_obs(a, target_slots, base_args)?;
            let (a2, b2, c2) = poly2_in_obs(b, target_slots, base_args)?;
            if a2 == 0.0 && b2 == 0.0 && c2 != 0.0 {
                Some((a1 / c2, b1 / c2, c1 / c2))
            } else {
                None
            }
        }
        Expr::Binary('^', base, exp) => {
            if !expr_uses_slots(exp, target_slots) {
                let p = exp.eval_value(base_args);
                if (p - 2.0).abs() <= 1e-12 {
                    let (a1, b1, c1) = poly2_in_obs(base, target_slots, base_args)?;
                    if a1 == 0.0 {
                        return Some((b1 * b1, 2.0 * b1 * c1, c1 * c1));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// Match `slope * f(lin(x)) + intercept` where `f` is `log`/`ln` or `sqrt` and `lin(x)` is
/// affine in `target_slots`, returning localized `(centre, local_scale)` where the expression
/// crosses zero (e.g. log-normal `(log(x) - log(mu)) / sigma` or sqrt-Gaussian `(sqrt(x) - c) / s`).
fn transformed_linear_feature(
    expr: &Expr,
    target_slots: &[usize],
    base_args: &[f64],
) -> Option<(f64, f64)> {
    #[derive(Clone, Copy)]
    enum Kind {
        Log,
        Sqrt,
    }
    fn decompose(
        expr: &Expr,
        target_slots: &[usize],
        base_args: &[f64],
    ) -> Option<(Kind, f64, f64, f64, f64)> {
        // Returns (kind, slope, intercept, inner_s, inner_b) representing
        // `slope * kind(inner_s * x + inner_b) + intercept`.
        match expr {
            Expr::Call(name, args) if args.len() == 1 => {
                let kind = match name.as_str() {
                    "log" | "ln" => Kind::Log,
                    "sqrt" => Kind::Sqrt,
                    _ => return None,
                };
                let (is, ib) = linear_in_obs(&args[0], target_slots, base_args)?;
                if is != 0.0 && is.is_finite() && ib.is_finite() {
                    Some((kind, 1.0, 0.0, is, ib))
                } else {
                    None
                }
            }
            Expr::Neg(a) => {
                let (k, s, b, is, ib) = decompose(a, target_slots, base_args)?;
                Some((k, -s, -b, is, ib))
            }
            Expr::Binary('+', a, b) => {
                if !expr_uses_slots(a, target_slots) {
                    let v = a.eval_value(base_args);
                    let (k, s, bi, is, ib) = decompose(b, target_slots, base_args)?;
                    Some((k, s, bi + v, is, ib))
                } else if !expr_uses_slots(b, target_slots) {
                    let v = b.eval_value(base_args);
                    let (k, s, bi, is, ib) = decompose(a, target_slots, base_args)?;
                    Some((k, s, bi + v, is, ib))
                } else {
                    None
                }
            }
            Expr::Binary('-', a, b) => {
                if !expr_uses_slots(a, target_slots) {
                    let v = a.eval_value(base_args);
                    let (k, s, bi, is, ib) = decompose(b, target_slots, base_args)?;
                    Some((k, -s, v - bi, is, ib))
                } else if !expr_uses_slots(b, target_slots) {
                    let v = b.eval_value(base_args);
                    let (k, s, bi, is, ib) = decompose(a, target_slots, base_args)?;
                    Some((k, s, bi - v, is, ib))
                } else {
                    None
                }
            }
            Expr::Binary('*', a, b) => {
                if !expr_uses_slots(a, target_slots) {
                    let v = a.eval_value(base_args);
                    let (k, s, bi, is, ib) = decompose(b, target_slots, base_args)?;
                    Some((k, s * v, bi * v, is, ib))
                } else if !expr_uses_slots(b, target_slots) {
                    let v = b.eval_value(base_args);
                    let (k, s, bi, is, ib) = decompose(a, target_slots, base_args)?;
                    Some((k, s * v, bi * v, is, ib))
                } else {
                    None
                }
            }
            Expr::Binary('/', a, b) => {
                if !expr_uses_slots(b, target_slots) {
                    let v = b.eval_value(base_args);
                    if v != 0.0 && v.is_finite() {
                        let (k, s, bi, is, ib) = decompose(a, target_slots, base_args)?;
                        return Some((k, s / v, bi / v, is, ib));
                    }
                }
                None
            }
            _ => None,
        }
    }

    let (kind, slope, intercept, is, ib) = decompose(expr, target_slots, base_args)?;
    if !slope.is_finite() || !intercept.is_finite() || slope == 0.0 {
        return None;
    }
    let target_f = -intercept / slope;
    match kind {
        Kind::Log => {
            if !target_f.is_finite() || target_f.abs() > 700.0 {
                return None;
            }
            let u = target_f.exp();
            let c = (u - ib) / is;
            let scale = (u / (is * slope)).abs();
            (c.is_finite() && scale.is_finite() && scale > 0.0).then_some((c, scale))
        }
        Kind::Sqrt => {
            if !target_f.is_finite() || target_f < 0.0 {
                return None;
            }
            let u = target_f * target_f;
            let c = (u - ib) / is;
            let scale = (2.0 * target_f / (is * slope)).abs().max(1e-12);
            (c.is_finite() && scale.is_finite() && scale > 0.0).then_some((c, scale))
        }
    }
}

/// Recursively walk `expr` extracting `(centre, scale)` peak features and comparison breakpoints.
fn extract_expr_features(
    expr: &Expr,
    target_slots: &[usize],
    base_args: &[f64],
    features: &mut Vec<(f64, f64)>,
    breakpoints: &mut Vec<f64>,
) {
    if !expr_uses_slots(expr, target_slots) {
        return;
    }
    if let Some((slope, intercept)) = linear_in_obs(expr, target_slots, base_args) {
        if slope.is_finite() && intercept.is_finite() && slope != 0.0 {
            // Skip bare unshifted/unscaled `x` (slope == 1, intercept == 0).
            if intercept != 0.0 || (slope.abs() - 1.0).abs() > 1e-12 {
                let c = -intercept / slope;
                let s = 1.0 / slope.abs();
                if c.is_finite() && s.is_finite() && s > 0.0 {
                    features.push((c, s));
                }
            }
        }
        return;
    }
    if let Some((c, s2)) = quadratic_in_obs(expr, target_slots, base_args) {
        if c.is_finite() && s2.is_finite() && s2 > 0.0 {
            let s = 1.0 / s2.sqrt();
            if s.is_finite() && s > 0.0 {
                features.push((c, s));
                return;
            }
        }
    }
    // General expanded quadratic `a*x^2 + b*x + c` (e.g. expanded Gaussian exponent or
    // relativistic Breit-Wigner `x^2 - M^2`, `EXT-38`).
    if let Some((a, b, c)) = poly2_in_obs(expr, target_slots, base_args) {
        if a.is_finite() && b.is_finite() && c.is_finite() && a != 0.0 {
            let vert = -b / (2.0 * a);
            let s_vert = 1.0 / a.abs().sqrt();
            if vert.is_finite() && s_vert.is_finite() && s_vert > 0.0 {
                features.push((vert, s_vert));
            }
            let disc = b * b - 4.0 * a * c;
            if disc >= 0.0 && disc.is_finite() {
                let sd = disc.sqrt();
                for root in [(-b - sd) / (2.0 * a), (-b + sd) / (2.0 * a)] {
                    let slope = (2.0 * a * root + b).abs();
                    if root.is_finite() && slope > 0.0 && slope.is_finite() {
                        features.push((root, 1.0 / slope));
                    }
                }
            }
            return;
        }
    }
    if let Some((c, s)) = transformed_linear_feature(expr, target_slots, base_args) {
        features.push((c, s));
        return;
    }
    match expr {
        Expr::Compare(_, a, b) => {
            if let (Some((sa, ba)), Some((sb, bb))) = (
                linear_in_obs(a, target_slots, base_args),
                linear_in_obs(b, target_slots, base_args),
            ) {
                let ds = sa - sb;
                if ds.abs() > 0.0 {
                    let bp = (bb - ba) / ds;
                    if bp.is_finite() {
                        breakpoints.push(bp);
                    }
                }
            } else if let (Some((a1, b1, c1)), Some((a2, b2, c2))) = (
                poly2_in_obs(a, target_slots, base_args),
                poly2_in_obs(b, target_slots, base_args),
            ) {
                let (da, db, dc) = (a1 - a2, b1 - b2, c1 - c2);
                if da.abs() > 0.0 {
                    let disc = db * db - 4.0 * da * dc;
                    if disc >= 0.0 && disc.is_finite() {
                        let sd = disc.sqrt();
                        for bp in [(-db - sd) / (2.0 * da), (-db + sd) / (2.0 * da)] {
                            if bp.is_finite() {
                                breakpoints.push(bp);
                            }
                        }
                    }
                } else if db.abs() > 0.0 {
                    let bp = -dc / db;
                    if bp.is_finite() {
                        breakpoints.push(bp);
                    }
                }
            } else {
                extract_expr_features(a, target_slots, base_args, features, breakpoints);
                extract_expr_features(b, target_slots, base_args, features, breakpoints);
            }
        }
        Expr::Neg(a) | Expr::Not(a) => {
            extract_expr_features(a, target_slots, base_args, features, breakpoints);
        }
        Expr::Binary(_, a, b) | Expr::Logic(_, a, b) => {
            extract_expr_features(a, target_slots, base_args, features, breakpoints);
            extract_expr_features(b, target_slots, base_args, features, breakpoints);
        }
        Expr::Ternary(c, a, b) => {
            extract_expr_features(c, target_slots, base_args, features, breakpoints);
            extract_expr_features(a, target_slots, base_args, features, breakpoints);
            extract_expr_features(b, target_slots, base_args, features, breakpoints);
        }
        Expr::Call(_, args) => {
            for a in args {
                extract_expr_features(a, target_slots, base_args, features, breakpoints);
            }
        }
        Expr::Number(_) | Expr::Arg(_) => {}
    }
}

/// Geometrically probe outward from a positive peak `f(c) = fc` above local baseline `base_v`
/// to find its approximate half-width.
fn probe_half_width_above<F: FnMut(f64) -> f64>(
    c: f64,
    lo: f64,
    hi: f64,
    fc: f64,
    base_v: f64,
    eval_at: &mut F,
) -> Option<f64> {
    let range = hi - lo;
    let mut delta = 1e-10 * range;
    let max_delta = 0.25 * range;
    let thresh = base_v + 0.5 * (fc - base_v);
    while delta <= max_delta {
        let vl = if c - delta >= lo {
            eval_at(c - delta)
        } else {
            base_v
        };
        let vr = if c + delta <= hi {
            eval_at(c + delta)
        } else {
            base_v
        };
        let vmax = vl.max(vr);
        if vmax.is_finite() && vmax <= thresh {
            return Some(delta);
        }
        delta *= 2.0;
    }
    None
}

/// Geometrically probe outward from a positive peak `f(c) = fc` to find its approximate half-width.
fn probe_half_width<F: FnMut(f64) -> f64>(
    c: f64,
    lo: f64,
    hi: f64,
    fc: f64,
    eval_at: &mut F,
) -> Option<f64> {
    probe_half_width_above(c, lo, hi, fc, 0.0, eval_at)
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

// ============================================================================
// 2. HistPdf (RooHistPdf)
// ============================================================================

/// Interpolation mode for [`HistPdf`] (`RooHistPdf`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistInterpolation {
    /// Order 0: piecewise-constant density $d_i = \text{content}_i / (e_{i+1} - e_i)$ within each bin.
    PiecewiseConstant,
    /// Order 1: continuous piecewise-linear interpolation between bin centers $(c_i, d_i)$,
    /// flat in $[e_0, c_0]$ and $[c_{B-1}, e_B]$.
    Linear,
    /// Order $k \ge 2$: RooFit `RooDataHist::interpolateDim` local Lagrange/Neville polynomial
    /// interpolation over neighboring bin centers with mirrored boundary ghost bins (`WS-11`).
    Polynomial(usize),
}

/// 1D histogram template PDF (`RooHistPdf`) with arbitrary variable bin edges and exact integration.
///
/// Supports 1D histograms with interpolation order 0 (piecewise-constant), 1 (piecewise-linear),
/// and higher-order polynomial interpolation `intOrder >= 2` (`WS-11`).
#[derive(Debug, Clone, PartialEq)]
pub struct HistPdf {
    pub obs_idx: usize,
    /// Strictly increasing bin edges (length $B + 1$).
    pub bin_edges: Vec<f64>,
    /// Non-negative bin contents (length $B$, matching `TH1` / `RooDataHist` counts per bin).
    pub bin_contents: Vec<f64>,
    pub interpolation: HistInterpolation,
}

impl HistPdf {
    pub fn validate(&self) -> Result<(), String> {
        if self.bin_edges.len() < 2 {
            return Err("HistPdf requires at least 2 bin edges".into());
        }
        if self.bin_contents.len() + 1 != self.bin_edges.len() {
            return Err(format!(
                "HistPdf bin_contents length ({}) must equal bin_edges.len() - 1 ({})",
                self.bin_contents.len(),
                self.bin_edges.len() - 1
            ));
        }
        for w in self.bin_edges.windows(2) {
            if !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0] {
                return Err(format!(
                    "HistPdf bin_edges must be finite and strictly increasing, got {}..{}",
                    w[0], w[1]
                ));
            }
        }
        for (i, &c) in self.bin_contents.iter().enumerate() {
            if !c.is_finite() || c < 0.0 {
                return Err(format!(
                    "HistPdf bin {i} content must be finite >= 0, got {c}"
                ));
            }
        }
        if let HistInterpolation::Polynomial(ord) = self.interpolation {
            if ord == 0 || ord > 16 {
                return Err(format!(
                    "HistPdf polynomial interpolation order must be in 1..=16, got {ord}"
                ));
            }
        }
        Ok(())
    }

    #[inline]
    fn bin_density(&self, i: usize) -> f64 {
        let w = self.bin_edges[i + 1] - self.bin_edges[i];
        self.bin_contents[i] / w
    }

    #[inline]
    fn bin_center(&self, i: usize) -> f64 {
        0.5 * (self.bin_edges[i] + self.bin_edges[i + 1])
    }

    /// Lookup stencil knot `(x_k, d_k)` for bin index `idx`, with RooFit-matching ghost bins
    /// for `idx < 0` and `idx >= nb`.
    #[inline]
    fn stencil_point(&self, idx: isize) -> (f64, f64) {
        let nb = self.bin_contents.len();
        if idx < 0 {
            let w0 = self.bin_edges[1] - self.bin_edges[0];
            (
                self.bin_edges[0] + (idx as f64 + 0.5) * w0,
                self.bin_density(0),
            )
        } else if idx >= nb as isize {
            let w_last = self.bin_edges[nb] - self.bin_edges[nb - 1];
            (
                self.bin_edges[nb] + ((idx - nb as isize) as f64 + 0.5) * w_last,
                self.bin_density(nb - 1),
            )
        } else {
            let u = idx as usize;
            (self.bin_center(u), self.bin_density(u))
        }
    }

    /// Evaluate RooFit `RooDataHist::interpolateDim` degree-`order` Neville polynomial at scalar `xv`.
    fn eval_polynomial_scalar(&self, xv: f64, order: usize) -> f64 {
        let nb = self.bin_contents.len();
        if nb == 1 {
            return self.bin_density(0);
        }
        // Largest bin-center index `j` with `bin_center(j) <= xv` (or `-1` if `xv < bin_center(0)`).
        let j: isize = if xv < self.bin_center(0) {
            -1
        } else if xv >= self.bin_center(nb - 1) {
            (nb - 1) as isize
        } else {
            let mut lo = 0usize;
            let mut hi = nb - 1;
            while lo + 1 < hi {
                let mid = (lo + hi) / 2;
                if self.bin_center(mid) <= xv {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo as isize
        };
        let eff_order = order.min(16);
        let half_l = (eff_order / 2) as isize;
        let half_r = eff_order.div_ceil(2) as isize;
        let (idx_lo, idx_hi) = if eff_order.is_multiple_of(2) {
            let center = j.clamp(0, nb as isize - 1);
            (
                (center - half_l).max(-1),
                (center + half_r).min(nb as isize),
            )
        } else {
            ((j - half_l).max(-1), (j + half_r).min(nb as isize))
        };
        let m = (idx_hi - idx_lo + 1).max(1) as usize;
        let mut xs = [0.0_f64; 17];
        let mut p = [0.0_f64; 17];
        let n_pts = m.min(xs.len());
        for k in 0..n_pts {
            let (xk, yk) = self.stencil_point(idx_lo + k as isize);
            xs[k] = xk;
            p[k] = yk;
        }
        // Neville's table for exact degree-(n_pts - 1) polynomial evaluation.
        for level in 1..n_pts {
            for i in (level..n_pts).rev() {
                let denom = xs[i] - xs[i - level];
                if denom.abs() > 0.0 {
                    p[i] = ((xv - xs[i - level]) * p[i] - (xv - xs[i]) * p[i - 1]) / denom;
                }
            }
        }
        let val = p[n_pts - 1];
        if val.is_finite() {
            val.max(0.0)
        } else {
            0.0
        }
    }

    /// Evaluate unnormalized histogram density at scalar observable coordinate `xv`.
    pub fn eval_unnorm_scalar(&self, xv: f64) -> f64 {
        let nb = self.bin_contents.len();
        if nb == 0 || self.bin_edges.len() != nb + 1 {
            return 0.0;
        }
        let x_lo = self.bin_edges[0];
        let x_hi = self.bin_edges[nb];
        if !xv.is_finite() || xv < x_lo || xv > x_hi {
            return 0.0;
        }

        match self.interpolation {
            HistInterpolation::PiecewiseConstant => {
                // Find i such that bin_edges[i] <= xv < bin_edges[i+1] (include right endpoint in last bin).
                let idx = self.bin_edges.partition_point(|&e| e <= xv);
                let i = if idx == 0 { 0 } else { (idx - 1).min(nb - 1) };
                self.bin_density(i)
            }
            HistInterpolation::Linear => {
                if nb == 1 {
                    return self.bin_density(0);
                }
                let c0 = self.bin_center(0);
                if xv <= c0 {
                    return self.bin_density(0);
                }
                let c_last = self.bin_center(nb - 1);
                if xv >= c_last {
                    return self.bin_density(nb - 1);
                }
                // Binary search bin centers: find largest i with center(i) <= xv
                let mut lo = 0usize;
                let mut hi = nb - 1;
                while lo + 1 < hi {
                    let mid = (lo + hi) / 2;
                    if self.bin_center(mid) <= xv {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let ci = self.bin_center(lo);
                let cj = self.bin_center(lo + 1);
                let di = self.bin_density(lo);
                let dj = self.bin_density(lo + 1);
                let t = (xv - ci) / (cj - ci);
                di + t * (dj - di)
            }
            HistInterpolation::Polynomial(order) => self.eval_polynomial_scalar(xv, order),
        }
    }

    /// Evaluate unnormalized histogram density at `x`.
    pub fn eval_unnorm(&self, x: &[f64]) -> f64 {
        let xv = x.get(self.obs_idx).copied().unwrap_or(f64::NAN);
        self.eval_unnorm_scalar(xv)
    }

    /// Build piecewise-linear segments `(a, b, da, db)` for exact integration & sampling of Linear mode.
    fn linear_segments(&self) -> Vec<(f64, f64, f64, f64)> {
        let nb = self.bin_contents.len();
        let mut segs = Vec::with_capacity(nb + 1);
        if nb == 0 {
            return segs;
        }
        let c0 = self.bin_center(0);
        let d0 = self.bin_density(0);
        segs.push((self.bin_edges[0], c0, d0, d0));
        for i in 0..(nb - 1) {
            segs.push((
                self.bin_center(i),
                self.bin_center(i + 1),
                self.bin_density(i),
                self.bin_density(i + 1),
            ));
        }
        let c_last = self.bin_center(nb - 1);
        let d_last = self.bin_density(nb - 1);
        segs.push((c_last, self.bin_edges[nb], d_last, d_last));
        segs
    }

    /// Sorted knot intervals `(a, b)` on which `Polynomial(order)` uses a single fixed stencil.
    fn polynomial_segments(&self) -> Vec<(f64, f64)> {
        let nb = self.bin_contents.len();
        let mut segs = Vec::with_capacity(nb + 1);
        if nb == 0 {
            return segs;
        }
        segs.push((self.bin_edges[0], self.bin_center(0)));
        for i in 0..(nb - 1) {
            segs.push((self.bin_center(i), self.bin_center(i + 1)));
        }
        segs.push((self.bin_center(nb - 1), self.bin_edges[nb]));
        segs
    }

    /// Exact integral over `domain[self.obs_idx]`.
    pub fn integral(&self, domain: &[(f64, f64)]) -> Result<f64, String> {
        self.validate()?;
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let nb = self.bin_contents.len();
        match self.interpolation {
            HistInterpolation::PiecewiseConstant => {
                let mut sum = 0.0_f64;
                for i in 0..nb {
                    let a = lo.max(self.bin_edges[i]);
                    let b = hi.min(self.bin_edges[i + 1]);
                    if b > a {
                        let w = self.bin_edges[i + 1] - self.bin_edges[i];
                        if a == self.bin_edges[i] && b == self.bin_edges[i + 1] {
                            sum += self.bin_contents[i];
                        } else {
                            sum += self.bin_contents[i] * ((b - a) / w);
                        }
                    }
                }
                Ok(sum)
            }
            HistInterpolation::Linear => {
                let mut sum = 0.0_f64;
                for (sa, sb, da, db) in self.linear_segments() {
                    let a = lo.max(sa);
                    let b = hi.min(sb);
                    if b > a {
                        let span = sb - sa;
                        let fa = da + ((a - sa) / span) * (db - da);
                        let fb = da + ((b - sa) / span) * (db - da);
                        sum += 0.5 * (fa + fb) * (b - a);
                    }
                }
                Ok(sum)
            }
            HistInterpolation::Polynomial(order) => {
                let mut sum = 0.0_f64;
                for (sa, sb) in self.polynomial_segments() {
                    let a = lo.max(sa);
                    let b = hi.min(sb);
                    if b > a {
                        // 32-pt Gauss-Legendre is exact to machine precision for any polynomial
                        // up to degree 63 on a fixed-stencil segment.
                        sum += gauss_legendre_32(a, b, |xv| self.eval_polynomial_scalar(xv, order));
                    }
                }
                Ok(sum)
            }
        }
    }

    /// Exact inverse-CDF (or piecewise majorant rejection for `Polynomial`) sampling on `[lo, hi]`.
    pub fn sample_1d(&self, lo: f64, hi: f64, n: usize, rng: &mut Rng) -> Result<Vec<f64>, String> {
        self.validate()?;
        let mut out = Vec::with_capacity(n);
        match self.interpolation {
            HistInterpolation::PiecewiseConstant => {
                let mut segs: Vec<(f64, f64, f64)> = Vec::new(); // (a, b, cum_mass)
                let mut total = 0.0_f64;
                for i in 0..self.bin_contents.len() {
                    let a = lo.max(self.bin_edges[i]);
                    let b = hi.min(self.bin_edges[i + 1]);
                    if b > a {
                        let mass = self.bin_density(i) * (b - a);
                        if mass > 0.0 {
                            total += mass;
                            segs.push((a, b, total));
                        }
                    }
                }
                if total <= 0.0 {
                    return Err("HistPdf has zero probability mass on sampling domain".into());
                }
                for _ in 0..n {
                    let target = rng.uniform() * total;
                    let idx = segs
                        .partition_point(|&(_, _, c)| c < target)
                        .min(segs.len() - 1);
                    let (a, b, _) = segs[idx];
                    out.push(a + rng.uniform() * (b - a));
                }
            }
            HistInterpolation::Linear => {
                let mut segs: Vec<(f64, f64, f64, f64, f64)> = Vec::new(); // (a, b, fa, fb, cum)
                let mut total = 0.0_f64;
                for (sa, sb, da, db) in self.linear_segments() {
                    let a = lo.max(sa);
                    let b = hi.min(sb);
                    if b > a {
                        let span = sb - sa;
                        let fa = (da + ((a - sa) / span) * (db - da)).max(0.0);
                        let fb = (da + ((b - sa) / span) * (db - da)).max(0.0);
                        let mass = 0.5 * (fa + fb) * (b - a);
                        if mass > 0.0 {
                            total += mass;
                            segs.push((a, b, fa, fb, total));
                        }
                    }
                }
                if total <= 0.0 {
                    return Err("HistPdf has zero probability mass on sampling domain".into());
                }
                for _ in 0..n {
                    let target = rng.uniform() * total;
                    let idx = segs
                        .partition_point(|&(_, _, _, _, c)| c < target)
                        .min(segs.len() - 1);
                    let (a, b, fa, fb, _) = segs[idx];
                    // Rationalized quadratic inverse CDF on linear segment (fa, fb)
                    let u = rng.uniform();
                    let disc = (fa * fa * (1.0 - u) + fb * fb * u).max(0.0).sqrt();
                    let denom = fa + disc;
                    let s = if denom > 0.0 {
                        (u * (fa + fb) / denom).clamp(0.0, 1.0)
                    } else {
                        u
                    };
                    out.push(a + s * (b - a));
                }
            }
            HistInterpolation::Polynomial(order) => {
                // Piecewise-majorant rejection sampling over polynomial segments.
                let mut segs: Vec<(f64, f64, f64, f64)> = Vec::new(); // (a, b, cap, cum_area)
                let mut total_area = 0.0_f64;
                for (sa, sb) in self.polynomial_segments() {
                    let a = lo.max(sa);
                    let b = hi.min(sb);
                    if b > a {
                        let mut mx = 0.0_f64;
                        for k in 0..=16 {
                            let xv = a + (b - a) * (k as f64 / 16.0);
                            mx = mx.max(self.eval_polynomial_scalar(xv, order));
                        }
                        if mx > 0.0 {
                            let cap = mx * 1.15;
                            total_area += cap * (b - a);
                            segs.push((a, b, cap, total_area));
                        }
                    }
                }
                if total_area <= 0.0 {
                    return Err("HistPdf has zero probability mass on sampling domain".into());
                }
                let max_iters = n.saturating_mul(200).max(50_000);
                let mut iters = 0usize;
                while out.len() < n {
                    iters += 1;
                    if iters > max_iters {
                        return Err(
                            "HistPdf polynomial rejection sampler exceeded iteration limit".into(),
                        );
                    }
                    let target = rng.uniform() * total_area;
                    let idx = segs
                        .partition_point(|&(_, _, _, c)| c < target)
                        .min(segs.len() - 1);
                    let (a, b, cap, _) = segs[idx];
                    let xv = a + rng.uniform() * (b - a);
                    let fx = self.eval_polynomial_scalar(xv, order);
                    if rng.uniform() * cap <= fx {
                        out.push(xv);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Peak features `(bin_center, bin_width)` for bins carrying significant density.
    pub(crate) fn features_at(&self, obs_idx: usize) -> Vec<(f64, f64)> {
        if self.obs_idx != obs_idx || self.bin_contents.is_empty() {
            return Vec::new();
        }
        let nb = self.bin_contents.len();
        let mut max_d = 0.0_f64;
        for i in 0..nb {
            max_d = max_d.max(self.bin_density(i));
        }
        if max_d <= 0.0 || !max_d.is_finite() {
            return Vec::new();
        }
        let range = self.bin_edges[nb] - self.bin_edges[0];
        let mut feats = Vec::new();
        for i in 0..nb {
            let d = self.bin_density(i);
            let w = self.bin_edges[i + 1] - self.bin_edges[i];
            let is_local_peak = (i == 0 || d >= self.bin_density(i - 1))
                && (i + 1 == nb || d >= self.bin_density(i + 1));
            if d >= 0.1 * max_d && (is_local_peak || w < range / 16.0) {
                feats.push((self.bin_center(i), w));
            }
        }
        feats
    }

    /// Exact discontinuity / kink breakpoints (`bin_edges`, plus `bin_centers` for Linear/Polynomial).
    pub(crate) fn breakpoints_at(&self, obs_idx: usize) -> Vec<f64> {
        if self.obs_idx != obs_idx {
            return Vec::new();
        }
        let mut bps = self.bin_edges.clone();
        if matches!(
            self.interpolation,
            HistInterpolation::Linear | HistInterpolation::Polynomial(_)
        ) {
            for i in 0..self.bin_contents.len() {
                bps.push(self.bin_center(i));
            }
        }
        bps
    }
}

// ============================================================================
// 3. AddPdf (RooAddPdf)
// ============================================================================

/// Combination mode for [`AddPdf`] (`RooAddPdf`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddMode {
    /// $N$ PDFs with $N - 1$ fraction coefficients $f_0, \dots, f_{N-2}$.
    /// - `recursive == false`: $w_k = f_k$ ($k < N-1$), $w_{N-1} = 1 - \sum_{j=0}^{N-2} f_j$.
    /// - `recursive == true`: $w_k = f_k \prod_{j < k} (1 - f_j)$ ($k < N-1$), $w_{N-1} = \prod_{j=0}^{N-2} (1 - f_j)$.
    Fractions { recursive: bool },
    /// $N$ PDFs with $N$ explicit yield coefficients $\nu_0, \dots, \nu_{N-1}$.
    /// Normalized PDF is $\frac{\sum_k \nu_k p_k(x)}{\sum_k \nu_k}$; total expected yield is $\sum_k \nu_k$.
    Extended,
}

/// Mixture / extended sum PDF (`RooAddPdf`).
///
/// Matches exact RooFit semantics: each component PDF $p_k(x)$ is individually normalized on the
/// integration domain before combining with component weights $w_k$ (for [`Pdf::eval_norm_and_grad`],
/// [`Pdf::eval_log_norm_batch`], [`Pdf::bin_integrals_and_grad`], and [`Pdf::sample`]).
#[derive(Debug, Clone, PartialEq)]
pub struct AddPdf {
    pub pdfs: Vec<Pdf>,
    pub coeffs: Vec<ParamRef>,
    pub mode: AddMode,
}

impl AddPdf {
    /// Validate lengths and compute normalized component weights $w_k$ ($\sum_k w_k = 1$),
    /// plus `Some(total_yield)` in [`AddMode::Extended`] mode.
    pub fn component_weights(
        &self,
        cond_x: &[f64],
        params: &[f64],
    ) -> Result<(Vec<f64>, Option<f64>), String> {
        let n = self.pdfs.len();
        if n == 0 {
            return Err("AddPdf requires at least 1 component PDF".into());
        }
        match self.mode {
            AddMode::Fractions { recursive } => {
                if self.coeffs.len() + 1 != n {
                    return Err(format!(
                        "AddPdf fraction mode expects {} coefficients for {} PDFs, got {}",
                        n - 1,
                        n,
                        self.coeffs.len()
                    ));
                }
                let mut weights = vec![0.0_f64; n];
                if recursive {
                    let mut rem = 1.0_f64;
                    for (k, (w_slot, c)) in
                        weights.iter_mut().take(n - 1).zip(&self.coeffs).enumerate()
                    {
                        let fk = c.eval_at(cond_x, params);
                        if !fk.is_finite() {
                            return Err(format!("AddPdf fraction {k} is non-finite: {fk}"));
                        }
                        *w_slot = rem * fk;
                        rem *= 1.0 - fk;
                    }
                    weights[n - 1] = rem;
                } else {
                    let mut sum = 0.0_f64;
                    for (k, (w_slot, c)) in
                        weights.iter_mut().take(n - 1).zip(&self.coeffs).enumerate()
                    {
                        let fk = c.eval_at(cond_x, params);
                        if !fk.is_finite() {
                            return Err(format!("AddPdf fraction {k} is non-finite: {fk}"));
                        }
                        *w_slot = fk;
                        sum += fk;
                    }
                    if sum > 1.0 + 1e-5 {
                        return Err(format!(
                            "AddPdf plain fractions sum to {sum} (> 1.0 + 1e-5), making implicit last fraction negative ({})",
                            1.0 - sum
                        ));
                    }
                    weights[n - 1] = 1.0 - sum;
                }
                Ok((weights, None))
            }
            AddMode::Extended => {
                if self.coeffs.len() != n {
                    return Err(format!(
                        "AddPdf extended mode expects {n} yields for {n} PDFs, got {}",
                        self.coeffs.len()
                    ));
                }
                let mut yields = Vec::with_capacity(n);
                let mut total = 0.0_f64;
                for (k, c) in self.coeffs.iter().enumerate() {
                    let y = c.eval_at(cond_x, params);
                    if !y.is_finite() {
                        return Err(format!("AddPdf yield {k} is non-finite: {y}"));
                    }
                    yields.push(y);
                    total += y;
                }
                if total <= 0.0 {
                    return Err(format!(
                        "AddPdf total expected yield must be > 0, got {total}"
                    ));
                }
                let inv_tot = 1.0 / total;
                for y in &mut yields {
                    *y *= inv_tot;
                }
                Ok((yields, Some(total)))
            }
        }
    }

    /// Backpropagate $\frac{\partial}{\partial c} \bigl(\sum_k w_k(c) v_k\bigr)$
    /// into `grad_out` for all three [`AddMode`] variants.
    ///
    /// `mix_val` must equal $\sum_k w_k v_k$.
    pub(crate) fn accum_coeff_grads(
        &self,
        cond_x: &[f64],
        params: &[f64],
        comp_vals: &[f64],
        mix_val: f64,
        total_yield: Option<f64>,
        grad_out: &mut [f64],
    ) {
        if grad_out.is_empty() {
            return;
        }
        let n = self.pdfs.len();
        match self.mode {
            AddMode::Fractions { recursive: false } => {
                let v_last = comp_vals[n - 1];
                for (c, &vk) in self.coeffs.iter().zip(comp_vals.iter().take(n - 1)) {
                    c.accum_grad_at(cond_x, params, vk - v_last, grad_out);
                }
            }
            AddMode::Fractions { recursive: true } => {
                if n <= 1 {
                    return;
                }
                let nm1 = n - 1;
                let mut f_stack = [0.0_f64; 16];
                let mut p_stack = [0.0_f64; 16];
                let mut f_heap;
                let mut p_heap;
                let (f_vals, pref): (&mut [f64], &mut [f64]) = if nm1 <= f_stack.len() {
                    (&mut f_stack[..nm1], &mut p_stack[..nm1])
                } else {
                    f_heap = vec![0.0_f64; nm1];
                    p_heap = vec![0.0_f64; nm1];
                    (&mut f_heap, &mut p_heap)
                };
                let mut rem = 1.0_f64;
                for (k, c) in self.coeffs.iter().enumerate() {
                    let fk = c.eval_at(cond_x, params);
                    f_vals[k] = fk;
                    pref[k] = rem;
                    rem *= 1.0 - fk;
                }
                let mut r_next = comp_vals[n - 1];
                for k in (0..nm1).rev() {
                    let df = pref[k] * (comp_vals[k] - r_next);
                    self.coeffs[k].accum_grad_at(cond_x, params, df, grad_out);
                    r_next = f_vals[k] * comp_vals[k] + (1.0 - f_vals[k]) * r_next;
                }
            }
            AddMode::Extended => {
                if let Some(n_tot) = total_yield {
                    let inv_tot = 1.0 / n_tot;
                    for (c, &vk) in self.coeffs.iter().zip(comp_vals) {
                        c.accum_grad_at(cond_x, params, inv_tot * (vk - mix_val), grad_out);
                    }
                }
            }
        }
    }

    /// Raw unnormalized combination $\sum_k \tilde{w}_k g_k(x)$ (with $\tilde{w}_k = w_k$ in fraction
    /// mode or $\tilde{w}_k = \nu_k$ in extended mode). Note that for RooFit-consistent normalized
    /// evaluation where each component is individually normalized, use [`Pdf::eval_norm_and_grad`].
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let n = self.pdfs.len();
        if n == 0 {
            return 0.0;
        }
        let want_grad = !grad_out.is_empty();
        let mut raw_weights = vec![0.0_f64; n];
        match self.mode {
            AddMode::Fractions { recursive } => {
                if self.coeffs.len() + 1 != n {
                    return 0.0;
                }
                if recursive {
                    let mut rem = 1.0;
                    for (w_slot, c) in raw_weights.iter_mut().take(n - 1).zip(&self.coeffs) {
                        let fk = c.eval_at(x, params);
                        *w_slot = rem * fk;
                        rem *= 1.0 - fk;
                    }
                    raw_weights[n - 1] = rem;
                } else {
                    let mut s = 0.0;
                    for (w_slot, c) in raw_weights.iter_mut().take(n - 1).zip(&self.coeffs) {
                        let fk = c.eval_at(x, params);
                        if !fk.is_finite() {
                            return f64::NAN;
                        }
                        *w_slot = fk;
                        s += fk;
                    }
                    if s > 1.0 + 1e-5 {
                        return f64::NAN;
                    }
                    raw_weights[n - 1] = 1.0 - s;
                }
            }
            AddMode::Extended => {
                if self.coeffs.len() != n {
                    return 0.0;
                }
                for (w_slot, c) in raw_weights.iter_mut().zip(&self.coeffs) {
                    *w_slot = c.eval_at(x, params);
                }
            }
        }

        let mut comp_vals = vec![0.0_f64; n];
        let mut total = 0.0_f64;
        let mut scratch = if want_grad {
            vec![0.0_f64; grad_out.len()]
        } else {
            Vec::new()
        };
        for k in 0..n {
            let wk = raw_weights[k];
            if want_grad {
                scratch.fill(0.0);
                let gk = self.pdfs[k].eval_unnorm_and_grad(x, params, &mut scratch);
                comp_vals[k] = gk;
                total += wk * gk;
                for (g, &s) in grad_out.iter_mut().zip(&scratch) {
                    *g += wk * s;
                }
            } else {
                let gk = self.pdfs[k].eval_unnorm_and_grad(x, params, &mut []);
                comp_vals[k] = gk;
                total += wk * gk;
            }
        }
        if want_grad {
            match self.mode {
                AddMode::Fractions { .. } => {
                    self.accum_coeff_grads(x, params, &comp_vals, total, None, grad_out);
                }
                AddMode::Extended => {
                    for (c, &gk) in self.coeffs.iter().zip(&comp_vals) {
                        c.accum_grad_at(x, params, gk, grad_out);
                    }
                }
            }
        }
        total
    }

    /// Raw integral of [`AddPdf::eval_unnorm_and_grad`] over `domain`: $\sum_k \tilde{w}_k Z_k$.
    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (weights, total_yield) = self.component_weights(cond_x, params)?;
        let n = self.pdfs.len();
        let want_grad = !grad_out.is_empty();
        let scale_factor = total_yield.unwrap_or(1.0);
        let mut comp_z = vec![0.0_f64; n];
        let mut total = 0.0_f64;
        let mut scratch = if want_grad {
            vec![0.0_f64; grad_out.len()]
        } else {
            Vec::new()
        };
        for k in 0..n {
            let wk = weights[k] * scale_factor;
            if want_grad {
                scratch.fill(0.0);
                let zk = self.pdfs[k].integral_and_grad_at(cond_x, domain, params, &mut scratch)?;
                comp_z[k] = zk;
                total += wk * zk;
                for (g, &s) in grad_out.iter_mut().zip(&scratch) {
                    *g += wk * s;
                }
            } else {
                let zk = self.pdfs[k].integral_and_grad_at(cond_x, domain, params, &mut [])?;
                comp_z[k] = zk;
                total += wk * zk;
            }
        }
        if want_grad {
            match self.mode {
                AddMode::Fractions { .. } => {
                    self.accum_coeff_grads(cond_x, params, &comp_z, total, None, grad_out);
                }
                AddMode::Extended => {
                    for (c, &zk) in self.coeffs.iter().zip(&comp_z) {
                        c.accum_grad_at(cond_x, params, zk, grad_out);
                    }
                }
            }
        }
        Ok(total)
    }

    /// Exact RooFit normalized mixture evaluation $p(x) = \sum_k w_k p_k(x)$ and $\nabla_\theta p(x)$.
    pub fn eval_norm_and_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (weights, total_yield) = self.component_weights(x, params)?;
        let n = self.pdfs.len();
        let want_grad = !grad_out.is_empty();
        let mut comp_stack = [0.0_f64; 16];
        let mut comp_heap;
        let comp_p: &mut [f64] = if n <= comp_stack.len() {
            &mut comp_stack[..n]
        } else {
            comp_heap = vec![0.0_f64; n];
            &mut comp_heap
        };
        let mut total = 0.0_f64;
        let ng = grad_out.len();
        let mut scratch_stack = [0.0_f64; 32];
        let mut scratch_heap;
        let scratch: &mut [f64] = if !want_grad {
            &mut []
        } else if ng <= scratch_stack.len() {
            &mut scratch_stack[..ng]
        } else {
            scratch_heap = vec![0.0_f64; ng];
            &mut scratch_heap
        };
        for k in 0..n {
            let wk = weights[k];
            if want_grad {
                scratch.fill(0.0);
                let pk = self.pdfs[k].eval_norm_and_grad(x, domain, params, scratch)?;
                comp_p[k] = pk;
                total += wk * pk;
                for (g, &s) in grad_out.iter_mut().zip(scratch.iter()) {
                    *g += wk * s;
                }
            } else {
                let pk = self.pdfs[k].eval_norm_and_grad(x, domain, params, &mut [])?;
                comp_p[k] = pk;
                total += wk * pk;
            }
        }
        if want_grad {
            self.accum_coeff_grads(x, params, comp_p, total, total_yield, grad_out);
        }
        Ok(total)
    }

    /// Fast batch log-likelihood $\sum_e w_e \ln\bigl(\sum_k w_k p_k(x_e)\bigr)$ and exact gradient,
    /// delegating to [`super::PreparedPdf`] (`PDF-07`, `PDF-17`, `PDF-18`).
    pub fn eval_log_norm_batch(
        &self,
        columns: &[&[f64]],
        domain: &[(f64, f64)],
        params: &[f64],
        weights: Option<&[f64]>,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let n_events = super::validate_batch_columns(columns, weights)?;
        let prep = super::PreparedPdf::prepare_add(self, domain, params, !grad_out.is_empty())?;
        if n_events == 0 {
            return Ok(0.0);
        }
        prep.eval_log_norm_batch(columns, weights, grad_out)
    }

    /// Exact normalized bin probabilities $P_b = \sum_k w_k P_{k,b}$ and Jacobians.
    pub fn bin_integrals_and_grad(
        &self,
        edges: &[f64],
        params: &[f64],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        let (weights, total_yield) = self.component_weights(&[], params)?;
        let n_comp = self.pdfs.len();
        let n_bins = edges.len().saturating_sub(1);
        let n_params = params.len();

        let mut comp_probs = Vec::with_capacity(n_comp);
        let mut comp_grads = Vec::with_capacity(n_comp);
        for pdf in &self.pdfs {
            let (p, g) = pdf.bin_integrals_and_grad(edges, params)?;
            comp_probs.push(p);
            comp_grads.push(g);
        }

        let mut probs = vec![0.0_f64; n_bins];
        let mut grads = vec![vec![0.0_f64; n_params]; n_bins];
        let mut comp_b = vec![0.0_f64; n_comp];

        for b in 0..n_bins {
            let mut pb = 0.0_f64;
            for k in 0..n_comp {
                let pkb = comp_probs[k][b];
                comp_b[k] = pkb;
                pb += weights[k] * pkb;
                let wk = weights[k];
                for j in 0..n_params {
                    grads[b][j] += wk * comp_grads[k][b][j];
                }
            }
            probs[b] = pb;
            self.accum_coeff_grads(&[], params, &comp_b, pb, total_yield, &mut grads[b]);
        }
        Ok((probs, grads))
    }

    /// Expected total event yield $\sum_k \nu_k$ and gradient if [`AddMode::Extended`], else `None`.
    pub fn expected_events_and_grad(&self, params: &[f64], grad_out: &mut [f64]) -> Option<f64> {
        if self.mode != AddMode::Extended {
            return None;
        }
        let mut total = 0.0_f64;
        for c in &self.coeffs {
            total += c.eval_at(&[], params);
            if !grad_out.is_empty() {
                c.accum_grad_at(&[], params, 1.0, grad_out);
            }
        }
        Some(total)
    }

    /// Exact mixture sampling: draw component counts/assignments from $w_k$, then sample each component.
    pub fn sample(
        &self,
        domain: &[(f64, f64)],
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<Vec<f64>>, String> {
        let (weights, _) = self.component_weights(&[], params)?;
        for (k, &w) in weights.iter().enumerate() {
            if w < -1e-12 {
                return Err(format!(
                    "AddPdf component {k} has negative weight {w} for sampling"
                ));
            }
        }
        let mut cdf = Vec::with_capacity(weights.len());
        let mut acc = 0.0_f64;
        for &w in &weights {
            acc += w.max(0.0);
            cdf.push(acc);
        }
        if acc <= 0.0 {
            return Err("AddPdf weights sum to zero for sampling".into());
        }

        // Draw component assignment per event so event order stays i.i.d.
        let mut counts = vec![0usize; weights.len()];
        let mut assign = Vec::with_capacity(n);
        for _ in 0..n {
            let u = rng.uniform() * acc;
            let k = cdf.partition_point(|&c| c < u).min(weights.len() - 1);
            counts[k] += 1;
            assign.push(k);
        }

        let n_obs = domain.len();
        let mut comp_samples = Vec::with_capacity(weights.len());
        for (k, &cnt) in counts.iter().enumerate() {
            if cnt > 0 {
                comp_samples.push(self.pdfs[k].sample(domain, params, cnt, rng)?);
            } else {
                comp_samples.push(vec![Vec::new(); n_obs]);
            }
        }

        let mut cursors = vec![0usize; weights.len()];
        let mut out = vec![Vec::with_capacity(n); n_obs];
        for k in assign {
            let pos = cursors[k];
            cursors[k] += 1;
            for oi in 0..n_obs {
                out[oi].push(comp_samples[k][oi][pos]);
            }
        }
        Ok(out)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        for p in &self.pdfs {
            p.collect_params(out);
        }
        for c in &self.coeffs {
            c.collect_params(out);
        }
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        for p in &self.pdfs {
            p.collect_obs(out);
        }
        for c in &self.coeffs {
            c.collect_obs(out);
        }
    }
}

// ============================================================================
// 4. ProdPdf (RooProdPdf)
// ============================================================================

/// Single factor inside [`ProdPdf`].
#[derive(Debug, Clone, PartialEq)]
pub struct ProdFactor {
    /// Component PDF.
    pub pdf: Pdf,
    /// If `Some(obs_indices)`, this factor is conditional (normalized ONLY over `obs_indices`,
    /// holding all other observables in `x` fixed, matching `RooFit::Conditional`).
    /// If `None`, normalized over all of its own observables (standard factorized product).
    pub conditional_obs: Option<Vec<usize>>,
}

/// Product PDF (`RooProdPdf`) supporting:
/// 1. Multi-dimensional factorized products $\prod_k p_k(\vec{x}_k)$ with exact factored normalization $\prod_k Z_k$,
/// 2. Conditional products $p(x \mid y; \theta) \cdot q(y; \theta)$ (e.g. $m_{4\ell} \mid \sigma_m$),
/// 3. Overlapping same-observable products $g_1(x) \cdot g_2(x)$ normalized via adaptive quadrature.
///
/// **Dimensional limits:** Overlapping same-observable factor groups and conditional sampling
/// support 1D shared/conditional observables only (multi-dimensional overlap returns `Err`).
#[derive(Debug, Clone, PartialEq)]
pub struct ProdPdf {
    pub factors: Vec<ProdFactor>,
}

/// Connected component of [`ProdFactor`]s sharing normalized observable indices.
pub(crate) struct ProdFactorGroup {
    pub(crate) factor_indices: Vec<usize>,
    /// Sorted, deduplicated union of normalized observable indices for this group.
    pub(crate) norm_obs: Vec<usize>,
    /// Whether any factor in this group depends on an observable outside `norm_obs`.
    pub(crate) depends_on_other_obs: bool,
}

impl ProdPdf {
    /// Construct a purely factorized product (`conditional_obs: None` for all factors).
    pub fn factorized(pdfs: Vec<Pdf>) -> Self {
        Self {
            factors: pdfs
                .into_iter()
                .map(|pdf| ProdFactor {
                    pdf,
                    conditional_obs: None,
                })
                .collect(),
        }
    }

    /// Construct a general product with explicit conditional specifications.
    pub fn new(factors: Vec<ProdFactor>) -> Self {
        Self { factors }
    }

    /// Normalized observable indices for a single factor:
    /// - When `conditional_obs` is `None`: all observables referenced by the factor PDF.
    /// - When `conditional_obs` is `Some(cobs)`: for any 1D leaf PDF (whose `integral_and_grad_at`
    ///   always integrates exclusively over its own `obs_idx`), returns `[obs_idx]` regardless of
    ///   whether `cobs` listed the normalized observable (RooFit API) or the conditioning variable
    ///   (declarative TOML); for `GenericPdf`, uses `cobs`; for `AddPdf`/`ProdPdf`, recurses.
    fn factor_norm_obs(f: &ProdFactor) -> Vec<usize> {
        fn cond_norm_obs(pdf: &Pdf, cobs: &[usize]) -> Vec<usize> {
            match pdf {
                Pdf::Gaussian(p) => vec![p.obs_idx],
                Pdf::CrystalBall(p) => vec![p.obs_idx],
                Pdf::DoubleCrystalBall(p) => vec![p.obs_idx],
                Pdf::Voigtian(p) => vec![p.obs_idx],
                Pdf::BreitWigner(p) => vec![p.obs_idx],
                Pdf::Landau(p) => vec![p.obs_idx],
                Pdf::Argus(p) => vec![p.obs_idx],
                Pdf::Exponential(p) => vec![p.obs_idx],
                Pdf::SumExp(p) => vec![p.obs_idx],
                Pdf::PowerLaw(p) => vec![p.obs_idx],
                Pdf::Bernstein(p) => vec![p.obs_idx],
                Pdf::Chebychev(p) => vec![p.obs_idx],
                Pdf::Laurent(p) => vec![p.obs_idx],
                Pdf::Dijet(p) => vec![p.obs_idx],
                Pdf::BifurGauss(p) => vec![p.obs_idx],
                Pdf::Uniform(p) => {
                    let mut v = p.obs_indices.clone();
                    v.sort_unstable();
                    v.dedup();
                    v
                }
                Pdf::Gamma(p) => vec![p.obs_idx],
                Pdf::Poisson(p) => vec![p.obs_idx],
                Pdf::Hist(p) => vec![p.obs_idx],
                Pdf::ParametricHist(p) => vec![p.obs_idx],
                Pdf::FftConv(p) => vec![p.obs_idx],
                Pdf::ModZ(p) => vec![p.obs_idx],
                Pdf::SumTwoExp(p) => vec![p.obs_idx],
                Pdf::Lognormal(p) => vec![p.obs_idx],
                Pdf::Novosibirsk(p) => vec![p.obs_idx],
                Pdf::Johnson(p) => vec![p.obs_idx],
                Pdf::ExpPdf(p) => vec![p.obs_idx],
                Pdf::PowerLawPdf(p) => vec![p.obs_idx],
                Pdf::VerticalInterp(p) => vec![p.obs_idx],
                Pdf::FastVerticalInterpHist2D(p) => {
                    if p.conditional {
                        vec![p.obs_y]
                    } else {
                        let mut v = cobs.to_vec();
                        v.sort_unstable();
                        v.dedup();
                        v
                    }
                }
                Pdf::ParametricShapeBin(p) => cond_norm_obs(&p.pdf, cobs),
                Pdf::Add(a) => {
                    let mut v = Vec::new();
                    for child in &a.pdfs {
                        v.extend(cond_norm_obs(child, cobs));
                    }
                    v.sort_unstable();
                    v.dedup();
                    v
                }
                Pdf::Generic(_) | Pdf::Prod(_) => {
                    let mut v = cobs.to_vec();
                    v.sort_unstable();
                    v.dedup();
                    v
                }
            }
        }
        match &f.conditional_obs {
            Some(cobs) => cond_norm_obs(&f.pdf, cobs),
            None => match &f.pdf {
                Pdf::FastVerticalInterpHist2D(p) if p.conditional => vec![p.obs_y],
                _ => f.pdf.observables(),
            },
        }
    }

    /// Returns true if ALL factors (both unconditional and conditional) have pairwise-disjoint
    /// normalized observable sets.
    pub(crate) fn normalized_obs_disjoint(&self) -> bool {
        let mut seen = Vec::new();
        for f in &self.factors {
            for o in Self::factor_norm_obs(f) {
                if seen.contains(&o) {
                    return false;
                }
                seen.push(o);
            }
        }
        true
    }

    /// Partition `self.factors` into connected components sharing normalized observables,
    /// validating that cross-group conditional dependencies are acyclic.
    pub(crate) fn factor_groups(&self) -> Result<Vec<ProdFactorGroup>, String> {
        let n = self.factors.len();
        let norm_sets: Vec<Vec<usize>> = self.factors.iter().map(Self::factor_norm_obs).collect();
        let all_sets: Vec<Vec<usize>> = self.factors.iter().map(|f| f.pdf.observables()).collect();

        // Union-find over factor indices sharing any normalized observable.
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        for i in 0..n {
            for j in (i + 1)..n {
                if norm_sets[i].iter().any(|o| norm_sets[j].contains(o)) {
                    let ri = find(&mut parent, i);
                    let rj = find(&mut parent, j);
                    if ri != rj {
                        if ri < rj {
                            parent[rj] = ri;
                        } else {
                            parent[ri] = rj;
                        }
                    }
                }
            }
        }

        let mut root_to_group: Vec<Option<usize>> = vec![None; n];
        let mut groups: Vec<ProdFactorGroup> = Vec::new();
        for (i, norm_i) in norm_sets.iter().enumerate() {
            let r = find(&mut parent, i);
            let g_idx = match root_to_group[r] {
                Some(idx) => idx,
                None => {
                    let idx = groups.len();
                    root_to_group[r] = Some(idx);
                    groups.push(ProdFactorGroup {
                        factor_indices: Vec::new(),
                        norm_obs: Vec::new(),
                        depends_on_other_obs: false,
                    });
                    idx
                }
            };
            groups[g_idx].factor_indices.push(i);
            groups[g_idx].norm_obs.extend_from_slice(norm_i);
        }

        for g in &mut groups {
            g.norm_obs.sort_unstable();
            g.norm_obs.dedup();
            g.depends_on_other_obs = g
                .factor_indices
                .iter()
                .any(|&fi| all_sets[fi].iter().any(|o| !g.norm_obs.contains(o)));
        }

        // Verify acyclic cross-group conditioning dependencies via Kahn's algorithm.
        let ng = groups.len();
        if ng > 1 {
            let mut indeg = vec![0usize; ng];
            let mut adj = vec![Vec::new(); ng];
            for a in 0..ng {
                for b in 0..ng {
                    if a == b {
                        continue;
                    }
                    // Group `a` depends on group `b` if a factor in `a` uses an observable normalized by `b`.
                    let a_uses_b = groups[a]
                        .factor_indices
                        .iter()
                        .any(|&fi| all_sets[fi].iter().any(|o| groups[b].norm_obs.contains(o)));
                    if a_uses_b {
                        adj[b].push(a);
                        indeg[a] += 1;
                    }
                }
            }
            let mut queue: Vec<usize> = (0..ng).filter(|&i| indeg[i] == 0).collect();
            let mut visited = 0usize;
            while let Some(u) = queue.pop() {
                visited += 1;
                for &v in &adj[u] {
                    indeg[v] -= 1;
                    if indeg[v] == 0 {
                        queue.push(v);
                    }
                }
            }
            if visited < ng {
                return Err(
                    "cyclic observable dependency between conditional ProdPdf factors".into(),
                );
            }
        }

        Ok(groups)
    }

    /// Evaluate the unnormalized product of factors in an overlapping group `g` (using component-normalized
    /// evaluation for nested composite factors like `AddPdf` so RooFit mixture weights are respected).
    pub(crate) fn eval_group_unnorm_and_grad(
        &self,
        g: &ProdFactorGroup,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let m = g.factor_indices.len();
        if m == 0 {
            return Ok(1.0);
        }
        let want_grad = !grad_out.is_empty();
        if !want_grad {
            let mut prod = 1.0_f64;
            for &fi in &g.factor_indices {
                let f = &self.factors[fi];
                let v = match &f.pdf {
                    Pdf::Add(_)
                    | Pdf::Prod(_)
                    | Pdf::ParametricShapeBin(_)
                    | Pdf::FftConv(_)
                    | Pdf::SumTwoExp(_)
                    | Pdf::FastVerticalInterpHist2D(_) => match &f.conditional_obs {
                        None => f.pdf.eval_norm_and_grad(x, domain, params, &mut [])?,
                        Some(cobs) => f.pdf.eval_norm_conditional_and_grad(
                            x,
                            cobs,
                            domain,
                            params,
                            &mut [],
                        )?,
                    },
                    _ => f.pdf.eval_unnorm_and_grad(x, params, &mut []),
                };
                prod *= v;
            }
            return Ok(prod);
        }
        let mut vals = Vec::with_capacity(m);
        let mut grads = Vec::with_capacity(m);
        for &fi in &g.factor_indices {
            let f = &self.factors[fi];
            let mut fg = vec![0.0_f64; grad_out.len()];
            let v = match &f.pdf {
                Pdf::Add(_)
                | Pdf::Prod(_)
                | Pdf::ParametricShapeBin(_)
                | Pdf::FftConv(_)
                | Pdf::SumTwoExp(_)
                | Pdf::FastVerticalInterpHist2D(_) => match &f.conditional_obs {
                    None => f.pdf.eval_norm_and_grad(x, domain, params, &mut fg)?,
                    Some(cobs) => f
                        .pdf
                        .eval_norm_conditional_and_grad(x, cobs, domain, params, &mut fg)?,
                },
                _ => f.pdf.eval_unnorm_and_grad(x, params, &mut fg),
            };
            vals.push(v);
            grads.push(fg);
        }
        Ok(accumulate_product_rule(&vals, &grads, grad_out))
    }

    /// Numerically integrate an overlapping 1D factor group `g` over its shared normalized
    /// observable `oi`, holding any conditioning observables in `cond_x` fixed, using graded
    /// recursive feature breakpoints and purely relative adaptive GK15 quadrature.
    pub(crate) fn integrate_group_1d(
        &self,
        g: &ProdFactorGroup,
        oi: usize,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, oi)?;
        let want_grad = !grad_out.is_empty();
        let mut active = Vec::new();
        if want_grad {
            for &fi in &g.factor_indices {
                self.factors[fi].pdf.collect_params(&mut active);
            }
            active.sort_unstable();
            active.dedup();
            active.retain(|&idx| idx < grad_out.len());
        }
        let n_active = active.len();
        let max_obs = domain.len().max(cond_x.len()).max(oi + 1);
        let mut x_buf = vec![0.0_f64; max_obs];
        for (i, &v) in cond_x.iter().enumerate() {
            x_buf[i] = v;
        }
        let mut full_grad = if want_grad {
            vec![0.0_f64; grad_out.len()]
        } else {
            Vec::new()
        };

        // Collect recursive graded features & breakpoints from every factor in the overlapping group
        // so tails beyond ±3σ are resolved accurately.
        let mut feats = Vec::new();
        let mut bps = Vec::new();
        for &fi in &g.factor_indices {
            feats.extend(self.factors[fi].pdf.features_at(oi, cond_x, domain, params));
            bps.extend(
                self.factors[fi]
                    .pdf
                    .breakpoints_at(oi, cond_x, domain, params),
            );
        }
        dedup_features(&mut feats);
        let edges = graded_mesh_edges_params(lo, hi, 32, &feats, &bps, 0.5, 12.0, 1.4);

        let cfg = QuadConfig {
            rtol: 1e-10,
            atol: 0.0,
            max_depth: 18,
        };
        let mut eval_err: Option<String> = None;
        let res = adaptive_integrate_vec_typed(lo, hi, n_active, cfg, &edges, |xv, out| {
            x_buf[oi] = xv;
            if want_grad {
                for &idx in &active {
                    full_grad[idx] = 0.0;
                }
                match self.eval_group_unnorm_and_grad(g, &x_buf, domain, params, &mut full_grad) {
                    Ok(v) => {
                        for (slot, &idx) in active.iter().enumerate() {
                            out[slot] = full_grad[idx];
                        }
                        v
                    }
                    Err(e) => {
                        if eval_err.is_none() {
                            eval_err = Some(e);
                        }
                        f64::NAN
                    }
                }
            } else {
                match self.eval_group_unnorm_and_grad(g, &x_buf, domain, params, &mut []) {
                    Ok(v) => v,
                    Err(e) => {
                        if eval_err.is_none() {
                            eval_err = Some(e);
                        }
                        f64::NAN
                    }
                }
            }
        });
        if let Some(e) = eval_err {
            return Err(e);
        }
        let (z, ext) = res.map_err(|e| EngineError::from(e).to_string())?;
        if want_grad {
            for (slot, &idx) in active.iter().enumerate() {
                grad_out[idx] += ext[slot];
            }
        }
        Ok(z)
    }

    /// Exact product-rule evaluation of $\prod_k g_k(x)$ and its gradient (handles zero factors without 0/0).
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let n = self.factors.len();
        if n == 0 {
            return 1.0;
        }
        let want_grad = !grad_out.is_empty();
        if !want_grad {
            let mut prod = 1.0_f64;
            for f in &self.factors {
                prod *= f.pdf.eval_unnorm_and_grad(x, params, &mut []);
            }
            return prod;
        }
        let mut vals = Vec::with_capacity(n);
        let mut grads = Vec::with_capacity(n);
        for f in &self.factors {
            let mut g = vec![0.0_f64; grad_out.len()];
            let v = f.pdf.eval_unnorm_and_grad(x, params, &mut g);
            vals.push(v);
            grads.push(g);
        }
        accumulate_product_rule(&vals, &grads, grad_out)
    }

    /// Integral of [`ProdPdf`]:
    /// - Disjoint factors: exact product of unconditional $Z_k$ (conditional singletons integrate to 1).
    /// - Overlapping 1D groups: integrates $\prod_{k \in G} g_k(x)$ via graded adaptive GK15.
    /// - Overlapping conditional groups require conditioning observable values in `cond_x`; returns
    ///   an explicit error if conditioning values are missing or if overlap spans >1 observable.
    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        if self.factors.is_empty() {
            return Ok(1.0);
        }
        let groups = self.factor_groups()?;
        let want_grad = !grad_out.is_empty();
        let mut vals = Vec::with_capacity(groups.len());
        let mut grads = Vec::with_capacity(groups.len());

        for g in &groups {
            let mut g_grad = if want_grad {
                vec![0.0_f64; grad_out.len()]
            } else {
                Vec::new()
            };
            let z_g = if g.factor_indices.len() == 1 {
                let f = &self.factors[g.factor_indices[0]];
                if f.conditional_obs.is_none() {
                    f.pdf
                        .integral_and_grad_at(cond_x, domain, params, &mut g_grad)?
                } else {
                    1.0
                }
            } else {
                if g.norm_obs.len() != 1 {
                    return Err(format!(
                        "overlapping ProdPdf integration supports 1D shared normalized observable, got {} observables",
                        g.norm_obs.len()
                    ));
                }
                let oi = g.norm_obs[0];
                if g.depends_on_other_obs {
                    // Verify all conditioning observables for this overlapping group are present and finite.
                    for &fi in &g.factor_indices {
                        for o in self.factors[fi].pdf.observables() {
                            if o != oi && !cond_x.get(o).is_some_and(|v| v.is_finite()) {
                                return Err(format!(
                                    "cannot compute x-independent integral of ProdPdf with overlapping conditional factors on observable {oi} (missing conditioning observable {o})"
                                ));
                            }
                        }
                    }
                }
                self.integrate_group_1d(g, oi, cond_x, domain, params, &mut g_grad)?
            };
            vals.push(z_g);
            grads.push(g_grad);
        }

        if want_grad {
            Ok(accumulate_product_rule(&vals, &grads, grad_out))
        } else {
            Ok(vals.iter().product())
        }
    }

    /// Exact normalized evaluation of `ProdPdf` (factorized, conditional, overlapping unconditional,
    /// or overlapping conditional + unconditional factors).
    pub fn eval_norm_and_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        if self.factors.is_empty() {
            return Ok(1.0);
        }
        let want_grad = !grad_out.is_empty();
        if self.normalized_obs_disjoint() {
            let mut vals = Vec::with_capacity(self.factors.len());
            let mut grads = Vec::with_capacity(self.factors.len());
            for f in &self.factors {
                let mut g = if want_grad {
                    vec![0.0_f64; grad_out.len()]
                } else {
                    Vec::new()
                };
                let p = match &f.conditional_obs {
                    None => f.pdf.eval_norm_and_grad(x, domain, params, &mut g)?,
                    Some(cobs) => f
                        .pdf
                        .eval_norm_conditional_and_grad(x, cobs, domain, params, &mut g)?,
                };
                vals.push(p);
                grads.push(g);
            }
            if want_grad {
                return Ok(accumulate_product_rule(&vals, &grads, grad_out));
            }
            return Ok(vals.iter().product());
        }

        // Connected-component group normalization: each group sharing normalized observables is
        // normalized jointly (at fixed conditioning values x for conditional groups).
        let groups = self.factor_groups()?;
        let mut vals = Vec::with_capacity(groups.len());
        let mut grads = Vec::with_capacity(groups.len());

        for g in &groups {
            let mut p_grad = if want_grad {
                vec![0.0_f64; grad_out.len()]
            } else {
                Vec::new()
            };
            let p_g = if g.factor_indices.len() == 1 {
                let f = &self.factors[g.factor_indices[0]];
                match &f.conditional_obs {
                    None => f.pdf.eval_norm_and_grad(x, domain, params, &mut p_grad)?,
                    Some(cobs) => f.pdf.eval_norm_conditional_and_grad(
                        x,
                        cobs,
                        domain,
                        params,
                        &mut p_grad,
                    )?,
                }
            } else {
                if g.norm_obs.len() != 1 {
                    return Err(format!(
                        "overlapping ProdPdf evaluation supports 1D shared normalized observable, got {} observables",
                        g.norm_obs.len()
                    ));
                }
                let oi = g.norm_obs[0];
                let mut g_x = if want_grad {
                    vec![0.0_f64; grad_out.len()]
                } else {
                    Vec::new()
                };
                let mut g_z = if want_grad {
                    vec![0.0_f64; grad_out.len()]
                } else {
                    Vec::new()
                };
                let val = self.eval_group_unnorm_and_grad(g, x, domain, params, &mut g_x)?;
                let z = self.integrate_group_1d(g, oi, x, domain, params, &mut g_z)?;
                if !z.is_finite() || z <= 0.0 {
                    return Err(format!(
                        "overlapping ProdPdf group has non-positive integral {z}"
                    ));
                }
                let p = val / z;
                if want_grad {
                    let inv_z = 1.0 / z;
                    for i in 0..grad_out.len() {
                        p_grad[i] = (g_x[i] - p * g_z[i]) * inv_z;
                    }
                }
                p
            };
            vals.push(p_g);
            grads.push(p_grad);
        }

        if want_grad {
            Ok(accumulate_product_rule(&vals, &grads, grad_out))
        } else {
            Ok(vals.iter().product())
        }
    }

    /// Fast batch log-likelihood evaluation for `ProdPdf` delegating to [`super::PreparedPdf`]
    /// (`PDF-07`, `PDF-17`).
    pub fn eval_log_norm_batch(
        &self,
        columns: &[&[f64]],
        domain: &[(f64, f64)],
        params: &[f64],
        weights: Option<&[f64]>,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let n_events = super::validate_batch_columns(columns, weights)?;
        let prep = super::PreparedPdf::prepare_prod(self, domain, params, !grad_out.is_empty())?;
        if n_events == 0 || self.factors.is_empty() {
            return Ok(0.0);
        }
        prep.eval_log_norm_batch(columns, weights, grad_out)
    }

    /// Sample from `ProdPdf` (factorized, conditional in dependency order, or 1D overlapping).
    pub fn sample(
        &self,
        domain: &[(f64, f64)],
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<Vec<f64>>, String> {
        let n_obs = domain.len();
        if self.factors.is_empty() {
            return Ok(vec![vec![0.0; n]; n_obs]);
        }
        if !self.normalized_obs_disjoint() {
            // Overlapping 1D product: sample via `eval_group_unnorm_and_grad` so nested composite
            // factors (such as `AddPdf`) use component-normalized mixture weights matching the
            // likelihood (PDF-20).
            let groups = self.factor_groups()?;
            let obs = {
                let mut o = Vec::new();
                self.collect_obs(&mut o);
                o.sort_unstable();
                o.dedup();
                o
            };
            if obs.len() != 1 || groups.len() != 1 || groups[0].norm_obs.len() != 1 {
                return Err(
                    "overlapping ProdPdf sampling only supports 1D shared observable".into(),
                );
            }
            let group = &groups[0];
            let oi = group.norm_obs[0];
            let (lo, hi) = domain_1d(domain, oi)?;
            let mut bps = Vec::new();
            for f in &self.factors {
                bps.extend(f.pdf.sampling_hints(&[], params));
            }
            let mut x_buf = vec![0.0_f64; n_obs];
            let mut eval_err: Option<String> = None;
            let vals = super::sample_1d_rejection(lo, hi, &bps, n, rng, |xv| {
                if eval_err.is_some() {
                    return 0.0;
                }
                x_buf[oi] = xv;
                match self.eval_group_unnorm_and_grad(group, &x_buf, domain, params, &mut []) {
                    Ok(v) => v,
                    Err(e) => {
                        eval_err = Some(e);
                        0.0
                    }
                }
            })?;
            if let Some(e) = eval_err {
                return Err(e);
            }
            let mut out = vec![vec![0.0; n]; n_obs];
            out[oi] = vals;
            return Ok(out);
        }

        let mut out = vec![vec![0.0; n]; n_obs];
        let mut sampled_obs = vec![false; n_obs];

        // 1. Sample unconditional factors first.
        for f in &self.factors {
            if f.conditional_obs.is_none() {
                let cols = f.pdf.sample(domain, params, n, rng)?;
                for oi in f.pdf.observables() {
                    if oi < n_obs {
                        out[oi] = cols[oi].clone();
                        sampled_obs[oi] = true;
                    }
                }
            }
        }

        // 2. Sample conditional factors in topological dependency order.
        let mut pending: Vec<&ProdFactor> = self
            .factors
            .iter()
            .filter(|f| f.conditional_obs.is_some())
            .collect();
        let mut cond_x = vec![0.0_f64; n_obs];
        while !pending.is_empty() {
            let mut progressed = false;
            let mut next_pending = Vec::new();
            for f in pending {
                let cobs = f.conditional_obs.as_deref().unwrap_or(&[]);
                let all_obs = f.pdf.observables();
                let deps_ready = all_obs
                    .iter()
                    .all(|&oi| cobs.contains(&oi) || (oi < n_obs && sampled_obs[oi]));
                if !deps_ready {
                    next_pending.push(f);
                    continue;
                }
                progressed = true;
                if cobs.len() != 1 {
                    return Err(format!(
                        "conditional ProdPdf sampling supports 1D conditional observable, got {}",
                        cobs.len()
                    ));
                }
                let target_obs = cobs[0];
                let (lo, hi) = domain_1d(domain, target_obs)?;
                for e in 0..n {
                    for (dst, col) in cond_x.iter_mut().zip(&out) {
                        *dst = col[e];
                    }
                    let draws = f.pdf.sample_1d_at(&cond_x, lo, hi, params, 1, rng)?;
                    out[target_obs][e] = draws[0];
                }
                if target_obs < n_obs {
                    sampled_obs[target_obs] = true;
                }
            }
            if !progressed {
                return Err(
                    "cyclic or unresolved observable dependency in conditional ProdPdf".into(),
                );
            }
            pending = next_pending;
        }
        Ok(out)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        for f in &self.factors {
            f.pdf.collect_params(out);
        }
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        for f in &self.factors {
            f.pdf.collect_obs(out);
            if let Some(cobs) = &f.conditional_obs {
                out.extend_from_slice(cobs);
            }
        }
    }
}

/// Compute $\prod_k v_k$ and accumulate exact product-rule gradient $\sum_k (\prod_{j \neq k} v_j) \nabla v_k$
/// into `grad_out` without division by zero.
fn accumulate_product_rule(vals: &[f64], grads: &[Vec<f64>], grad_out: &mut [f64]) -> f64 {
    let n = vals.len();
    if n == 0 {
        return 1.0;
    }
    let mut pref = vec![1.0_f64; n];
    for i in 1..n {
        pref[i] = pref[i - 1] * vals[i - 1];
    }
    let mut suff = 1.0_f64;
    for i in (0..n).rev() {
        let other = pref[i] * suff;
        if other != 0.0 {
            for (dst, &src) in grad_out.iter_mut().zip(&grads[i]) {
                *dst += other * src;
            }
        }
        suff *= vals[i];
    }
    suff
}

// ============================================================================
// 5. ParametricShapeBinPdf (RooParametricShapeBinPdf)
// ============================================================================

/// Piecewise-constant binned wrapper around any 1D parametric [`Pdf`] (`RooParametricShapeBinPdf`),
/// computing exact per-bin integrals $I_b(\theta) = \int_{e_b}^{e_{b+1}} g(x;\theta)\,dx$, normalized
/// bin probabilities $p_b(\theta) = I_b / \sum_j I_j$, and their exact Jacobian $\partial p_b / \partial\theta$.
#[derive(Debug, Clone, PartialEq)]
pub struct ParametricShapeBinPdf {
    pub pdf: Box<Pdf>,
    /// Strictly increasing bin edges (length $B + 1$, arbitrary variable widths).
    pub bin_edges: Vec<f64>,
}

impl ParametricShapeBinPdf {
    pub fn validate(&self) -> Result<usize, String> {
        if self.bin_edges.len() < 2 {
            return Err("ParametricShapeBinPdf requires at least 2 bin edges".into());
        }
        for w in self.bin_edges.windows(2) {
            if !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0] {
                return Err(format!(
                    "ParametricShapeBinPdf bin_edges must be finite and strictly increasing, got {}..{}",
                    w[0], w[1]
                ));
            }
        }
        let obs = self.pdf.observables();
        if obs.len() != 1 {
            return Err(format!(
                "ParametricShapeBinPdf requires a 1D underlying PDF, got {} observables",
                obs.len()
            ));
        }
        Ok(obs[0])
    }

    /// Compute normalized bin probabilities $p_b(\theta)$ and exact Jacobians $\partial p_b / \partial\theta$.
    pub fn bin_probs_and_grad(&self, params: &[f64]) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        let _ = self.validate()?;
        self.pdf.bin_integrals_and_grad(&self.bin_edges, params)
    }

    /// Fallible piecewise-constant unnormalized bin density $I_b(\theta) / (e_{b+1} - e_b)$
    /// and its exact parameter gradient, propagating any inner integral error (PDF-15).
    pub fn try_eval_unnorm_and_grad(
        &self,
        x: &[f64],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let oi = self.validate()?;
        let nb = self.bin_edges.len() - 1;
        let xv = x.get(oi).copied().unwrap_or(f64::NAN);
        if !xv.is_finite() || xv < self.bin_edges[0] || xv > self.bin_edges[nb] {
            return Ok(0.0);
        }
        let idx = self.bin_edges.partition_point(|&e| e <= xv);
        let b = if idx == 0 { 0 } else { (idx - 1).min(nb - 1) };
        let e0 = self.bin_edges[b];
        let e1 = self.bin_edges[b + 1];
        let width = e1 - e0;
        let mut dom = vec![(0.0, 1.0); oi + 1];
        dom[oi] = (e0, e1);
        let want_grad = !grad_out.is_empty();
        let mut g_bin = if want_grad {
            vec![0.0_f64; grad_out.len()]
        } else {
            Vec::new()
        };
        let ib = self.pdf.integral_and_grad_at(x, &dom, params, &mut g_bin)?;
        if want_grad {
            let inv_w = 1.0 / width;
            for (dst, &src) in grad_out.iter_mut().zip(&g_bin) {
                *dst += src * inv_w;
            }
        }
        Ok(ib / width)
    }

    /// Evaluate piecewise-constant unnormalized bin density $I_b(\theta) / (e_{b+1} - e_b)$
    /// and its exact parameter gradient (matching `RooParametricShapeBinPdf::evaluate()`).
    ///
    /// Returns `NaN` rather than silently returning `0.0` if the inner integral fails (use
    /// [`Self::try_eval_unnorm_and_grad`] or [`Self::eval_norm_and_grad`] to inspect the `Err`).
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        self.try_eval_unnorm_and_grad(x, params, grad_out)
            .unwrap_or(f64::NAN)
    }

    /// Exact integral of [`ParametricShapeBinPdf::eval_unnorm_and_grad`] over `domain`.
    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let oi = self.validate()?;
        let (lo, hi) = domain_1d(domain, oi)?;
        let nb = self.bin_edges.len() - 1;
        let full = lo <= self.bin_edges[0] && hi >= self.bin_edges[nb];
        let mut dom = vec![(0.0, 1.0); oi + 1];
        if full {
            dom[oi] = (self.bin_edges[0], self.bin_edges[nb]);
            return self
                .pdf
                .integral_and_grad_at(cond_x, &dom, params, grad_out);
        }
        let want_grad = !grad_out.is_empty();
        let mut total = 0.0_f64;
        let mut g_bin = if want_grad {
            vec![0.0_f64; grad_out.len()]
        } else {
            Vec::new()
        };
        for b in 0..nb {
            let e0 = self.bin_edges[b];
            let e1 = self.bin_edges[b + 1];
            let a = lo.max(e0);
            let c = hi.min(e1);
            if c > a {
                let frac = (c - a) / (e1 - e0);
                dom[oi] = (e0, e1);
                if want_grad {
                    g_bin.fill(0.0);
                    let ib = self
                        .pdf
                        .integral_and_grad_at(cond_x, &dom, params, &mut g_bin)?;
                    total += frac * ib;
                    for (dst, &src) in grad_out.iter_mut().zip(&g_bin) {
                        *dst += frac * src;
                    }
                } else {
                    total += frac
                        * self
                            .pdf
                            .integral_and_grad_at(cond_x, &dom, params, &mut [])?;
                }
            }
        }
        Ok(total)
    }

    /// Normalized evaluation on the full bin range: returns $p_b(\theta) / (e_{b+1} - e_b)$ and exact gradient.
    pub fn eval_norm_and_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let oi = self.validate()?;
        let (lo, hi) = domain_1d(domain, oi)?;
        let nb = self.bin_edges.len() - 1;
        let xv = x.get(oi).copied().unwrap_or(f64::NAN);
        if !xv.is_finite() || xv < self.bin_edges[0] || xv > self.bin_edges[nb] {
            return Ok(0.0);
        }
        let full =
            (lo - self.bin_edges[0]).abs() <= 1e-12 && (hi - self.bin_edges[nb]).abs() <= 1e-12;
        if full {
            let (probs, grads) = self.bin_probs_and_grad(params)?;
            let idx = self.bin_edges.partition_point(|&e| e <= xv);
            let b = if idx == 0 { 0 } else { (idx - 1).min(nb - 1) };
            let width = self.bin_edges[b + 1] - self.bin_edges[b];
            if !grad_out.is_empty() {
                let inv_w = 1.0 / width;
                for (dst, &src) in grad_out.iter_mut().zip(&grads[b]) {
                    *dst += src * inv_w;
                }
            }
            return Ok(probs[b] / width);
        }

        // Subrange normalization fallback: eval_unnorm / integral(domain)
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
        let val = self.try_eval_unnorm_and_grad(x, params, &mut gx)?;
        let z = self.integral_and_grad_at(x, domain, params, &mut gz)?;
        if !z.is_finite() || z <= 0.0 {
            return Err(format!(
                "ParametricShapeBinPdf has non-positive integral {z}"
            ));
        }
        let p = val / z;
        if want_grad {
            let inv_z = 1.0 / z;
            for i in 0..grad_out.len() {
                grad_out[i] += (gx[i] - p * gz[i]) * inv_z;
            }
        }
        Ok(p)
    }

    /// Fast batch evaluation delegating to [`super::PreparedPdf`] (`PDF-15`, `PDF-17`).
    pub fn eval_log_norm_batch(
        &self,
        columns: &[&[f64]],
        domain: &[(f64, f64)],
        params: &[f64],
        weights: Option<&[f64]>,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let n_events = super::validate_batch_columns(columns, weights)?;
        let prep = super::PreparedPdf::prepare_parametric_shape_bin(
            self,
            domain,
            params,
            !grad_out.is_empty(),
        )?;
        if n_events == 0 {
            return Ok(0.0);
        }
        prep.eval_log_norm_batch(columns, weights, grad_out)
    }

    /// Exact sampling: draw bin $b$ from $p_b(\theta)$ and draw uniform $x \in [e_b, e_{b+1}]$.
    pub fn sample(
        &self,
        domain: &[(f64, f64)],
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<Vec<f64>>, String> {
        let oi = self.validate()?;
        let (lo, hi) = domain_1d(domain, oi)?;
        let (probs, _) = self.bin_probs_and_grad(params)?;
        let mut segs: Vec<(f64, f64, f64)> = Vec::new();
        let mut total = 0.0_f64;
        for (b, &pb) in probs.iter().enumerate() {
            let e0 = self.bin_edges[b];
            let e1 = self.bin_edges[b + 1];
            let a = lo.max(e0);
            let c = hi.min(e1);
            if c > a {
                let mass = pb * ((c - a) / (e1 - e0));
                if mass > 0.0 {
                    total += mass;
                    segs.push((a, c, total));
                }
            }
        }
        if total <= 0.0 {
            return Err("ParametricShapeBinPdf has zero probability mass on domain".into());
        }
        let mut out = vec![vec![0.0; n]; domain.len()];
        for slot in &mut out[oi] {
            let target = rng.uniform() * total;
            let idx = segs
                .partition_point(|&(_, _, cum)| cum < target)
                .min(segs.len() - 1);
            let (a, c, _) = segs[idx];
            *slot = a + rng.uniform() * (c - a);
        }
        Ok(out)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.pdf.collect_params(out);
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        self.pdf.collect_obs(out);
    }
}

// ============================================================================
// 6. ParametricHistPdf (RooParametricHist / CMSHistFunc / CMSHistErrorPropagator / RooRealSumPdf)
// ============================================================================

/// Binned 1D histogram PDF with differentiable per-bin expected yields $Y_b(\theta)$
/// (`RooParametricHist`, `CMSHistFunc`, `CMSHistFuncWrapper`, `CMSHistErrorPropagator`,
/// and binned `RooRealSumPdf`).
///
/// For $x \in [e_b, e_{b+1})$, the unnormalized density is
/// $$g(x; \theta) = \frac{\max(Y_b(\theta), \text{min\_bin\_yield})}{e_{b+1} - e_b},$$
/// so the exact integral over bin $b$ is $\max(Y_b(\theta), \text{min\_bin\_yield})$ and the exact
/// normalized bin probability is $p_b(\theta) = \tilde{Y}_b(\theta) / \sum_j \tilde{Y}_j(\theta)$.
#[derive(Debug, Clone, PartialEq)]
pub struct ParametricHistPdf {
    pub obs_idx: usize,
    /// Strictly increasing bin edges (length $B + 1$).
    pub bin_edges: Vec<f64>,
    /// Per-bin expected yield (integral over bin $b$) parameter expressions (length $B$).
    pub bin_yields: Vec<ParamRef>,
    /// Per-bin lower floor applied to each bin yield (`>= 0.0`, e.g. `1e-9` for `CMSHistFunc`).
    pub min_bin_yield: f64,
}

impl ParametricHistPdf {
    pub fn validate(&self) -> Result<(), String> {
        if self.bin_edges.len() < 2 {
            return Err("ParametricHistPdf requires at least 2 bin edges".into());
        }
        if self.bin_yields.len() + 1 != self.bin_edges.len() {
            return Err(format!(
                "ParametricHistPdf bin_yields length ({}) must equal bin_edges.len() - 1 ({})",
                self.bin_yields.len(),
                self.bin_edges.len() - 1
            ));
        }
        for w in self.bin_edges.windows(2) {
            if !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0] {
                return Err(format!(
                    "ParametricHistPdf bin_edges must be finite and strictly increasing, got {}..{}",
                    w[0], w[1]
                ));
            }
        }
        if !self.min_bin_yield.is_finite() || self.min_bin_yield < 0.0 {
            return Err(format!(
                "ParametricHistPdf min_bin_yield must be finite >= 0, got {}",
                self.min_bin_yield
            ));
        }
        Ok(())
    }

    #[inline]
    fn eval_bin_yield_and_accum(
        &self,
        b: usize,
        x: &[f64],
        params: &[f64],
        scale: f64,
        grad_out: &mut [f64],
    ) -> f64 {
        let floor = self.min_bin_yield.max(0.0);
        let raw = self.bin_yields[b].eval_at(x, params);
        if !raw.is_finite() || raw <= floor {
            return floor * scale;
        }
        if !grad_out.is_empty() && scale != 0.0 {
            self.bin_yields[b].accum_grad_at(x, params, scale, grad_out);
        }
        raw * scale
    }

    #[inline]
    fn edges_match(&self, edges: &[f64]) -> bool {
        self.bin_edges.len() == edges.len()
            && self
                .bin_edges
                .iter()
                .zip(edges)
                .all(|(&a, &b)| (a - b).abs() <= 1e-12 * (1.0 + a.abs().max(b.abs())))
    }

    /// Evaluate unnormalized bin density $\tilde{Y}_b(\theta) / (e_{b+1} - e_b)$ and exact gradient.
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let nb = self.bin_yields.len();
        if nb == 0 || self.bin_edges.len() != nb + 1 {
            return 0.0;
        }
        let xv = x.get(self.obs_idx).copied().unwrap_or(f64::NAN);
        if !xv.is_finite() || xv < self.bin_edges[0] || xv > self.bin_edges[nb] {
            return 0.0;
        }
        let idx = self.bin_edges.partition_point(|&e| e <= xv);
        let b = if idx == 0 { 0 } else { (idx - 1).min(nb - 1) };
        let width = self.bin_edges[b + 1] - self.bin_edges[b];
        if width <= 0.0 || !width.is_finite() {
            return 0.0;
        }
        self.eval_bin_yield_and_accum(b, x, params, 1.0 / width, grad_out)
    }

    /// Exact integral of [`Self::eval_unnorm_and_grad`] over `domain[self.obs_idx]` and gradient.
    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        self.validate()?;
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let nb = self.bin_yields.len();
        let mut total = 0.0_f64;
        for b in 0..nb {
            let e0 = self.bin_edges[b];
            let e1 = self.bin_edges[b + 1];
            let a = lo.max(e0);
            let c = hi.min(e1);
            if c > a {
                let frac = if a == e0 && c == e1 {
                    1.0
                } else {
                    (c - a) / (e1 - e0)
                };
                total += self.eval_bin_yield_and_accum(b, cond_x, params, frac, grad_out);
            }
        }
        Ok(total)
    }

    /// Exact normalized bin probabilities $p_b(\theta) = \tilde{Y}_b / \sum_j \tilde{Y}_j$ and
    /// their exact Jacobians $\partial p_b / \partial\theta$ on `self.bin_edges`.
    pub fn bin_probs_and_grad(&self, params: &[f64]) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        self.validate()?;
        let nb = self.bin_yields.len();
        let n_params = params.len();
        let mut raw_y = Vec::with_capacity(nb);
        let mut raw_g = Vec::with_capacity(nb);
        let mut total_y = 0.0_f64;
        let mut total_g = vec![0.0_f64; n_params];
        for b in 0..nb {
            let mut gb = vec![0.0_f64; n_params];
            let yb = self.eval_bin_yield_and_accum(b, &[], params, 1.0, &mut gb);
            total_y += yb;
            for j in 0..n_params {
                total_g[j] += gb[j];
            }
            raw_y.push(yb);
            raw_g.push(gb);
        }
        if !total_y.is_finite() || total_y <= 0.0 {
            return Err(format!(
                "ParametricHistPdf total yield must be > 0, got {total_y}"
            ));
        }
        let inv_tot = 1.0 / total_y;
        let mut probs = Vec::with_capacity(nb);
        let mut grads = Vec::with_capacity(nb);
        for b in 0..nb {
            let pb = raw_y[b] * inv_tot;
            let mut dpb = vec![0.0_f64; n_params];
            for j in 0..n_params {
                dpb[j] = (raw_g[b][j] - pb * total_g[j]) * inv_tot;
            }
            probs.push(pb);
            grads.push(dpb);
        }
        Ok((probs, grads))
    }

    /// Exact normalized bin probabilities and Jacobians over arbitrary target `edges` (fast $O(B)$
    /// path when `edges` matches `self.bin_edges`).
    pub fn bin_integrals_and_grad(
        &self,
        edges: &[f64],
        params: &[f64],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        self.validate()?;
        if self.edges_match(edges) {
            return self.bin_probs_and_grad(params);
        }
        let n_target = edges.len().saturating_sub(1);
        let n_params = params.len();
        let mut raw_i = Vec::with_capacity(n_target);
        let mut raw_g = Vec::with_capacity(n_target);
        let mut total_i = 0.0_f64;
        let mut total_g = vec![0.0_f64; n_params];
        let mut dom = vec![(0.0, 1.0); self.obs_idx + 1];
        for b in 0..n_target {
            dom[self.obs_idx] = (edges[b], edges[b + 1]);
            let mut gb = vec![0.0_f64; n_params];
            let ib = self.integral_and_grad_at(&[], &dom, params, &mut gb)?;
            total_i += ib;
            for j in 0..n_params {
                total_g[j] += gb[j];
            }
            raw_i.push(ib);
            raw_g.push(gb);
        }
        if !total_i.is_finite() || total_i <= 0.0 {
            return Err(format!(
                "ParametricHistPdf total integral over target edges must be > 0, got {total_i}"
            ));
        }
        let inv_tot = 1.0 / total_i;
        let mut probs = Vec::with_capacity(n_target);
        let mut grads = Vec::with_capacity(n_target);
        for b in 0..n_target {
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

    /// Normalized density evaluation and exact parameter gradient.
    pub fn eval_norm_and_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        self.validate()?;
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
            return Err(format!(
                "ParametricHistPdf has non-positive normalization integral {z}"
            ));
        }
        let p = val / z;
        if want_grad {
            let inv_z = 1.0 / z;
            for i in 0..grad_out.len() {
                grad_out[i] += (gx[i] - p * gz[i]) * inv_z;
            }
        }
        Ok(p)
    }

    /// Fast batch evaluation for unbinned event tables: evaluates all $B$ bin probabilities ONCE,
    /// then accumulates weighted bin counts in one $O(N \log B)$ pass.
    pub fn eval_log_norm_batch(
        &self,
        columns: &[&[f64]],
        domain: &[(f64, f64)],
        params: &[f64],
        weights: Option<&[f64]>,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        self.validate()?;
        let n_events = super::validate_batch_columns(columns, weights)?;
        if n_events == 0 {
            return Ok(0.0);
        }
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let nb = self.bin_yields.len();
        let full =
            (lo - self.bin_edges[0]).abs() <= 1e-12 && (hi - self.bin_edges[nb]).abs() <= 1e-12;
        let col = columns.get(self.obs_idx).ok_or_else(|| {
            format!(
                "observable {} out of bounds for columns of length {}",
                self.obs_idx,
                columns.len()
            )
        })?;
        if full {
            let (probs, grads) = self.bin_probs_and_grad(params)?;
            let mut counts = vec![0.0_f64; nb];
            let mut total_ll = 0.0_f64;
            for (e, &xv) in col.iter().enumerate() {
                let we = weights.map_or(1.0, |w| w[e]);
                if !xv.is_finite() || xv < self.bin_edges[0] || xv > self.bin_edges[nb] {
                    return Err(format!(
                        "event {e} value {xv} outside ParametricHistPdf range [{}, {}]",
                        self.bin_edges[0], self.bin_edges[nb]
                    ));
                }
                let idx = self.bin_edges.partition_point(|&edge| edge <= xv);
                let b = if idx == 0 { 0 } else { (idx - 1).min(nb - 1) };
                let pb = probs[b];
                let width = self.bin_edges[b + 1] - self.bin_edges[b];
                if !pb.is_finite() || pb <= 0.0 {
                    return Err(format!(
                        "non-positive ParametricHistPdf probability {pb} in bin {b}"
                    ));
                }
                total_ll += we * (pb / width).ln();
                counts[b] += we;
            }
            if !grad_out.is_empty() {
                for b in 0..nb {
                    let nb_cnt = counts[b];
                    if nb_cnt != 0.0 {
                        let fac = nb_cnt / probs[b];
                        for (dst, &src) in grad_out.iter_mut().zip(&grads[b]) {
                            *dst += fac * src;
                        }
                    }
                }
            }
            return Ok(total_ll);
        }

        // Subrange fallback.
        let want_grad = !grad_out.is_empty();
        let mut z_grad = if want_grad {
            vec![0.0_f64; grad_out.len()]
        } else {
            Vec::new()
        };
        let z = self.integral_and_grad_at(&[], domain, params, &mut z_grad)?;
        if !z.is_finite() || z <= 0.0 {
            return Err(format!("ParametricHistPdf has non-positive integral {z}"));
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
            for (c, ccol) in columns.iter().enumerate() {
                x_buf[c] = ccol[e];
            }
            if want_grad {
                g_scratch.fill(0.0);
                let g = self.eval_unnorm_and_grad(&x_buf, params, &mut g_scratch);
                if !g.is_finite() || g <= 0.0 {
                    return Err(format!(
                        "non-positive ParametricHistPdf value {g} at event {e}"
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
                        "non-positive ParametricHistPdf value {g} at event {e}"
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

    /// Exact sampling on `domain[self.obs_idx]`: draw bin $b$ proportional to overlap yield, then
    /// uniform within `[a, c]`.
    pub fn sample(
        &self,
        domain: &[(f64, f64)],
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<Vec<f64>>, String> {
        self.validate()?;
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let col = self.sample_1d(&[], lo, hi, params, n, rng)?;
        let mut out = vec![vec![0.0; n]; domain.len()];
        out[self.obs_idx] = col;
        Ok(out)
    }

    pub fn sample_1d(
        &self,
        cond_x: &[f64],
        lo: f64,
        hi: f64,
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<f64>, String> {
        self.validate()?;
        let mut segs: Vec<(f64, f64, f64)> = Vec::new();
        let mut total = 0.0_f64;
        for b in 0..self.bin_yields.len() {
            let e0 = self.bin_edges[b];
            let e1 = self.bin_edges[b + 1];
            let a = lo.max(e0);
            let c = hi.min(e1);
            if c > a {
                let yb = self.eval_bin_yield_and_accum(b, cond_x, params, 1.0, &mut []);
                let mass = yb * ((c - a) / (e1 - e0));
                if mass > 0.0 {
                    total += mass;
                    segs.push((a, c, total));
                }
            }
        }
        if total <= 0.0 {
            return Err("ParametricHistPdf has zero probability mass on domain".into());
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let target = rng.uniform() * total;
            let idx = segs
                .partition_point(|&(_, _, cum)| cum < target)
                .min(segs.len() - 1);
            let (a, c, _) = segs[idx];
            out.push(a + rng.uniform() * (c - a));
        }
        Ok(out)
    }

    /// Peak features `(bin_center, bin_width)` for bins carrying significant density.
    pub(crate) fn features_at(
        &self,
        obs_idx: usize,
        cond_x: &[f64],
        params: &[f64],
    ) -> Vec<(f64, f64)> {
        if self.obs_idx != obs_idx || self.bin_yields.is_empty() {
            return Vec::new();
        }
        let nb = self.bin_yields.len();
        let mut dens = Vec::with_capacity(nb);
        let mut max_d = 0.0_f64;
        for b in 0..nb {
            let w = self.bin_edges[b + 1] - self.bin_edges[b];
            let yb = self.eval_bin_yield_and_accum(b, cond_x, params, 1.0, &mut []);
            let d = if w > 0.0 { yb / w } else { 0.0 };
            if d.is_finite() {
                max_d = max_d.max(d);
            }
            dens.push(d);
        }
        if max_d <= 0.0 {
            return Vec::new();
        }
        let range = self.bin_edges[nb] - self.bin_edges[0];
        let mut feats = Vec::new();
        for b in 0..nb {
            let d = dens[b];
            let w = self.bin_edges[b + 1] - self.bin_edges[b];
            let is_local_peak = (b == 0 || d >= dens[b - 1]) && (b + 1 == nb || d >= dens[b + 1]);
            if d >= 0.1 * max_d && (is_local_peak || w < range / 16.0) {
                feats.push((0.5 * (self.bin_edges[b] + self.bin_edges[b + 1]), w));
            }
        }
        feats
    }

    pub(crate) fn breakpoints_at(&self, obs_idx: usize) -> Vec<f64> {
        if self.obs_idx == obs_idx {
            self.bin_edges.clone()
        } else {
            Vec::new()
        }
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        for y in &self.bin_yields {
            y.collect_params(out);
        }
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        for y in &self.bin_yields {
            y.collect_obs(out);
        }
    }
}

// ============================================================================
// 7. VerticalInterpPdf (Combine VerticalInterpPdf over arbitrary child PDFs)
// ============================================================================

/// General vertical interpolation combinator matching CMS Combine's `VerticalInterpPdf`:
/// morphs a nominal PDF $f_0(x)$ with pairs of $(f^+_k(x), f^-_k(x))$ variation PDFs controlled
/// by morphing nuisances $\theta_k$, with exact analytic gradients and adaptive quadrature.
#[derive(Debug, Clone, PartialEq)]
pub struct VerticalInterpPdf {
    pub obs_idx: usize,
    pub nominal: Box<Pdf>,
    /// `(theta, up_pdf, down_pdf)` per morphing nuisance parameter.
    pub morphs: Vec<(ParamRef, Pdf, Pdf)>,
    /// Quadratic/smooth transition half-width (`_quadraticRegion`, `0` = piecewise linear).
    pub quadratic_region: f64,
    /// Morphing mode (`>= 0`: additive; `< 0`: log-multiplicative).
    pub quadratic_algo: i32,
    /// Lower density floor (`_pdfFloorVal`, default `1e-15`).
    pub pdf_floor: f64,
}

impl VerticalInterpPdf {
    pub fn validate(&self) -> Result<(), String> {
        if !self.quadratic_region.is_finite() || self.quadratic_region < 0.0 {
            return Err(format!(
                "VerticalInterpPdf: quadratic_region must be finite and >= 0, got {}",
                self.quadratic_region
            ));
        }
        if !self.pdf_floor.is_finite() || self.pdf_floor < 0.0 {
            return Err(format!(
                "VerticalInterpPdf: pdf_floor must be finite and >= 0, got {}",
                self.pdf_floor
            ));
        }
        if !matches!(self.quadratic_algo, -1 | 0 | 1 | 2 | 6 | 100 | 101 | 102) {
            return Err(format!(
                "VerticalInterpPdf: unsupported quadratic_algo {} (supported: -1, 0, 1, 2, 6, 100, 101, 102)",
                self.quadratic_algo
            ));
        }
        Ok(())
    }

    /// Map Combine's `100+algo` (`_forceNumInt = true`) codes onto the base interpolation mode.
    #[inline]
    fn effective_algo(&self) -> i32 {
        match self.quadratic_algo {
            100 => 0,
            101 => 1,
            102 => 2,
            other => other,
        }
    }

    #[inline]
    fn smooth_step_and_deriv(theta: f64, region: f64, algo: i32) -> (f64, f64) {
        if region <= 0.0 || theta.abs() >= region {
            let sgn = if theta > 0.0 {
                1.0
            } else if theta < 0.0 {
                -1.0
            } else {
                0.0
            };
            (sgn, sgn)
        } else if algo == 0 {
            let u = theta / region;
            (u, 2.0 * u)
        } else {
            let u = theta / region;
            let u2 = u * u;
            let h = 0.125 * u * (u2 * (3.0 * u2 - 10.0) + 15.0);
            let dh = 0.125 * (15.0 * u2 * u2 - 30.0 * u2 + 15.0);
            (h, h + u * dh)
        }
    }

    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let want_grad = !grad_out.is_empty();
        let ng = grad_out.len();
        let mut g0 = if want_grad {
            vec![0.0_f64; ng]
        } else {
            Vec::new()
        };
        let f0 = self.nominal.eval_unnorm_and_grad(x, params, &mut g0);
        if !f0.is_finite() {
            return self.pdf_floor;
        }
        if self.morphs.is_empty() {
            if f0 > self.pdf_floor {
                if want_grad {
                    for i in 0..ng {
                        grad_out[i] += g0[i];
                    }
                }
                return f0;
            }
            return self.pdf_floor;
        }

        let algo = self.effective_algo();
        if algo == -1 {
            // Exact CMS Combine v10.3.1 `VerticalInterpPdf::_quadraticAlgo == -1` (used by `shapeN`
            // on `RooAbsPdf` shapes): multiplicative `f0 * prod_k (th > 0 ? fUp/f0 : f0/fDn)^|th|`
            // with no smoothing region.
            if f0 <= 0.0 {
                return self.pdf_floor;
            }
            let mut log_val = f0.ln();
            let mut dlog_df0 = 1.0 / f0;
            let mut local_g = if want_grad {
                vec![0.0_f64; ng]
            } else {
                Vec::new()
            };
            let mut gu = if want_grad {
                vec![0.0_f64; ng]
            } else {
                Vec::new()
            };
            let mut gd = if want_grad {
                vec![0.0_f64; ng]
            } else {
                Vec::new()
            };
            for (theta_ref, up_pdf, dn_pdf) in &self.morphs {
                let th = theta_ref.eval_at(x, params);
                if !th.is_finite() {
                    return self.pdf_floor;
                }
                if th > 0.0 {
                    if want_grad {
                        gu.fill(0.0);
                    }
                    let fu = up_pdf.eval_unnorm_and_grad(x, params, &mut gu);
                    if !fu.is_finite() || fu <= 0.0 {
                        return self.pdf_floor;
                    }
                    let log_r = (fu / f0).ln();
                    log_val += th * log_r;
                    if want_grad {
                        if log_r != 0.0 && log_r.is_finite() {
                            theta_ref.accum_grad_at(x, params, log_r, &mut local_g);
                        }
                        let s = th / fu;
                        for i in 0..ng {
                            local_g[i] += s * gu[i];
                        }
                        dlog_df0 -= th / f0;
                    }
                } else if th < 0.0 {
                    if want_grad {
                        gd.fill(0.0);
                    }
                    let fd = dn_pdf.eval_unnorm_and_grad(x, params, &mut gd);
                    if fd.is_finite() && fd > 0.0 {
                        // (f0 / fd)^|th| = (f0 / fd)^(-th) = (fd / f0)^th
                        let log_r = (fd / f0).ln();
                        log_val += th * log_r;
                        if want_grad {
                            if log_r != 0.0 && log_r.is_finite() {
                                theta_ref.accum_grad_at(x, params, log_r, &mut local_g);
                            }
                            let s = th / fd;
                            for i in 0..ng {
                                local_g[i] += s * gd[i];
                            }
                            dlog_df0 -= th / f0;
                        }
                    }
                } else if want_grad {
                    let fu = up_pdf.eval_unnorm_and_grad(x, params, &mut []);
                    let fd = dn_pdf.eval_unnorm_and_grad(x, params, &mut []);
                    let hi = if fu.is_finite() && fu > 0.0 {
                        (fu / f0).ln()
                    } else {
                        0.0
                    };
                    let lo = if fd.is_finite() && fd > 0.0 {
                        (fd / f0).ln()
                    } else {
                        0.0
                    };
                    let d_th = 0.5 * (hi + lo);
                    if d_th != 0.0 && d_th.is_finite() {
                        theta_ref.accum_grad_at(x, params, d_th, &mut local_g);
                    }
                }
            }
            let val = log_val.clamp(-700.0, 700.0).exp();
            if val > self.pdf_floor && val.is_finite() {
                if want_grad {
                    for i in 0..ng {
                        grad_out[i] += val * (local_g[i] + dlog_df0 * g0[i]);
                    }
                }
                val
            } else {
                self.pdf_floor
            }
        } else {
            let mut val = f0;
            let mut df_df0 = 1.0_f64;
            let mut local_g = if want_grad {
                vec![0.0_f64; ng]
            } else {
                Vec::new()
            };
            let mut gu = if want_grad {
                vec![0.0_f64; ng]
            } else {
                Vec::new()
            };
            let mut gd = if want_grad {
                vec![0.0_f64; ng]
            } else {
                Vec::new()
            };
            for (theta_ref, up_pdf, dn_pdf) in &self.morphs {
                let th = theta_ref.eval_at(x, params);
                if want_grad {
                    gu.fill(0.0);
                    gd.fill(0.0);
                }
                let fu = up_pdf.eval_unnorm_and_grad(x, params, &mut gu);
                let fd = dn_pdf.eval_unnorm_and_grad(x, params, &mut gd);
                if algo == 1 {
                    // Exact CMS Combine v10.3.1 `VerticalInterpPdf::_quadraticAlgo == 1`:
                    // for |th| < R, c_up = (R + th)^2 / (4 R), c_dn = (R - th)^2 / (4 R),
                    // c_cen = -c_up - c_dn; outside |th| >= R, linear extrapolation.
                    let r = self.quadratic_region;
                    if r > 0.0 && th.abs() < r {
                        let rp = r + th;
                        let rm = r - th;
                        let c_up = (rp * rp) / (4.0 * r);
                        let c_dn = (rm * rm) / (4.0 * r);
                        let c_cen = -c_up - c_dn;
                        val += c_up * fu + c_dn * fd + c_cen * f0;
                        if want_grad {
                            let d_th = (rp * (fu - f0) - rm * (fd - f0)) / (2.0 * r);
                            if d_th != 0.0 && d_th.is_finite() {
                                theta_ref.accum_grad_at(x, params, d_th, &mut local_g);
                            }
                            for i in 0..ng {
                                local_g[i] += c_up * gu[i] + c_dn * gd[i];
                            }
                            df_df0 += c_cen;
                        }
                    } else if th > 0.0 {
                        val += th * (fu - f0);
                        if want_grad {
                            let d_th = fu - f0;
                            if d_th != 0.0 && d_th.is_finite() {
                                theta_ref.accum_grad_at(x, params, d_th, &mut local_g);
                            }
                            for i in 0..ng {
                                local_g[i] += th * gu[i];
                            }
                            df_df0 -= th;
                        }
                    } else if th < 0.0 {
                        val += th * (f0 - fd);
                        if want_grad {
                            let d_th = f0 - fd;
                            if d_th != 0.0 && d_th.is_finite() {
                                theta_ref.accum_grad_at(x, params, d_th, &mut local_g);
                            }
                            for i in 0..ng {
                                local_g[i] -= th * gd[i];
                            }
                            df_df0 += th;
                        }
                    } else if want_grad {
                        let d_th = 0.5 * (fu - fd);
                        if d_th != 0.0 && d_th.is_finite() {
                            theta_ref.accum_grad_at(x, params, d_th, &mut local_g);
                        }
                    }
                } else {
                    let (h, d_th_h) = Self::smooth_step_and_deriv(th, self.quadratic_region, algo);
                    let hi = fu - f0;
                    let lo = fd - f0;
                    let diff = hi - lo;
                    let sum = hi + lo;
                    val += 0.5 * th * (diff + h * sum);
                    if want_grad {
                        let w_u = 0.5 * th * (1.0 + h);
                        let w_d = 0.5 * th * (h - 1.0);
                        let d_th = 0.5 * (diff + d_th_h * sum);
                        if d_th != 0.0 && d_th.is_finite() {
                            theta_ref.accum_grad_at(x, params, d_th, &mut local_g);
                        }
                        for i in 0..ng {
                            local_g[i] += w_u * gu[i] + w_d * gd[i];
                        }
                        df_df0 -= w_u + w_d;
                    }
                }
            }
            if val > self.pdf_floor && val.is_finite() {
                if want_grad {
                    for i in 0..ng {
                        grad_out[i] += local_g[i] + df_df0 * g0[i];
                    }
                }
                val
            } else {
                self.pdf_floor
            }
        }
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let want_grad = !grad_out.is_empty();
        let ng = grad_out.len();
        let max_obs = cond_x.len().max(self.obs_idx + 1);
        let mut x_buf = vec![0.0_f64; max_obs];
        for (i, &v) in cond_x.iter().enumerate() {
            x_buf[i] = v;
        }
        let mut feats = self
            .nominal
            .features_at(self.obs_idx, cond_x, domain, params);
        for (_, up, dn) in &self.morphs {
            feats.extend(up.features_at(self.obs_idx, cond_x, domain, params));
            feats.extend(dn.features_at(self.obs_idx, cond_x, domain, params));
        }
        dedup_features(&mut feats);
        let mut bps = self
            .nominal
            .breakpoints_at(self.obs_idx, cond_x, domain, params);
        for (_, up, dn) in &self.morphs {
            bps.extend(up.breakpoints_at(self.obs_idx, cond_x, domain, params));
            bps.extend(dn.breakpoints_at(self.obs_idx, cond_x, domain, params));
        }
        let edges = graded_mesh_edges_params(lo, hi, 32, &feats, &bps, 0.5, 12.0, 1.4);
        let cfg = QuadConfig {
            rtol: 1e-10,
            atol: 0.0,
            max_depth: 18,
        };
        let (total_val, seg_grad) = adaptive_integrate_vec_typed(
            lo,
            hi,
            if want_grad { ng } else { 0 },
            cfg,
            &edges,
            |xv, g| {
                g.fill(0.0);
                x_buf[self.obs_idx] = xv;
                self.eval_unnorm_and_grad(&x_buf, params, g)
            },
        )
        .map_err(|e| {
            quad_error_to_engine(
                e,
                format!("VerticalInterpPdf quadrature failed on [{lo}, {hi}]"),
            )
            .to_string()
        })?;
        if want_grad {
            for (dst, src) in grad_out.iter_mut().zip(seg_grad) {
                *dst += src;
            }
        }
        Ok(total_val)
    }

    pub fn collect_params(&self, out: &mut Vec<usize>) {
        self.nominal.collect_params(out);
        for (th, up, dn) in &self.morphs {
            th.collect_params(out);
            up.collect_params(out);
            dn.collect_params(out);
        }
    }

    pub fn collect_obs(&self, out: &mut Vec<usize>) {
        out.push(self.obs_idx);
        self.nominal.collect_obs(out);
        for (th, up, dn) in &self.morphs {
            th.collect_obs(out);
            up.collect_obs(out);
            dn.collect_obs(out);
        }
    }
}
