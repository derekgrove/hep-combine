//! Composite and non-analytic PDF combinators matching RooFit / CMS Combine:
//! - [`AddPdf`] (`RooAddPdf`: non-recursive fractions, recursive fractions, and extended yield sums)
//! - [`ProdPdf`] (`RooProdPdf`: 2D/3D factorized products, conditional $p(x|y)q(y)$ products, and same-observable products)
//! - [`GenericPdf`] (`RooGenericPdf`: arbitrary differentiable [`crate::formula::Expr`])
//! - [`HistPdf`] (`RooHistPdf`: piecewise-constant and linear-interpolated binned templates)
//! - [`ParametricShapeBinPdf`] (`RooParametricShapeBinPdf`: exact per-bin integration on variable bin edges)

use crate::fit::Rng;
use crate::formula::Expr;

use super::analytic::domain_1d;
use super::special::{adaptive_integrate_vec, QuadConfig, GL32_HALF};
use super::{ParamRef, Pdf};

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
        self.expr.check()?;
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
                Ok(self.eval_unnorm_and_grad(cond_x, params, grad_out))
            }
            1 => {
                let oi = integrate_obs[0];
                let (lo, hi) = domain_1d(domain, oi)?;
                let mut x_buf = vec![0.0_f64; max_obs];
                for (i, &v) in cond_x.iter().enumerate() {
                    x_buf[i] = v;
                }
                let mut full_grad = if want_grad {
                    vec![0.0_f64; grad_out.len()]
                } else {
                    Vec::new()
                };
                let cfg = QuadConfig {
                    rtol: 1e-10,
                    atol: 1e-12,
                    max_depth: 14,
                };
                let (z, ext) =
                    adaptive_integrate_vec(lo, hi, n_active, cfg, &[], |xv, out| {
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
                    })?;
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
                let (lo0, hi0) = domain_1d(domain, o0)?;
                let (lo1, hi1) = domain_1d(domain, o1)?;
                let mut x_buf = vec![0.0_f64; max_obs];
                for (i, &v) in cond_x.iter().enumerate() {
                    x_buf[i] = v;
                }
                let mut full_grad = if want_grad {
                    vec![0.0_f64; grad_out.len()]
                } else {
                    Vec::new()
                };
                // Outer 32-pt Gauss-Legendre over o0, inner adaptive GK15 over o1.
                let mid0 = 0.5 * (lo0 + hi0);
                let half0 = 0.5 * (hi0 - lo0);
                let mut total_z = 0.0_f64;
                let mut total_g = vec![0.0_f64; n_active];
                for &(xi, wi) in &GL32_HALF {
                    let dx0 = half0 * xi;
                    for &x0 in &[mid0 - dx0, mid0 + dx0] {
                        x_buf[o0] = x0;
                        let cfg = QuadConfig {
                            rtol: 1e-9,
                            atol: 1e-11,
                            max_depth: 10,
                        };
                        let (inner_z, inner_g) = adaptive_integrate_vec(
                            lo1,
                            hi1,
                            n_active,
                            cfg,
                            &[],
                            |x1, out| {
                                x_buf[o1] = x1;
                                if want_grad {
                                    for &idx in &active {
                                        full_grad[idx] = 0.0;
                                    }
                                    let v =
                                        self.eval_unnorm_and_grad(&x_buf, params, &mut full_grad);
                                    for (slot, &idx) in active.iter().enumerate() {
                                        out[slot] = full_grad[idx];
                                    }
                                    v
                                } else {
                                    self.eval_unnorm_and_grad(&x_buf, params, &mut [])
                                }
                            },
                        )?;
                        let wt = half0 * wi;
                        total_z += wt * inner_z;
                        for j in 0..n_active {
                            total_g[j] += wt * inner_g[j];
                        }
                    }
                }
                if want_grad {
                    for (slot, &idx) in active.iter().enumerate() {
                        grad_out[idx] += total_g[slot];
                    }
                }
                Ok(total_z)
            }
            k => Err(format!(
                "GenericPdf numeric integration supports up to 2 observables, got {k}"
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
}

/// Histogram template PDF (`RooHistPdf`) with arbitrary variable bin edges and exact integration.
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
                return Err(format!("HistPdf bin {i} content must be finite >= 0, got {c}"));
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

    /// Evaluate unnormalized histogram density at `x`.
    pub fn eval_unnorm(&self, x: &[f64]) -> f64 {
        let nb = self.bin_contents.len();
        if nb == 0 || self.bin_edges.len() != nb + 1 {
            return 0.0;
        }
        let xv = x.get(self.obs_idx).copied().unwrap_or(f64::NAN);
        let x_lo = self.bin_edges[0];
        let x_hi = self.bin_edges[nb];
        if !xv.is_finite() || xv < x_lo || xv > x_hi {
            return 0.0;
        }

        match self.interpolation {
            HistInterpolation::PiecewiseConstant => {
                // Find i such that bin_edges[i] <= xv < bin_edges[i+1] (include right endpoint in last bin).
                let idx = self.bin_edges.partition_point(|&e| e <= xv);
                let i = if idx == 0 {
                    0
                } else {
                    (idx - 1).min(nb - 1)
                };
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
        }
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
        }
    }

    /// Exact inverse-CDF sampling on `[lo, hi]`.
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
        }
        Ok(out)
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
                    for (k, (w_slot, c)) in weights
                        .iter_mut()
                        .take(n - 1)
                        .zip(&self.coeffs)
                        .enumerate()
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
                    for (k, (w_slot, c)) in weights
                        .iter_mut()
                        .take(n - 1)
                        .zip(&self.coeffs)
                        .enumerate()
                    {
                        let fk = c.eval_at(cond_x, params);
                        if !fk.is_finite() {
                            return Err(format!("AddPdf fraction {k} is non-finite: {fk}"));
                        }
                        *w_slot = fk;
                        sum += fk;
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
                    return Err(format!("AddPdf total expected yield must be > 0, got {total}"));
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
                let mut f_vals = Vec::with_capacity(n - 1);
                let mut pref = Vec::with_capacity(n - 1);
                let mut rem = 1.0_f64;
                for c in &self.coeffs {
                    let fk = c.eval_at(cond_x, params);
                    f_vals.push(fk);
                    pref.push(rem);
                    rem *= 1.0 - fk;
                }
                let mut r_next = comp_vals[n - 1];
                for k in (0..(n - 1)).rev() {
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
                        *w_slot = fk;
                        s += fk;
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
                let pk = self.pdfs[k].eval_norm_and_grad(x, domain, params, &mut scratch)?;
                comp_p[k] = pk;
                total += wk * pk;
                for (g, &s) in grad_out.iter_mut().zip(&scratch) {
                    *g += wk * s;
                }
            } else {
                let pk = self.pdfs[k].eval_norm_and_grad(x, domain, params, &mut [])?;
                comp_p[k] = pk;
                total += wk * pk;
            }
        }
        if want_grad {
            self.accum_coeff_grads(x, params, &comp_p, total, total_yield, grad_out);
        }
        Ok(total)
    }

    /// Fast batch log-likelihood $\sum_e w_e \ln\bigl(\sum_k w_k p_k(x_e)\bigr)$ and exact gradient,
    /// computing component normalizations $Z_k$ and $\nabla Z_k$ ONCE outside the event loop!
    pub fn eval_log_norm_batch(
        &self,
        columns: &[&[f64]],
        domain: &[(f64, f64)],
        params: &[f64],
        weights: Option<&[f64]>,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let n_comp = self.pdfs.len();
        let (comp_w, total_yield) = self.component_weights(&[], params)?;
        let n_events = super::validate_batch_columns(columns, weights)?;
        if n_events == 0 {
            return Ok(0.0);
        }

        // Check if all children are simple (non-Add, non-conditional Prod) so we can cache Z_k once.
        let all_cacheable = self
            .pdfs
            .iter()
            .all(|p| !matches!(p, Pdf::Add(_) | Pdf::Prod(_)));

        let want_grad = !grad_out.is_empty();
        let n_grad = grad_out.len();

        if all_cacheable {
            let mut z_vals = Vec::with_capacity(n_comp);
            let mut z_grads: Vec<Vec<f64>> = Vec::with_capacity(n_comp);
            for k in 0..n_comp {
                let mut zg = if want_grad {
                    vec![0.0_f64; n_grad]
                } else {
                    Vec::new()
                };
                let zk = self.pdfs[k].integral_and_grad(domain, params, &mut zg)?;
                if !zk.is_finite() || zk <= 0.0 {
                    return Err(format!(
                        "AddPdf component {k} has non-positive integral {zk}"
                    ));
                }
                z_vals.push(zk);
                z_grads.push(zg);
            }

            let mut total_ll = 0.0_f64;
            let mut sum_w = 0.0_f64;
            let mut sum_s = vec![0.0_f64; n_comp]; // S_k = sum_e w_e * p_k(x_e) / p(x_e)
            let mut sum_resp = vec![0.0_f64; n_comp]; // R_k = sum_e w_e * w_k * p_k(x_e) / p(x_e)
            let mut comp_pk = vec![0.0_f64; n_comp];
            let mut x_buf = vec![0.0_f64; columns.len()];
            let mut g_scratch = if want_grad {
                vec![0.0_f64; n_grad]
            } else {
                Vec::new()
            };

            for e in 0..n_events {
                let we = weights.map_or(1.0, |w| w[e]);
                for (c, col) in columns.iter().enumerate() {
                    x_buf[c] = col[e];
                }
                let mut p_mix = 0.0_f64;
                for k in 0..n_comp {
                    let gk = self.pdfs[k].eval_unnorm_and_grad(&x_buf, params, &mut []);
                    let pk = gk / z_vals[k];
                    comp_pk[k] = pk;
                    p_mix += comp_w[k] * pk;
                }
                if !p_mix.is_finite() || p_mix <= 0.0 {
                    return Err(format!(
                        "non-positive normalized AddPdf value {p_mix} at event {e}"
                    ));
                }
                total_ll += we * p_mix.ln();
                sum_w += we;

                if want_grad {
                    let inv_p = we / p_mix;
                    for k in 0..n_comp {
                        let sk_e = inv_p * comp_pk[k];
                        sum_s[k] += sk_e;
                        let r_ek = comp_w[k] * sk_e;
                        sum_resp[k] += r_ek;
                        if r_ek != 0.0 {
                            g_scratch.fill(0.0);
                            let _ = self.pdfs[k].eval_unnorm_and_grad(&x_buf, params, &mut g_scratch);
                            let factor = inv_p * comp_w[k] / z_vals[k];
                            for (dst, &src) in grad_out.iter_mut().zip(&g_scratch) {
                                *dst += factor * src;
                            }
                        }
                    }
                }
            }

            if want_grad {
                // Subtract -R_k * (grad Z_k / Z_k) once outside the event loop!
                for k in 0..n_comp {
                    let factor = sum_resp[k] / z_vals[k];
                    for (dst, &zg) in grad_out.iter_mut().zip(&z_grads[k]) {
                        *dst -= factor * zg;
                    }
                }
                // Exact weight / fraction / yield gradient once outside the event loop!
                self.accum_coeff_grads(&[], params, &sum_s, sum_w, total_yield, grad_out);
            }
            return Ok(total_ll);
        }

        // General nested-combinator fallback: uses exact eval_norm_and_grad per component.
        let mut total_ll = 0.0_f64;
        let mut x_buf = vec![0.0_f64; columns.len()];
        let mut g_scratch = if want_grad {
            vec![0.0_f64; n_grad]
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
                let p = self.eval_norm_and_grad(&x_buf, domain, params, &mut g_scratch)?;
                if !p.is_finite() || p <= 0.0 {
                    return Err(format!(
                        "non-positive normalized AddPdf value {p} at event {e}"
                    ));
                }
                total_ll += we * p.ln();
                let factor = we / p;
                for (dst, &src) in grad_out.iter_mut().zip(&g_scratch) {
                    *dst += factor * src;
                }
            } else {
                let p = self.eval_norm_and_grad(&x_buf, domain, params, &mut [])?;
                if !p.is_finite() || p <= 0.0 {
                    return Err(format!(
                        "non-positive normalized AddPdf value {p} at event {e}"
                    ));
                }
                total_ll += we * p.ln();
            }
        }
        Ok(total_ll)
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
                return Err(format!("AddPdf component {k} has negative weight {w} for sampling"));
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
/// 1. 2D/3D factorized products $\prod_k p_k(\vec{x}_k)$ with exact factored normalization $\prod_k Z_k$,
/// 2. Conditional products $p(x \mid y; \theta) \cdot q(y; \theta)$ (e.g. $m_{4\ell} \mid \sigma_m$),
/// 3. Overlapping same-observable products $g_1(x) \cdot g_2(x)$ normalized via adaptive quadrature.
#[derive(Debug, Clone, PartialEq)]
pub struct ProdPdf {
    pub factors: Vec<ProdFactor>,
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

    /// Returns true if all unconditional factors act on pairwise-disjoint observable sets.
    fn unconditional_disjoint(&self) -> bool {
        let mut seen = Vec::new();
        for f in &self.factors {
            if f.conditional_obs.is_none() {
                let obs = f.pdf.observables();
                for o in obs {
                    if seen.contains(&o) {
                        return false;
                    }
                    seen.push(o);
                }
            }
        }
        true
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
    /// - If unconditional factors are disjoint and there are no conditional factors: exact $\prod_k Z_k$.
    /// - If conditional factors exist alongside disjoint unconditional factors: returns product of
    ///   unconditional $Z_k$ (since conditional factors integrate to 1 for every conditioning value).
    /// - If unconditional factors overlap on a shared 1D observable: integrates $\prod g_k(x)$ via adaptive GK15.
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
        let has_cond = self.factors.iter().any(|f| f.conditional_obs.is_some());
        if !has_cond && self.unconditional_disjoint() {
            let want_grad = !grad_out.is_empty();
            let mut vals = Vec::with_capacity(self.factors.len());
            let mut grads = Vec::with_capacity(self.factors.len());
            for f in &self.factors {
                let mut g = if want_grad {
                    vec![0.0_f64; grad_out.len()]
                } else {
                    Vec::new()
                };
                let z = f.pdf.integral_and_grad_at(cond_x, domain, params, &mut g)?;
                vals.push(z);
                grads.push(g);
            }
            if want_grad {
                return Ok(accumulate_product_rule(&vals, &grads, grad_out));
            }
            return Ok(vals.iter().product());
        }

        if has_cond {
            // In a normalized conditional product p(x|y)*q(y), the 2D integral of the normalized
            // conditional factor over x is identically 1 for all y, so the total integral equals
            // the integral of the unconditional factors (or 1.0 if all are conditional).
            let mut vals = Vec::new();
            let mut grads = Vec::new();
            let want_grad = !grad_out.is_empty();
            for f in &self.factors {
                if f.conditional_obs.is_none() {
                    let mut g = if want_grad {
                        vec![0.0_f64; grad_out.len()]
                    } else {
                        Vec::new()
                    };
                    let z = f.pdf.integral_and_grad_at(cond_x, domain, params, &mut g)?;
                    vals.push(z);
                    grads.push(g);
                }
            }
            if vals.is_empty() {
                return Ok(1.0);
            }
            if want_grad {
                return Ok(accumulate_product_rule(&vals, &grads, grad_out));
            }
            return Ok(vals.iter().product());
        }

        // Overlapping unconditional factors (e.g. 1D g1(x) * g2(x)): adaptive quadrature on shared obs.
        let mut obs = Vec::new();
        self.collect_obs(&mut obs);
        obs.sort_unstable();
        obs.dedup();
        if obs.len() != 1 {
            return Err(format!(
                "overlapping non-conditional ProdPdf integration currently supports 1D shared observable, got {} observables",
                obs.len()
            ));
        }
        let oi = obs[0];
        let (lo, hi) = domain_1d(domain, oi)?;
        let want_grad = !grad_out.is_empty();
        let mut active = Vec::new();
        if want_grad {
            self.collect_params(&mut active);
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
        let mut bps = Vec::new();
        for f in &self.factors {
            bps.extend(f.pdf.sampling_hints(cond_x, params));
        }
        let cfg = QuadConfig {
            rtol: 1e-10,
            atol: 1e-12,
            max_depth: 14,
        };
        let (z, ext) =
            adaptive_integrate_vec(lo, hi, n_active, cfg, &bps, |xv, out| {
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
            })?;
        if want_grad {
            for (slot, &idx) in active.iter().enumerate() {
                grad_out[idx] += ext[slot];
            }
        }
        Ok(z)
    }

    /// Exact normalized evaluation of `ProdPdf` (factorized, conditional, or overlapping).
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
        if self.unconditional_disjoint() {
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
                    Some(cobs) => {
                        f.pdf
                            .eval_norm_conditional_and_grad(x, cobs, domain, params, &mut g)?
                    }
                };
                vals.push(p);
                grads.push(g);
            }
            if want_grad {
                return Ok(accumulate_product_rule(&vals, &grads, grad_out));
            }
            return Ok(vals.iter().product());
        }

        // Overlapping non-conditional product: g(x) / Z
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
        let val = self.eval_unnorm_and_grad(x, params, &mut g_x);
        let z = self.integral_and_grad_at(x, domain, params, &mut g_z)?;
        if !z.is_finite() || z <= 0.0 {
            return Err(format!("ProdPdf has non-positive integral {z}"));
        }
        let p = val / z;
        if want_grad {
            let inv_z = 1.0 / z;
            for i in 0..grad_out.len() {
                grad_out[i] += (g_x[i] - p * g_z[i]) * inv_z;
            }
        }
        Ok(p)
    }

    /// Fast batch log-likelihood evaluation for `ProdPdf`.
    pub fn eval_log_norm_batch(
        &self,
        columns: &[&[f64]],
        domain: &[(f64, f64)],
        params: &[f64],
        weights: Option<&[f64]>,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let n_events = super::validate_batch_columns(columns, weights)?;
        if n_events == 0 || self.factors.is_empty() {
            return Ok(0.0);
        }
        if self.unconditional_disjoint() {
            let mut total_ll = 0.0_f64;
            let want_grad = !grad_out.is_empty();
            let mut x_buf = vec![0.0_f64; columns.len()];
            let mut g_scratch = if want_grad {
                vec![0.0_f64; grad_out.len()]
            } else {
                Vec::new()
            };
            for f in &self.factors {
                match &f.conditional_obs {
                    None => {
                        total_ll += f
                            .pdf
                            .eval_log_norm_batch(columns, domain, params, weights, grad_out)?;
                    }
                    Some(cobs) => {
                        for e in 0..n_events {
                            let we = weights.map_or(1.0, |w| w[e]);
                            for (c, col) in columns.iter().enumerate() {
                                x_buf[c] = col[e];
                            }
                            if want_grad {
                                g_scratch.fill(0.0);
                                let p = f.pdf.eval_norm_conditional_and_grad(
                                    &x_buf,
                                    cobs,
                                    domain,
                                    params,
                                    &mut g_scratch,
                                )?;
                                if !p.is_finite() || p <= 0.0 {
                                    return Err(format!(
                                        "non-positive conditional ProdPdf factor {p} at event {e}"
                                    ));
                                }
                                total_ll += we * p.ln();
                                let fac = we / p;
                                for (dst, &src) in grad_out.iter_mut().zip(&g_scratch) {
                                    *dst += fac * src;
                                }
                            } else {
                                let p = f.pdf.eval_norm_conditional_and_grad(
                                    &x_buf,
                                    cobs,
                                    domain,
                                    params,
                                    &mut [],
                                )?;
                                if !p.is_finite() || p <= 0.0 {
                                    return Err(format!(
                                        "non-positive conditional ProdPdf factor {p} at event {e}"
                                    ));
                                }
                                total_ll += we * p.ln();
                            }
                        }
                    }
                }
            }
            return Ok(total_ll);
        }

        // Overlapping non-conditional product: compute Z once outside event loop!
        let want_grad = !grad_out.is_empty();
        let mut z_grad = if want_grad {
            vec![0.0_f64; grad_out.len()]
        } else {
            Vec::new()
        };
        let z = self.integral_and_grad_at(&[], domain, params, &mut z_grad)?;
        if !z.is_finite() || z <= 0.0 {
            return Err(format!("ProdPdf has non-positive integral {z}"));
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
                        "non-positive overlapping ProdPdf value {g} at event {e}"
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
                        "non-positive overlapping ProdPdf value {g} at event {e}"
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
        if !self.unconditional_disjoint() {
            // Overlapping 1D product: use general 1D rejection sampler via Pdf::Prod
            let obs = {
                let mut o = Vec::new();
                self.collect_obs(&mut o);
                o.sort_unstable();
                o.dedup();
                o
            };
            if obs.len() != 1 {
                return Err("overlapping ProdPdf sampling only supports 1D shared observable".into());
            }
            let oi = obs[0];
            let (lo, hi) = domain_1d(domain, oi)?;
            let mut bps = Vec::new();
            for f in &self.factors {
                bps.extend(f.pdf.sampling_hints(&[], params));
            }
            let mut x_buf = vec![0.0_f64; n_obs];
            let vals = super::sample_1d_rejection(lo, hi, &bps, n, rng, |xv| {
                x_buf[oi] = xv;
                self.eval_unnorm_and_grad(&x_buf, params, &mut [])
            })?;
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
                return Err("cyclic or unresolved observable dependency in conditional ProdPdf".into());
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
    pub fn bin_probs_and_grad(
        &self,
        params: &[f64],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        let _ = self.validate()?;
        self.pdf.bin_integrals_and_grad(&self.bin_edges, params)
    }

    /// Evaluate piecewise-constant unnormalized bin density $I_b(\theta) / (e_{b+1} - e_b)$
    /// and its exact parameter gradient (matching `RooParametricShapeBinPdf::evaluate()`).
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let Ok(oi) = self.validate() else {
            return 0.0;
        };
        let nb = self.bin_edges.len() - 1;
        let xv = x.get(oi).copied().unwrap_or(f64::NAN);
        if !xv.is_finite() || xv < self.bin_edges[0] || xv > self.bin_edges[nb] {
            return 0.0;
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
        let Ok(ib) = self.pdf.integral_and_grad_at(x, &dom, params, &mut g_bin) else {
            return 0.0;
        };
        if want_grad {
            let inv_w = 1.0 / width;
            for (dst, &src) in grad_out.iter_mut().zip(&g_bin) {
                *dst += src * inv_w;
            }
        }
        ib / width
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
            return self.pdf.integral_and_grad_at(cond_x, &dom, params, grad_out);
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
                    let ib = self.pdf.integral_and_grad_at(cond_x, &dom, params, &mut g_bin)?;
                    total += frac * ib;
                    for (dst, &src) in grad_out.iter_mut().zip(&g_bin) {
                        *dst += frac * src;
                    }
                } else {
                    total += frac * self.pdf.integral_and_grad_at(cond_x, &dom, params, &mut [])?;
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
        let full = (lo - self.bin_edges[0]).abs() <= 1e-12
            && (hi - self.bin_edges[nb]).abs() <= 1e-12;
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
        let val = self.eval_unnorm_and_grad(x, params, &mut gx);
        let z = self.integral_and_grad_at(x, domain, params, &mut gz)?;
        if !z.is_finite() || z <= 0.0 {
            return Err(format!("ParametricShapeBinPdf has non-positive integral {z}"));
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

    /// Fast batch evaluation: computes all $B$ bin probabilities & Jacobians ONCE, then accumulates
    /// bin counts $N_b$ in a single $O(N_{\text{events}} \log B)$ pass.
    pub fn eval_log_norm_batch(
        &self,
        columns: &[&[f64]],
        domain: &[(f64, f64)],
        params: &[f64],
        weights: Option<&[f64]>,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let oi = self.validate()?;
        let n_events = super::validate_batch_columns(columns, weights)?;
        if n_events == 0 {
            return Ok(0.0);
        }
        let (lo, hi) = domain_1d(domain, oi)?;
        let nb = self.bin_edges.len() - 1;
        let full = (lo - self.bin_edges[0]).abs() <= 1e-12
            && (hi - self.bin_edges[nb]).abs() <= 1e-12;
        if !full {
            return Err(
                "ParametricShapeBinPdf batch evaluation requires domain matching [bin_edges[0], bin_edges[last]]"
                    .into(),
            );
        }
        let col = columns.get(oi).ok_or_else(|| {
            format!(
                "observable {oi} out of bounds for columns of length {}",
                columns.len()
            )
        })?;
        let (probs, grads) = self.bin_probs_and_grad(params)?;
        let mut counts = vec![0.0_f64; nb];
        let mut total_ll = 0.0_f64;
        for (e, &xv) in col.iter().enumerate() {
            let we = weights.map_or(1.0, |w| w[e]);
            if !xv.is_finite() || xv < self.bin_edges[0] || xv > self.bin_edges[nb] {
                return Err(format!(
                    "event {e} value {xv} outside ParametricShapeBinPdf range [{}, {}]",
                    self.bin_edges[0], self.bin_edges[nb]
                ));
            }
            let idx = self.bin_edges.partition_point(|&edge| edge <= xv);
            let b = if idx == 0 { 0 } else { (idx - 1).min(nb - 1) };
            let pb = probs[b];
            let width = self.bin_edges[b + 1] - self.bin_edges[b];
            if !pb.is_finite() || pb <= 0.0 {
                return Err(format!(
                    "non-positive ParametricShapeBinPdf probability {pb} in bin {b}"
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
        Ok(total_ll)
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
