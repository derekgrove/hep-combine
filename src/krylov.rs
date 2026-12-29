//! Matrix-free exact analytic Hessian-vector products (`hvp`), Jacobi-preconditioned
//! Conjugate Gradient (`hinv_solve`, `poi_covariance_matrix_free`), and Preconditioned
//! Projected Trust-Region Newton-CG (`fit_krylov`) for mega-scale HL-LHC fits (`G3.04`).
//!
//! All second derivatives are computed analytically in $O(\text{nnz})$ via forward-over-reverse
//! dual-number automatic differentiation (`Dual { v, d }`), with **zero $N\times N$ matrix
//! allocations** and **exact Implicit-Function-Theorem Schur complements** for profiled
//! Barlow–Beeston-lite (`autoMCStats`) bin parameters.

use std::time::Instant;

use nalgebra::{Cholesky, DMatrix, DVector, Dyn};
use rayon::prelude::*;

use crate::lbfgs;
use crate::model::{
    eval_expr_grad_dual, BbBinEval, BbBinSens, Dual, DualScratch, McStatModel, Model, YieldForward,
    YieldReverseScratch,
};
use crate::pyfmt::g;

// ============================================================================
// Core Forward-over-Reverse HVP & Directional Decomposition (shared ARCH-02 kernel)
// ============================================================================

/// Result of a single matrix-free directional evaluation at `params` along `v`,
/// exposing the exact profiled HVP alongside data-Hessian, expected-Fisher, BB-lite
/// Schur shift, and formula-constraint directional pieces for [`crate::global_impacts`].
#[derive(Debug, Clone)]
pub struct DirectionalDecomposition {
    /// NLL at `params`.
    pub nll: f64,
    /// Analytic gradient at `params`.
    pub grad: Vec<f64>,
    /// Exact matrix-free Hessian-vector product `H(params) * v`.
    pub hvp: Vec<f64>,
    /// Exact data-only Hessian quadratic form `v_full^T H_data v_full` (unmasked bins).
    pub data_hessian_quad: f64,
    /// Expected-Fisher data variance `sum_{b unmasked} (1 / mu_b) * dmu_b(v)^2`.
    pub data_fisher_var: f64,
    /// Per-bin BB-lite directional shift `dx_b = (d x_hat_b / d theta) . v`.
    pub bb_dx: Vec<f64>,
    /// Profiled BB-lite parameter values `x_b` at `params`.
    pub bb_x: Vec<f64>,
    /// Exact signed unit-variance global-observable impact of each bin's BB-lite auxiliary
    /// measurement along `v`:
    /// - [`McStatModel::GaussianBbLite`]: `dx_b` for active interior and pinned-zero bins (`0` otherwise).
    /// - [`McStatModel::GammaBbLite`]: `sqrt(m_b * beta_{g,b}) * (dbeta_b / beta_b - dbeta_{g,b} / beta_{g,b})`
    ///   for active interior bins with `beta_{g,b} > 0`, so `sum_b bb_impact[b]^2 == gamma_mc_quad`
    ///   identically and equals the exact Fisher/Asimov score impact even when `bb_gobs != 0` (`INF-08`).
    pub bb_impact: Vec<f64>,
    /// Effective auxiliary global-observable width for each BB-lite bin (`1.0` for `GaussianBbLite`,
    /// `sqrt(m_b * beta_{g,b})` for `GammaBbLite`).
    pub bb_gobs_sigma: Vec<f64>,
    /// Whether bin `b` has an active unfrozen interior BB-lite parameter contributing to the Schur complement.
    pub bb_active: Vec<bool>,
    /// Whether bin `b` is an unfrozen unmasked zero-count Gaussian BB-lite bin pinned at $\mu_b = 0$
    /// ($x_{\text{pin},b} = -V_b / T_b > g_b - T_b$ within bounds), whose global observable $g_b$
    /// carries exact tangent sensitivity `bb_dx[b]`.
    pub bb_pinned_zero: Vec<bool>,
    /// Exact signed second-order curvature remainder $\sum_{b \in \text{pinned}} (x_{\text{pin},b} - g_b)(v^\top \nabla^2 x_{\text{pin},b} v)$
    /// of pinned zero-count BB-lite bins (`0.0` when no bins are pinned).
    pub bb_pinned_curvature_remainder: f64,
    /// Primal formula-constraint values `f_c(params)`.
    pub fc_values: Vec<f64>,
    /// Directional derivatives `(grad f_c) . v`.
    pub fc_directional_derivs: Vec<f64>,
    /// Exact Hessian quadratic form `(v^T H_{fc,c} v)` for each formula constraint `c`.
    pub fc_hessian_quads: Vec<f64>,
}

/// Single-pass exact forward-over-reverse dual evaluation returning NLL, analytic gradient,
/// exact HVP `H(params) * v`, and directional decomposition pieces in $O(\text{nnz})$ time
/// with zero $N\times N$ allocation. Routes directly through [`Model`]'s shared generic-scalar
/// yield & Barlow–Beeston-lite kernel (`ARCH-02`).
pub fn directional_decomposition(
    model: &Model,
    params: &[f64],
    v: &[f64],
) -> DirectionalDecomposition {
    let n_params = model.names.len();
    let n_bins = model.bins.len();
    let zero_decomp = |nll: f64| DirectionalDecomposition {
        nll,
        grad: vec![0.0; n_params],
        hvp: vec![0.0; n_params],
        data_hessian_quad: 0.0,
        data_fisher_var: 0.0,
        bb_dx: vec![0.0; n_bins],
        bb_x: vec![0.0; n_bins],
        bb_impact: vec![0.0; n_bins],
        bb_gobs_sigma: vec![1.0; n_bins],
        bb_active: vec![false; n_bins],
        bb_pinned_zero: vec![false; n_bins],
        bb_pinned_curvature_remainder: 0.0,
        fc_values: vec![0.0; model.formula_constraints.len()],
        fc_directional_derivs: vec![0.0; model.formula_constraints.len()],
        fc_hessian_quads: vec![0.0; model.formula_constraints.len()],
    };
    if params.len() != n_params || v.len() != n_params {
        return zero_decomp(f64::NAN);
    }

    let p_dual: Vec<Dual> = (0..n_params).map(|k| Dual::new(params[k], v[k])).collect();

    // 1–5. Shared generic-scalar forward yield pass in Dual
    let mut fwd = YieldForward::<Dual>::default();
    model.eval_yield_forward_fast_into(&p_dual, &mut fwd);

    // 6–7. Shared generic-scalar Barlow–Beeston-lite (Gaussian or Gamma) & data NLL adjoints in Dual
    let mut bb_eval = BbBinEval::<Dual>::default();
    if model
        .eval_bb_bins_scalar_into(
            &fwd.nu_b,
            &fwd.t_b,
            &model.n_obs,
            &model.bb_gobs,
            false,
            &mut bb_eval,
        )
        .is_err()
    {
        return zero_decomp(f64::INFINITY);
    }
    let mut nll = bb_eval.nll;

    // 8. Shared generic-scalar reverse pass (in Dual!) over data + BB-lite terms
    let mut rev = YieldReverseScratch::<Dual>::default();
    let mut grad_dual = vec![Dual::ZERO; n_params];
    model.yield_reverse_pass_into(
        &fwd,
        &p_dual,
        &bb_eval.d_nll_dv,
        &bb_eval.d_nll_dt,
        &mut rev,
        &mut grad_dual,
    );

    // Compute exact data-only Hessian quadratic form v_full^T H_data v_full BEFORE adding
    // auxiliary parameter constraints.
    let any_pinned = bb_eval.bb_pinned_zero.iter().any(|&p| p);
    let (mut data_hessian_quad, bb_pinned_curvature_remainder) = if any_pinned {
        let mut d_pin_dv = vec![Dual::ZERO; n_bins];
        let mut d_pin_dt = vec![Dual::ZERO; n_bins];
        let mut pinned_gn_quad = 0.0;
        for j in 0..n_bins {
            if bb_eval.bb_pinned_zero[j] {
                d_pin_dv[j] = bb_eval.d_nll_dv[j];
                d_pin_dt[j] = bb_eval.d_nll_dt[j];
                pinned_gn_quad += bb_eval.x_b[j].d * bb_eval.x_b[j].d;
            }
        }
        let mut grad_pin_dual = vec![Dual::ZERO; n_params];
        model.yield_reverse_pass_into(
            &fwd,
            &p_dual,
            &d_pin_dv,
            &d_pin_dt,
            &mut rev,
            &mut grad_pin_dual,
        );
        let full_quad: f64 = (0..n_params)
            .map(|k| {
                if v[k] != 0.0 {
                    v[k] * grad_dual[k].d
                } else {
                    0.0
                }
            })
            .sum();
        let pinned_hess_quad: f64 = (0..n_params)
            .map(|k| {
                if v[k] != 0.0 {
                    v[k] * grad_pin_dual[k].d
                } else {
                    0.0
                }
            })
            .sum();
        (
            full_quad - pinned_hess_quad,
            pinned_hess_quad - pinned_gn_quad,
        )
    } else {
        let quad: f64 = (0..n_params)
            .map(|k| {
                if v[k] != 0.0 {
                    v[k] * grad_dual[k].d
                } else {
                    0.0
                }
            })
            .sum();
        (quad, 0.0)
    };
    match model.mc_stat_model {
        McStatModel::GaussianBbLite => {
            for j in 0..n_bins {
                if bb_eval.bb_active[j] {
                    let g_data_x_dot = (bb_eval.d_nll_dv[j] * fwd.t_b[j]).d;
                    data_hessian_quad += bb_eval.x_b[j].d * g_data_x_dot;
                }
            }
        }
        McStatModel::GammaBbLite => {
            data_hessian_quad -= bb_eval.gamma_mc_quad;
        }
    }

    // 9. Auxiliary constraints (Poisson, Gaussian/bifur-Gaussian, FormulaConstraint)
    let ignored_mask: Vec<bool> = if model.ignored_constraints.is_empty() {
        Vec::new()
    } else {
        let mut m = vec![false; n_params];
        for &k in &model.ignored_constraints {
            if k < n_params {
                m[k] = true;
            }
        }
        m
    };
    let is_ignored = |k: usize| !ignored_mask.is_empty() && ignored_mask[k];

    for &k in &model.poisson {
        if is_ignored(k) {
            continue;
        }
        let (val, g_obs) = (params[k], model.gobs[k]);
        if val <= 0.0 {
            if g_obs > 0.0 {
                return zero_decomp(f64::INFINITY);
            }
            nll += val;
            grad_dual[k] += Dual::ONE;
        } else {
            nll += val - g_obs * val.ln();
            grad_dual[k] += Dual::ONE - Dual::constant(g_obs) / p_dual[k];
        }
    }

    for c in &model.constraints {
        if is_ignored(c.index) {
            continue;
        }
        let g_obs = model.gobs[c.index];
        let diff = p_dual[c.index] - Dual::constant(g_obs);
        let sigma = if diff.v >= 0.0 {
            c.sigma_up
        } else {
            c.sigma_down
        };
        let inv_s2 = 1.0 / (sigma * sigma);
        nll += 0.5 * (diff.v / sigma).powi(2);
        grad_dual[c.index] += Dual::new(diff.v * inv_s2, diff.d * inv_s2);
    }

    let mut fc_values = Vec::with_capacity(model.formula_constraints.len());
    let mut fc_directional_derivs = Vec::with_capacity(model.formula_constraints.len());
    let mut fc_hessian_quads = Vec::with_capacity(model.formula_constraints.len());
    for fc in &model.formula_constraints {
        let args: Vec<Dual> = fc.args.iter().map(|&k| p_dual[k]).collect();
        let (val, df) = eval_expr_grad_dual(&fc.expr, &args);
        let inv_s2 = 1.0 / (fc.sigma * fc.sigma);
        nll += 0.5 * (val.v / fc.sigma).powi(2);
        let scale = Dual::new(val.v * inv_s2, val.d * inv_s2);
        let mut quad = 0.0;
        for (&k, &d) in fc.args.iter().zip(&df) {
            let contrib = scale * d;
            grad_dual[k] += contrib;
            quad += v[k] * contrib.d;
        }
        fc_values.push(val.v);
        fc_directional_derivs.push(val.d);
        fc_hessian_quads.push(quad);
    }

    for ex in &model.exotic_constraints {
        let idx = ex.param_idx();
        if is_ignored(idx) {
            continue;
        }
        let (enll, egrad, ehess) = ex.nll_grad_hess_with_gobs(params[idx], model.gobs[idx]);
        if !enll.is_finite() || !egrad.is_finite() || !ehess.is_finite() {
            return zero_decomp(f64::INFINITY);
        }
        nll += enll;
        grad_dual[idx] += Dual::new(egrad, ehess * v[idx]);
    }

    let grad: Vec<f64> = grad_dual.iter().map(|g| g.v).collect();
    let hvp_vec: Vec<f64> = grad_dual.iter().map(|g| g.d).collect();
    if !nll.is_finite() {
        return zero_decomp(f64::INFINITY);
    }

    let bb_dx: Vec<f64> = bb_eval.x_b.iter().map(|xb| xb.d).collect();
    let bb_x: Vec<f64> = bb_eval.x_b.iter().map(|xb| xb.v).collect();

    DirectionalDecomposition {
        nll,
        grad,
        hvp: hvp_vec,
        data_hessian_quad,
        data_fisher_var: bb_eval.data_fisher_var,
        bb_dx,
        bb_x,
        bb_impact: bb_eval.bb_impact,
        bb_gobs_sigma: bb_eval.bb_gobs_sigma,
        bb_active: bb_eval.bb_active,
        bb_pinned_zero: bb_eval.bb_pinned_zero,
        bb_pinned_curvature_remainder,
        fc_values,
        fc_directional_derivs,
        fc_hessian_quads,
    }
}

/// Compute `(nll, grad, H(params) * v)` in a single $O(\text{nnz})$ forward-over-reverse pass.
pub fn nll_grad_hvp(model: &Model, params: &[f64], v: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
    model.eval_dual(params, v)
}

/// Exact matrix-free Hessian-vector product $H(\theta)\mathbf{v}$ in $O(\text{nnz})$ time
/// with zero $N\times N$ matrix allocation.
///
/// Covers all [`Model`] physics: symmetric & asymmetric `lnN` (exact 2nd derivative of Combine's
/// quintic smoothstep), `rateParam`, formula `rateParam`, `YieldScale::Expr`, `Template` vertical
/// morphing (`Density`, `Events`, `Unnormalized`, `shapeN`), `autoMCStats` Barlow–Beeston-lite
/// with the exact Implicit-Function-Theorem Schur complement, `gmN` Poisson, `cell_stats`,
/// symmetric & bifurcated Gaussian `Constraint`, `FormulaConstraint`, and `channel_mask`.
pub fn hvp(model: &Model, params: &[f64], v: &[f64]) -> Vec<f64> {
    model.eval_dual(params, v).2
}

/// Restrict [`hvp`] cleanly to free parameters: indices in `fixed` and `model.constant`
/// are zeroed in both the input direction `v` and the output product.
pub fn hvp_free(model: &Model, params: &[f64], fixed: &[usize], v: &[f64]) -> Vec<f64> {
    let n = model.names.len();
    if params.len() != n || v.len() != n {
        return vec![f64::NAN; n];
    }
    let is_fixed = build_fixed_mask(model, fixed);
    let mut v_masked = v.to_vec();
    for k in 0..n {
        if is_fixed[k] {
            v_masked[k] = 0.0;
        }
    }
    let mut out = hvp(model, params, &v_masked);
    for k in 0..n {
        if is_fixed[k] {
            out[k] = 0.0;
        }
    }
    out
}

// ============================================================================
// Exact Full Hessian & Factored Solver (Wave 5 R&D, §2)
// ============================================================================

/// Exact full analytic Hessian evaluated on the free parameters of a [`Model`] via
/// $N_{\text{free}}$ forward-over-reverse exact HVPs (`Model::eval_dual`), with zero
/// finite-difference step-size tuning or truncation error.
#[derive(Debug, Clone)]
pub struct ExactHessian {
    /// Model parameter indices (`Model::names`) included in `matrix`, excluding `fixed` and `model.constant`.
    pub free_indices: Vec<usize>,
    /// Names of the free parameters in `free_indices` order.
    pub names: Vec<String>,
    /// NLL evaluated at `params`.
    pub nll: f64,
    /// Analytic gradient at `params` restricted to `free_indices`.
    pub grad: Vec<f64>,
    /// Exact symmetrized $N_{\text{free}} \times N_{\text{free}}$ Hessian `(H + H^T) / 2`.
    pub matrix: DMatrix<f64>,
    /// Maximum pre-symmetrization asymmetry `max_{i < j} |H_raw[i, j] - H_raw[j, i]|`
    /// (typically `< 1e-12` times the Hessian scale on smooth regions).
    pub max_asymmetry: f64,
    /// Number of exact forward-over-reverse HVPs executed (`== free_indices.len()`).
    pub hvps: usize,
}

impl ExactHessian {
    /// Dimension $N_{\text{free}}$ of the Hessian matrix.
    #[inline]
    pub fn dim(&self) -> usize {
        self.free_indices.len()
    }

    /// Whether the NLL, gradient, asymmetry diagnostic, and all Hessian entries are finite.
    pub fn is_finite(&self) -> bool {
        self.nll.is_finite()
            && self.max_asymmetry.is_finite()
            && self.grad.iter().all(|v| v.is_finite())
            && self.matrix.iter().all(|v| v.is_finite())
    }

    /// Look up the local row/column position in `matrix` for full model parameter index `param_idx`.
    pub fn position(&self, param_idx: usize) -> Option<usize> {
        self.free_indices.iter().position(|&k| k == param_idx)
    }

    /// Factor this exact Hessian into a [`FactoredHessian`] (equilibrated Cholesky with automatic
    /// modified-Cholesky / eigendecomposition fallback when indefinite or near-singular).
    pub fn factor(&self) -> Result<FactoredHessian, String> {
        if !self.is_finite() {
            return Err("ExactHessian::factor: Hessian contains non-finite entries".into());
        }
        FactoredHessian::new(&self.matrix)
    }
}

/// Symmetrize a raw column-assembled Hessian and compute its maximum entrywise asymmetry.
fn symmetrize_with_asymmetry(raw: &DMatrix<f64>) -> (DMatrix<f64>, f64) {
    let n = raw.nrows();
    let mut sym = DMatrix::zeros(n, n);
    let mut max_asym = 0.0_f64;
    for i in 0..n {
        sym[(i, i)] = raw[(i, i)];
        for j in (i + 1)..n {
            let hij = raw[(i, j)];
            let hji = raw[(j, i)];
            let diff = (hij - hji).abs();
            if !diff.is_finite() {
                max_asym = f64::NAN;
            } else if max_asym.is_finite() && diff > max_asym {
                max_asym = diff;
            }
            let avg = 0.5 * (hij + hji);
            sym[(i, j)] = avg;
            sym[(j, i)] = avg;
        }
    }
    (sym, max_asym)
}

/// Compute the exact $N_{\text{free}} \times N_{\text{free}}$ analytic Hessian of `model` at
/// `params` over all parameters not in `fixed` or `model.constant`, using $N_{\text{free}}$
/// exact forward-over-reverse HVPs (`Model::eval_dual_with_scratch`) with zero finite-difference
/// step noise and per-thread [`DualScratch`] reuse (`PROP-07`).
///
/// Automatically parallelizes across columns with `rayon` when $N_{\text{free}} \ge 8$.
pub fn exact_hessian(model: &Model, params: &[f64], fixed: &[usize]) -> ExactHessian {
    exact_hessian_with_data(
        model,
        params,
        fixed,
        &model.n_obs,
        &model.gobs,
        &model.bb_gobs,
    )
}

/// Compute the exact $N_{\text{free}} \times N_{\text{free}}$ analytic Hessian of `model` at
/// `params` against explicit `(n_obs, gobs, bb_gobs)` data slices (e.g. a [`crate::model::DataOverlay`]
/// or toy dataset), reusing per-thread [`DualScratch`] buffers via `rayon::map_init` (`PROP-07`).
///
/// Automatically parallelizes across columns with `rayon` when $N_{\text{free}} \ge 8$ and is
/// bit-reproducible across arbitrary rayon thread counts.
pub fn exact_hessian_with_data(
    model: &Model,
    params: &[f64],
    fixed: &[usize],
    n_obs: &[f64],
    gobs: &[f64],
    bb_gobs: &[f64],
) -> ExactHessian {
    let n_all = model.names.len();
    let n_bins = model.bins.len();
    let is_fixed = build_fixed_mask(model, fixed);
    let free_indices: Vec<usize> = (0..n_all).filter(|&k| !is_fixed[k]).collect();
    let names: Vec<String> = free_indices
        .iter()
        .map(|&k| model.names[k].clone())
        .collect();
    let nf = free_indices.len();

    if params.len() != n_all
        || n_obs.len() != n_bins
        || gobs.len() != n_all
        || bb_gobs.len() != n_bins
    {
        return ExactHessian {
            free_indices,
            names,
            nll: f64::NAN,
            grad: vec![f64::NAN; nf],
            matrix: DMatrix::from_element(nf, nf, f64::NAN),
            max_asymmetry: f64::NAN,
            hvps: 0,
        };
    }

    if nf == 0 {
        let zero_v = vec![0.0; n_all];
        let (nll, _, _) = model.eval_dual_with_data(params, &zero_v, n_obs, gobs, bb_gobs);
        return ExactHessian {
            free_indices,
            names,
            nll,
            grad: Vec::new(),
            matrix: DMatrix::zeros(0, 0),
            max_asymmetry: 0.0,
            hvps: 0,
        };
    }

    let cols: Vec<(f64, Vec<f64>, Vec<f64>)> = if nf >= 8 {
        (0..nf)
            .into_par_iter()
            .map_init(
                || (model.new_dual_scratch(), vec![0.0; n_all]),
                |(scratch, e), j| {
                    let k_j = free_indices[j];
                    e[k_j] = 1.0;
                    let (val, g_full, hv_full) = model
                        .eval_dual_with_data_and_scratch(params, e, n_obs, gobs, bb_gobs, scratch);
                    e[k_j] = 0.0;
                    let col: Vec<f64> = free_indices.iter().map(|&k| hv_full[k]).collect();
                    let g_sub = if j == 0 {
                        free_indices.iter().map(|&k| g_full[k]).collect()
                    } else {
                        Vec::new()
                    };
                    (val, g_sub, col)
                },
            )
            .collect()
    } else {
        let mut scratch = model.new_dual_scratch();
        let mut e = vec![0.0; n_all];
        (0..nf)
            .map(|j| {
                let k_j = free_indices[j];
                e[k_j] = 1.0;
                let (val, g_full, hv_full) = model.eval_dual_with_data_and_scratch(
                    params,
                    &e,
                    n_obs,
                    gobs,
                    bb_gobs,
                    &mut scratch,
                );
                e[k_j] = 0.0;
                let col: Vec<f64> = free_indices.iter().map(|&k| hv_full[k]).collect();
                let g_sub = if j == 0 {
                    free_indices.iter().map(|&k| g_full[k]).collect()
                } else {
                    Vec::new()
                };
                (val, g_sub, col)
            })
            .collect()
    };

    let nll = cols[0].0;
    let grad = cols[0].1.clone();
    if !nll.is_finite() {
        return ExactHessian {
            free_indices,
            names,
            nll,
            grad,
            matrix: DMatrix::from_element(nf, nf, f64::NAN),
            max_asymmetry: f64::NAN,
            hvps: nf,
        };
    }

    let mut raw = DMatrix::zeros(nf, nf);
    for (j, (_, _, col)) in cols.iter().enumerate() {
        for i in 0..nf {
            raw[(i, j)] = col[i];
        }
    }
    let (matrix, max_asymmetry) = symmetrize_with_asymmetry(&raw);

    ExactHessian {
        free_indices,
        names,
        nll,
        grad,
        matrix,
        max_asymmetry,
        hvps: nf,
    }
}

/// Compute the exact full $N \times N$ analytic Hessian of `model` at `params` across all
/// `model.names.len()` parameters via exact forward-over-reverse HVPs (parallelized with
/// `rayon` when $N \ge 8$, reusing per-thread [`DualScratch`] buffers via `map_init`, `PROP-07`).
pub fn exact_hessian_full(model: &Model, params: &[f64]) -> DMatrix<f64> {
    let n = model.names.len();
    if params.len() != n {
        return DMatrix::from_element(n, n, f64::NAN);
    }
    if n == 0 {
        return DMatrix::zeros(0, 0);
    }
    let cols: Vec<(f64, Vec<f64>)> = if n >= 8 {
        (0..n)
            .into_par_iter()
            .map_init(
                || (model.new_dual_scratch(), vec![0.0; n]),
                |(scratch, e), j| {
                    e[j] = 1.0;
                    let (val, _, hv) = model.eval_dual_with_scratch(params, e, scratch);
                    e[j] = 0.0;
                    (val, hv)
                },
            )
            .collect()
    } else {
        let mut scratch = model.new_dual_scratch();
        let mut e = vec![0.0; n];
        (0..n)
            .map(|j| {
                e[j] = 1.0;
                let (val, _, hv) = model.eval_dual_with_scratch(params, &e, &mut scratch);
                e[j] = 0.0;
                (val, hv)
            })
            .collect()
    };
    if !cols[0].0.is_finite() {
        return DMatrix::from_element(n, n, f64::NAN);
    }
    let mut raw = DMatrix::zeros(n, n);
    for (j, (_, col)) in cols.iter().enumerate() {
        for i in 0..n {
            raw[(i, j)] = col[i];
        }
    }
    symmetrize_with_asymmetry(&raw).0
}

/// Result of a Schur-complement block solve for a partitioned `(poi_pos, nuis_pos)` Hessian.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct SchurComplement {
    /// Schur-complement reduced Hessian on `poi_pos`:
    /// $S_{PP} = H_{PP} - H_{PN} H_{NN}^{-1} H_{NP}$.
    pub schur: DMatrix<f64>,
    /// Exact implicit profile tangent $d\theta_N / d\theta_P = -H_{NN}^{-1} H_{NP}$
    /// (shape `nuis_pos.len() x poi_pos.len()`).
    pub tangent: DMatrix<f64>,
    /// Block solve $H_{NN}^{-1} H_{NP} = -\text{tangent}$ (shape `nuis_pos.len() x poi_pos.len()`).
    pub h_nn_inv_h_np: DMatrix<f64>,
}

#[derive(Debug, Clone)]
enum HessianFactorKind {
    Empty,
    Cholesky {
        diag_scale: Vec<f64>,
        chol: Cholesky<f64, Dyn>,
    },
    ModifiedEigen {
        eigenvectors: DMatrix<f64>,
        mod_eigenvalues: Vec<f64>,
    },
}

/// Factored symmetric Hessian supporting fast $O(N^2)$ linear solves $H^{-1} b$, covariance
/// extraction $H^{-1}$, and exact Schur-complement block solves $H_{\theta\theta}^{-1} H_{\theta r}$.
///
/// Uses diagonally equilibrated Cholesky when strictly positive definite, automatically falling
/// back to a modified-Cholesky spectral factorization ($V \operatorname{diag}(\max(\lambda_i, \tau)) V^\top$)
/// whenever the Hessian is indefinite or near-singular.
#[derive(Debug, Clone)]
pub struct FactoredHessian {
    hessian: DMatrix<f64>,
    factor: HessianFactorKind,
    /// Smallest eigenvalue of the input Hessian (may be `<= 0` when indefinite/singular).
    pub min_eigenvalue: f64,
    /// Largest eigenvalue of the input Hessian.
    pub max_eigenvalue: f64,
    /// Whether the input Hessian passed strict positive-definiteness checks without modification.
    pub is_positive_definite: bool,
    /// Estimated 2-norm condition number $\max|\lambda_i| / \min|\lambda_i|$ (`INFINITY` if singular).
    pub condition_estimate: f64,
    /// Spectral floor $\tau > 0$ applied in the modified-Cholesky fallback (`0.0` when exact Cholesky succeeded).
    pub regularization_floor: f64,
}

fn try_equilibrated_cholesky(sym: &DMatrix<f64>) -> Option<(Vec<f64>, Cholesky<f64, Dyn>)> {
    let n = sym.nrows();
    let mut d = Vec::with_capacity(n);
    for i in 0..n {
        let dii = sym[(i, i)];
        if !dii.is_finite() || dii <= 0.0 {
            return None;
        }
        d.push(1.0 / dii.sqrt());
    }
    let mut eq = DMatrix::zeros(n, n);
    for i in 0..n {
        eq[(i, i)] = 1.0;
        for j in (i + 1)..n {
            let v = sym[(i, j)] * d[i] * d[j];
            if !v.is_finite() {
                return None;
            }
            eq[(i, j)] = v;
            eq[(j, i)] = v;
        }
    }
    let chol = eq.cholesky()?;
    let l = chol.l();
    for i in 0..n {
        let piv = l[(i, i)];
        if !piv.is_finite() || piv <= 1e-11 {
            return None;
        }
    }
    Some((d, chol))
}

/// Estimate `(min_eig, max_eig)` of an SPD matrix in $O(N^2)$ via power & Cholesky inverse-power
/// iteration (used when $N > 128$ or diagonal spread $\ge 10^{10}$).
fn estimate_spd_extremal_eigs(
    sym: &DMatrix<f64>,
    diag_scale: &[f64],
    chol: &Cholesky<f64, Dyn>,
) -> (f64, f64) {
    let n = sym.nrows();
    let solve_chol = |rhs: &DVector<f64>| -> DVector<f64> {
        let scaled = DVector::from_fn(n, |i, _| diag_scale[i] * rhs[i]);
        let y = chol.solve(&scaled);
        DVector::from_fn(n, |i, _| diag_scale[i] * y[i])
    };

    // Deterministic non-trivial seed vector emphasizing smallest/largest diagonals
    let mut u_max = DVector::from_fn(n, |i, _| {
        let dii = sym[(i, i)];
        if dii > 0.0 {
            dii.sqrt()
        } else {
            1.0
        }
    });
    let u_max_norm = u_max.norm();
    if u_max_norm > 0.0 {
        u_max /= u_max_norm;
    }
    let mut max_eig = sym[(0, 0)];
    for _ in 0..24 {
        let w = sym * &u_max;
        let rq = u_max.dot(&w);
        if rq.is_finite() && rq > 0.0 {
            max_eig = rq;
        }
        let wn = w.norm();
        if !wn.is_finite() || wn <= 1e-300 {
            break;
        }
        u_max = w / wn;
    }

    let mut u_min = DVector::from_fn(n, |i, _| diag_scale[i]);
    let u_min_norm = u_min.norm();
    if u_min_norm > 0.0 {
        u_min /= u_min_norm;
    }
    let mut min_eig = max_eig;
    for _ in 0..24 {
        let w = solve_chol(&u_min);
        let wn = w.norm();
        if !wn.is_finite() || wn <= 1e-300 {
            break;
        }
        u_min = w / wn;
        let hu = sym * &u_min;
        let rq = u_min.dot(&hu);
        if rq.is_finite() && rq > 0.0 {
            min_eig = rq;
        }
    }
    (min_eig.min(max_eig), max_eig.max(min_eig))
}

impl FactoredHessian {
    /// Factor a symmetric matrix `h` via equilibrated Cholesky, falling back automatically to
    /// modified-Cholesky spectral regularization when `h` is indefinite or near-singular.
    pub fn new(h: &DMatrix<f64>) -> Result<Self, String> {
        if h.nrows() != h.ncols() {
            return Err(format!(
                "FactoredHessian::new: matrix must be square, got {}x{}",
                h.nrows(),
                h.ncols()
            ));
        }
        if !h.iter().all(|v| v.is_finite()) {
            return Err("FactoredHessian::new: matrix contains non-finite entries".into());
        }
        let n = h.nrows();
        if n == 0 {
            return Ok(Self {
                hessian: DMatrix::zeros(0, 0),
                factor: HessianFactorKind::Empty,
                min_eigenvalue: f64::INFINITY,
                max_eigenvalue: 0.0,
                is_positive_definite: true,
                condition_estimate: 1.0,
                regularization_floor: 0.0,
            });
        }
        let sym = symmetrize_with_asymmetry(h).0;

        // Fast exact SPD path via diagonally equilibrated Cholesky
        if let Some((diag_scale, chol)) = try_equilibrated_cholesky(&sym) {
            let mut min_diag = f64::INFINITY;
            let mut max_diag = 0.0_f64;
            for i in 0..n {
                let d = sym[(i, i)];
                if d < min_diag {
                    min_diag = d;
                }
                if d > max_diag {
                    max_diag = d;
                }
            }
            let extreme_spread = min_diag > 0.0 && (max_diag / min_diag) >= 1e10;
            let (min_eig, max_eig) = if n <= 128 && !extreme_spread {
                let eig = sym.clone().symmetric_eigen();
                let mut mn = f64::INFINITY;
                let mut mx = f64::NEG_INFINITY;
                for &lam in eig.eigenvalues.iter() {
                    if lam < mn {
                        mn = lam;
                    }
                    if lam > mx {
                        mx = lam;
                    }
                }
                (mn, mx)
            } else {
                estimate_spd_extremal_eigs(&sym, &diag_scale, &chol)
            };

            if min_eig.is_finite() && max_eig.is_finite() && min_eig > 0.0 {
                let cond = if min_eig > 0.0 {
                    max_eig / min_eig
                } else {
                    f64::INFINITY
                };
                return Ok(Self {
                    hessian: sym,
                    factor: HessianFactorKind::Cholesky { diag_scale, chol },
                    min_eigenvalue: min_eig,
                    max_eigenvalue: max_eig,
                    is_positive_definite: true,
                    condition_estimate: cond,
                    regularization_floor: 0.0,
                });
            }
        }

        // Indefinite or near-singular fallback: symmetric eigendecomposition with spectral floor
        let eigen = sym.clone().symmetric_eigen();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
        let raw_eigs: Vec<f64> = order.iter().map(|&i| eigen.eigenvalues[i]).collect();
        let eigenvectors = DMatrix::from_fn(n, n, |r, c| eigen.eigenvectors[(r, order[c])]);

        let min_eigenvalue = raw_eigs[0];
        let max_eigenvalue = raw_eigs[n - 1];
        let max_abs = raw_eigs.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let min_abs = raw_eigs
            .iter()
            .map(|v| v.abs())
            .fold(f64::INFINITY, f64::min);
        let condition_estimate = if min_abs <= 1e-15 * max_abs.max(1.0) {
            f64::INFINITY
        } else {
            max_abs / min_abs
        };
        let tau = (1e-8 * max_abs).max(1e-12);
        let mod_eigenvalues: Vec<f64> = raw_eigs
            .iter()
            .map(|&lam| if lam > tau { lam } else { tau })
            .collect();

        Ok(Self {
            hessian: sym,
            factor: HessianFactorKind::ModifiedEigen {
                eigenvectors,
                mod_eigenvalues,
            },
            min_eigenvalue,
            max_eigenvalue,
            is_positive_definite: false,
            condition_estimate,
            regularization_floor: tau,
        })
    }

    /// Matrix dimension $N$.
    #[inline]
    pub fn dim(&self) -> usize {
        self.hessian.nrows()
    }

    /// Underlying symmetrized Hessian matrix.
    #[inline]
    pub fn hessian(&self) -> &DMatrix<f64> {
        &self.hessian
    }

    /// Fast $O(N^2)$ linear solve $H^{-1} b$ (or modified-Cholesky $H_{\text{mod}}^{-1} b$ when
    /// indefinite/near-singular) for a [`DVector`].
    pub fn solve_vec(&self, rhs: &DVector<f64>) -> Result<DVector<f64>, String> {
        let n = self.dim();
        if rhs.len() != n {
            return Err(format!(
                "FactoredHessian::solve_vec: rhs length {} does not match dimension {n}",
                rhs.len()
            ));
        }
        if !rhs.iter().all(|v| v.is_finite()) {
            return Err("FactoredHessian::solve_vec: rhs contains non-finite entries".into());
        }
        match &self.factor {
            HessianFactorKind::Empty => Ok(DVector::zeros(0)),
            HessianFactorKind::Cholesky { diag_scale, chol } => {
                let scaled = DVector::from_fn(n, |i, _| diag_scale[i] * rhs[i]);
                let sol_eq = chol.solve(&scaled);
                let out = DVector::from_fn(n, |i, _| diag_scale[i] * sol_eq[i]);
                if !out.iter().all(|v| v.is_finite()) {
                    return Err("FactoredHessian::solve_vec: non-finite Cholesky solve".into());
                }
                Ok(out)
            }
            HessianFactorKind::ModifiedEigen {
                eigenvectors,
                mod_eigenvalues,
            } => {
                let proj = eigenvectors.transpose() * rhs;
                let scaled = DVector::from_fn(n, |i, _| proj[i] / mod_eigenvalues[i]);
                let out = eigenvectors * scaled;
                if !out.iter().all(|v| v.is_finite()) {
                    return Err("FactoredHessian::solve_vec: non-finite spectral solve".into());
                }
                Ok(out)
            }
        }
    }

    /// Fast $O(N^2)$ linear solve $H^{-1} b$ (or $H_{\text{mod}}^{-1} b$) for a slice `rhs`.
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>, String> {
        let v = DVector::from_column_slice(rhs);
        let sol = self.solve_vec(&v)?;
        Ok(sol.as_slice().to_vec())
    }

    /// Multi-RHS solve $H^{-1} B$ ($O(K N^2)$ for $K$ columns).
    pub fn solve_mat(&self, rhs: &DMatrix<f64>) -> Result<DMatrix<f64>, String> {
        let n = self.dim();
        if rhs.nrows() != n {
            return Err(format!(
                "FactoredHessian::solve_mat: rhs rows {} do not match dimension {n}",
                rhs.nrows()
            ));
        }
        let k = rhs.ncols();
        let mut out = DMatrix::zeros(n, k);
        for c in 0..k {
            let col = rhs.column(c).into_owned();
            let sol = self.solve_vec(&col)?;
            out.set_column(c, &sol);
        }
        Ok(out)
    }

    /// Extract the full inverse Hessian $H^{-1}$ (exact when strictly positive definite, or
    /// regularized positive-definite $H_{\text{mod}}^{-1}$ when indefinite/near-singular).
    pub fn covariance(&self) -> DMatrix<f64> {
        let n = self.dim();
        match &self.factor {
            HessianFactorKind::Empty => DMatrix::zeros(0, 0),
            HessianFactorKind::Cholesky { diag_scale, chol } => {
                let inv_eq = chol.inverse();
                let mut cov = DMatrix::zeros(n, n);
                for i in 0..n {
                    for j in 0..n {
                        cov[(i, j)] = diag_scale[i] * inv_eq[(i, j)] * diag_scale[j];
                    }
                }
                symmetrize_with_asymmetry(&cov).0
            }
            HessianFactorKind::ModifiedEigen {
                eigenvectors,
                mod_eigenvalues,
            } => {
                let mut scaled = eigenvectors.clone();
                for c in 0..n {
                    let inv_lam = 1.0 / mod_eigenvalues[c];
                    for r in 0..n {
                        scaled[(r, c)] *= inv_lam;
                    }
                }
                let cov = &scaled * eigenvectors.transpose();
                symmetrize_with_asymmetry(&cov).0
            }
        }
    }

    /// Return `Some(H^{-1})` only when `self.is_positive_definite` is `true`, otherwise `None`.
    pub fn inverse_if_spd(&self) -> Option<DMatrix<f64>> {
        if self.is_positive_definite {
            Some(self.covariance())
        } else {
            None
        }
    }

    /// Exact Schur-complement block solve for a partitioned `(poi_pos, nuis_pos)` block of this
    /// Hessian (indices into `0..self.dim()`):
    /// - `h_nn_inv_h_np` $= H_{NN}^{-1} H_{NP}$
    /// - `tangent` $= -H_{NN}^{-1} H_{NP} = d\theta_N / d\theta_P$
    /// - `schur` $= H_{PP} - H_{PN} H_{NN}^{-1} H_{NP}$
    ///
    /// When `poi_pos` and `nuis_pos` form a full disjoint partition of `0..dim()` and `self` is
    /// strictly positive definite, reuses the existing Cholesky factorization in $O(K N^2)$ via
    /// the exact block-inverse identity $-H_{NN}^{-1} H_{NP} = C_{NP} C_{PP}^{-1}$, $S_{PP} = C_{PP}^{-1}$.
    /// Otherwise extracts and factors the $H_{NN}$ sub-block directly.
    pub fn schur_complement(
        &self,
        poi_pos: &[usize],
        nuis_pos: &[usize],
    ) -> Result<SchurComplement, String> {
        let n = self.dim();
        let kp = poi_pos.len();
        let kn = nuis_pos.len();
        let mut seen = vec![0u8; n];
        for &p in poi_pos {
            if p >= n {
                return Err(format!(
                    "FactoredHessian::schur_complement: poi index {p} out of range {n}"
                ));
            }
            if seen[p] != 0 {
                return Err(format!(
                    "FactoredHessian::schur_complement: duplicate or overlapping index {p}"
                ));
            }
            seen[p] = 1;
        }
        for &q in nuis_pos {
            if q >= n {
                return Err(format!(
                    "FactoredHessian::schur_complement: nuisance index {q} out of range {n}"
                ));
            }
            if seen[q] != 0 {
                return Err(format!(
                    "FactoredHessian::schur_complement: duplicate or overlapping index {q}"
                ));
            }
            seen[q] = 2;
        }

        if kp == 0 {
            return Ok(SchurComplement {
                schur: DMatrix::zeros(0, 0),
                tangent: DMatrix::zeros(kn, 0),
                h_nn_inv_h_np: DMatrix::zeros(kn, 0),
            });
        }
        if kn == 0 {
            let h_pp = DMatrix::from_fn(kp, kp, |r, c| self.hessian[(poi_pos[r], poi_pos[c])]);
            return Ok(SchurComplement {
                schur: symmetrize_with_asymmetry(&h_pp).0,
                tangent: DMatrix::zeros(0, kp),
                h_nn_inv_h_np: DMatrix::zeros(0, kp),
            });
        }

        // Fast O(K N^2) full-partition path using the already-factored full SPD Hessian
        if kp + kn == n && self.is_positive_definite {
            let mut c_pp = DMatrix::zeros(kp, kp);
            let mut c_np = DMatrix::zeros(kn, kp);
            let mut ok = true;
            for (col_idx, &p) in poi_pos.iter().enumerate() {
                let mut e = DVector::zeros(n);
                e[p] = 1.0;
                if let Ok(col) = self.solve_vec(&e) {
                    for (r, &pr) in poi_pos.iter().enumerate() {
                        c_pp[(r, col_idx)] = col[pr];
                    }
                    for (r, &nr) in nuis_pos.iter().enumerate() {
                        c_np[(r, col_idx)] = col[nr];
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                let c_pp_sym = symmetrize_with_asymmetry(&c_pp).0;
                if let Ok(c_pp_fact) = FactoredHessian::new(&c_pp_sym) {
                    if c_pp_fact.is_positive_definite {
                        let schur = c_pp_fact.covariance();
                        let tangent = &c_np * &schur;
                        if schur.iter().all(|v| v.is_finite())
                            && tangent.iter().all(|v| v.is_finite())
                        {
                            let h_nn_inv_h_np = -&tangent;
                            return Ok(SchurComplement {
                                schur,
                                tangent,
                                h_nn_inv_h_np,
                            });
                        }
                    }
                }
            }
        }

        // General sub-block path (handles active-bound subsets & indefinite full Hessians)
        let h_nn = DMatrix::from_fn(kn, kn, |r, c| self.hessian[(nuis_pos[r], nuis_pos[c])]);
        let h_np = DMatrix::from_fn(kn, kp, |r, c| self.hessian[(nuis_pos[r], poi_pos[c])]);
        let h_pp = DMatrix::from_fn(kp, kp, |r, c| self.hessian[(poi_pos[r], poi_pos[c])]);
        let h_nn_fact = FactoredHessian::new(&h_nn)?;
        let h_nn_inv_h_np = h_nn_fact.solve_mat(&h_np)?;
        let tangent = -&h_nn_inv_h_np;
        let schur_raw = &h_pp - h_np.transpose() * &h_nn_inv_h_np;
        let schur = symmetrize_with_asymmetry(&schur_raw).0;
        Ok(SchurComplement {
            schur,
            tangent,
            h_nn_inv_h_np,
        })
    }

    /// Convenience wrapper returning the exact implicit profile tangent
    /// $d\theta_N / d\theta_P = -H_{NN}^{-1} H_{NP}$ (shape `nuis_pos.len() x poi_pos.len()`).
    pub fn solve_schur_tangent(
        &self,
        poi_pos: &[usize],
        nuis_pos: &[usize],
    ) -> Result<DMatrix<f64>, String> {
        Ok(self.schur_complement(poi_pos, nuis_pos)?.tangent)
    }
}

/// Gauss–Newton + Barlow–Beeston-lite Schur + prior curvature diagonal preconditioner computed in
/// $O(\text{nnz})$ time with zero $N\times N$ allocation.
///
/// This is a guaranteed non-negative SPD Jacobi preconditioner for [`hinv_solve`] and
/// [`fit_krylov`], **not** the exact Hessian diagonal `diag(H)`: it omits second-order
/// data-residual curvature $\frac{\partial^2 \mu_b}{\partial \theta_k^2}(1 - n_b/\mu_b)$ and
/// pinned-BB curvature $(x_{\text{pin},b} - g_b)\frac{\partial^2 x_{\text{pin},b}}{\partial \theta_k^2}$.
/// It matches `diag(H)` identically on exact Asimov data (where all residuals vanish), and may
/// differ from exact `diag(H)` on observed data with strong residuals or zero-count/pinned bins.
pub fn hessian_diag(model: &Model, params: &[f64]) -> Vec<f64> {
    let n_params = model.names.len();
    let n_cells = model.cells.len();
    let n_bins = model.bins.len();
    if params.len() != n_params {
        return vec![f64::NAN; n_params];
    }

    // 1. Shared sparse analytic yield Jacobian & per-bin BB-lite sensitivities (ARCH-02)
    let jac = model.sparse_yield_jacobian(params);
    let bb_sens: Vec<BbBinSens> = (0..n_bins)
        .map(|j| model.bb_bin_sensitivity(j, jac.nu_b[j], jac.t_b[j], false))
        .collect();

    let mut param_cell_derivs: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); n_params];
    for i in 0..n_cells {
        for &(k, dn) in &jac.cell_dnuc[i] {
            param_cell_derivs[k].push((i, dn, 0.0));
        }
        for &(k, ds) in &jac.cell_dshape[i] {
            param_cell_derivs[k].push((i, 0.0, ds));
        }
    }

    // 2. Accumulate Gauss-Newton + BB-Schur diagonal in O(nnz) using sparse touched-bin scratch
    let mut diag = vec![0.0; n_params];
    let mut dv_bin = vec![0.0; n_bins];
    let mut dt_bin = vec![0.0; n_bins];
    let mut touched_flag = vec![false; n_bins];
    let mut touched = Vec::new();

    for (k, entries) in param_cell_derivs.iter().enumerate() {
        for &(i, d_nuc, d_shape) in entries {
            let b = model.cell_bin[i];
            if model.channel_mask[b] {
                continue;
            }
            if !touched_flag[b] {
                touched_flag[b] = true;
                touched.push(b);
            }
            dv_bin[b] += d_nuc * jac.shape[i] + jac.nu_c[i] * d_shape;
            if model.bb[b] && jac.t_b[b] > 0.0 && model.rel_err[i] != 0.0 && d_nuc != 0.0 {
                dt_bin[b] +=
                    (model.rel_err[i] * model.rel_err[i] * jac.nu_c[i] / jac.t_b[b]) * d_nuc;
            }
        }
        let mut d_k = 0.0;
        for &b in &touched {
            let dv = dv_bin[b];
            let dt = dt_bin[b];
            let bs = bb_sens[b];
            let tb = jac.t_b[b];
            let vb = jac.nu_b[b];
            match model.mc_stat_model {
                McStatModel::GaussianBbLite => {
                    let mu_b = vb + tb * bs.x;
                    if bs.pinned_zero && tb > 0.0 {
                        let dx = bs.dx_dv * dv + bs.dx_dt * dt;
                        d_k += dx * dx;
                    } else if model.n_obs[b] > 0.0 && mu_b > 0.0 {
                        let w = model.n_obs[b] / (mu_b * mu_b);
                        if bs.active {
                            let dx = bs.dx_dv * dv + bs.dx_dt * dt;
                            let dmu = dv + bs.x * dt + tb * dx;
                            d_k += w * dmu * dmu + dx * dx;
                        } else {
                            let dmu = dv + bs.x * dt;
                            d_k += w * dmu * dmu;
                        }
                    }
                }
                McStatModel::GammaBbLite => {
                    if model.bb[b] && tb > 0.0 && vb > 0.0 {
                        let s = vb / tb;
                        let m = s * s;
                        let g_obs = model.bb_gobs[b];
                        let beta_g = 1.0 + g_obs / s;
                        let beta = 1.0 + bs.x / s;
                        if beta > 0.0 {
                            let ds = (dv - s * dt) / tb;
                            let dx = bs.dx_dv * dv + bs.dx_dt * dt;
                            let dbeta = dx / s - (bs.x / m) * ds;
                            let mu = vb * beta;
                            let dmu = beta * dv + vb * dbeta;
                            if model.n_obs[b] > 0.0 && mu > 0.0 {
                                d_k += (model.n_obs[b] / (mu * mu)) * dmu * dmu;
                            }
                            if beta_g > 0.0 {
                                let dbeta_g = -g_obs * ds / m;
                                let d_log_ratio = dbeta / beta - dbeta_g / beta_g;
                                d_k += (m * beta_g) * d_log_ratio * d_log_ratio;
                            }
                        }
                    } else if model.n_obs[b] > 0.0 && vb > 0.0 {
                        d_k += (model.n_obs[b] / (vb * vb)) * dv * dv;
                    }
                }
            }
            dv_bin[b] = 0.0;
            dt_bin[b] = 0.0;
            touched_flag[b] = false;
        }
        touched.clear();
        diag[k] += d_k;
    }

    // 3. Auxiliary constraint diagonals
    let ignored_mask: Vec<bool> = if model.ignored_constraints.is_empty() {
        Vec::new()
    } else {
        let mut m = vec![false; n_params];
        for &k in &model.ignored_constraints {
            if k < n_params {
                m[k] = true;
            }
        }
        m
    };
    let is_ignored = |k: usize| !ignored_mask.is_empty() && ignored_mask[k];

    for c in &model.constraints {
        if is_ignored(c.index) {
            continue;
        }
        let s = if params[c.index] >= model.gobs[c.index] {
            c.sigma_up
        } else {
            c.sigma_down
        };
        diag[c.index] += 1.0 / (s * s);
    }
    for &k in &model.poisson {
        if is_ignored(k) {
            continue;
        }
        if params[k] > 0.0 {
            diag[k] += model.gobs[k] / (params[k] * params[k]);
        }
    }
    for fc in &model.formula_constraints {
        let args: Vec<f64> = fc.args.iter().map(|&k| params[k]).collect();
        let (_, df) = fc.expr.eval_grad(&args);
        let inv_s2 = 1.0 / (fc.sigma * fc.sigma);
        for (&k, &d) in fc.args.iter().zip(&df) {
            diag[k] += d * d * inv_s2;
        }
    }

    diag
}

// ============================================================================
// Preconditioned Conjugate Gradient (`hinv_solve`, `poi_covariance_matrix_free`)
// ============================================================================

/// Outcome of a matrix-free Jacobi-preconditioned Conjugate Gradient solve $H_{\text{free}} u = \text{rhs}$.
#[derive(Debug, Clone)]
pub struct PcgResult {
    /// Solution vector `u` in full `Model::names` coordinates (fixed/constant entries are `0.0`).
    pub solution: Vec<f64>,
    /// True Euclidean residual norm `||H_free * u - rhs_free||_2`.
    pub residual_norm: f64,
    /// Scale-invariant preconditioned relative residual norm
    /// `||r||_{M^-1} / ||rhs_free||_{M^-1} = sqrt(r^T M^-1 r) / sqrt(b^T M^-1 b)`.
    pub relative_residual: f64,
    /// Number of PCG iterations (HVP evaluations during iteration).
    pub iterations: usize,
    /// Whether `relative_residual <= tol` without encountering non-positive curvature.
    pub converged: bool,
    /// Whether PCG detected a non-positive curvature direction (`p^T H p <= 0`).
    pub negative_curvature: bool,
}

fn build_fixed_mask(model: &Model, fixed: &[usize]) -> Vec<bool> {
    let n = model.names.len();
    let mut mask = vec![false; n];
    for &k in &model.constant {
        if k < n {
            mask[k] = true;
        }
    }
    for &k in fixed {
        if k < n {
            mask[k] = true;
        }
    }
    mask
}

/// Solve $H_{\text{free}}(\theta) \mathbf{u} = \mathbf{rhs}_{\text{free}}$ matrix-free using
/// Jacobi-preconditioned Conjugate Gradient with [`hessian_diag`] preconditioning.
///
/// `params` and `rhs` have length `model.names.len()`. Indices in `fixed` and `model.constant`
/// are held out of the linear system (`solution[k] == 0.0`).
pub fn hinv_solve(
    model: &Model,
    params: &[f64],
    fixed: &[usize],
    rhs: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<PcgResult, String> {
    let n = model.names.len();
    if params.len() != n {
        return Err(format!(
            "hinv_solve: params length {} does not match model parameter count {n}",
            params.len()
        ));
    }
    if rhs.len() != n {
        return Err(format!(
            "hinv_solve: rhs length {} does not match model parameter count {n}",
            rhs.len()
        ));
    }
    if !(tol > 0.0 && tol.is_finite()) {
        return Err(format!("hinv_solve: tol must be finite and > 0, got {tol}"));
    }

    let is_fixed = build_fixed_mask(model, fixed);
    let free: Vec<usize> = (0..n).filter(|&k| !is_fixed[k]).collect();
    if free.is_empty() {
        return Ok(PcgResult {
            solution: vec![0.0; n],
            residual_norm: 0.0,
            relative_residual: 0.0,
            iterations: 0,
            converged: true,
            negative_curvature: false,
        });
    }

    let b_norm = free.iter().map(|&k| rhs[k] * rhs[k]).sum::<f64>().sqrt();
    if b_norm == 0.0 {
        return Ok(PcgResult {
            solution: vec![0.0; n],
            residual_norm: 0.0,
            relative_residual: 0.0,
            iterations: 0,
            converged: true,
            negative_curvature: false,
        });
    }

    let diag = hessian_diag(model, params);
    let m_diag: Vec<f64> = free
        .iter()
        .map(|&k| {
            let d = diag[k];
            if d.is_finite() && d > 1e-30 {
                d
            } else {
                1.0
            }
        })
        .collect();
    let inv_m: Vec<f64> = m_diag.iter().map(|&d| 1.0 / d).collect();

    let mut x = vec![0.0; n];
    let mut r: Vec<f64> = free.iter().map(|&k| rhs[k]).collect();
    let mut z: Vec<f64> = r.iter().zip(&inv_m).map(|(&ri, &mi)| ri * mi).collect();
    let mut p = z.clone();
    let mut rz: f64 = r.iter().zip(&z).map(|(&a, &b)| a * b).sum();
    let b_m_norm = rz.max(0.0).sqrt();
    if !b_m_norm.is_finite() || b_m_norm == 0.0 {
        return Ok(PcgResult {
            solution: vec![0.0; n],
            residual_norm: 0.0,
            relative_residual: 0.0,
            iterations: 0,
            converged: true,
            negative_curvature: false,
        });
    }
    let mut p_full = vec![0.0; n];
    let mut dual_scratch = model.new_dual_scratch();

    // EXT-27: test convergence in the scale-invariant preconditioned norm
    // sqrt(r^T M^-1 r) <= tol * sqrt(b^T M^-1 b) instead of raw unscaled ||r||_2, so correlated
    // parameters differing by >= 1e9 in physical units never stop prematurely after 1 iteration.
    let target_m = tol * b_m_norm;
    let mut iterations = 0;
    let mut negative_curvature = false;
    let mut converged = false;

    for _ in 0..max_iter {
        for (&idx, &pi) in free.iter().zip(&p) {
            p_full[idx] = pi;
        }
        let ap_full = model
            .eval_dual_with_scratch(params, &p_full, &mut dual_scratch)
            .2;
        iterations += 1;

        let mut pap = 0.0;
        let mut p_m_p = 0.0;
        for (j, &idx) in free.iter().enumerate() {
            let pi = p[j];
            pap += pi * ap_full[idx];
            p_m_p += m_diag[j] * pi * pi;
        }
        if !pap.is_finite() || pap <= 1e-14 * p_m_p.max(f64::MIN_POSITIVE) {
            negative_curvature = true;
            break;
        }
        let alpha = rz / pap;
        let mut rz_new = 0.0;
        for (j, &idx) in free.iter().enumerate() {
            x[idx] += alpha * p[j];
            r[j] -= alpha * ap_full[idx];
            z[j] = r[j] * inv_m[j];
            rz_new += r[j] * z[j];
        }
        if !rz_new.is_finite() {
            break;
        }
        if rz_new.max(0.0).sqrt() <= target_m {
            // Certify true preconditioned residual to prevent recurrence drift on ill-conditioned systems
            let ax_full = model
                .eval_dual_with_scratch(params, &x, &mut dual_scratch)
                .2;
            let mut true_rz = 0.0;
            for (j, &idx) in free.iter().enumerate() {
                r[j] = rhs[idx] - ax_full[idx];
                z[j] = r[j] * inv_m[j];
                true_rz += r[j] * z[j];
            }
            if true_rz.is_finite() && true_rz.max(0.0).sqrt() <= target_m * 2.0 {
                converged = true;
                break;
            }
            if !true_rz.is_finite() || true_rz <= 0.0 {
                break;
            }
            // Restart direction from true residual if recurrence drifted
            p.copy_from_slice(&z);
            rz = true_rz;
            continue;
        }
        if rz_new <= 0.0 {
            break;
        }
        let beta = rz_new / rz;
        for j in 0..free.len() {
            p[j] = z[j] + beta * p[j];
        }
        rz = rz_new;
    }

    let final_ax = model
        .eval_dual_with_scratch(params, &x, &mut dual_scratch)
        .2;
    let mut residual_norm2 = 0.0;
    let mut precond_res2 = 0.0;
    for (j, &idx) in free.iter().enumerate() {
        let rj = rhs[idx] - final_ax[idx];
        residual_norm2 += rj * rj;
        precond_res2 += rj * rj * inv_m[j];
    }
    let residual_norm = residual_norm2.sqrt();
    let relative_residual = precond_res2.max(0.0).sqrt() / b_m_norm;
    if !negative_curvature && relative_residual.is_finite() && relative_residual <= tol * 2.0 {
        converged = true;
    }

    Ok(PcgResult {
        solution: x,
        residual_norm,
        relative_residual,
        iterations,
        converged,
        negative_curvature,
    })
}

/// Compute the exact $K \times K$ POI covariance submatrix $(H_{\text{free}}^{-1})_{\text{POI},\text{POI}}$
/// via **only $K$ matrix-free PCG solves** (e.g. $K = 1$ solve even for $N = 2{,}000$ nuisances).
pub fn poi_covariance_matrix_free(
    model: &Model,
    params: &[f64],
    fixed: &[usize],
    poi_indices: &[usize],
    tol: f64,
) -> Result<DMatrix<f64>, String> {
    let n = model.names.len();
    if params.len() != n {
        return Err(format!(
            "poi_covariance_matrix_free: params length {} does not match model parameter count {n}",
            params.len()
        ));
    }
    for &p in poi_indices {
        if p >= n {
            return Err(format!(
                "poi_covariance_matrix_free: POI index {p} out of range (model has {n} parameters)"
            ));
        }
    }
    let k = poi_indices.len();
    if k == 0 {
        return Ok(DMatrix::zeros(0, 0));
    }
    let is_fixed = build_fixed_mask(model, fixed);
    let n_free = is_fixed.iter().filter(|&&f| !f).count();
    let max_iter = (2 * n_free).clamp(100, 4000);

    let cols: Vec<Result<Vec<f64>, String>> = poi_indices
        .par_iter()
        .map(|&p| {
            if is_fixed[p] {
                return Ok(vec![0.0; n]);
            }
            let mut rhs = vec![0.0; n];
            rhs[p] = 1.0;
            let res = hinv_solve(model, params, fixed, &rhs, tol, max_iter)?;
            if res.negative_curvature {
                return Err(format!(
                    "poi_covariance_matrix_free: Hessian is not positive definite along POI '{}'",
                    model.names[p]
                ));
            }
            if !res.converged {
                return Err(format!(
                    "poi_covariance_matrix_free: PCG did not converge for POI '{}' (iters={}, rel_res={:.3e})",
                    model.names[p], res.iterations, res.relative_residual
                ));
            }
            Ok(res.solution)
        })
        .collect();

    let mut cov = DMatrix::zeros(k, k);
    for (a, col_res) in cols.into_iter().enumerate() {
        let col = col_res?;
        for (b, &pb) in poi_indices.iter().enumerate() {
            cov[(a, b)] = col[pb];
        }
    }
    Ok((&cov + cov.transpose()) * 0.5)
}

// ============================================================================
// Matrix-Free Preconditioned Projected Trust-Region Newton-CG (Steihaug–Toint / TRON)
// ============================================================================

/// Options controlling [`fit_krylov`].
#[derive(Debug, Clone)]
pub struct KrylovOptions {
    /// Stopping EDM tolerance (`EDM = 0.5 * g^T H^-1 g < tolerance`). Default: `1e-6`.
    pub tolerance: f64,
    /// Maximum outer Trust-Region Newton-CG iterations. Default: `100`.
    pub max_outer_iter: usize,
    /// Maximum inner Steihaug–Toint CG iterations per outer trust-region step. Default: `200`.
    pub cg_max_iter: usize,
    /// Eisenstat–Walker inexact CG forcing cap (`eta = min(cg_tol_factor, sqrt(||g||))`). Default: `0.1`.
    pub cg_tol_factor: f64,
    /// Initial trust-region radius in the preconditioned $M$-norm `||p||_M <= Delta`. Default: `10.0`.
    pub initial_trust_radius: f64,
    /// Compute exact matrix-free POI errors at the minimum via [`poi_covariance_matrix_free`]. Default: `true`.
    pub compute_poi_errors: bool,
    /// Run a short L-BFGS-B warmup pass before Trust-Region Newton-CG polishing. Default: `true`.
    pub use_lbfgs_warmup: bool,
}

impl Default for KrylovOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-6,
            max_outer_iter: 100,
            cg_max_iter: 200,
            cg_tol_factor: 0.1,
            initial_trust_radius: 10.0,
            compute_poi_errors: true,
            use_lbfgs_warmup: true,
        }
    }
}

/// Result of a matrix-free [`fit_krylov`] optimization.
#[derive(Debug, Clone)]
pub struct KrylovFitResult {
    /// Names of the free parameters.
    pub names: Vec<String>,
    /// Best-fit values of the free parameters.
    pub values: Vec<f64>,
    /// Exact matrix-free 1-sigma errors for each model POI `(name, error)` (empty if `!compute_poi_errors`).
    pub poi_errors: Vec<(String, f64)>,
    /// Final NLL at the minimum.
    pub nll: f64,
    /// Projected infinity-norm of the gradient at the minimum.
    pub grad_norm: f64,
    /// Estimated distance to the minimum `0.5 * g^T H^-1 g` computed matrix-free.
    pub edm: f64,
    /// Whether the fit converged with `edm < tolerance`, positive curvature, and finite NLL.
    pub converged: bool,
    /// Outer Trust-Region Newton-CG iterations executed.
    pub outer_iters: usize,
    /// Total matrix-free HVP evaluations performed (optimization + POI error solves).
    pub total_hvps: usize,
    /// Wall-clock runtime in seconds.
    pub seconds: f64,
    /// Full parameter vector at the solution (in `Model::names` order, fixed ones included).
    pub point: Vec<f64>,
    /// Free parameter names held at a box bound by an outward-pointing gradient.
    pub at_bound: Vec<String>,
    /// Human-readable convergence status message.
    pub message: String,
}

impl KrylovFitResult {
    /// Look up the best-fit value of parameter `name` among the free parameters.
    pub fn value(&self, name: &str) -> Option<f64> {
        self.names
            .iter()
            .position(|n| n == name)
            .map(|i| self.values[i])
    }

    /// Look up the matrix-free 1-sigma error of POI `name`.
    pub fn poi_error(&self, name: &str) -> Option<f64> {
        self.poi_errors
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, e)| *e)
    }
}

fn held_at_bound(x: &[f64], gradient: &[f64], bounds: &[(f64, f64)]) -> Vec<bool> {
    (0..x.len())
        .map(|i| {
            let (lo, hi) = bounds[i];
            (x[i] <= lo + 1e-12 && gradient[i] > 0.0) || (x[i] >= hi - 1e-12 && gradient[i] < 0.0)
        })
        .collect()
}

fn projected_grad_inf_norm(x: &[f64], g: &[f64], bounds: &[(f64, f64)]) -> f64 {
    x.iter()
        .zip(g)
        .zip(bounds)
        .map(|((&xi, &gi), &(lo, hi))| ((xi - gi).clamp(lo, hi) - xi).abs())
        .fold(0.0_f64, f64::max)
}

/// Positive root `tau > 0` solving `(p + tau d)^T M (p + tau d) = delta^2`.
fn trust_boundary_tau(p_m_p: f64, p_m_d: f64, d_m_d: f64, delta: f64) -> f64 {
    let c = p_m_p - delta * delta;
    if d_m_d <= 0.0 || c >= 0.0 {
        return 0.0;
    }
    let disc = (p_m_d * p_m_d - d_m_d * c).max(0.0).sqrt();
    if p_m_d >= 0.0 {
        (-c) / (p_m_d + disc).max(1e-30)
    } else {
        (-p_m_d + disc) / d_m_d
    }
}

struct SteihaugStep {
    step: Vec<f64>,
    q_val: f64,
    p_m_norm: f64,
    cg_met_tol: bool,
    hit_boundary: bool,
    neg_curv: bool,
    hvps: usize,
}

/// Preconditioned Steihaug–Toint Trust-Region CG on the moving subspace `moving`,
/// using the scaled metric `||p||_M = sqrt(p^T M p) <= delta` with diagonal preconditioner `m_diag`.
#[allow(clippy::too_many_arguments)]
fn steihaug_toint_cg(
    model: &Model,
    full_point: &[f64],
    free: &[usize],
    moving: &[usize],
    g_free: &[f64],
    m_diag_free: &[f64],
    delta: f64,
    cg_tol_factor: f64,
    cg_max_iter: usize,
    dual_scratch: &mut DualScratch,
) -> SteihaugStep {
    let nf = free.len();
    let nm = moving.len();
    let mut step_free = vec![0.0; nf];
    if nm == 0 {
        return SteihaugStep {
            step: step_free,
            q_val: 0.0,
            p_m_norm: 0.0,
            cg_met_tol: true,
            hit_boundary: false,
            neg_curv: false,
            hvps: 0,
        };
    }

    let n_all = model.names.len();
    let inv_m: Vec<f64> = moving.iter().map(|&i| 1.0 / m_diag_free[i]).collect();
    let m_sub: Vec<f64> = moving.iter().map(|&i| m_diag_free[i]).collect();

    let mut p = vec![0.0; nm];
    let mut r: Vec<f64> = moving.iter().map(|&i| g_free[i]).collect();
    let mut z: Vec<f64> = (0..nm).map(|j| r[j] * inv_m[j]).collect();
    let mut d: Vec<f64> = z.iter().map(|&zj| -zj).collect();

    let mut rz: f64 = r.iter().zip(&z).map(|(&a, &b)| a * b).sum();
    let g_norm_m = rz.max(0.0).sqrt();
    if g_norm_m == 0.0 {
        return SteihaugStep {
            step: step_free,
            q_val: 0.0,
            p_m_norm: 0.0,
            cg_met_tol: true,
            hit_boundary: false,
            neg_curv: false,
            hvps: 0,
        };
    }

    let mut eta = cg_tol_factor.min(g_norm_m.sqrt()).max(1e-7);
    if g_norm_m < 1e-3 {
        eta = eta.min(1e-4);
    }
    let stop_tol = (eta * g_norm_m).max(1e-13);

    let mut d_full = vec![0.0; n_all];
    let mut q_val = 0.0;
    let mut p_m_p = 0.0;
    let mut cg_met_tol = false;
    let mut hit_boundary = false;
    let mut neg_curv = false;
    let mut hvps = 0;

    for _ in 0..cg_max_iter {
        for (j, &fi) in moving.iter().enumerate() {
            d_full[free[fi]] = d[j];
        }
        let hd_full = model
            .eval_dual_with_scratch(full_point, &d_full, dual_scratch)
            .2;
        hvps += 1;

        let mut dhd = 0.0;
        let mut d_m_d = 0.0;
        let mut p_m_d = 0.0;
        let mut rd = 0.0;
        for (j, &fi) in moving.iter().enumerate() {
            let hdj = hd_full[free[fi]];
            dhd += d[j] * hdj;
            d_m_d += m_sub[j] * d[j] * d[j];
            p_m_d += m_sub[j] * p[j] * d[j];
            rd += r[j] * d[j];
        }

        if !dhd.is_finite() || dhd <= 1e-16 * d_m_d.max(1e-30) {
            // Negative or zero curvature: ride d to the trust-region boundary (strict descent!)
            let tau = trust_boundary_tau(p_m_p, p_m_d, d_m_d, delta);
            for j in 0..nm {
                p[j] += tau * d[j];
            }
            q_val += tau * rd + 0.5 * tau * tau * dhd.min(0.0);
            p_m_p = delta * delta;
            hit_boundary = true;
            neg_curv = true;
            break;
        }

        let alpha = rz / dhd;
        let next_p_m_p = p_m_p + 2.0 * alpha * p_m_d + alpha * alpha * d_m_d;
        if next_p_m_p >= delta * delta {
            let tau = trust_boundary_tau(p_m_p, p_m_d, d_m_d, delta);
            for j in 0..nm {
                p[j] += tau * d[j];
            }
            q_val += tau * rd + 0.5 * tau * tau * dhd;
            p_m_p = delta * delta;
            hit_boundary = true;
            break;
        }

        q_val += alpha * rd + 0.5 * alpha * alpha * dhd;
        p_m_p = next_p_m_p.max(0.0);
        for (j, &fi) in moving.iter().enumerate() {
            p[j] += alpha * d[j];
            r[j] += alpha * hd_full[free[fi]];
        }
        let mut rz_new = 0.0;
        for j in 0..nm {
            z[j] = r[j] * inv_m[j];
            rz_new += r[j] * z[j];
        }
        if !rz_new.is_finite() {
            break;
        }
        if rz_new.max(0.0).sqrt() <= stop_tol {
            cg_met_tol = true;
            break;
        }
        let beta = rz_new / rz;
        for j in 0..nm {
            d[j] = -z[j] + beta * d[j];
        }
        rz = rz_new;
    }

    for (j, &fi) in moving.iter().enumerate() {
        step_free[fi] = p[j];
    }
    SteihaugStep {
        step: step_free,
        q_val,
        p_m_norm: p_m_p.sqrt(),
        cg_met_tol,
        hit_boundary,
        neg_curv,
        hvps,
    }
}

/// Minimize the NLL of `model` matrix-free using optional short L-BFGS-B warm-start followed
/// by Preconditioned Projected Trust-Region Newton-CG (Steihaug–Toint), with automatic
/// negative-curvature saddle-point escape and matrix-free exact POI error evaluation.
pub fn fit_krylov(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    opts: &KrylovOptions,
    log: &dyn Fn(&str),
) -> Result<KrylovFitResult, String> {
    let t0 = Instant::now();
    if !(opts.tolerance > 0.0 && opts.tolerance.is_finite()) {
        return Err(format!(
            "fit_krylov: tolerance must be finite and > 0, got {}",
            opts.tolerance
        ));
    }

    // Separate normal parameter fixes and merged BB-lite parameter overrides
    let mut bb_overrides: Vec<(usize, f64)> = Vec::new();
    let mut held_params: Vec<(usize, f64)> = Vec::with_capacity(fixed.len() + model.constant.len());
    for (name, val) in fixed {
        if let Some(idx) = model.names.iter().position(|n| n == name) {
            held_params.push((idx, *val));
        } else if let Some(bin_idx) = model.bb_index(name) {
            bb_overrides.push((bin_idx, *val));
        } else {
            return Err(format!(
                "fit_krylov: cannot fix '{name}': no such parameter"
            ));
        }
    }
    let overridden;
    let model = if bb_overrides.is_empty() {
        model
    } else {
        let mut m = model.clone();
        for (bin_idx, val) in bb_overrides {
            m.bb_frozen[bin_idx] = Some(val);
        }
        overridden = m;
        &overridden
    };
    for &k in &model.constant {
        if !held_params.iter().any(|&(idx, _)| idx == k) {
            held_params.push((k, model.initial[k]));
        }
    }

    let n_all = model.names.len();
    let mut full = match start {
        Some(s) => {
            if s.len() != n_all {
                return Err(format!(
                    "fit_krylov: start length {} does not match model parameter count {n_all}",
                    s.len()
                ));
            }
            s.to_vec()
        }
        None => model.initial.clone(),
    };
    let mut is_fixed = vec![false; n_all];
    for &(idx, val) in &held_params {
        full[idx] = val;
        is_fixed[idx] = true;
    }

    let free: Vec<usize> = (0..n_all).filter(|&k| !is_fixed[k]).collect();
    let names: Vec<String> = free.iter().map(|&k| model.names[k].clone()).collect();
    let bounds: Vec<(f64, f64)> = free.iter().map(|&k| model.bounds[k]).collect();
    let nf = free.len();

    let expand = |x: &[f64]| -> Vec<f64> {
        let mut p = full.clone();
        for (i, &k) in free.iter().enumerate() {
            p[k] = x[i];
        }
        p
    };
    let mut nll_scratch = model.new_scratch();
    let mut full_buf = full.clone();
    let mut fg = |x: &[f64]| -> (f64, Vec<f64>) {
        for (i, &k) in free.iter().enumerate() {
            full_buf[k] = x[i];
        }
        let (v, gr) = model.nll_and_grad_with_scratch(&full_buf, &mut nll_scratch);
        let g_free: Vec<f64> = free.iter().map(|&k| gr[k]).collect();
        if !v.is_finite() || g_free.iter().any(|c| !c.is_finite()) {
            (f64::INFINITY, vec![0.0; free.len()])
        } else {
            (v, g_free)
        }
    };

    if nf == 0 {
        let (nll, _) = model.nll_and_grad_with_scratch(&full, &mut nll_scratch);
        return Ok(KrylovFitResult {
            names,
            values: Vec::new(),
            poi_errors: Vec::new(),
            nll,
            grad_norm: 0.0,
            edm: 0.0,
            converged: nll.is_finite(),
            outer_iters: 0,
            total_hvps: 0,
            seconds: t0.elapsed().as_secs_f64(),
            point: full,
            at_bound: Vec::new(),
            message: if nll.is_finite() {
                "converged (no free parameters)".into()
            } else {
                "NLL is not finite".into()
            },
        });
    }

    // Clamp initial point and guard against non-finite domain walls
    let mut x: Vec<f64> = free
        .iter()
        .enumerate()
        .map(|(i, &k)| full[k].clamp(bounds[i].0, bounds[i].1))
        .collect();
    if !fg(&x).0.is_finite() {
        let mut alt = x.clone();
        for (i, &k) in free.iter().enumerate() {
            if model.pois.contains(&k) {
                alt[i] = 0.0_f64.clamp(bounds[i].0, bounds[i].1);
            }
        }
        if fg(&alt).0.is_finite() {
            x = alt;
        }
    }

    log(&format!(
        "fit_krylov: {nf} free parameters, {} fixed",
        held_params.len()
    ));

    // Phase 1: optional short L-BFGS-B warm-start to enter the quadratic basin cheaply
    if opts.use_lbfgs_warmup && fg(&x).0.is_finite() {
        let warm_opts = lbfgs::Options {
            memory: 15,
            max_iterations: 80,
            max_evaluations: 200,
            ftol: 1e-12,
            gtol: 1e-2,
        };
        let res = lbfgs::minimize(&mut |p: &[f64]| fg(p), &x, &bounds, &warm_opts);
        if res.f.is_finite() {
            x = res.x;
            log(&format!(
                "  L-BFGS-B warmup: {} iters, NLL {:.6}",
                res.iterations, res.f
            ));
        }
    }

    // Phase 2: Preconditioned Projected Trust-Region Newton-CG (Steihaug–Toint)
    let (mut f_cur, mut g_cur) = fg(&x);
    let mut full_cur = expand(&x);
    let mut diag_full = hessian_diag(model, &full_cur);
    let mut m_diag_free: Vec<f64> = free
        .iter()
        .map(|&k| {
            let d = diag_full[k];
            if d.is_finite() && d > 1e-30 {
                d
            } else {
                1.0
            }
        })
        .collect();

    let pg_tol = (2.0 * opts.tolerance).sqrt().max(1e-10);
    let pg_m_norm = |xv: &[f64], gv: &[f64], md: &[f64]| -> f64 {
        xv.iter()
            .zip(gv)
            .zip(&bounds)
            .zip(md)
            .map(|(((&xi, &gi), &(lo, hi)), &mi)| {
                (((xi - gi / mi).clamp(lo, hi) - xi) * mi.sqrt()).abs()
            })
            .fold(0.0_f64, f64::max)
    };

    let mut delta = opts.initial_trust_radius.max(1e-2);
    let mut outer_iters = 0;
    let mut total_hvps = 0;
    let mut edm = f64::INFINITY;
    let mut converged = false;
    let mut last_neg_curv = false;

    let mut dual_scratch = model.new_dual_scratch();

    if f_cur.is_finite() {
        for it in 0..opts.max_outer_iter {
            outer_iters = it + 1;
            let pg_inf = projected_grad_inf_norm(&x, &g_cur, &bounds);
            let held = held_at_bound(&x, &g_cur, &bounds);
            let moving: Vec<usize> = (0..nf).filter(|&i| !held[i]).collect();

            if moving.is_empty() || pg_inf <= 1e-13 {
                edm = 0.0;
                converged = true;
                last_neg_curv = false;
                break;
            }

            let st = steihaug_toint_cg(
                model,
                &full_cur,
                &free,
                &moving,
                &g_cur,
                &m_diag_free,
                delta,
                opts.cg_tol_factor,
                opts.cg_max_iter,
                &mut dual_scratch,
            );
            total_hvps += st.hvps;
            last_neg_curv = st.neg_curv;

            // Project onto box bounds
            let mut x_trial = vec![0.0; nf];
            let mut s = vec![0.0; nf];
            let mut bound_clipped = false;
            for i in 0..nf {
                let raw = x[i] + st.step[i];
                let clamped = raw.clamp(bounds[i].0, bounds[i].1);
                if (clamped - raw).abs() > 1e-15 {
                    bound_clipped = true;
                }
                x_trial[i] = clamped;
                s[i] = clamped - x[i];
            }

            let (mut pred, mut s_m_norm) = if !bound_clipped {
                (-st.q_val, st.p_m_norm)
            } else {
                let mut s_full = vec![0.0; n_all];
                for (i, &k) in free.iter().enumerate() {
                    s_full[k] = s[i];
                }
                let hs_full = model
                    .eval_dual_with_scratch(&full_cur, &s_full, &mut dual_scratch)
                    .2;
                total_hvps += 1;
                let mut gs = 0.0;
                let mut shs = 0.0;
                let mut sms = 0.0;
                for (i, &k) in free.iter().enumerate() {
                    gs += g_cur[i] * s[i];
                    shs += s[i] * hs_full[k];
                    sms += m_diag_free[i] * s[i] * s[i];
                }
                (-(gs + 0.5 * shs), sms.sqrt())
            };

            // If box-bound clipping ruined quadratic decrease, fall back to a projected Cauchy step
            let mut used_cauchy_fallback = false;
            if pred <= 0.0 || s_m_norm == 0.0 {
                used_cauchy_fallback = true;
                let mut d_cauchy = vec![0.0; nf];
                let mut d_m_d = 0.0;
                for &i in &moving {
                    let di = -g_cur[i] / m_diag_free[i];
                    d_cauchy[i] = di;
                    d_m_d += m_diag_free[i] * di * di;
                }
                let mut step_len = if d_m_d > 0.0 {
                    (delta / d_m_d.sqrt()).min(1.0)
                } else {
                    0.0
                };
                for _ in 0..16 {
                    for i in 0..nf {
                        x_trial[i] =
                            (x[i] + step_len * d_cauchy[i]).clamp(bounds[i].0, bounds[i].1);
                        s[i] = x_trial[i] - x[i];
                    }
                    let mut s_full = vec![0.0; n_all];
                    for (i, &k) in free.iter().enumerate() {
                        s_full[k] = s[i];
                    }
                    let hs_full = model
                        .eval_dual_with_scratch(&full_cur, &s_full, &mut dual_scratch)
                        .2;
                    total_hvps += 1;
                    let mut gs = 0.0;
                    let mut shs = 0.0;
                    let mut sms = 0.0;
                    for (i, &k) in free.iter().enumerate() {
                        gs += g_cur[i] * s[i];
                        shs += s[i] * hs_full[k];
                        sms += m_diag_free[i] * s[i] * s[i];
                    }
                    pred = -(gs + 0.5 * shs);
                    s_m_norm = sms.sqrt();
                    if pred > 0.0 {
                        break;
                    }
                    step_len *= 0.25;
                }
            }

            // Matrix-free EDM is valid ONLY when CG explicitly met its forcing tolerance
            // at an interior positive-curvature Newton step (INF-11).
            let interior_newton = st.cg_met_tol
                && !st.hit_boundary
                && !st.neg_curv
                && !bound_clipped
                && !used_cauchy_fallback;
            if interior_newton {
                edm = pred.max(0.0);
            }

            // Clean zero-step exit: never spin to max_outer_iter with a zero step (INF-11).
            if s_m_norm == 0.0 {
                let pg_m_cur = pg_m_norm(&x, &g_cur, &m_diag_free);
                if interior_newton && edm.is_finite() && edm < opts.tolerance && pg_m_cur <= pg_tol
                {
                    converged = true;
                }
                break;
            }

            let (f_trial, g_trial) = fg(&x_trial);
            if !f_trial.is_finite() {
                delta = (0.25 * s_m_norm.min(delta)).max(1e-12);
                if delta <= 1e-12 {
                    break;
                }
                continue;
            }

            let ared = f_cur - f_trial;
            if pred <= 0.0 && ared == 0.0 {
                let pg_m_cur = pg_m_norm(&x, &g_cur, &m_diag_free);
                if interior_newton && edm.is_finite() && edm < opts.tolerance && pg_m_cur <= pg_tol
                {
                    converged = true;
                }
                break;
            }
            let rho = if pred > 1e-30 {
                ared / pred
            } else if ared > 0.0 {
                1.0
            } else if ared == 0.0 {
                let pg_m_cur = pg_m_norm(&x, &g_cur, &m_diag_free);
                if interior_newton && edm.is_finite() && edm < opts.tolerance && pg_m_cur <= pg_tol
                {
                    converged = true;
                    break;
                }
                0.0
            } else {
                -1.0
            };

            let accepted = rho > 1e-4 || (ared > 0.0 && pred <= 1e-12);
            if accepted {
                x = x_trial;
                f_cur = f_trial;
                g_cur = g_trial;
                full_cur = expand(&x);
                diag_full = hessian_diag(model, &full_cur);
                for (i, &k) in free.iter().enumerate() {
                    let d = diag_full[k];
                    m_diag_free[i] = if d.is_finite() && d > 1e-30 { d } else { 1.0 };
                }
            }

            // Check convergence after taking an interior positive-curvature Newton step (INF-11)
            if interior_newton && edm.is_finite() && edm < opts.tolerance {
                let pg_m_after = pg_m_norm(&x, &g_cur, &m_diag_free);
                if pg_m_after <= pg_tol {
                    converged = true;
                    break;
                }
            }

            // Trust-region radius update
            if rho < 0.25 {
                let next_d = 0.25
                    * if s_m_norm > 0.0 {
                        s_m_norm.min(delta)
                    } else {
                        delta
                    };
                delta = next_d;
            } else if rho > 0.75 && (st.hit_boundary || s_m_norm >= 0.9 * delta) {
                delta = (2.0 * delta).min(1e6);
            }

            if delta < 1e-12 {
                // Verify whether we're already at an accurate minimum
                let pg_m_cur = pg_m_norm(&x, &g_cur, &m_diag_free);
                if edm.is_finite() && edm < opts.tolerance && !last_neg_curv && pg_m_cur <= pg_tol {
                    converged = true;
                }
                break;
            }
        }
    }

    let grad_norm = projected_grad_inf_norm(&x, &g_cur, &bounds);
    let held_final = held_at_bound(&x, &g_cur, &bounds);
    let at_bound: Vec<String> = (0..nf)
        .filter(|&i| held_final[i])
        .map(|i| names[i].clone())
        .collect();

    // Exact matrix-free POI errors (only K PCG solves!)
    let mut poi_errors = Vec::new();
    let mut pcg_failed = false;
    if opts.compute_poi_errors && f_cur.is_finite() {
        let mut fixed_indices: Vec<usize> = held_params.iter().map(|&(idx, _)| idx).collect();
        // Condition out non-POI parameters held at a bound, matching Minuit's active-set covariance
        for (i, &k) in free.iter().enumerate() {
            if held_final[i] && !model.pois.contains(&k) {
                fixed_indices.push(k);
            }
        }
        let max_pcg_iter = (2 * nf).clamp(100, 4000);
        for &poi_idx in &model.pois {
            if is_fixed[poi_idx] {
                poi_errors.push((model.names[poi_idx].clone(), 0.0));
                continue;
            }
            let mut rhs = vec![0.0; n_all];
            rhs[poi_idx] = 1.0;
            match hinv_solve(model, &full_cur, &fixed_indices, &rhs, 1e-8, max_pcg_iter) {
                Ok(pcg) => {
                    total_hvps += pcg.iterations;
                    let err = if pcg.negative_curvature || !pcg.converged {
                        converged = false;
                        if pcg.negative_curvature {
                            last_neg_curv = true;
                        } else {
                            pcg_failed = true;
                        }
                        f64::NAN
                    } else {
                        pcg.solution[poi_idx].max(0.0).sqrt()
                    };
                    poi_errors.push((model.names[poi_idx].clone(), err));
                }
                Err(_) => {
                    converged = false;
                    pcg_failed = true;
                    poi_errors.push((model.names[poi_idx].clone(), f64::NAN));
                }
            }
        }
    }

    let mut message = if converged {
        "converged".to_string()
    } else if !f_cur.is_finite() {
        "NLL is not finite".to_string()
    } else if last_neg_curv {
        "encountered negative curvature".to_string()
    } else if pcg_failed {
        "PCG covariance solve did not converge".to_string()
    } else {
        "EDM above tolerance".to_string()
    };
    if !at_bound.is_empty() {
        message += &format!(" ({} at a bound)", at_bound.join(", "));
    }

    let seconds = t0.elapsed().as_secs_f64();
    log(&format!(
        "  Krylov Trust-Region Newton-CG: {outer_iters} outer iter(s), {total_hvps} HVPs, EDM {}, NLL {f_cur:.6}, {seconds:.3} s ({message})",
        g(edm, 3)
    ));

    Ok(KrylovFitResult {
        names,
        values: x,
        poi_errors,
        nll: f_cur,
        grad_norm,
        edm,
        converged,
        outer_iters,
        total_hvps,
        seconds,
        point: full_cur,
        at_bound,
        message,
    })
}
