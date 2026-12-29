//! What the terms of the NLL contribute to its curvature along one direction.

use crate::model::{
    eval_expr_grad_dual, Dual, DualScratch, EvalScratch, McStatModel, Model, YieldScalar,
};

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
///
/// Where the NLL is not finite it is infinite, and all else 0.
pub fn directional_decomposition(
    model: &Model,
    params: &[f64],
    v: &[f64],
) -> DirectionalDecomposition {
    let n_params = model.names.len();
    if params.len() != n_params || v.len() != n_params {
        return without_derivatives(model, f64::NAN);
    }
    decompose(model, params, v).unwrap_or_else(|| without_derivatives(model, f64::INFINITY))
}

fn without_derivatives(model: &Model, nll: f64) -> DirectionalDecomposition {
    let (n_params, n_bins) = (model.names.len(), model.bins.len());
    let n_constraints = model.formula_constraints.len();
    DirectionalDecomposition {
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
        fc_values: vec![0.0; n_constraints],
        fc_directional_derivs: vec![0.0; n_constraints],
        fc_hessian_quads: vec![0.0; n_constraints],
    }
}

fn decompose(model: &Model, params: &[f64], v: &[f64]) -> Option<DirectionalDecomposition> {
    let mut scratch = model.new_dual_scratch();
    scratch.set_point(params, v);
    let nll = model.eval_dual_bins(model.data(), &mut scratch)?;
    let quadratic_form = |gradient: &[Dual]| -> f64 {
        let moving = v.iter().zip(gradient).filter(|(&v, _)| v != 0.0);
        moving.map(|(v, slope)| v * slope.d).sum()
    };

    let (data_hessian_quad, bb_pinned_curvature_remainder) = {
        let of_bins = quadratic_form(&scratch.grad_dual);
        let EvalScratch { fwd, rev, bb_eval } = &mut scratch.eval;
        let is_pinned = &bb_eval.bb_pinned_zero;
        let (of_pinned, of_pinned_shifts) = if is_pinned.contains(&true) {
            let only_pinned = |slopes: &[Dual]| -> Vec<Dual> {
                let slopes = slopes.iter().zip(is_pinned);
                let kept = slopes.map(|(&slope, &pinned)| if pinned { slope } else { Dual::ZERO });
                kept.collect()
            };
            let d_v = only_pinned(&bb_eval.d_nll_dv);
            let d_t = only_pinned(&bb_eval.d_nll_dt);
            let mut gradient = vec![Dual::ZERO; params.len()];
            model.yield_reverse_pass_into(fwd, &scratch.p_dual, &d_v, &d_t, rev, &mut gradient);
            let shifts = bb_eval.x_b.iter().zip(is_pinned);
            let shifts = shifts.filter(|(_, &pinned)| pinned).map(|(x, _)| x.d * x.d);
            (quadratic_form(&gradient), shifts.sum())
        } else {
            (0.0, 0.0)
        };
        // the profiled MC statistics' own constraints are not data
        let of_mc_stat: f64 = match model.mc_stat_model {
            McStatModel::GaussianBbLite => (0..model.bins.len())
                .filter(|&b| bb_eval.bb_active[b])
                .map(|b| bb_eval.x_b[b].d * (bb_eval.d_nll_dv[b] * fwd.t_b[b]).d)
                .sum(),
            McStatModel::GammaBbLite => -bb_eval.gamma_mc_quad,
        };
        (
            of_bins - of_pinned + of_mc_stat,
            of_pinned - of_pinned_shifts,
        )
    };

    let n_constraints = model.formula_constraints.len();
    let mut fc_values = Vec::with_capacity(n_constraints);
    let mut fc_directional_derivs = Vec::with_capacity(n_constraints);
    let mut fc_hessian_quads = Vec::with_capacity(n_constraints);
    for constraint in &model.formula_constraints {
        let args: Vec<Dual> = constraint.args.iter().map(|&k| scratch.p_dual[k]).collect();
        let (value, slopes) = eval_expr_grad_dual(&constraint.expr, &args);
        let scale = value.scale_f64(1.0 / (constraint.sigma * constraint.sigma));
        let terms = constraint.args.iter().zip(&slopes);
        fc_values.push(value.v);
        fc_directional_derivs.push(value.d);
        fc_hessian_quads.push(terms.map(|(&k, &slope)| v[k] * (scale * slope).d).sum());
    }

    let nll = model.add_dual_constraints(nll, &model.gobs, &mut scratch)?;
    let DualScratch {
        eval: EvalScratch { bb_eval, .. },
        grad_dual,
        ..
    } = scratch;
    Some(DirectionalDecomposition {
        nll,
        grad: grad_dual.iter().map(|slope| slope.v).collect(),
        hvp: grad_dual.iter().map(|slope| slope.d).collect(),
        data_hessian_quad,
        data_fisher_var: bb_eval.data_fisher_var,
        bb_dx: bb_eval.x_b.iter().map(|x| x.d).collect(),
        bb_x: bb_eval.x_b.iter().map(|x| x.v).collect(),
        bb_impact: bb_eval.bb_impact,
        bb_gobs_sigma: bb_eval.bb_gobs_sigma,
        bb_active: bb_eval.bb_active,
        bb_pinned_zero: bb_eval.bb_pinned_zero,
        bb_pinned_curvature_remainder,
        fc_values,
        fc_directional_derivs,
        fc_hessian_quads,
    })
}
