//! The diagonal of the Gauss-Newton approximation of the Hessian, which scales the parameters for the conjugate
//! gradients.

use crate::model::{BbBinSens, McStatModel, Model};

/// Gauss–Newton + Barlow–Beeston-lite Schur + prior curvature diagonal preconditioner computed in
/// $O(\text{nnz})$ time with zero $N\times N$ allocation.
///
/// This is a guaranteed non-negative SPD Jacobi preconditioner for [`super::hinv_solve`] and
/// [`super::fit_krylov`], **not** the exact Hessian diagonal `diag(H)`: it omits second-order
/// data-residual curvature $\frac{\partial^2 \mu_b}{\partial \theta_k^2}(1 - n_b/\mu_b)$ and
/// pinned-BB curvature $(x_{\text{pin},b} - g_b)\frac{\partial^2 x_{\text{pin},b}}{\partial \theta_k^2}$.
/// It matches `diag(H)` identically on exact Asimov data (where all residuals vanish), and may
/// differ from exact `diag(H)` on observed data with strong residuals or zero-count/pinned bins.
pub fn hessian_diag(model: &Model, params: &[f64]) -> Vec<f64> {
    let n_params = model.names.len();
    if params.len() != n_params {
        return vec![f64::NAN; n_params];
    }
    let jacobian = model.sparse_yield_jacobian(params);
    let mc_stat = jacobian.mc_stat(model);
    let mut cells: Vec<Vec<usize>> = vec![Vec::new(); model.bins.len()];
    for (cell, &bin) in model.cell_bin.iter().enumerate() {
        if !model.channel_mask[bin] {
            cells[bin].push(cell);
        }
    }

    let mut diagonal = vec![0.0; n_params];
    // the slopes of the yield and of the MC error of one bin, and the parameters that have them
    let mut slopes = vec![(0.0, 0.0); n_params];
    let mut moving = Vec::new();
    for (bin, cells) in cells.iter().enumerate() {
        let (nu, t) = (jacobian.nu_b[bin], jacobian.t_b[bin]);
        let mut add = |k: usize, dv: f64, dt: f64| {
            if slopes[k] == (0.0, 0.0) {
                moving.push(k);
            }
            slopes[k].0 += dv;
            slopes[k].1 += dt;
        };
        for &cell in cells {
            let error = model.rel_err[cell];
            let dt = if model.bb[bin] && t > 0.0 {
                error * error * jacobian.nu_c[cell] / t
            } else {
                0.0
            };
            for &(k, slope) in &jacobian.cell_dnuc[cell] {
                add(k, slope * jacobian.shape[cell], dt * slope);
            }
            for &(k, slope) in &jacobian.cell_dshape[cell] {
                add(k, jacobian.nu_c[cell] * slope, 0.0);
            }
        }
        // (a parameter that is there twice has no slopes left the second time)
        for k in moving.drain(..) {
            let slopes = std::mem::take(&mut slopes[k]);
            diagonal[k] += bin_curvature(model, bin, (nu, t), mc_stat[bin], slopes);
        }
    }

    for c in &model.constraints {
        if !model.is_constraint_ignored(c.index) {
            let sigma = if params[c.index] >= model.gobs[c.index] {
                c.sigma_up
            } else {
                c.sigma_down
            };
            diagonal[c.index] += 1.0 / (sigma * sigma);
        }
    }
    for &k in &model.poisson {
        if params[k] > 0.0 && !model.is_constraint_ignored(k) {
            diagonal[k] += model.gobs[k] / (params[k] * params[k]);
        }
    }
    for constraint in &model.formula_constraints {
        let args: Vec<f64> = constraint.args.iter().map(|&k| params[k]).collect();
        let (_, slopes) = constraint.expr.eval_grad(&args);
        for (&k, slope) in constraint.args.iter().zip(&slopes) {
            diagonal[k] += slope * slope / (constraint.sigma * constraint.sigma);
        }
    }
    diagonal
}

/// The curvature of the NLL of a bin with the yield `v` and the MC error `t` along a parameter with the slopes `dv`
/// and `dt`, without the terms that vanish where the data agree with the prediction.
fn bin_curvature(
    model: &Model,
    bin: usize,
    (v, t): (f64, f64),
    mc_stat: BbBinSens,
    (dv, dt): (f64, f64),
) -> f64 {
    let n = model.n_obs[bin];
    let of_data = |mu: f64, dmu: f64| {
        if n > 0.0 && mu > 0.0 {
            n / (mu * mu) * dmu * dmu
        } else {
            0.0
        }
    };
    let x = mc_stat.x;
    let dx = mc_stat.dx_dv * dv + mc_stat.dx_dt * dt;
    match model.mc_stat_model {
        McStatModel::GaussianBbLite => {
            let mu = v + t * x;
            if mc_stat.pinned_zero && t > 0.0 {
                dx * dx
            } else if n > 0.0 && mu > 0.0 {
                of_data(mu, dv + x * dt + t * dx) + dx * dx
            } else {
                0.0
            }
        }
        McStatModel::GammaBbLite if !(model.bb[bin] && t > 0.0 && v > 0.0) => of_data(v, dv),
        McStatModel::GammaBbLite => {
            let s = v / t;
            let events = s * s;
            let observed = model.bb_gobs[bin];
            let beta = 1.0 + x / s;
            let beta_observed = 1.0 + observed / s;
            if beta <= 0.0 {
                return 0.0;
            }
            let ds = (dv - s * dt) / t;
            let dbeta = dx / s - (x / events) * ds;
            let of_constraint = if beta_observed > 0.0 {
                let dbeta_observed = -observed * ds / events;
                let change = dbeta / beta - dbeta_observed / beta_observed;
                events * beta_observed * change * change
            } else {
                0.0
            };
            of_data(v * beta, beta * dv + v * dbeta) + of_constraint
        }
    }
}
