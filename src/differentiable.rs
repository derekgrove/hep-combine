//! Exact implicit differentiation of statistical results (`Wave 5 §6`):
//! - Expected discovery significance gradients: $\partial Z_0 / \partial \text{rate}_c$,
//!   $\partial q_0 / \partial \text{rate}_c$, $\partial Z_0 / \partial S_b$, and
//!   $\partial Z_0 / \partial B_b$ via the Envelope Theorem (simultaneously capturing both the
//!   Asimov data dependence $n_{A,b}(s, b)$ and the profiled likelihood / Barlow–Beeston-lite
//!   template dependence).
//! - Fitted parameter-of-interest gradients: $\partial \hat r / \partial n_{\text{obs}, b}$ and
//!   $\partial \hat r / \partial \text{rate}_c$ via ONE exact adjoint Hessian solve
//!   $H_{FF}\lambda = e_r$ followed by ONE forward-mode `Dual` pass at $\theta^* + \varepsilon\lambda$,
//!   yielding exact derivatives with respect to all $B$ bins and all $C$ cells in $O(\text{nnz})$
//!   time with zero per-bin solves or finite differences.

use nalgebra::DVector;
use serde_json::{json, Value};

use crate::fit::{fit_with, FitResult};
use crate::krylov::exact_hessian;
use crate::model::{BbBinEval, Dual, Model, YieldForward};
use crate::stats::asimov_signal;

/// Exact implicit-differentiation sensitivities of expected discovery significance $Z_0 = \sqrt{q_0}$
/// on the pre-fit Asimov dataset at signal strength `expect_signal` (`Wave 5 §6`).
///
/// - `d_q0_d_rate[c]` and `d_z0_d_rate[c]`: exact total derivatives of $q_0$ and $Z_0$ with respect
///   to `model.rate[c]` (holding `model.rel_err[c]` fixed), accounting for BOTH the Asimov dataset
///   yield dependence $n_{A,b}(\text{rate})$ and the profiled B-only / S+B likelihood dependence
///   (including correlated `lnN` systematics, `rateParam`, shape templates, and `autoMCStats`
///   Barlow–Beeston-lite).
/// - `d_z0_d_signal_bin[b]`: exact derivative of $Z_0$ with respect to bin $b$'s nominal unit-$r$
///   signal yield $S_b$ (scaling all signal cells in bin $b$ proportionally; equals `d_z0_d_rate[c]`
///   directly when bin $b$ has a single unit-shape signal cell).
/// - `d_z0_d_background_bin[b]`: exact derivative of $Z_0$ with respect to bin $b$'s nominal
///   background yield $B_b$ (scaling all background cells in bin $b$ proportionally; equals
///   `d_z0_d_rate[c]` directly when bin $b$ has a single unit-shape background cell).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ExpectedSignificanceSensitivity {
    /// Expected discovery significance $Z_0 = \sqrt{q_0} \ge 0$.
    pub z0: f64,
    /// Expected profile likelihood-ratio test statistic $q_0 = 2[\mathrm{NLL}_A(r=0) - \mathrm{NLL}_A(\hat r)]$.
    pub q0: f64,
    /// Injected signal strength used to generate the pre-fit Asimov dataset (`--expectSignal`).
    pub expect_signal: f64,
    /// Bin names in `Model::bins` order.
    pub bins: Vec<String>,
    /// Cell `(bin, process)` labels in `Model::cells` order.
    pub cells: Vec<(String, String)>,
    /// Exact $\mathrm{d} Z_0 / \mathrm{d}(\text{rate}_c)$ for every cell $c$.
    pub d_z0_d_rate: Vec<f64>,
    /// Exact $\mathrm{d} q_0 / \mathrm{d}(\text{rate}_c)$ for every cell $c$.
    pub d_q0_d_rate: Vec<f64>,
    /// Exact $\mathrm{d} Z_0 / \mathrm{d} S_b$ for every bin $b$.
    pub d_z0_d_signal_bin: Vec<f64>,
    /// Exact $\mathrm{d} Z_0 / \mathrm{d} B_b$ for every bin $b$.
    pub d_z0_d_background_bin: Vec<f64>,
}

impl ExpectedSignificanceSensitivity {
    /// Serialize all significance sensitivities to structured JSON.
    pub fn to_json(&self) -> Value {
        let cells_json: Vec<Value> = self
            .cells
            .iter()
            .enumerate()
            .map(|(i, (bin, proc_name))| {
                json!({
                    "bin": bin,
                    "process": proc_name,
                    "d_z0_d_rate": self.d_z0_d_rate[i],
                    "d_q0_d_rate": self.d_q0_d_rate[i],
                })
            })
            .collect();
        let bins_json: Vec<Value> = self
            .bins
            .iter()
            .enumerate()
            .map(|(j, bin)| {
                json!({
                    "bin": bin,
                    "d_z0_d_signal": self.d_z0_d_signal_bin[j],
                    "d_z0_d_background": self.d_z0_d_background_bin[j],
                })
            })
            .collect();
        json!({
            "z0": self.z0,
            "q0": self.q0,
            "expect_signal": self.expect_signal,
            "bins": self.bins,
            "d_z0_d_signal_bin": self.d_z0_d_signal_bin,
            "d_z0_d_background_bin": self.d_z0_d_background_bin,
            "cells": cells_json,
            "d_z0_d_rate": self.d_z0_d_rate,
            "d_q0_d_rate": self.d_q0_d_rate,
            "bin_sensitivities": bins_json,
        })
    }
}

/// Exact adjoint implicit-differentiation sensitivities of a fitted parameter of interest $\hat r$
/// with respect to every bin's observed count $n_{\text{obs}, b}$ and every cell's template rate
/// `model.rate[c]` (`Wave 5 §6`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct FitSensitivity {
    /// Name of the differentiated parameter of interest.
    pub poi_name: String,
    /// Best-fit value $\hat r$ of the POI.
    pub poi_value: f64,
    /// Bin names in `Model::bins` order.
    pub bins: Vec<String>,
    /// Cell `(bin, process)` labels in `Model::cells` order.
    pub cells: Vec<(String, String)>,
    /// Exact $\partial \hat r / \partial n_{\text{obs}, b}$ for every bin $b$.
    pub d_poi_d_n_obs: Vec<f64>,
    /// Exact $\partial \hat r / \partial \text{rate}_c$ for every cell $c$.
    pub d_poi_d_rate: Vec<f64>,
}

impl FitSensitivity {
    /// Serialize all fitted-POI sensitivities to structured JSON.
    pub fn to_json(&self) -> Value {
        let bins_json: Vec<Value> = self
            .bins
            .iter()
            .enumerate()
            .map(|(j, bin)| {
                json!({
                    "bin": bin,
                    "d_poi_d_n_obs": self.d_poi_d_n_obs[j],
                })
            })
            .collect();
        let cells_json: Vec<Value> = self
            .cells
            .iter()
            .enumerate()
            .map(|(i, (bin, proc_name))| {
                json!({
                    "bin": bin,
                    "process": proc_name,
                    "d_poi_d_rate": self.d_poi_d_rate[i],
                })
            })
            .collect();
        json!({
            "poi_name": self.poi_name,
            "poi_value": self.poi_value,
            "bins": self.bins,
            "cells": cells_json,
            "d_poi_d_n_obs": self.d_poi_d_n_obs,
            "d_poi_d_rate": self.d_poi_d_rate,
            "bin_sensitivities": bins_json,
        })
    }
}

/// Primal per-bin profiled expected yields $\mu_b$ and direct partial derivatives
/// $\partial \mathrm{NLL} / \partial \text{rate}_c$ at fixed parameters `params`.
struct PrimalRatePartials {
    /// Profiled expected yield $\mu_b = V_b + T_b \hat x_b$ per bin.
    mu_b: Vec<f64>,
    /// Direct partial derivative $\partial \mathrm{NLL} / \partial \text{rate}_c$ per cell.
    d_nll_d_rate: Vec<f64>,
}

fn eval_primal_rate_partials(model: &Model, params: &[f64]) -> Result<PrimalRatePartials, String> {
    let n_bins = model.bins.len();
    let n_cells = model.cells.len();

    let mut fwd = YieldForward::<f64>::default();
    model.eval_yield_forward_into(params, &mut fwd);

    let mut bb_eval = BbBinEval::<f64>::default();
    model
        .eval_bb_bins_scalar_into(
            &fwd.nu_b,
            &fwd.t_b,
            &model.n_obs,
            &model.bb_gobs,
            false,
            &mut bb_eval,
        )
        .map_err(|()| {
            "differentiable: non-finite or invalid bin expectation during forward pass".to_string()
        })?;

    let mut mu_b = Vec::with_capacity(n_bins);
    for j in 0..n_bins {
        let mu = if bb_eval.bb_pinned_zero[j] {
            0.0
        } else {
            fwd.nu_b[j] + fwd.t_b[j] * bb_eval.x_b[j]
        };
        mu_b.push(mu);
    }

    let mut d_nll_d_rate = Vec::with_capacity(n_cells);
    for i in 0..n_cells {
        let b = model.cell_bin[i];
        let dv = bb_eval.d_nll_dv[b];
        let dt = bb_eval.d_nll_dt[b];
        let g_nu = if dv == 0.0 && dt == 0.0 {
            0.0
        } else {
            let d_t = if dt != 0.0 && model.bb[b] && fwd.t_b[b] > 0.0 && model.rel_err[i] != 0.0 {
                (model.rel_err[i] * model.rel_err[i] * fwd.nu_c[i]) / fwd.t_b[b]
            } else {
                0.0
            };
            dv * fwd.shape[i] + dt * d_t
        };
        // Exact multiplier m_i = d(nu_c[i]) / d(rate[i]), valid even when rate[i] == 0.0
        let m_i = fwd.f_log[i].exp() * fwd.rp_factor[i] * fwd.scale_vec[i];
        d_nll_d_rate.push(g_nu * m_i);
    }

    Ok(PrimalRatePartials { mu_b, d_nll_d_rate })
}

/// Evaluate per-cell unit-rate yield derivative $\partial y_i / \partial \text{rate}_i = m_i(p) \cdot \text{shape}_i(p)$
/// at parameter vector `params`.
fn eval_cell_yield_per_rate(model: &Model, params: &[f64]) -> Vec<f64> {
    let n_cells = model.cells.len();
    let mut fwd = YieldForward::<f64>::default();
    model.eval_yield_forward_into(params, &mut fwd);
    (0..n_cells)
        .map(|i| fwd.f_log[i].exp() * fwd.rp_factor[i] * fwd.scale_vec[i] * fwd.shape[i])
        .collect()
}

/// Compute exact implicit-differentiation gradients of expected discovery significance
/// $Z_0 = \sqrt{q_0}$ on the pre-fit Asimov dataset at `expect_signal` with respect to every
/// cell rate `model.rate[c]` and every bin's nominal signal and background yields (`Wave 5 §6`).
///
/// Uses the Envelope Theorem at both the S+B fit $\theta_{sb}^*$ and the constrained B-only fit
/// $\theta_b^*$:
///
/// $$\frac{\mathrm{d} q_0}{\mathrm{d}\,\text{rate}_c} = 2\left[\ln\!\left(\frac{\mu_{sb, b}}{\mu_{b, b}}\right)\frac{\partial n_{A, b}}{\partial \text{rate}_c} + \left.\frac{\partial \mathrm{NLL}_b}{\partial \text{rate}_c}\right|_{\theta_b^*} - \left.\frac{\partial \mathrm{NLL}_{sb}}{\partial \text{rate}_c}\right|_{\theta_{sb}^*}\right]$$
///
/// where $b = \text{bin}(c)$, automatically incorporating correlated `lnN` systematics, `rateParam`,
/// shape morphing, active box bounds, and analytic `autoMCStats` Barlow–Beeston-lite (`GaussianBbLite`
/// and `GammaBbLite`).
pub fn expected_significance_gradient(
    model: &Model,
    expect_signal: f64,
) -> Result<ExpectedSignificanceSensitivity, String> {
    if !expect_signal.is_finite() {
        return Err(format!(
            "expected_significance_gradient: expect_signal must be finite, got {expect_signal}"
        ));
    }
    if expect_signal < 0.0 {
        return Err(format!(
            "expected_significance_gradient: expect_signal must be >= 0 for discovery significance, got {expect_signal}"
        ));
    }

    let poi_idx = model.primary_poi();
    let poi_name = model.names[poi_idx].clone();
    let (_, cur_hi) = model.bounds[poi_idx];
    if cur_hi < 0.0 {
        return Err(format!(
            "expected_significance_gradient: POI '{poi_name}' upper bound {cur_hi} < 0"
        ));
    }

    let n_bins = model.bins.len();
    let n_cells = model.cells.len();

    if expect_signal == 0.0 {
        return Ok(ExpectedSignificanceSensitivity {
            z0: 0.0,
            q0: 0.0,
            expect_signal,
            bins: model.bins.clone(),
            cells: model.cells.clone(),
            d_z0_d_rate: vec![0.0; n_cells],
            d_q0_d_rate: vec![0.0; n_cells],
            d_z0_d_signal_bin: vec![0.0; n_bins],
            d_z0_d_background_bin: vec![0.0; n_bins],
        });
    }

    // Build exact pre-fit Asimov dataset matching `stats::significance_with` (capped at r >= 0)
    let mut asimov = asimov_signal(model, expect_signal);
    asimov.bounds[poi_idx].0 = 0.0;

    let p_nom = model.nominal(expect_signal);

    // Unconditional S+B fit on the Asimov dataset (start from exact nominal & default, keep deeper)
    let mut fit_sb = fit_with(&asimov, &[], Some(&p_nom), 1e-14, 80, &crate::quiet)?;
    if let Ok(alt) = fit_with(&asimov, &[], None, 1e-14, 80, &crate::quiet) {
        if alt.nll.is_finite() && (!fit_sb.nll.is_finite() || alt.nll < fit_sb.nll - 1e-12) {
            fit_sb = alt;
        }
    }
    if !fit_sb.nll.is_finite() {
        return Err("expected_significance_gradient: non-finite S+B Asimov fit NLL".into());
    }

    // Conditional B-only fit (`poi = 0`) on the Asimov dataset
    let fixed_b = [(poi_name.clone(), 0.0)];
    let mut fit_b = fit_with(
        &asimov,
        &fixed_b,
        Some(&fit_sb.point),
        1e-14,
        80,
        &crate::quiet,
    )?;
    if let Ok(alt) = fit_with(&asimov, &fixed_b, None, 1e-14, 80, &crate::quiet) {
        if alt.nll.is_finite() && (!fit_b.nll.is_finite() || alt.nll < fit_b.nll - 1e-12) {
            fit_b = alt;
        }
    }
    if !fit_b.nll.is_finite() {
        return Err("expected_significance_gradient: non-finite B-only Asimov fit NLL".into());
    }
    polish_stationary_point(&asimov, &mut fit_sb.point, &[]);
    polish_stationary_point(&asimov, &mut fit_b.point, &[poi_idx]);

    // Cancellation-free saturated deviance difference for q0 = 2 * (NLL_b - NLL_sb)
    let nll_b_sat = asimov.nll_saturated(&fit_b.point);
    let nll_sb_sat = asimov.nll_saturated(&fit_sb.point);
    let diff = if nll_b_sat.is_finite() && nll_sb_sat.is_finite() {
        nll_b_sat - nll_sb_sat
    } else {
        fit_b.nll - fit_sb.nll
    };
    let nll_tol = 8.0 * f64::EPSILON * fit_b.nll.abs().max(fit_sb.nll.abs()).max(1.0);
    let q0 = if diff > nll_tol && fit_sb.point[poi_idx] > 0.0 {
        2.0 * diff
    } else {
        0.0
    };
    let z0 = if q0 > 0.0 { q0.sqrt() } else { 0.0 };

    if z0 == 0.0 {
        return Ok(ExpectedSignificanceSensitivity {
            z0: 0.0,
            q0: 0.0,
            expect_signal,
            bins: model.bins.clone(),
            cells: model.cells.clone(),
            d_z0_d_rate: vec![0.0; n_cells],
            d_q0_d_rate: vec![0.0; n_cells],
            d_z0_d_signal_bin: vec![0.0; n_bins],
            d_z0_d_background_bin: vec![0.0; n_bins],
        });
    }

    // Exact Envelope-Theorem partial derivatives at θ_b* and θ_sb*
    let partials_b = eval_primal_rate_partials(&asimov, &fit_b.point)?;
    let partials_sb = eval_primal_rate_partials(&asimov, &fit_sb.point)?;

    // Exact Asimov observation derivative d(n_A[bin(c)]) / d(rate[c]) at p_nom(expect_signal)
    let d_na_d_rate = eval_cell_yield_per_rate(model, &p_nom);

    let mut d_q0_d_rate = Vec::with_capacity(n_cells);
    let mut d_z0_d_rate = Vec::with_capacity(n_cells);
    let inv_two_z0 = 0.5 / z0;

    for (i, &dna_i) in d_na_d_rate.iter().enumerate() {
        let b = model.cell_bin[i];
        let d_nll_diff_d_nobs = if asimov.channel_mask[b] || dna_i == 0.0 {
            0.0
        } else {
            let mu_b = partials_b.mu_b[b];
            let mu_sb = partials_sb.mu_b[b];
            if mu_b > 0.0 && mu_sb > 0.0 {
                (mu_sb / mu_b).ln()
            } else if mu_b == 0.0 && mu_sb == 0.0 {
                0.0
            } else {
                return Err(format!(
                    "expected_significance_gradient: non-positive bin expectation in bin '{}' (mu_b={mu_b}, mu_sb={mu_sb})",
                    model.bins[b]
                ));
            }
        };
        let dq = 2.0
            * (d_nll_diff_d_nobs * dna_i
                + (partials_b.d_nll_d_rate[i] - partials_sb.d_nll_d_rate[i]));
        let dz = dq * inv_two_z0;
        if !dq.is_finite() || !dz.is_finite() {
            return Err(format!(
                "expected_significance_gradient: non-finite derivative for cell ({}, {})",
                model.cells[i].0, model.cells[i].1
            ));
        }
        d_q0_d_rate.push(dq);
        d_z0_d_rate.push(dz);
    }

    // Aggregate per-bin signal and background sensitivities by nominal unit-r yields
    let p_nom_1 = model.nominal(1.0);
    let unit_yield_1 = eval_cell_yield_per_rate(model, &p_nom_1);

    let mut sig_nom_bin = vec![0.0_f64; n_bins];
    let mut sig_weighted_dz = vec![0.0_f64; n_bins];
    let mut sig_cells_in_bin: Vec<Vec<usize>> = vec![Vec::new(); n_bins];

    let mut bkg_nom_bin = vec![0.0_f64; n_bins];
    let mut bkg_weighted_dz = vec![0.0_f64; n_bins];
    let mut bkg_cells_in_bin: Vec<Vec<usize>> = vec![Vec::new(); n_bins];

    for i in 0..n_cells {
        let b = model.cell_bin[i];
        let y_nom = model.rate[i] * unit_yield_1[i];
        if model.is_signal[i] {
            sig_nom_bin[b] += y_nom;
            sig_weighted_dz[b] += model.rate[i] * d_z0_d_rate[i];
            sig_cells_in_bin[b].push(i);
        } else {
            bkg_nom_bin[b] += y_nom;
            bkg_weighted_dz[b] += model.rate[i] * d_z0_d_rate[i];
            bkg_cells_in_bin[b].push(i);
        }
    }

    let mut d_z0_d_signal_bin = vec![0.0_f64; n_bins];
    let mut d_z0_d_background_bin = vec![0.0_f64; n_bins];
    for j in 0..n_bins {
        if sig_nom_bin[j] > 0.0 {
            d_z0_d_signal_bin[j] = sig_weighted_dz[j] / sig_nom_bin[j];
        } else if sig_cells_in_bin[j].len() == 1 {
            let c = sig_cells_in_bin[j][0];
            if unit_yield_1[c] > 0.0 {
                d_z0_d_signal_bin[j] = d_z0_d_rate[c] / unit_yield_1[c];
            }
        }
        if bkg_nom_bin[j] > 0.0 {
            d_z0_d_background_bin[j] = bkg_weighted_dz[j] / bkg_nom_bin[j];
        } else if bkg_cells_in_bin[j].len() == 1 {
            let c = bkg_cells_in_bin[j][0];
            if unit_yield_1[c] > 0.0 {
                d_z0_d_background_bin[j] = d_z0_d_rate[c] / unit_yield_1[c];
            }
        }
    }

    Ok(ExpectedSignificanceSensitivity {
        z0,
        q0,
        expect_signal,
        bins: model.bins.clone(),
        cells: model.cells.clone(),
        d_z0_d_rate,
        d_q0_d_rate,
        d_z0_d_signal_bin,
        d_z0_d_background_bin,
    })
}

/// Compute exact implicit-differentiation sensitivities of a fitted POI $\hat r$ with respect to
/// all observed bin counts $n_{\text{obs}, b}$ and all cell rates `model.rate[c]` at an already
/// converged global [`FitResult`] (`Wave 5 §6`).
///
/// Solves ONE exact linear system $H_{FF}\lambda = e_{\text{poi}}$ on the non-bound-held free
/// active set $F$, then runs ONE forward-mode `Dual` pass seeded at $\theta^* + \varepsilon\lambda$:
/// - $\partial \hat r / \partial n_{\text{obs}, b} = -D_\lambda(\partial \mathrm{NLL} / \partial n_b) = +\mu_b.\text{d} / \mu_b.\text{v}$
/// - $\partial \hat r / \partial \text{rate}_c = -D_\lambda(\partial \mathrm{NLL} / \partial \text{rate}_c)$
pub fn fit_poi_gradient_at(
    model: &Model,
    fit_res: &FitResult,
    poi_name: Option<&str>,
) -> Result<FitSensitivity, String> {
    let n_all = model.names.len();
    let n_bins = model.bins.len();
    let n_cells = model.cells.len();

    if fit_res.point.len() != n_all {
        return Err(format!(
            "fit_poi_gradient_at: fit point length {} does not match model parameter count {n_all}",
            fit_res.point.len()
        ));
    }

    let resolved_name = poi_name.unwrap_or(&model.poi);
    let poi_idx = model
        .names
        .iter()
        .position(|n| n == resolved_name)
        .ok_or_else(|| format!("fit_poi_gradient: unknown parameter '{resolved_name}'"))?;
    let poi_value = fit_res.point[poi_idx];

    let (nll0, grad0) = model.nll_and_grad(&fit_res.point);
    if !nll0.is_finite() || grad0.iter().any(|g| !g.is_finite()) {
        return Err("fit_poi_gradient: non-finite NLL or gradient at fitted point".into());
    }

    // Active-set mask: exclude model.constant and parameters strictly held at a box bound
    let mut fixed_indices: Vec<usize> = model.constant.clone();
    for (k, &gk) in grad0.iter().enumerate() {
        if fixed_indices.contains(&k) {
            continue;
        }
        let (lo, hi) = model.bounds[k];
        let held = (fit_res.point[k] <= lo + 1e-12 && gk > 0.0)
            || (fit_res.point[k] >= hi - 1e-12 && gk < 0.0);
        if held {
            fixed_indices.push(k);
        }
    }

    // If the POI itself is constant or strictly pinned at an active bound, its local sensitivity is 0
    if fixed_indices.contains(&poi_idx) {
        return Ok(FitSensitivity {
            poi_name: resolved_name.to_string(),
            poi_value,
            bins: model.bins.clone(),
            cells: model.cells.clone(),
            d_poi_d_n_obs: vec![0.0; n_bins],
            d_poi_d_rate: vec![0.0; n_cells],
        });
    }

    // ONE exact Hessian + ONE O(N^2) adjoint linear solve H_FF * lambda = e_poi
    let eh = exact_hessian(model, &fit_res.point, &fixed_indices);
    if !eh.is_finite() {
        return Err("fit_poi_gradient: exact Hessian contains non-finite entries".into());
    }
    let poi_pos = eh.position(poi_idx).ok_or_else(|| {
        format!("fit_poi_gradient: POI '{resolved_name}' missing from active Hessian")
    })?;
    let factored = eh.factor()?;
    if !factored.is_positive_definite {
        return Err(format!(
            "fit_poi_gradient: active Hessian at '{}' = {poi_value:.4} is not positive definite (min_eig = {:.3e})",
            resolved_name, factored.min_eigenvalue
        ));
    }

    let mut rhs = DVector::zeros(eh.dim());
    rhs[poi_pos] = 1.0;
    let lambda_free = factored.solve_vec(&rhs)?;

    let mut lambda_full = vec![0.0_f64; n_all];
    for (pos, &idx) in eh.free_indices.iter().enumerate() {
        lambda_full[idx] = lambda_free[pos];
    }

    // ONE forward-mode Dual pass at theta* + eps * lambda yields ALL B + C derivatives simultaneously!
    let p_dual: Vec<Dual> = (0..n_all)
        .map(|k| Dual::new(fit_res.point[k], lambda_full[k]))
        .collect();

    let mut fwd = YieldForward::<Dual>::default();
    model.eval_yield_forward_into(&p_dual, &mut fwd);

    let mut bb_eval = BbBinEval::<Dual>::default();
    model
        .eval_bb_bins_scalar_into(
            &fwd.nu_b,
            &fwd.t_b,
            &model.n_obs,
            &model.bb_gobs,
            false,
            &mut bb_eval,
        )
        .map_err(|()| {
            "fit_poi_gradient: non-finite or invalid bin expectation during Dual adjoint pass"
                .to_string()
        })?;

    // 1. dr_hat / d(n_obs[j]) = -D_lambda(d NLL / d n_obs[j]) = +mu_j.d / mu_j.v
    let mut d_poi_d_n_obs = Vec::with_capacity(n_bins);
    for j in 0..n_bins {
        if model.channel_mask[j] || bb_eval.bb_pinned_zero[j] {
            d_poi_d_n_obs.push(0.0);
        } else {
            let mu = fwd.nu_b[j] + fwd.t_b[j] * bb_eval.x_b[j];
            if mu.v > 0.0 && mu.v.is_finite() && mu.d.is_finite() {
                d_poi_d_n_obs.push(mu.d / mu.v);
            } else {
                d_poi_d_n_obs.push(0.0);
            }
        }
    }

    // 2. dr_hat / d(rate[i]) = -D_lambda(d NLL / d rate[i])
    let mut d_poi_d_rate = Vec::with_capacity(n_cells);
    for i in 0..n_cells {
        let b = model.cell_bin[i];
        let dv = bb_eval.d_nll_dv[b];
        let dt = bb_eval.d_nll_dt[b];
        let g_nu_dual = if dv.v == 0.0 && dv.d == 0.0 && dt.v == 0.0 && dt.d == 0.0 {
            Dual::ZERO
        } else {
            let d_t = if (dt.v != 0.0 || dt.d != 0.0)
                && model.bb[b]
                && fwd.t_b[b].v > 0.0
                && model.rel_err[i] != 0.0
            {
                let r2 = model.rel_err[i] * model.rel_err[i];
                Dual::new(fwd.nu_c[i].v * r2, fwd.nu_c[i].d * r2) / fwd.t_b[b]
            } else {
                Dual::ZERO
            };
            dv * fwd.shape[i] + dt * d_t
        };
        let m_dual = fwd.f_log[i].exp() * fwd.rp_factor[i] * fwd.scale_vec[i];
        let grad_rate_dual = g_nu_dual * m_dual;
        let sens = -grad_rate_dual.d;
        if !sens.is_finite() {
            return Err(format!(
                "fit_poi_gradient: non-finite rate derivative for cell ({}, {})",
                model.cells[i].0, model.cells[i].1
            ));
        }
        d_poi_d_rate.push(sens);
    }

    Ok(FitSensitivity {
        poi_name: resolved_name.to_string(),
        poi_value,
        bins: model.bins.clone(),
        cells: model.cells.clone(),
        d_poi_d_n_obs,
        d_poi_d_rate,
    })
}

/// Polish a converged fit point with up to 4 exact-Hessian Newton steps driven by the analytic
/// gradient norm (bypassing raw-NLL ULP quantization on high-count models) so `||g_F|| < 1e-12`.
fn polish_stationary_point(model: &Model, point: &mut [f64], extra_fixed: &[usize]) {
    let n_all = model.names.len();
    for _ in 0..4 {
        let (nll, grad) = model.nll_and_grad(point);
        if !nll.is_finite() || grad.iter().any(|g| !g.is_finite()) {
            break;
        }
        let mut fixed: Vec<usize> = model.constant.clone();
        for &k in extra_fixed {
            if !fixed.contains(&k) {
                fixed.push(k);
            }
        }
        for k in 0..n_all {
            if fixed.contains(&k) {
                continue;
            }
            let (lo, hi) = model.bounds[k];
            let held = (point[k] <= lo + 1e-12 && grad[k] > 0.0)
                || (point[k] >= hi - 1e-12 && grad[k] < 0.0);
            if held {
                fixed.push(k);
            }
        }
        let g_inf = (0..n_all)
            .filter(|k| !fixed.contains(k))
            .map(|k| grad[k].abs())
            .fold(0.0_f64, f64::max);
        if g_inf <= 1e-12 {
            break;
        }
        let eh = exact_hessian(model, point, &fixed);
        if !eh.is_finite() || eh.dim() == 0 {
            break;
        }
        let Ok(fact) = eh.factor() else {
            break;
        };
        if !fact.is_positive_definite {
            break;
        }
        let g_vec = DVector::from_column_slice(&eh.grad);
        let Ok(step) = fact.solve_vec(&g_vec) else {
            break;
        };
        let mut cand = point.to_vec();
        let mut clipped = false;
        for (i, &k) in eh.free_indices.iter().enumerate() {
            let (lo, hi) = model.bounds[k];
            let raw = point[k] - step[i];
            let cl = raw.clamp(lo, hi);
            if (cl - raw).abs() > 1e-15 {
                clipped = true;
            }
            cand[k] = cl;
        }
        if clipped {
            break;
        }
        let (nll_c, grad_c) = model.nll_and_grad(&cand);
        if !nll_c.is_finite() || grad_c.iter().any(|g| !g.is_finite()) {
            break;
        }
        let g_inf_c = eh
            .free_indices
            .iter()
            .map(|&k| grad_c[k].abs())
            .fold(0.0_f64, f64::max);
        if g_inf_c < g_inf {
            point.copy_from_slice(&cand);
        } else {
            break;
        }
    }
}

/// Fit `model` unconditionally and compute exact implicit-differentiation gradients of the fitted
/// parameter of interest `poi_name` (defaulting to `model.poi` when `None`) with respect to every
/// bin's observed count $n_{\text{obs}, b}$ and every cell's rate `model.rate[c]` (`Wave 5 §6`).
pub fn fit_poi_gradient(model: &Model, poi_name: Option<&str>) -> Result<FitSensitivity, String> {
    let mut best = fit_with(model, &[], None, 1e-14, 80, &crate::quiet)?;
    let poi_idx = match poi_name {
        Some(name) => model
            .names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| format!("fit_poi_gradient: unknown parameter '{name}'"))?,
        None => model.primary_poi(),
    };
    let (lo, hi) = model.bounds[poi_idx];
    if lo <= 0.0 && 0.0 <= hi && model.initial[poi_idx].abs() > 1e-12 {
        let mut alt_start = model.initial.clone();
        alt_start[poi_idx] = 0.0;
        if let Ok(alt) = fit_with(model, &[], Some(&alt_start), 1e-14, 80, &crate::quiet) {
            if alt.nll.is_finite() && (!best.nll.is_finite() || alt.nll < best.nll - 1e-12) {
                best = alt;
            }
        }
    }
    if !best.nll.is_finite() {
        return Err("fit_poi_gradient: global fit failed with non-finite NLL".into());
    }
    polish_stationary_point(model, &mut best.point, &[]);
    fit_poi_gradient_at(model, &best, poi_name)
}
