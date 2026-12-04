//! Orthogonal global-observable impacts (`RABBIT` / `SMP-23-002`, *EPJC* 84 (2024) 593) and
//! blind-safe masked-channel post-fit derived observable propagation (`G3.05`).
//!
//! ## Orthogonal Global-Observable Impacts
//!
//! At the MLE $(\hat\theta, \hat{\mathbf{x}})$, partitioning the full model Hessian into data
//! curvature and auxiliary-constraint precision $H_{\text{full}} = H_{\text{data}} + P_{\text{aux}}$
//! and solving a **single adjoint linear system** $H_{\text{prof}} \mathbf{u}_p = \mathbf{e}_p$
//! (from a dense covariance matrix if available, or matrix-free via [`crate::krylov::hinv_solve`]
//! on mega-scale models) yields the exact orthogonal variance decomposition:
//!
//! $$\sigma_{p,\text{total}}^2 = \Delta_{p,\text{stat}}^2 + \sum_{k \in \text{nuis}} \Delta_{p,k}^2 + \sum_{b \in \text{BB}} \Delta_{p,\text{BB},b}^2 + \sum_{c \in \text{constr}} \Delta_{p,c}^2,$$
//!
//! where:
//! - Gaussian / bifurcated-Gaussian nuisances: $\Delta_{p,k} = u_{p,k} / \sigma_k$,
//! - Poisson nuisances (`gmN`, per-process MC stats): $\Delta_{p,k} = u_{p,k} \sqrt{g_k} / \hat\theta_k$,
//! - Profiled Barlow–Beeston-lite bins: $\Delta_{p,\text{BB},b} = \mathbf{u}_p^\top \frac{\partial \hat x_b}{\partial \theta}$,
//! - Group impacts add **strictly in quadrature**: $\Delta_{p,G} = \sqrt{\sum_{k \in G} \Delta_{p,k}^2}$.
//!
//! ## Masked-Channel Derived Observable Propagation
//!
//! [`propagate_masked_observables`] evaluates arbitrary derived observables (channel totals,
//! per-process yields in masked signal regions, cross-channel ratios such as $\sigma_{\text{SR}}/\sigma_{\text{CR}}$,
//! and arbitrary differentiable [`crate::formula::Expr`] functions of parameters and yields) with:
//! - Exact analytic Jacobians across all [`Model`] features (`lnN`, `rateParam`, `formulas`,
//!   `YieldScale::Param`/`Expr`, `Template` morphing, `cell_stats`),
//! - Exact $\theta$–$x_b$ Barlow–Beeston-lite Schur cross-covariance, and
//! - Strict blinding on masked channels (`model.channel_mask[b] == true`), never reading
//!   `model.n_obs[b]` (resolving `REV-STAT-02`).

use std::collections::HashSet;

use nalgebra::DMatrix;
use serde_json::{json, Map, Value};

use crate::diagnostics::full_covariance;
use crate::fit::FitResult;
use crate::formula::Expr;
use crate::krylov::{directional_decomposition, hinv_solve, KrylovFitResult};
use crate::model::{Coefficients, Model, TemplateMode, YieldScale};
use crate::pyfmt::g;

// ============================================================================
// Orthogonal Global-Observable Impacts (`RABBIT` / `SMP-23-002`)
// ============================================================================

/// One orthogonal global-observable impact entry on a target POI.
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalImpactEntry {
    /// Parameter, BB-lite bin (`prop_bin*`), or formula-constraint name.
    pub name: String,
    /// Constraint source kind: `"Gaussian"`, `"AsymmetricGaussian"`, `"Poisson"`,
    /// `"BarlowBeeston"`, or `"FormulaConstraint"`.
    pub kind: String,
    /// Signed orthogonal global-observable impact $\Delta_{p,k} = \frac{\partial\hat\theta_p}{\partial\tilde\theta_k}\sigma_{\tilde\theta_k}$.
    pub impact: f64,
    /// Magnitude $|\Delta_{p,k}|$.
    pub abs_impact: f64,
    /// Fraction of total POI variance $\Delta_{p,k}^2 / \sigma_{p,\text{total}}^2$.
    pub variance_fraction: f64,
    /// Datacard nuisance groups containing this entry (plus `"autoMCStats"` for BB-lite bins).
    pub groups: Vec<String>,
    /// Auxiliary global observable standard deviation $\sigma_{\tilde\theta_k}$.
    pub gobs_sigma: f64,
    /// Post-fit parameter value (or profiled $\hat x_b$ for BB-lite bins).
    pub value: f64,
    /// Post-fit Hesse conditional impact $\Sigma_{pk}/\sqrt{\Sigma_{kk}}$ when dense covariance is supplied.
    pub conditional_impact: Option<f64>,
}

impl GlobalImpactEntry {
    /// Serialize to JSON.
    pub fn to_json(&self) -> Value {
        let mut obj = Map::new();
        obj.insert("name".into(), json!(self.name));
        obj.insert("kind".into(), json!(self.kind));
        obj.insert("impact".into(), json!(self.impact));
        obj.insert("abs_impact".into(), json!(self.abs_impact));
        obj.insert("variance_fraction".into(), json!(self.variance_fraction));
        obj.insert("groups".into(), json!(self.groups));
        obj.insert("gobs_sigma".into(), json!(self.gobs_sigma));
        obj.insert("value".into(), json!(self.value));
        if let Some(ci) = self.conditional_impact {
            obj.insert("conditional_impact".into(), json!(ci));
        }
        Value::Object(obj)
    }
}

/// Exact additive group impact $\Delta_{p,G} = \sqrt{\sum_{k \in G} \Delta_{p,k}^2}$.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupImpact {
    /// Group name (from `Model::groups`, `"data_stat"`, or `"autoMCStats"`).
    pub name: String,
    /// Exact quadrature sum of member orthogonal impacts.
    pub impact: f64,
    /// Fraction of total POI variance $\Delta_{p,G}^2 / \sigma_{p,\text{total}}^2$.
    pub variance_fraction: f64,
    /// Number of orthogonal global-observable terms summed in this group.
    pub n_terms: usize,
}

impl GroupImpact {
    /// Serialize to JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "name": self.name,
            "impact": self.impact,
            "variance_fraction": self.variance_fraction,
            "n_terms": self.n_terms,
        })
    }
}

/// Complete orthogonal global-observable variance breakdown for one target POI.
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalObservableImpacts {
    /// Target POI name.
    pub poi: String,
    /// Best-fit value $\hat\theta_p$ of the target POI.
    pub poi_value: f64,
    /// Total Hesse 1-sigma uncertainty $\sigma_{p,\text{total}} = \sqrt{(H_{\text{prof}}^{-1})_{pp}}$.
    pub poi_error: f64,
    /// Data statistical uncertainty $\Delta_{p,\text{stat}} = \sqrt{\max(0, \mathbf{v}_p^\top H_{\text{data}} \mathbf{v}_p)}$.
    pub data_stat: f64,
    /// Signed exact data-Hessian variance $\mathbf{v}_p^\top H_{\text{data}} \mathbf{v}_p$ (closes identically to `poi_error^2`).
    pub data_stat_variance: f64,
    /// RABBIT expected-Fisher data statistical uncertainty $\sqrt{\mathbf{v}_p^\top J_{\text{data}} \mathbf{v}_p}$
    /// (equals `data_stat` identically on Asimov datasets).
    pub data_stat_fisher: f64,
    /// RABBIT sandwich total uncertainty $\sqrt{\Delta_{\text{stat,Fisher}}^2 + \sum \Delta_{\text{nuis}}^2 + \sum \Delta_{\text{BB}}^2 + \sum \Delta_{\text{fc}}^2}$.
    pub poi_error_sandwich: f64,
    /// Total constrained-nuisance impact $\sqrt{\sum_{k \in \text{nuis}} \Delta_{p,k}^2}$.
    pub total_nuisance_syst: f64,
    /// Total Barlow–Beeston-lite MC-statistics impact $\sqrt{\sum_{b \in \text{BB}} \Delta_{p,\text{BB},b}^2}$.
    pub total_bb_mc_stat: f64,
    /// Total formula-constraint (`constr`) impact $\sqrt{\sum_{c} \Delta_{p,c}^2}$.
    pub total_formula_constr: f64,
    /// Exact signed second-order curvature remainder $\sum_{b \in \text{pinned}} (x_{\text{pin},b} - g_b)(u_p^\top \nabla^2 x_{\text{pin},b} u_p)$
    /// from zero-count pinned Barlow–Beeston-lite bins (`0.0` when no BB-lite bins are pinned).
    pub bb_pinned_curvature_remainder: f64,
    /// Quadrature closure residual $|\Delta_{\text{stat}}^2 + \sum \Delta_{\text{nuis}}^2 + \sum \Delta_{\text{BB}}^2 + \sum \Delta_{\text{fc}}^2 + R_{\text{BB,pin}} - \sigma_{p,\text{total}}^2|$.
    pub closure_residual: f64,
    /// Individual constrained nuisance impacts (Gaussian, bifurcated Gaussian, Poisson), sorted by `abs_impact` descending.
    pub nuisances: Vec<GlobalImpactEntry>,
    /// Individual Barlow–Beeston-lite bin impacts (`prop_bin*`), sorted by `abs_impact` descending.
    pub bb_impacts: Vec<GlobalImpactEntry>,
    /// Individual formula-constraint (`constr`) impacts, sorted by `abs_impact` descending.
    pub formula_constraints: Vec<GlobalImpactEntry>,
    /// Exact additive group impact breakdown.
    pub groups: Vec<GroupImpact>,
    /// Adjoint vector $\mathbf{u}_p = H_{\text{free}}^{-1} \mathbf{e}_p$ (length `Model::names.len()`).
    pub adjoint: Vec<f64>,
    /// Diagnostic warnings (e.g. when the target POI sits on an active box bound at the best fit).
    pub warnings: Vec<String>,
}

impl GlobalObservableImpacts {
    /// Look up the exact quadrature impact of a named group.
    pub fn group_impact(&self, name: &str) -> Option<f64> {
        self.groups
            .iter()
            .find(|g| g.name == name)
            .map(|g| g.impact)
    }

    /// Compute the exact additive quadrature impact $\sqrt{\sum_{k \in S} \Delta_{p,k}^2}$
    /// for an arbitrary subset of nuisance, BB-lite, or formula-constraint names.
    pub fn custom_group_impact(&self, members: &[&str]) -> f64 {
        let wanted: HashSet<&str> = members.iter().copied().collect();
        let var: f64 = self
            .nuisances
            .iter()
            .chain(&self.bb_impacts)
            .chain(&self.formula_constraints)
            .filter(|e| wanted.contains(e.name.as_str()))
            .map(|e| e.impact * e.impact)
            .sum();
        var.sqrt()
    }

    /// Serialize the full orthogonal global-observable impact breakdown to JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "method": "global_observable",
            "poi": self.poi,
            "poi_value": self.poi_value,
            "poi_error": self.poi_error,
            "poi_error_sandwich": self.poi_error_sandwich,
            "data_stat": self.data_stat,
            "data_stat_variance": self.data_stat_variance,
            "data_stat_fisher": self.data_stat_fisher,
            "total_nuisance_syst": self.total_nuisance_syst,
            "total_bb_mc_stat": self.total_bb_mc_stat,
            "total_formula_constr": self.total_formula_constr,
            "bb_pinned_curvature_remainder": self.bb_pinned_curvature_remainder,
            "closure_residual": self.closure_residual,
            "warnings": self.warnings,
            "groups": self.groups.iter().map(GroupImpact::to_json).collect::<Vec<_>>(),
            "nuisances": self.nuisances.iter().map(GlobalImpactEntry::to_json).collect::<Vec<_>>(),
            "bb_impacts": self.bb_impacts.iter().map(GlobalImpactEntry::to_json).collect::<Vec<_>>(),
            "formula_constraints": self.formula_constraints.iter().map(GlobalImpactEntry::to_json).collect::<Vec<_>>(),
        })
    }

    /// Format a human-readable summary table showing total error, quadrature breakdown,
    /// group impacts, and the `top` largest individual global-observable impacts (`None` = all).
    pub fn summary_table(&self, top: Option<usize>) -> String {
        let mut lines = Vec::new();
        for w in &self.warnings {
            lines.push(format!("WARNING: {w}"));
        }
        lines.push(format!(
            "Global-Observable Impacts on {}: {} ± {} (stat {}, nuis {}, BB-MC {}, closure {})",
            self.poi,
            g(self.poi_value, 4),
            g(self.poi_error, 4),
            g(self.data_stat, 4),
            g(self.total_nuisance_syst, 4),
            g(self.total_bb_mc_stat, 4),
            g(self.closure_residual, 3),
        ));
        if self.bb_pinned_curvature_remainder.abs() > 1e-12 {
            lines.push(format!(
                "  (pinned BB-lite 2nd-order curvature remainder: {:+.5})",
                self.bb_pinned_curvature_remainder
            ));
        }
        if !self.groups.is_empty() {
            lines.push("Groups (exact quadrature):".into());
            for gr in &self.groups {
                lines.push(format!(
                    "  {:32} {:10.5}  ({:5.1}% var, {} terms)",
                    gr.name,
                    gr.impact,
                    100.0 * gr.variance_fraction,
                    gr.n_terms
                ));
            }
        }
        let mut all_entries: Vec<&GlobalImpactEntry> = self
            .nuisances
            .iter()
            .chain(&self.bb_impacts)
            .chain(&self.formula_constraints)
            .collect();
        all_entries.sort_by(|a, b| b.abs_impact.total_cmp(&a.abs_impact));
        let limit = top.unwrap_or(all_entries.len()).min(all_entries.len());
        if limit > 0 {
            lines.push(format!("Top {limit} global-observable impacts:"));
            for e in &all_entries[..limit] {
                lines.push(format!(
                    "  {:36} {:+10.5}  ({:5.1}% var)  [{}]",
                    e.name,
                    e.impact,
                    100.0 * e.variance_fraction,
                    e.kind
                ));
            }
        }
        lines.join("\n")
    }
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

/// Extract adjoint vector $\mathbf{u}_p = \Sigma_{\theta\theta} \mathbf{e}_p$ from either a dense
/// covariance matrix (full `N x N` or free-subspace `n_free x n_free`) or a single matrix-free
/// PCG solve [`crate::krylov::hinv_solve`] when `covariance` is `None`.
fn solve_adjoint(
    model: &Model,
    params: &[f64],
    fixed: &[usize],
    is_fixed: &[bool],
    free: &[usize],
    covariance: Option<&DMatrix<f64>>,
    poi_idx: usize,
) -> Result<(Vec<f64>, Option<Vec<f64>>), String> {
    let n = model.names.len();
    if is_fixed[poi_idx] {
        return Err(format!(
            "global_observable_impacts: target POI '{}' is fixed/constant",
            model.names[poi_idx]
        ));
    }
    if let Some(cov) = covariance {
        if cov.nrows() == n && cov.ncols() == n {
            let mut u = vec![0.0; n];
            let mut diag = vec![0.0; n];
            for k in 0..n {
                if !is_fixed[k] {
                    let v = cov[(k, poi_idx)];
                    if !v.is_finite() {
                        return Err(format!(
                            "global_observable_impacts: non-finite covariance entry at ({k}, {poi_idx})"
                        ));
                    }
                    u[k] = v;
                    diag[k] = cov[(k, k)];
                }
            }
            return Ok((u, Some(diag)));
        }
        if cov.nrows() == free.len() && cov.ncols() == free.len() {
            let Some(poi_pos) = free.iter().position(|&k| k == poi_idx) else {
                return Ok((vec![0.0; n], None));
            };
            let mut u = vec![0.0; n];
            let mut diag = vec![0.0; n];
            for (r, &k) in free.iter().enumerate() {
                let v = cov[(r, poi_pos)];
                if !v.is_finite() {
                    return Err(format!(
                        "global_observable_impacts: non-finite free covariance entry at ({r}, {poi_pos})"
                    ));
                }
                u[k] = v;
                diag[k] = cov[(r, r)];
            }
            return Ok((u, Some(diag)));
        }
        return Err(format!(
            "global_observable_impacts: covariance shape {}x{} matches neither full ({n}x{n}) nor free ({}x{}) parameter counts",
            cov.nrows(),
            cov.ncols(),
            free.len(),
            free.len()
        ));
    }

    // Matrix-free single PCG solve H_free * u_p = e_p
    let mut rhs = vec![0.0; n];
    rhs[poi_idx] = 1.0;
    let max_iter = (2 * free.len()).clamp(150, 4000);
    let pcg = hinv_solve(model, params, fixed, &rhs, 1e-11, max_iter)?;
    if pcg.negative_curvature {
        return Err(format!(
            "global_observable_impacts: Hessian is not positive definite along POI '{}'",
            model.names[poi_idx]
        ));
    }
    if !pcg.converged {
        return Err(format!(
            "global_observable_impacts: PCG adjoint solve did not converge for POI '{}' (iters={}, rel_res={:.3e})",
            model.names[poi_idx], pcg.iterations, pcg.relative_residual
        ));
    }
    Ok((pcg.solution, None))
}

/// Compute exact orthogonal global-observable impacts (`RABBIT` / `SMP-23-002`) on target POI `poi`
/// at parameter vector `params`.
///
/// - Pass `covariance: Some(&cov)` (either full `N x N` from [`crate::diagnostics::full_covariance`]
///   or free-subspace `n_free x n_free` from [`FitResult::covariance`]) to reuse an existing dense
///   Hessian inverse with zero linear solves.
/// - Pass `covariance: None` on mega-scale models to solve the single adjoint system
///   $H_{\text{free}} \mathbf{u}_p = \mathbf{e}_p$ completely matrix-free via [`crate::krylov::hinv_solve`].
pub fn global_observable_impacts(
    model: &Model,
    params: &[f64],
    fixed: &[usize],
    covariance: Option<&DMatrix<f64>>,
    poi: &str,
) -> Result<GlobalObservableImpacts, String> {
    let n = model.names.len();
    if params.len() != n {
        return Err(format!(
            "global_observable_impacts: params length {} does not match model parameter count {n}",
            params.len()
        ));
    }
    let poi_idx = model
        .names
        .iter()
        .position(|name| name == poi)
        .ok_or_else(|| format!("global_observable_impacts: unknown parameter '{poi}'"))?;

    // EXT-43.10: validate every user-specified group member name against the model's parameters,
    // active BB-lite bin parameters, and formula constraints so typos never produce silent empty groups.
    if !model.groups.is_empty() {
        let mut known_members: HashSet<&str> = HashSet::new();
        for name in &model.names {
            known_members.insert(name.as_str());
        }
        for (b, &has_bb) in model.bb.iter().enumerate() {
            if has_bb {
                if let Some(bb_name) = model.bb_names.get(b) {
                    if !bb_name.is_empty() {
                        known_members.insert(bb_name.as_str());
                    }
                }
            }
        }
        for fc in &model.formula_constraints {
            known_members.insert(fc.name.as_str());
        }
        for (gname, members) in &model.groups {
            if members.is_empty() {
                return Err(format!(
                    "global_observable_impacts: nuisance group '{gname}' matched no parameters"
                ));
            }
            for member in members {
                if !known_members.contains(member.as_str()) {
                    return Err(format!(
                        "global_observable_impacts: nuisance group '{gname}' references unknown member '{member}'"
                    ));
                }
            }
        }
    }

    let is_fixed = build_fixed_mask(model, fixed);
    let free: Vec<usize> = (0..n).filter(|&k| !is_fixed[k]).collect();
    let (u_p, postfit_diag) =
        solve_adjoint(model, params, fixed, &is_fixed, &free, covariance, poi_idx)?;

    let total_var = u_p[poi_idx];
    let poi_error = total_var.max(0.0).sqrt();
    let inv_total_var = if total_var > 0.0 { 1.0 / total_var } else { 0.0 };

    // Single O(nnz) forward-over-reverse pass along u_p gives:
    //  - exact data-Hessian quadratic form v_p^T H_data v_p
    //  - RABBIT expected-Fisher data variance v_p^T J_data v_p
    //  - exact BB-lite impacts dx_b = (d x_hat_b / d theta) . u_p for every bin b (active & pinned)
    //  - exact formula-constraint directional derivatives
    let decomp = directional_decomposition(model, params, &u_p);

    let mut warnings = Vec::new();
    let (poi_lo, poi_hi) = model.bounds[poi_idx];
    let poi_val = params[poi_idx];
    let poi_grad = decomp.grad[poi_idx];
    if (poi_lo.is_finite() && poi_val <= poi_lo + 1e-12 && poi_grad > 0.0)
        || (poi_hi.is_finite() && poi_val >= poi_hi - 1e-12 && poi_grad < 0.0)
    {
        warnings.push(format!(
            "POI '{poi}' sits on its bound ({}) at the best fit; impacts are evaluated along the unconstrained local Hessian tangent",
            g(poi_val, 6)
        ));
    }

    let groups_of = |name: &str| -> Vec<String> {
        model
            .groups
            .iter()
            .filter(|(_, members)| members.iter().any(|m| m == name))
            .map(|(gname, _)| gname.clone())
            .collect()
    };

    let mut nuisances = Vec::new();
    let mut nuis_var_sum = 0.0;

    // 1. Gaussian / bifurcated-Gaussian constraints
    for c in &model.constraints {
        if model.is_constraint_ignored(c.index) {
            continue;
        }
        let k = c.index;
        let sigma = if params[k] >= model.gobs[k] {
            c.sigma_up
        } else {
            c.sigma_down
        };
        let impact = if sigma > 0.0 { u_p[k] / sigma } else { 0.0 };
        let var = impact * impact;
        nuis_var_sum += var;
        let conditional_impact = postfit_diag.as_ref().and_then(|d| {
            let v = d[k];
            (v > 0.0 && v.is_finite()).then(|| u_p[k] / v.sqrt())
        });
        let name = model.names[k].clone();
        nuisances.push(GlobalImpactEntry {
            groups: groups_of(&name),
            name,
            kind: if c.is_asymmetric() {
                "AsymmetricGaussian".into()
            } else {
                "Gaussian".into()
            },
            impact,
            abs_impact: impact.abs(),
            variance_fraction: var * inv_total_var,
            gobs_sigma: sigma,
            value: params[k],
            conditional_impact,
        });
    }

    // 2. Poisson constraints (gmN & per-process MC statistics)
    for &k in &model.poisson {
        if model.is_constraint_ignored(k) {
            continue;
        }
        let g_obs = model.gobs[k];
        let gobs_sigma = g_obs.max(0.0).sqrt();
        let impact = if params[k] > 0.0 && g_obs > 0.0 {
            u_p[k] * gobs_sigma / params[k]
        } else {
            0.0
        };
        let var = impact * impact;
        nuis_var_sum += var;
        let conditional_impact = postfit_diag.as_ref().and_then(|d| {
            let v = d[k];
            (v > 0.0 && v.is_finite()).then(|| u_p[k] / v.sqrt())
        });
        let name = model.names[k].clone();
        nuisances.push(GlobalImpactEntry {
            groups: groups_of(&name),
            name,
            kind: "Poisson".into(),
            impact,
            abs_impact: impact.abs(),
            variance_fraction: var * inv_total_var,
            gobs_sigma,
            value: params[k],
            conditional_impact,
        });
    }

    // 3. Profiled Barlow–Beeston-lite bin parameters (both interior active bins and zero-count pinned bins, EXT-25)
    let mut bb_impacts = Vec::new();
    let mut bb_var_sum = 0.0;
    for b in 0..model.bins.len() {
        if !model.bb[b] {
            continue;
        }
        let impact = if decomp.bb_active[b] || decomp.bb_pinned_zero[b] {
            decomp.bb_dx[b]
        } else {
            0.0
        };
        let var = impact * impact;
        bb_var_sum += var;
        let name = model.bb_names[b].clone();
        let mut grps = groups_of(&name);
        if !grps.iter().any(|g| g == "autoMCStats") {
            grps.push("autoMCStats".into());
        }
        bb_impacts.push(GlobalImpactEntry {
            name,
            kind: "BarlowBeeston".into(),
            impact,
            abs_impact: impact.abs(),
            variance_fraction: var * inv_total_var,
            groups: grps,
            gobs_sigma: 1.0,
            value: decomp.bb_x[b],
            conditional_impact: None,
        });
    }

    // 4. Formula constraints (`constr`)
    let mut formula_constraints = Vec::new();
    let mut fc_var_sum = 0.0;
    for (ci, fc) in model.formula_constraints.iter().enumerate() {
        let impact = decomp.fc_directional_derivs[ci] / fc.sigma;
        let var = impact * impact;
        fc_var_sum += var;
        formula_constraints.push(GlobalImpactEntry {
            groups: groups_of(&fc.name),
            name: fc.name.clone(),
            kind: "FormulaConstraint".into(),
            impact,
            abs_impact: impact.abs(),
            variance_fraction: var * inv_total_var,
            gobs_sigma: fc.sigma,
            value: decomp.fc_values[ci],
            conditional_impact: None,
        });
    }

    // Sort individual lists by |impact| descending
    nuisances.sort_by(|a, b| b.abs_impact.total_cmp(&a.abs_impact));
    bb_impacts.sort_by(|a, b| b.abs_impact.total_cmp(&a.abs_impact));
    formula_constraints.sort_by(|a, b| b.abs_impact.total_cmp(&a.abs_impact));

    let data_stat_variance = decomp.data_hessian_quad;
    let data_stat = data_stat_variance.max(0.0).sqrt();
    let data_stat_fisher = decomp.data_fisher_var.max(0.0).sqrt();
    let total_nuisance_syst = nuis_var_sum.sqrt();
    let total_bb_mc_stat = bb_var_sum.sqrt();
    let total_formula_constr = fc_var_sum.sqrt();
    let bb_pinned_curvature_remainder = decomp.bb_pinned_curvature_remainder;

    let sum_var = data_stat_variance
        + nuis_var_sum
        + bb_var_sum
        + fc_var_sum
        + bb_pinned_curvature_remainder;
    let closure_residual = (sum_var - total_var).abs();
    let poi_error_sandwich = (decomp.data_fisher_var + nuis_var_sum + bb_var_sum + fc_var_sum)
        .max(0.0)
        .sqrt();

    // 5. Exact additive group impacts
    let mut groups = Vec::new();
    groups.push(GroupImpact {
        name: "data_stat".into(),
        impact: data_stat,
        variance_fraction: data_stat_variance * inv_total_var,
        n_terms: model.channel_mask.iter().filter(|&&m| !m).count(),
    });
    for (gname, members) in &model.groups {
        let member_set: HashSet<&str> = members.iter().map(String::as_str).collect();
        let mut g_var = 0.0;
        let mut count = 0;
        for e in nuisances
            .iter()
            .chain(&bb_impacts)
            .chain(&formula_constraints)
        {
            if member_set.contains(e.name.as_str()) {
                g_var += e.impact * e.impact;
                count += 1;
            }
        }
        groups.push(GroupImpact {
            name: gname.clone(),
            impact: g_var.sqrt(),
            variance_fraction: g_var * inv_total_var,
            n_terms: count,
        });
    }
    if !bb_impacts.is_empty() && !groups.iter().any(|gr| gr.name == "autoMCStats") {
        groups.push(GroupImpact {
            name: "autoMCStats".into(),
            impact: total_bb_mc_stat,
            variance_fraction: bb_var_sum * inv_total_var,
            n_terms: bb_impacts.len(),
        });
    }

    Ok(GlobalObservableImpacts {
        poi: poi.to_string(),
        poi_value: params[poi_idx],
        poi_error,
        data_stat,
        data_stat_variance,
        data_stat_fisher,
        poi_error_sandwich,
        total_nuisance_syst,
        total_bb_mc_stat,
        total_formula_constr,
        bb_pinned_curvature_remainder,
        closure_residual,
        nuisances,
        bb_impacts,
        formula_constraints,
        groups,
        adjoint: u_p,
        warnings,
    })
}

/// Convenience wrapper computing [`global_observable_impacts`] directly from a dense [`FitResult`].
/// Conditions out non-POI parameters held at a bound (`fit.at_bound`) while keeping the target POI
/// active along its unconstrained local Hessian tangent when the POI sits on its bound (`EXT-24`),
/// refusing non-converged fits loudly and falling back to matrix-free PCG if `fit.covariance` is
/// zeroed on the target POI or non-finite.
pub fn global_observable_impacts_from_fit(
    model: &Model,
    fit: &FitResult,
    poi: &str,
) -> Result<GlobalObservableImpacts, String> {
    if !fit.converged {
        return Err(format!(
            "global_observable_impacts_from_fit: fit did not converge ({})",
            fit.message
        ));
    }
    let poi_idx = model
        .names
        .iter()
        .position(|name| name == poi)
        .ok_or_else(|| format!("global_observable_impacts: unknown parameter '{poi}'"))?;
    if !fit.names.iter().any(|n| n == poi) {
        return Err(format!(
            "global_observable_impacts: target POI '{poi}' is fixed/constant in the fit"
        ));
    }
    let poi_at_bound = fit.at_bound.iter().any(|n| n == poi);
    let mut fixed = Vec::new();
    for (k, name) in model.names.iter().enumerate() {
        if k == poi_idx {
            continue;
        }
        if !fit.names.contains(name) || fit.at_bound.contains(name) {
            fixed.push(k);
        }
    }
    let cov = full_covariance(model, fit);
    // When `poi` sits at a bound, `fit.covariance` and `full_covariance` zero the POI row/col
    // (`EXT-26`); fall back to a matrix-free PCG solve with `poi` kept active so we compute the
    // exact unconstrained local Hessian tangent rather than all-zero impacts (`EXT-24`).
    let cov_opt = (!poi_at_bound
        && cov.iter().all(|v| v.is_finite())
        && cov[(poi_idx, poi_idx)] > 0.0)
        .then_some(&cov);
    let mut res = global_observable_impacts(model, &fit.point, &fixed, cov_opt, poi)?;
    if poi_at_bound && res.warnings.is_empty() {
        res.warnings.push(format!(
            "POI '{poi}' sits on its bound ({}) at the best fit; impacts are evaluated along the unconstrained local Hessian tangent",
            g(fit.point[poi_idx], 6)
        ));
    }
    Ok(res)
}

/// Convenience wrapper computing [`global_observable_impacts`] matrix-free directly from a
/// [`KrylovFitResult`] (using a single PCG solve, zero $N \times N$ allocation). Refuses
/// non-converged fits loudly and keeps the target POI active even when it sits on its bound (`EXT-24`).
pub fn global_observable_impacts_from_krylov(
    model: &Model,
    fit: &KrylovFitResult,
    poi: &str,
) -> Result<GlobalObservableImpacts, String> {
    if !fit.converged {
        return Err(format!(
            "global_observable_impacts_from_krylov: Krylov fit did not converge ({})",
            fit.message
        ));
    }
    let poi_idx = model
        .names
        .iter()
        .position(|name| name == poi)
        .ok_or_else(|| format!("global_observable_impacts: unknown parameter '{poi}'"))?;
    if !fit.names.iter().any(|n| n == poi) {
        return Err(format!(
            "global_observable_impacts: target POI '{poi}' is fixed/constant in the fit"
        ));
    }
    let poi_at_bound = fit.at_bound.iter().any(|n| n == poi);
    let mut fixed = Vec::new();
    for (k, name) in model.names.iter().enumerate() {
        if k == poi_idx {
            continue;
        }
        if !fit.names.contains(name) || fit.at_bound.contains(name) {
            fixed.push(k);
        }
    }
    let mut res = global_observable_impacts(model, &fit.point, &fixed, None, poi)?;
    if poi_at_bound && res.warnings.is_empty() {
        res.warnings.push(format!(
            "POI '{poi}' sits on its bound ({}) at the best fit; impacts are evaluated along the unconstrained local Hessian tangent",
            g(fit.point[poi_idx], 6)
        ));
    }
    Ok(res)
}

// ============================================================================
// Masked-Channel Post-Fit Derived Observable Propagation (`REV-STAT-02` / `G3.05`)
// ============================================================================

/// An argument `@i` supplied to [`DerivedObservableSpec::Expr`].
#[derive(Debug, Clone)]
pub enum ObservableArg {
    /// Model parameter by name (in `Model::names`).
    Param(String),
    /// Another derived observable (yield, channel total, ratio, etc.).
    Observable(Box<DerivedObservableSpec>),
}

/// Specification of a derived post-fit observable to propagate with exact analytic Jacobians,
/// full post-fit covariance, exact BB-lite $\theta$–$x_b$ Schur cross-covariance, and strict
/// blind safety on masked channels.
#[derive(Debug, Clone)]
pub enum DerivedObservableSpec {
    /// Sum of expected yields across all bins of `channel` (matching `Model::channel_of` or `Model::bins`),
    /// filtered by `include_signal` / `include_background`.
    ChannelTotal {
        name: String,
        channel: String,
        include_signal: bool,
        include_background: bool,
    },
    /// Integrated expected yield of `process` across all bins of `channel` (including its BB-lite share).
    ProcessYield {
        name: String,
        channel: String,
        process: String,
    },
    /// Expected yield of a single expanded bin `bin` (matching `Model::bins`), filtered by signal/background.
    BinTotal {
        name: String,
        bin: String,
        include_signal: bool,
        include_background: bool,
    },
    /// Exact ratio `numerator / denominator` of two derived observables (e.g. $\sigma_{\text{SR}}/\sigma_{\text{CR}}$).
    Ratio {
        name: String,
        numerator: Box<DerivedObservableSpec>,
        denominator: Box<DerivedObservableSpec>,
    },
    /// Arbitrary differentiable [`Expr`] over model parameters and/or other derived observables.
    Expr {
        name: String,
        expr: Expr,
        args: Vec<ObservableArg>,
    },
}

impl DerivedObservableSpec {
    /// Total expected yield (signal + background) in `channel`.
    pub fn channel_total(name: impl Into<String>, channel: impl Into<String>) -> Self {
        Self::ChannelTotal {
            name: name.into(),
            channel: channel.into(),
            include_signal: true,
            include_background: true,
        }
    }

    /// Total background yield in `channel`.
    pub fn channel_background(name: impl Into<String>, channel: impl Into<String>) -> Self {
        Self::ChannelTotal {
            name: name.into(),
            channel: channel.into(),
            include_signal: false,
            include_background: true,
        }
    }

    /// Total signal yield in `channel`.
    pub fn channel_signal(name: impl Into<String>, channel: impl Into<String>) -> Self {
        Self::ChannelTotal {
            name: name.into(),
            channel: channel.into(),
            include_signal: true,
            include_background: false,
        }
    }

    /// Per-process integrated yield in `channel`.
    pub fn process_yield(
        name: impl Into<String>,
        channel: impl Into<String>,
        process: impl Into<String>,
    ) -> Self {
        Self::ProcessYield {
            name: name.into(),
            channel: channel.into(),
            process: process.into(),
        }
    }

    /// Exact ratio `numerator / denominator`.
    pub fn ratio(
        name: impl Into<String>,
        numerator: DerivedObservableSpec,
        denominator: DerivedObservableSpec,
    ) -> Self {
        Self::Ratio {
            name: name.into(),
            numerator: Box::new(numerator),
            denominator: Box::new(denominator),
        }
    }

    /// User-supplied differentiable expression over parameters and/or yields.
    pub fn expr(name: impl Into<String>, expr: Expr, args: Vec<ObservableArg>) -> Self {
        Self::Expr {
            name: name.into(),
            expr,
            args,
        }
    }

    /// Display name of this derived observable.
    pub fn name(&self) -> &str {
        match self {
            Self::ChannelTotal { name, .. }
            | Self::ProcessYield { name, .. }
            | Self::BinTotal { name, .. }
            | Self::Ratio { name, .. }
            | Self::Expr { name, .. } => name,
        }
    }
}

/// Propagated central value and uncertainty breakdown for one derived observable.
#[derive(Debug, Clone, PartialEq)]
pub struct PropagatedObservable {
    /// Observable name.
    pub name: String,
    /// Post-fit central value.
    pub value: f64,
    /// Total 1-sigma post-fit uncertainty (combining correlated parameter + BB-lite Schur + residual MC-stat).
    pub error: f64,
    /// Parameter-covariance contribution $\sqrt{\mathbf{J}_{\text{eff}}^\top \Sigma_{\theta\theta} \mathbf{J}_{\text{eff}}}$
    /// (including exact $\theta$–$x_b$ BB-lite cross-covariance!).
    pub param_error: f64,
    /// Independent conditional BB-lite MC-stat residual contribution $\sqrt{\sum_b (J_{\epsilon,b} s_{x,b})^2}$.
    pub mc_stat_error: f64,
    /// Whether any masked (blinded) channel bin enters this observable.
    pub from_masked_channel: bool,
}

impl PropagatedObservable {
    /// Serialize to JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "name": self.name,
            "value": self.value,
            "error": self.error,
            "param_error": self.param_error,
            "mc_stat_error": self.mc_stat_error,
            "from_masked_channel": self.from_masked_channel,
        })
    }
}

/// Collection of propagated derived observables with full cross-covariance and correlation matrices.
#[derive(Debug, Clone)]
pub struct PropagatedObservables {
    /// Individual propagated observables in request order.
    pub observables: Vec<PropagatedObservable>,
    /// Full post-fit observable covariance matrix (`M x M`).
    pub covariance: DMatrix<f64>,
    /// Post-fit observable correlation matrix (`M x M`).
    pub correlation: DMatrix<f64>,
}

impl PropagatedObservables {
    /// Look up one propagated observable by name.
    pub fn get(&self, name: &str) -> Option<&PropagatedObservable> {
        self.observables.iter().find(|o| o.name == name)
    }

    /// Serialize to JSON.
    pub fn to_json(&self) -> Value {
        let m = self.observables.len();
        let cov_rows: Vec<Vec<f64>> = (0..m)
            .map(|r| (0..m).map(|c| self.covariance[(r, c)]).collect())
            .collect();
        let cor_rows: Vec<Vec<f64>> = (0..m)
            .map(|r| (0..m).map(|c| self.correlation[(r, c)]).collect())
            .collect();
        json!({
            "observables": self.observables.iter().map(PropagatedObservable::to_json).collect::<Vec<_>>(),
            "covariance": cov_rows,
            "correlation": cor_rows,
        })
    }

    /// Format a concise human-readable summary table.
    pub fn summary_table(&self) -> String {
        let mut lines = Vec::with_capacity(self.observables.len() + 1);
        lines.push("Propagated Derived Observables:".to_string());
        for o in &self.observables {
            let tag = if o.from_masked_channel { " [masked]" } else { "" };
            lines.push(format!(
                "  {:32} {:12.5} ± {:10.5}  (param {}, mc_stat {}){tag}",
                o.name,
                o.value,
                o.error,
                g(o.param_error, 4),
                g(o.mc_stat_error, 4),
            ));
        }
        lines.join("\n")
    }
}

/// Blind-safe BB-lite implicit derivative mode for bin `b`.
#[derive(Debug, Clone, Copy)]
enum BbSensMode {
    /// No BB-lite parameter, frozen, bound-clamped, or masked (dx_b/dtheta = 0).
    Zero,
    /// Unmasked unfrozen interior bin: dx_b/dtheta = c_v * dV_b/dtheta + c_t * dT_b/dtheta.
    Interior { c_v: f64, c_t: f64 },
    /// Unmasked unfrozen zero-count pinned bin: dx_b/dtheta = -(dV_b/dtheta + x_b * dT_b/dtheta) / T_b.
    PinnedZero { inv_t: f64, x_val: f64 },
}

/// Precomputed exact analytic sparse yield sensitivities and blind-safe BB-lite state at `params`.
struct YieldSensitivity {
    nu_c: Vec<f64>,
    shape: Vec<f64>,
    y_raw: Vec<f64>,
    cell_dnuc: Vec<Vec<(usize, f64)>>,
    cell_dshape: Vec<Vec<(usize, f64)>>,
    x: Vec<f64>,
    t: Vec<f64>,
    s_x: Vec<f64>,
    share: Vec<f64>,
    bb_mode: Vec<BbSensMode>,
    bin_dv: Vec<Vec<(usize, f64)>>,
    bin_dt: Vec<Vec<(usize, f64)>>,
}

#[inline]
fn smooth_01(x: f64, r: f64) -> (f64, f64) {
    if r <= 0.0 || x.abs() >= r {
        (x.signum(), 0.0)
    } else {
        let u = x / r;
        let u2 = u * u;
        (
            0.125 * u * (u2 * (3.0 * u2 - 10.0) + 15.0),
            1.875 * (1.0 - u2).powi(2) / r,
        )
    }
}

impl YieldSensitivity {
    fn build(model: &Model, params: &[f64]) -> Self {
        let n_cells = model.cells.len();
        let n_bins = model.bins.len();

        // 1. lnN factors
        let mut f_log = vec![0.0; n_cells];
        let coeffs: Vec<Coefficients> = (0..model.n_lnn)
            .map(|k| Coefficients::at(params[k]))
            .collect();
        for (col, c) in model.lnn.iter().zip(&coeffs) {
            if c.da != 0.0 {
                for ((&cell, &avg), &hd) in col.cells.iter().zip(&col.avg).zip(&col.halfdiff) {
                    f_log[cell as usize] += avg * c.a + hd * c.b;
                }
            } else if c.dc != 0.0 {
                for (&cell, &lk) in col.cells.iter().zip(&col.log_hi) {
                    f_log[cell as usize] += lk * c.c;
                }
            } else {
                for (&cell, &lk) in col.cells.iter().zip(&col.log_lo) {
                    f_log[cell as usize] += lk * c.d;
                }
            }
        }
        let base: Vec<f64> = (0..n_cells).map(|i| model.rate[i] * f_log[i].exp()).collect();

        // 2. Formulas & rateParams
        let formula_evals: Vec<(f64, Vec<f64>)> = model
            .formulas
            .iter()
            .map(|fm| {
                let args: Vec<f64> = fm.args.iter().map(|&k| params[k]).collect();
                fm.expr.eval_grad(&args)
            })
            .collect();
        let cell_formulas: Vec<Vec<usize>> = if model.formulas.is_empty() {
            Vec::new()
        } else {
            let mut cf = vec![Vec::new(); n_cells];
            for (fi, fm) in model.formulas.iter().enumerate() {
                for &cell in &fm.cells {
                    cf[cell].push(fi);
                }
            }
            cf
        };
        let rp = &params[model.n_lnn..model.n_lnn + model.n_rp];
        let mut rp_factor: Vec<f64> = model
            .cell_rate_params
            .iter()
            .map(|js| js.iter().fold(1.0, |acc, &j| acc * rp[j]))
            .collect();
        for (fi, fm) in model.formulas.iter().enumerate() {
            let fv = formula_evals[fi].0;
            for &i in &fm.cells {
                rp_factor[i] *= fv;
            }
        }

        // 3. Yield expressions & physics-model yield scales
        let ye_evals: Vec<(f64, Vec<f64>)> = model
            .yield_exprs
            .iter()
            .map(|ye| {
                let args: Vec<f64> = ye.args.iter().map(|&k| params[k]).collect();
                ye.expr.eval_grad(&args)
            })
            .collect();
        let scale_vec: Vec<f64> = (0..n_cells)
            .map(|i| match model.cell_yield_scale[i] {
                YieldScale::One => 1.0,
                YieldScale::Param(k) => params[k],
                YieldScale::Expr(e) => ye_evals[e].0,
            })
            .collect();
        let nu_c: Vec<f64> = (0..n_cells)
            .map(|i| base[i] * rp_factor[i] * scale_vec[i])
            .collect();

        // 4. Sparse cell_dnuc
        let mut cell_dnuc: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_cells];
        for (k, (col, c)) in model.lnn.iter().zip(&coeffs).enumerate() {
            if c.da != 0.0 {
                for ((&cell, &avg), &hd) in col.cells.iter().zip(&col.avg).zip(&col.halfdiff) {
                    let ci = cell as usize;
                    cell_dnuc[ci].push((k, nu_c[ci] * (avg * c.da + hd * c.db)));
                }
            } else {
                let (lks, slope) = if c.dc != 0.0 {
                    (&col.log_hi, c.dc)
                } else {
                    (&col.log_lo, c.dd)
                };
                for (&cell, &lk) in col.cells.iter().zip(lks) {
                    let ci = cell as usize;
                    cell_dnuc[ci].push((k, nu_c[ci] * lk * slope));
                }
            }
        }
        for (j, cells) in model.rate_param_cells.iter().enumerate() {
            let param = model.n_lnn + j;
            for &i in cells {
                let others: f64 = model.cell_rate_params[i]
                    .iter()
                    .filter(|&&k| k != j)
                    .map(|&k| rp[k])
                    .product();
                let f_prod: f64 = if cell_formulas.is_empty() {
                    1.0
                } else {
                    cell_formulas[i].iter().map(|&fi| formula_evals[fi].0).product()
                };
                cell_dnuc[i].push((param, base[i] * scale_vec[i] * others * f_prod));
            }
        }
        for i in 0..n_cells {
            match model.cell_yield_scale[i] {
                YieldScale::One => {}
                YieldScale::Param(k) => {
                    cell_dnuc[i].push((k, base[i] * rp_factor[i]));
                }
                YieldScale::Expr(e) => {
                    let coeff = base[i] * rp_factor[i];
                    for (&k, &d) in model.yield_exprs[e].args.iter().zip(&ye_evals[e].1) {
                        if d != 0.0 {
                            cell_dnuc[i].push((k, coeff * d));
                        }
                    }
                }
            }
        }
        for (fi, fm) in model.formulas.iter().enumerate() {
            let (fval, ref df) = formula_evals[fi];
            for &i in &fm.cells {
                let others = if fval != 0.0 {
                    rp_factor[i] / fval
                } else {
                    let rp_prod: f64 = model.cell_rate_params[i].iter().map(|&k| rp[k]).product();
                    let other_f: f64 = cell_formulas[i]
                        .iter()
                        .filter(|&&oj| oj != fi)
                        .map(|&oj| formula_evals[oj].0)
                        .product();
                    rp_prod * other_f
                };
                let coeff = base[i] * scale_vec[i] * others;
                for (&k, &d) in fm.args.iter().zip(df) {
                    if d != 0.0 {
                        cell_dnuc[i].push((k, coeff * d));
                    }
                }
            }
        }

        // 5. Templates & cell_stats (exact analytic sparse cell_dshape)
        let mut shape_tmpl = vec![1.0; n_cells];
        let mut cell_dshape: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_cells];
        let mut stat_factor = vec![1.0; n_cells];
        for s in &model.cell_stats {
            if let Some(n) = s.poisson {
                stat_factor[s.cell] = if n > 0.0 { params[s.param] / n } else { 0.0 };
            }
        }
        for t in &model.templates {
            let nb_t = t.h0.len();
            let mut h_raw = vec![0.0; nb_t];
            let mut morph_slopes: Vec<(usize, Vec<f64>)> = Vec::with_capacity(t.morphs.len());
            for m in &t.morphs {
                let x = m.scale * params[m.param];
                let (s, ds) = smooth_01(x, m.region);
                let mut dh_k = vec![0.0; nb_t];
                for b in 0..nb_t {
                    h_raw[b] += 0.5 * x * (m.diff[b] + s * m.sum[b]);
                    dh_k[b] = m.scale * 0.5 * (m.diff[b] + (s + x * ds) * m.sum[b]);
                }
                morph_slopes.push((m.param, dh_k));
            }
            let mut h_val = vec![0.0; nb_t];
            let mut dh_dhraw = vec![0.0; nb_t];
            for b in 0..nb_t {
                if t.log {
                    if t.h0[b] > 0.0 {
                        let hv = t.h0[b] * h_raw[b].exp();
                        h_val[b] = hv;
                        dh_dhraw[b] = hv;
                    }
                } else {
                    let hb = h_raw[b] + t.h0[b];
                    if hb < 1e-9 {
                        h_val[b] = 1e-9;
                        dh_dhraw[b] = 0.0;
                    } else {
                        h_val[b] = hb;
                        dh_dhraw[b] = 1.0;
                    }
                }
            }
            let renormalise = t.mode == TemplateMode::Density
                || (t.log && t.mode != TemplateMode::Unnormalized);
            let total: f64 = if renormalise {
                h_val.iter().sum()
            } else {
                t.integral
            };
            let f_t: Vec<f64> = h_val.iter().map(|&hv| hv / total).collect();
            for (b, &c) in t.cells.iter().enumerate() {
                shape_tmpl[c] = f_t[b];
            }
            for (param, dh_k) in morph_slopes {
                let dh_h: Vec<f64> = (0..nb_t).map(|b| dh_k[b] * dh_dhraw[b]).collect();
                let dtotal: f64 = if renormalise { dh_h.iter().sum() } else { 0.0 };
                for (b, &c) in t.cells.iter().enumerate() {
                    let df_b = if renormalise {
                        (dh_h[b] - f_t[b] * dtotal) / total
                    } else {
                        dh_h[b] / total
                    };
                    if df_b != 0.0 {
                        cell_dshape[c].push((param, df_b * stat_factor[c]));
                    }
                }
            }
        }
        let mut shape = shape_tmpl.clone();
        for s in &model.cell_stats {
            match s.poisson {
                Some(n) => {
                    if n > 0.0 {
                        shape[s.cell] *= params[s.param] / n;
                        if params[s.param] > 0.0 {
                            cell_dshape[s.cell].push((s.param, shape_tmpl[s.cell] / n));
                        }
                    } else {
                        shape[s.cell] = 0.0;
                    }
                }
                None => {
                    shape[s.cell] += params[s.param] * model.rel_err[s.cell];
                    cell_dshape[s.cell].push((s.param, model.rel_err[s.cell]));
                }
            }
        }

        let y_raw: Vec<f64> = (0..n_cells).map(|i| nu_c[i] * shape[i]).collect();
        let nu_b = model.sum_by_bin(y_raw.iter().copied());
        let t = model.mc_error(&nu_c);

        // 6. Blind-safe BB-lite profile, posterior width s_x, and exact implicit derivative mode
        let mut x = vec![0.0; n_bins];
        let mut s_x = vec![0.0; n_bins];
        let mut bb_mode = vec![BbSensMode::Zero; n_bins];
        for b in 0..n_bins {
            if !model.bb[b] || t[b] <= 0.0 {
                continue;
            }
            if let Some(val) = model.bb_frozen[b] {
                x[b] = val;
                s_x[b] = 0.0;
                continue;
            }
            if model.channel_mask[b] {
                // STRICT BLINDING: masked channels NEVER inspect model.n_obs[b]!
                let (lo, hi) = model.bb_effective_bounds(b);
                x[b] = model.bb_gobs[b].clamp(lo, hi);
                s_x[b] = if (hi - lo) <= 0.0 { 0.0 } else { 1.0 };
                bb_mode[b] = BbSensMode::Zero;
                continue;
            }
            // Unmasked unfrozen BB-lite bin
            let (vv, tj, n, g_obs) = (nu_b[b], t[b], model.n_obs[b], model.bb_gobs[b]);
            let bq = tj + vv / tj - g_obs;
            let cq = vv - n - (vv / tj) * g_obs;
            let disc = (bq * bq - 4.0 * cq).max(0.0);
            let tmp = -0.5 * (bq + 1.0_f64.copysign(bq) * disc.sqrt());
            let x_free = if tmp == 0.0 {
                0.0
            } else {
                tmp.max(cq / tmp)
            };
            let (lo, hi) = model.bb_effective_bounds(b);
            let clamped = (lo.is_finite() && x_free < lo) || (hi.is_finite() && x_free > hi);
            let xv = if lo.is_finite() || hi.is_finite() {
                x_free.clamp(lo, hi)
            } else {
                x_free
            };
            x[b] = xv;
            if clamped {
                s_x[b] = 0.0;
                bb_mode[b] = BbSensMode::Zero;
            } else if n == 0.0 {
                let x_pin = -vv / tj;
                let x_int = g_obs - tj;
                if x_pin > x_int {
                    s_x[b] = 0.0;
                    bb_mode[b] = BbSensMode::PinnedZero {
                        inv_t: 1.0 / tj,
                        x_val: xv,
                    };
                } else {
                    s_x[b] = 1.0;
                    bb_mode[b] = BbSensMode::Interior { c_v: 0.0, c_t: -1.0 };
                }
            } else {
                let mu = vv + tj * xv;
                if mu > 0.0 {
                    let w = n / (mu * mu);
                    let h_xx = 1.0 + w * tj * tj;
                    s_x[b] = 1.0 / h_xx.sqrt();
                    bb_mode[b] = BbSensMode::Interior {
                        c_v: -(w * tj) / h_xx,
                        c_t: -(1.0 - n / mu + w * tj * xv) / h_xx,
                    };
                } else {
                    s_x[b] = 0.0;
                    bb_mode[b] = BbSensMode::Zero;
                }
            }
        }

        let share: Vec<f64> = (0..n_cells)
            .map(|i| {
                let b = model.cell_bin[i];
                if model.bb[b] && t[b] > 0.0 {
                    (model.rel_err[i] * nu_c[i] / t[b]).powi(2)
                } else {
                    0.0
                }
            })
            .collect();

        // 7. Precompute sparse per-bin dV_b/dtheta and dT_b/dtheta for BB-lite bins
        let mut bin_dv: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_bins];
        let mut bin_dt: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_bins];
        for i in 0..n_cells {
            let b = model.cell_bin[i];
            if !model.bb[b] || t[b] <= 0.0 {
                continue;
            }
            let dt_coeff = model.rel_err[i] * model.rel_err[i] * nu_c[i] / t[b];
            for &(k, dn) in &cell_dnuc[i] {
                bin_dv[b].push((k, dn * shape[i]));
                if dt_coeff != 0.0 {
                    bin_dt[b].push((k, dt_coeff * dn));
                }
            }
            for &(k, ds) in &cell_dshape[i] {
                bin_dv[b].push((k, nu_c[i] * ds));
            }
        }

        Self {
            nu_c,
            shape,
            y_raw,
            cell_dnuc,
            cell_dshape,
            x,
            t,
            s_x,
            share,
            bb_mode,
            bin_dv,
            bin_dt,
        }
    }

    /// Accumulate one cell's effective post-fit yield (including its BB-lite share & exact
    /// $\theta$–$x_b$ Schur derivative) into `(val, grad_theta, grad_eps_bb)`.
    fn accumulate_cell(
        &self,
        model: &Model,
        cell: usize,
        val: &mut f64,
        grad_theta: &mut [f64],
        grad_eps_bb: &mut [f64],
    ) {
        let b = model.cell_bin[cell];
        let tb = self.t[b];
        let xb = self.x[b];
        let sh = self.share[cell];
        *val += self.y_raw[cell] + sh * tb * xb;

        for &(k, dn) in &self.cell_dnuc[cell] {
            grad_theta[k] += dn * self.shape[cell];
        }
        for &(k, ds) in &self.cell_dshape[cell] {
            grad_theta[k] += self.nu_c[cell] * ds;
        }

        if model.bb[b] && tb > 0.0 && sh > 0.0 {
            if xb != 0.0 {
                let d_share_t_dnuc =
                    2.0 * model.rel_err[cell] * model.rel_err[cell] * self.nu_c[cell] * xb / tb;
                for &(k, dn) in &self.cell_dnuc[cell] {
                    grad_theta[k] += d_share_t_dnuc * dn;
                }
                let coeff_dt = -sh * xb;
                for &(k, dt) in &self.bin_dt[b] {
                    grad_theta[k] += coeff_dt * dt;
                }
            }
            let coeff_dx = sh * tb;
            match self.bb_mode[b] {
                BbSensMode::Zero => {}
                BbSensMode::Interior { c_v, c_t } => {
                    if c_v != 0.0 {
                        let wv = coeff_dx * c_v;
                        for &(k, dv) in &self.bin_dv[b] {
                            grad_theta[k] += wv * dv;
                        }
                    }
                    if c_t != 0.0 {
                        let wt = coeff_dx * c_t;
                        for &(k, dt) in &self.bin_dt[b] {
                            grad_theta[k] += wt * dt;
                        }
                    }
                }
                BbSensMode::PinnedZero { inv_t, x_val } => {
                    let wv = -coeff_dx * inv_t;
                    for &(k, dv) in &self.bin_dv[b] {
                        grad_theta[k] += wv * dv;
                    }
                    let wt = -coeff_dx * x_val * inv_t;
                    for &(k, dt) in &self.bin_dt[b] {
                        grad_theta[k] += wt * dt;
                    }
                }
            }
            grad_eps_bb[b] += coeff_dx;
        }
    }
}

struct EvaluatedObservable {
    value: f64,
    grad_theta: Vec<f64>,
    grad_eps_bb: Vec<f64>,
    from_masked: bool,
}

fn eval_observable_spec(
    model: &Model,
    params: &[f64],
    sens: &YieldSensitivity,
    spec: &DerivedObservableSpec,
) -> Result<EvaluatedObservable, String> {
    let n_params = model.names.len();
    let n_bins = model.bins.len();
    match spec {
        DerivedObservableSpec::ChannelTotal {
            name,
            channel,
            include_signal,
            include_background,
        } => {
            let mut val = 0.0;
            let mut grad_theta = vec![0.0; n_params];
            let mut grad_eps_bb = vec![0.0; n_bins];
            let mut matched = false;
            let mut from_masked = false;
            for i in 0..model.cells.len() {
                let b = model.cell_bin[i];
                if model.channel_of[b] == *channel || model.bins[b] == *channel {
                    matched = true;
                    let keep = if model.is_signal[i] {
                        *include_signal
                    } else {
                        *include_background
                    };
                    if keep {
                        if model.channel_mask[b] {
                            from_masked = true;
                        }
                        sens.accumulate_cell(model, i, &mut val, &mut grad_theta, &mut grad_eps_bb);
                    }
                }
            }
            if !matched {
                return Err(format!(
                    "propagate_masked_observables: observable '{name}' references unknown channel '{channel}'"
                ));
            }
            Ok(EvaluatedObservable {
                value: val,
                grad_theta,
                grad_eps_bb,
                from_masked,
            })
        }
        DerivedObservableSpec::ProcessYield {
            name,
            channel,
            process,
        } => {
            let mut val = 0.0;
            let mut grad_theta = vec![0.0; n_params];
            let mut grad_eps_bb = vec![0.0; n_bins];
            let mut matched = false;
            let mut from_masked = false;
            for i in 0..model.cells.len() {
                let b = model.cell_bin[i];
                if (model.channel_of[b] == *channel || model.bins[b] == *channel)
                    && model.cells[i].1 == *process
                {
                    matched = true;
                    if model.channel_mask[b] {
                        from_masked = true;
                    }
                    sens.accumulate_cell(model, i, &mut val, &mut grad_theta, &mut grad_eps_bb);
                }
            }
            if !matched {
                return Err(format!(
                    "propagate_masked_observables: observable '{name}' found no cells for channel '{channel}', process '{process}'"
                ));
            }
            Ok(EvaluatedObservable {
                value: val,
                grad_theta,
                grad_eps_bb,
                from_masked,
            })
        }
        DerivedObservableSpec::BinTotal {
            name,
            bin,
            include_signal,
            include_background,
        } => {
            let b = model
                .bins
                .iter()
                .position(|bn| bn == bin)
                .ok_or_else(|| {
                    format!(
                        "propagate_masked_observables: observable '{name}' references unknown bin '{bin}'"
                    )
                })?;
            let mut val = 0.0;
            let mut grad_theta = vec![0.0; n_params];
            let mut grad_eps_bb = vec![0.0; n_bins];
            let mut from_masked = false;
            for i in 0..model.cells.len() {
                if model.cell_bin[i] != b {
                    continue;
                }
                let keep = if model.is_signal[i] {
                    *include_signal
                } else {
                    *include_background
                };
                if keep {
                    if model.channel_mask[b] {
                        from_masked = true;
                    }
                    sens.accumulate_cell(model, i, &mut val, &mut grad_theta, &mut grad_eps_bb);
                }
            }
            Ok(EvaluatedObservable {
                value: val,
                grad_theta,
                grad_eps_bb,
                from_masked,
            })
        }
        DerivedObservableSpec::Ratio {
            name,
            numerator,
            denominator,
        } => {
            let num = eval_observable_spec(model, params, sens, numerator)?;
            let den = eval_observable_spec(model, params, sens, denominator)?;
            if den.value == 0.0 || !den.value.is_finite() {
                return Err(format!(
                    "propagate_masked_observables: ratio '{name}' has zero or non-finite denominator ({})",
                    den.value
                ));
            }
            let inv_d = 1.0 / den.value;
            let ratio = num.value * inv_d;
            let grad_theta: Vec<f64> = (0..n_params)
                .map(|k| (num.grad_theta[k] - ratio * den.grad_theta[k]) * inv_d)
                .collect();
            let grad_eps_bb: Vec<f64> = (0..n_bins)
                .map(|b| (num.grad_eps_bb[b] - ratio * den.grad_eps_bb[b]) * inv_d)
                .collect();
            Ok(EvaluatedObservable {
                value: ratio,
                grad_theta,
                grad_eps_bb,
                from_masked: num.from_masked || den.from_masked,
            })
        }
        DerivedObservableSpec::Expr { name, expr, args } => {
            expr.check()
                .map_err(|e| format!("propagate_masked_observables: expr '{name}': {e}"))?;
            if let Some(max_a) = expr.max_arg() {
                if max_a >= args.len() {
                    return Err(format!(
                        "propagate_masked_observables: expr '{name}' references @{max_a}, but only {} arguments were provided",
                        args.len()
                    ));
                }
            }
            let mut arg_vals = Vec::with_capacity(args.len());
            let mut arg_evals = Vec::with_capacity(args.len());
            let mut from_masked = false;
            for arg in args {
                match arg {
                    ObservableArg::Param(pname) => {
                        let k = model.names.iter().position(|n| n == pname).ok_or_else(|| {
                            format!(
                                "propagate_masked_observables: expr '{name}' references unknown parameter '{pname}'"
                            )
                        })?;
                        let mut gt = vec![0.0; n_params];
                        gt[k] = 1.0;
                        arg_vals.push(params[k]);
                        arg_evals.push(EvaluatedObservable {
                            value: params[k],
                            grad_theta: gt,
                            grad_eps_bb: vec![0.0; n_bins],
                            from_masked: false,
                        });
                    }
                    ObservableArg::Observable(sub) => {
                        let ev = eval_observable_spec(model, params, sens, sub)?;
                        if ev.from_masked {
                            from_masked = true;
                        }
                        arg_vals.push(ev.value);
                        arg_evals.push(ev);
                    }
                }
            }
            let (val, df) = expr.eval_grad(&arg_vals);
            if !val.is_finite() {
                return Err(format!(
                    "propagate_masked_observables: expr '{name}' evaluated to non-finite value {val}"
                ));
            }
            let mut grad_theta = vec![0.0; n_params];
            let mut grad_eps_bb = vec![0.0; n_bins];
            for (ev, &w) in arg_evals.iter().zip(&df) {
                if w == 0.0 {
                    continue;
                }
                for (gt, &eg) in grad_theta.iter_mut().zip(&ev.grad_theta) {
                    *gt += w * eg;
                }
                for (ge, &eb) in grad_eps_bb.iter_mut().zip(&ev.grad_eps_bb) {
                    *ge += w * eb;
                }
            }
            Ok(EvaluatedObservable {
                value: val,
                grad_theta,
                grad_eps_bb,
                from_masked,
            })
        }
    }
}

/// Propagate arbitrary derived observables (masked-SR channel totals, per-process yields,
/// cross-channel ratios, and arbitrary differentiable [`Expr`] functions) through the post-fit
/// parameter covariance with **exact analytic Jacobians**, **exact BB-lite $\theta$–$x_b$ Schur
/// cross-covariance**, and **zero blind-SR data leakage** (`REV-STAT-02`).
///
/// - Pass `covariance: Some(&cov)` (full `N x N` from [`crate::diagnostics::full_covariance`] or
///   free-subspace `n_free x n_free`) to propagate via dense matrix-vector products.
/// - Pass `covariance: None` on mega-scale models to propagate matrix-free via `M` PCG solves
///   ([`crate::krylov::hinv_solve`]).
pub fn propagate_masked_observables(
    model: &Model,
    params: &[f64],
    fixed: &[usize],
    covariance: Option<&DMatrix<f64>>,
    specs: &[DerivedObservableSpec],
) -> Result<PropagatedObservables, String> {
    let n = model.names.len();
    if params.len() != n {
        return Err(format!(
            "propagate_masked_observables: params length {} does not match model parameter count {n}",
            params.len()
        ));
    }
    let m = specs.len();
    if m == 0 {
        return Ok(PropagatedObservables {
            observables: Vec::new(),
            covariance: DMatrix::zeros(0, 0),
            correlation: DMatrix::zeros(0, 0),
        });
    }

    let is_fixed = build_fixed_mask(model, fixed);
    let free: Vec<usize> = (0..n).filter(|&k| !is_fixed[k]).collect();
    let sens = YieldSensitivity::build(model, params);

    let mut evals = Vec::with_capacity(m);
    for spec in specs {
        evals.push(eval_observable_spec(model, params, &sens, spec)?);
    }

    // Compute w_a = Sigma_{theta,theta} * g_{theta, a} for each observable a in 0..m
    let w_vecs: Vec<Vec<f64>> = if let Some(cov) = covariance {
        if cov.nrows() == n && cov.ncols() == n {
            evals
                .iter()
                .map(|ev| {
                    let mut w = vec![0.0; n];
                    for r in 0..n {
                        if is_fixed[r] {
                            continue;
                        }
                        let mut acc = 0.0;
                        for c in 0..n {
                            if !is_fixed[c] && ev.grad_theta[c] != 0.0 {
                                acc += cov[(r, c)] * ev.grad_theta[c];
                            }
                        }
                        w[r] = acc;
                    }
                    w
                })
                .collect()
        } else if cov.nrows() == free.len() && cov.ncols() == free.len() {
            evals
                .iter()
                .map(|ev| {
                    let mut w = vec![0.0; n];
                    for (r, &kr) in free.iter().enumerate() {
                        let mut acc = 0.0;
                        for (c, &kc) in free.iter().enumerate() {
                            if ev.grad_theta[kc] != 0.0 {
                                acc += cov[(r, c)] * ev.grad_theta[kc];
                            }
                        }
                        w[kr] = acc;
                    }
                    w
                })
                .collect()
        } else {
            return Err(format!(
                "propagate_masked_observables: covariance shape {}x{} matches neither full ({n}x{n}) nor free ({}x{}) parameter counts",
                cov.nrows(),
                cov.ncols(),
                free.len(),
                free.len()
            ));
        }
    } else {
        let max_iter = (2 * free.len()).clamp(150, 4000);
        let mut out = Vec::with_capacity(m);
        for ev in &evals {
            let pcg = hinv_solve(model, params, fixed, &ev.grad_theta, 1e-10, max_iter)?;
            if pcg.negative_curvature {
                return Err(
                    "propagate_masked_observables: Hessian is not positive definite during matrix-free propagation"
                        .into(),
                );
            }
            if !pcg.converged {
                return Err(format!(
                    "propagate_masked_observables: PCG did not converge during matrix-free propagation (iters={}, rel_res={:.3e})",
                    pcg.iterations, pcg.relative_residual
                ));
            }
            out.push(pcg.solution);
        }
        out
    };

    // Assemble M x M observable covariance & correlation matrices
    let n_bins = model.bins.len();
    let mut cov_mat = DMatrix::zeros(m, m);
    let mut observables = Vec::with_capacity(m);

    for a in 0..m {
        let mut param_var_a = 0.0;
        let mut mc_var_a = 0.0;
        for b in a..m {
            let p_cov: f64 = (0..n)
                .map(|k| evals[a].grad_theta[k] * w_vecs[b][k])
                .sum();
            let mc_cov: f64 = (0..n_bins)
                .map(|bin| {
                    let sb = sens.s_x[bin];
                    if sb > 0.0 {
                        evals[a].grad_eps_bb[bin] * evals[b].grad_eps_bb[bin] * sb * sb
                    } else {
                        0.0
                    }
                })
                .sum();
            let total_cov = p_cov + mc_cov;
            cov_mat[(a, b)] = total_cov;
            cov_mat[(b, a)] = total_cov;
            if a == b {
                param_var_a = p_cov;
                mc_var_a = mc_cov;
            }
        }
        observables.push(PropagatedObservable {
            name: specs[a].name().to_string(),
            value: evals[a].value,
            error: (param_var_a + mc_var_a).max(0.0).sqrt(),
            param_error: param_var_a.max(0.0).sqrt(),
            mc_stat_error: mc_var_a.max(0.0).sqrt(),
            from_masked_channel: evals[a].from_masked,
        });
    }

    let mut corr_mat = DMatrix::zeros(m, m);
    for a in 0..m {
        let sa = observables[a].error;
        for b in 0..m {
            let sb = observables[b].error;
            if a == b {
                corr_mat[(a, b)] = if sa > 0.0 { 1.0 } else { 0.0 };
            } else if sa > 0.0 && sb > 0.0 {
                corr_mat[(a, b)] = (cov_mat[(a, b)] / (sa * sb)).clamp(-1.0, 1.0);
            }
        }
    }

    Ok(PropagatedObservables {
        observables,
        covariance: cov_mat,
        correlation: corr_mat,
    })
}

/// Convenience wrapper propagating `specs` directly from a [`FitResult`].
pub fn propagate_masked_observables_from_fit(
    model: &Model,
    fit: &FitResult,
    specs: &[DerivedObservableSpec],
) -> Result<PropagatedObservables, String> {
    let mut fixed = Vec::new();
    for (k, name) in model.names.iter().enumerate() {
        if !fit.names.contains(name) || fit.at_bound.contains(name) {
            fixed.push(k);
        }
    }
    let cov = full_covariance(model, fit);
    let cov_opt = cov.iter().all(|v| v.is_finite()).then_some(&cov);
    propagate_masked_observables(model, &fit.point, &fixed, cov_opt, specs)
}

/// Automatically discover all masked channels in `model` and propagate each masked channel's
/// `TotalBkg`, `TotalSig`, `TotalProcs`, and per-process integrated yields.
pub fn propagate_all_masked_channels(
    model: &Model,
    params: &[f64],
    fixed: &[usize],
    covariance: Option<&DMatrix<f64>>,
) -> Result<PropagatedObservables, String> {
    let mut masked_channels = Vec::new();
    for (b, ch) in model.channel_of.iter().enumerate() {
        if model.channel_mask[b] && !masked_channels.contains(ch) {
            masked_channels.push(ch.clone());
        }
    }
    let mut specs = Vec::new();
    for ch in &masked_channels {
        specs.push(DerivedObservableSpec::channel_background(
            format!("{ch}/TotalBkg"),
            ch,
        ));
        specs.push(DerivedObservableSpec::channel_signal(
            format!("{ch}/TotalSig"),
            ch,
        ));
        specs.push(DerivedObservableSpec::channel_total(
            format!("{ch}/TotalProcs"),
            ch,
        ));
        let mut procs = Vec::new();
        for (i, (_, proc_name)) in model.cells.iter().enumerate() {
            if model.channel_of[model.cell_bin[i]] == *ch && !procs.contains(proc_name) {
                procs.push(proc_name.clone());
            }
        }
        for proc_name in procs {
            specs.push(DerivedObservableSpec::process_yield(
                format!("{ch}/{proc_name}"),
                ch,
                proc_name,
            ));
        }
    }
    propagate_masked_observables(model, params, fixed, covariance, &specs)
}
