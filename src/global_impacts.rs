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
use serde_json::{json, Value};

use crate::diagnostics::full_covariance;
use crate::fit::FitResult;
use crate::formula::Expr;
use crate::krylov::{directional_decomposition, hinv_solve, KrylovFitResult};
use crate::model::{BbBinSens, Model, SparseYieldJacobian};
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
        let mut entry = json!({
            "name": self.name,
            "kind": self.kind,
            "impact": self.impact,
            "abs_impact": self.abs_impact,
            "variance_fraction": self.variance_fraction,
            "groups": self.groups,
            "gobs_sigma": self.gobs_sigma,
            "value": self.value,
        });
        if let Some(impact) = self.conditional_impact {
            entry["conditional_impact"] = json!(impact);
        }
        entry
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

    /// Every nuisance, BB-lite and formula-constraint entry.
    fn entries(&self) -> impl Iterator<Item = &GlobalImpactEntry> {
        self.nuisances
            .iter()
            .chain(&self.bb_impacts)
            .chain(&self.formula_constraints)
    }

    /// Compute the exact additive quadrature impact $\sqrt{\sum_{k \in S} \Delta_{p,k}^2}$
    /// for an arbitrary subset of nuisance, BB-lite, or formula-constraint names.
    pub fn custom_group_impact(&self, members: &[&str]) -> f64 {
        let wanted: HashSet<&str> = members.iter().copied().collect();
        let var: f64 = self
            .entries()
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
        let mut all_entries: Vec<&GlobalImpactEntry> = self.entries().collect();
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

/// The parameters of the model that are neither constant nor in `fixed`.
fn free_parameters(model: &Model, fixed: &[usize]) -> Vec<usize> {
    let is_free = |k: &usize| !model.constant.contains(k) && !fixed.contains(k);
    (0..model.names.len()).filter(is_free).collect()
}

/// The row of every free parameter, as (parameter, row), in a covariance of all parameters or of the free ones.
fn covariance_rows(
    covariance: &DMatrix<f64>,
    n: usize,
    free: &[usize],
    caller: &str,
) -> Result<Vec<(usize, usize)>, String> {
    let n_free = free.len();
    if covariance.shape() == (n, n) {
        Ok(free.iter().map(|&k| (k, k)).collect())
    } else if covariance.shape() == (n_free, n_free) {
        Ok(free.iter().copied().zip(0..).collect())
    } else {
        Err(format!(
            "{caller}: covariance shape {}x{} matches neither full ({n}x{n}) nor free ({n_free}x{n_free}) parameter counts",
            covariance.nrows(),
            covariance.ncols(),
        ))
    }
}

/// H_free^-1 `rhs` by matrix-free conjugate gradients; `purpose` ends the error messages.
fn solve_matrix_free(
    model: &Model,
    params: &[f64],
    fixed: &[usize],
    rhs: &[f64],
    tolerance: f64,
    purpose: &str,
) -> Result<Vec<f64>, String> {
    let n_free = free_parameters(model, fixed).len();
    let max_iter = (2 * n_free).clamp(150, 4000);
    let solved = hinv_solve(model, params, fixed, rhs, tolerance, max_iter)?;
    if solved.negative_curvature {
        return Err(format!("Hessian is not positive definite {purpose}"));
    }
    if !solved.converged {
        return Err(format!(
            "PCG did not converge {purpose} (iters={}, rel_res={:.3e})",
            solved.iterations, solved.relative_residual
        ));
    }
    Ok(solved.solution)
}

/// The adjoint u_p = Sigma e_p of the POI, from a dense covariance (with its diagonal) or from one matrix-free solve.
fn solve_adjoint(
    model: &Model,
    params: &[f64],
    fixed: &[usize],
    covariance: Option<&DMatrix<f64>>,
    poi: usize,
) -> Result<(Vec<f64>, Option<Vec<f64>>), String> {
    let n = model.names.len();
    let name = &model.names[poi];
    let free = free_parameters(model, fixed);
    if !free.contains(&poi) {
        return Err(format!(
            "global_observable_impacts: target POI '{name}' is fixed/constant"
        ));
    }
    let Some(covariance) = covariance else {
        let mut rhs = vec![0.0; n];
        rhs[poi] = 1.0;
        let purpose = format!("along POI '{name}'");
        let solution = solve_matrix_free(model, params, fixed, &rhs, 1e-11, &purpose)
            .map_err(|e| format!("global_observable_impacts: {e}"))?;
        return Ok((solution, None));
    };
    let rows = covariance_rows(covariance, n, &free, "global_observable_impacts")?;
    let mut adjoint = vec![0.0; n];
    let mut diagonal = vec![0.0; n];
    for &(_, column) in rows.iter().filter(|(k, _)| *k == poi) {
        for &(k, row) in &rows {
            adjoint[k] = covariance[(row, column)];
            diagonal[k] = covariance[(row, row)];
            if !adjoint[k].is_finite() {
                return Err(format!(
                    "global_observable_impacts: non-finite covariance entry at ({row}, {column})"
                ));
            }
        }
    }
    Ok((adjoint, Some(diagonal)))
}

/// Every member of a group must be a parameter, an active BB-lite bin or a formula constraint, so that a typo does not
/// make an empty group (`EXT-43.10`).
fn check_groups(model: &Model) -> Result<(), String> {
    let bb_names = model.bb_names.iter().zip(&model.bb);
    let bb_names = bb_names.filter(|(name, &active)| active && !name.is_empty());
    let known: HashSet<&String> = model
        .names
        .iter()
        .chain(bb_names.map(|(name, _)| name))
        .chain(model.formula_constraints.iter().map(|c| &c.name))
        .collect();
    for (group, members) in &model.groups {
        if members.is_empty() {
            return Err(format!(
                "global_observable_impacts: nuisance group '{group}' matched no parameters"
            ));
        }
        if let Some(member) = members.iter().find(|m| !known.contains(m)) {
            return Err(format!(
                "global_observable_impacts: nuisance group '{group}' references unknown member '{member}'"
            ));
        }
    }
    Ok(())
}

/// The sum of the squared impacts, and the entries sorted by |impact|, largest first.
fn total_and_sorted(mut entries: Vec<GlobalImpactEntry>) -> (f64, Vec<GlobalImpactEntry>) {
    let variance = entries.iter().fold(0.0, |sum, e| sum + e.impact * e.impact);
    entries.sort_by(|a, b| b.abs_impact.total_cmp(&a.abs_impact));
    (variance, entries)
}

fn bound_warning(poi: &str, value: f64) -> String {
    format!(
        "POI '{poi}' sits on its bound ({}) at the best fit; impacts are evaluated along the unconstrained local Hessian tangent",
        g(value, 6)
    )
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
        .index(poi)
        .ok_or_else(|| format!("global_observable_impacts: unknown parameter '{poi}'"))?;
    check_groups(model)?;
    let (adjoint, postfit_variance) = solve_adjoint(model, params, fixed, covariance, poi_idx)?;
    let total_var = adjoint[poi_idx];
    let inv_total_var = if total_var > 0.0 {
        1.0 / total_var
    } else {
        0.0
    };

    // One O(nnz) forward-over-reverse pass along the adjoint gives the data's quadratic form and Fisher variance, the
    // shift of every BB-lite bin and the directional derivatives of the formula constraints.
    let decomp = directional_decomposition(model, params, &adjoint);

    let mut warnings = Vec::new();
    let (poi_lo, poi_hi) = model.bounds[poi_idx];
    let (poi_value, poi_grad) = (params[poi_idx], decomp.grad[poi_idx]);
    if (poi_lo.is_finite() && poi_value <= poi_lo + 1e-12 && poi_grad > 0.0)
        || (poi_hi.is_finite() && poi_value >= poi_hi - 1e-12 && poi_grad < 0.0)
    {
        warnings.push(bound_warning(poi, poi_value));
    }

    let entry = |name: &String, kind: &str, impact: f64, gobs_sigma: f64, value: f64| {
        let groups = model.groups.iter();
        GlobalImpactEntry {
            name: name.clone(),
            kind: kind.into(),
            impact,
            abs_impact: impact.abs(),
            variance_fraction: impact * impact * inv_total_var,
            groups: groups
                .filter(|(_, members)| members.contains(name))
                .map(|(group, _)| group.clone())
                .collect(),
            gobs_sigma,
            value,
            conditional_impact: None,
        }
    };
    let nuisance = |k: usize, kind: &str, impact: f64, gobs_sigma: f64| {
        let variance = postfit_variance.as_ref().map(|v| v[k]);
        let variance = variance.filter(|v| *v > 0.0 && v.is_finite());
        GlobalImpactEntry {
            conditional_impact: variance.map(|v| adjoint[k] / v.sqrt()),
            ..entry(&model.names[k], kind, impact, gobs_sigma, params[k])
        }
    };

    let mut nuisances = Vec::new();
    for c in &model.constraints {
        let k = c.index;
        if model.is_constraint_ignored(k) {
            continue;
        }
        let sigma = if params[k] >= model.gobs[k] {
            c.sigma_up
        } else {
            c.sigma_down
        };
        let impact = if sigma > 0.0 { adjoint[k] / sigma } else { 0.0 };
        let kind = if c.is_asymmetric() {
            "AsymmetricGaussian"
        } else {
            "Gaussian"
        };
        nuisances.push(nuisance(k, kind, impact, sigma));
    }
    // gmN and per-process MC statistics
    for &k in &model.poisson {
        if model.is_constraint_ignored(k) {
            continue;
        }
        let gobs = model.gobs[k];
        let sigma = gobs.max(0.0).sqrt();
        let impact = if params[k] > 0.0 && gobs > 0.0 {
            adjoint[k] * sigma / params[k]
        } else {
            0.0
        };
        nuisances.push(nuisance(k, "Poisson", impact, sigma));
    }

    // profiled Barlow–Beeston-lite bins, Gaussian and Gamma (EXT-25 / INF-08)
    let bb_bins = (0..model.bins.len()).filter(|&b| model.bb[b]);
    let bb_entry = |b: usize| {
        let sigma = decomp.bb_gobs_sigma[b];
        let name = &model.bb_names[b];
        let impact = decomp.bb_impact[b];
        let mut entry = entry(name, "BarlowBeeston", impact, sigma, decomp.bb_x[b]);
        if !entry.groups.iter().any(|g| g == "autoMCStats") {
            entry.groups.push("autoMCStats".into());
        }
        entry
    };
    let constraints = model.formula_constraints.iter().enumerate();
    let formula_entry = |(i, c): (usize, &crate::model::FormulaConstraint)| {
        let impact = decomp.fc_directional_derivs[i] / c.sigma;
        let value = decomp.fc_values[i];
        entry(&c.name, "FormulaConstraint", impact, c.sigma, value)
    };

    let (nuis_var, nuisances) = total_and_sorted(nuisances);
    let (bb_var, bb_impacts) = total_and_sorted(bb_bins.map(bb_entry).collect());
    let (fc_var, formula_constraints) = total_and_sorted(constraints.map(formula_entry).collect());

    let data_var = decomp.data_hessian_quad;
    let fisher_var = decomp.data_fisher_var;
    let bb_pinned_curvature_remainder = decomp.bb_pinned_curvature_remainder;
    let sum_var = data_var + nuis_var + bb_var + fc_var + bb_pinned_curvature_remainder;
    let mut result = GlobalObservableImpacts {
        poi: poi.to_string(),
        poi_value,
        poi_error: total_var.max(0.0).sqrt(),
        data_stat: data_var.max(0.0).sqrt(),
        data_stat_variance: data_var,
        data_stat_fisher: fisher_var.max(0.0).sqrt(),
        poi_error_sandwich: (fisher_var + nuis_var + bb_var + fc_var).max(0.0).sqrt(),
        total_nuisance_syst: nuis_var.sqrt(),
        total_bb_mc_stat: bb_var.sqrt(),
        total_formula_constr: fc_var.sqrt(),
        bb_pinned_curvature_remainder,
        closure_residual: (sum_var - total_var).abs(),
        nuisances,
        bb_impacts,
        formula_constraints,
        groups: Vec::new(),
        adjoint,
        warnings,
    };

    // the groups add in quadrature
    let mut groups = vec![GroupImpact {
        name: "data_stat".into(),
        impact: result.data_stat,
        variance_fraction: data_var * inv_total_var,
        n_terms: model.channel_mask.iter().filter(|&&m| !m).count(),
    }];
    let group = |name: &str, variance: f64, n_terms: usize| GroupImpact {
        name: name.into(),
        impact: variance.sqrt(),
        variance_fraction: variance * inv_total_var,
        n_terms,
    };
    for (name, members) in &model.groups {
        let members: HashSet<&String> = members.iter().collect();
        let (mut variance, mut n_terms) = (0.0, 0);
        for e in result.entries().filter(|e| members.contains(&e.name)) {
            variance += e.impact * e.impact;
            n_terms += 1;
        }
        groups.push(group(name, variance, n_terms));
    }
    if !result.bb_impacts.is_empty() && !groups.iter().any(|g| g.name == "autoMCStats") {
        groups.push(group("autoMCStats", bb_var, result.bb_impacts.len()));
    }
    result.groups = groups;
    Ok(result)
}

/// The parameters a fit did not leave free: not among its `names`, or held at a bound.
fn held_in_fit(model: &Model, names: &[String], at_bound: &[String]) -> Vec<usize> {
    let is_held = |name: &String| !names.contains(name) || at_bound.contains(name);
    (0..model.names.len())
        .filter(|&k| is_held(&model.names[k]))
        .collect()
}

/// The impacts at a fitted `point`. The other parameters held in the fit stay fixed, the POI does not (`EXT-24`).
/// `covariance` is used if it holds for the POI.
fn impacts_at_fit(
    model: &Model,
    names: &[String],
    at_bound: &[String],
    point: &[f64],
    covariance: Option<&DMatrix<f64>>,
    poi: &str,
) -> Result<GlobalObservableImpacts, String> {
    let k = model
        .index(poi)
        .ok_or_else(|| format!("global_observable_impacts: unknown parameter '{poi}'"))?;
    if !names.iter().any(|n| n == poi) {
        return Err(format!(
            "global_observable_impacts: target POI '{poi}' is fixed/constant in the fit"
        ));
    }
    let mut fixed = held_in_fit(model, names, at_bound);
    fixed.retain(|&j| j != k);
    // the covariance of a fit with the POI at its bound has zeros for it (`EXT-26`): solve for its local tangent
    let is_at_bound = at_bound.iter().any(|n| n == poi);
    let covariance = covariance
        .filter(|cov| !is_at_bound && cov.iter().all(|v| v.is_finite()) && cov[(k, k)] > 0.0);
    let mut impacts = global_observable_impacts(model, point, &fixed, covariance, poi)?;
    if is_at_bound && impacts.warnings.is_empty() {
        impacts.warnings.push(bound_warning(poi, point[k]));
    }
    Ok(impacts)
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
    let covariance = full_covariance(model, fit);
    impacts_at_fit(
        model,
        &fit.names,
        &fit.at_bound,
        &fit.point,
        Some(&covariance),
        poi,
    )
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
    impacts_at_fit(model, &fit.names, &fit.at_bound, &fit.point, None, poi)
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
        let rows = |matrix: &DMatrix<f64>| -> Vec<Vec<f64>> {
            matrix
                .row_iter()
                .map(|r| r.iter().copied().collect())
                .collect()
        };
        json!({
            "observables": self.observables.iter().map(PropagatedObservable::to_json).collect::<Vec<_>>(),
            "covariance": rows(&self.covariance),
            "correlation": rows(&self.correlation),
        })
    }

    /// Format a concise human-readable summary table.
    pub fn summary_table(&self) -> String {
        let mut lines = Vec::with_capacity(self.observables.len() + 1);
        lines.push("Propagated Derived Observables:".to_string());
        for o in &self.observables {
            let tag = if o.from_masked_channel {
                " [masked]"
            } else {
                ""
            };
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

/// The value of an observable and its derivatives by the parameters and by the independent part of every BB-lite bin.
struct EvaluatedObservable {
    value: f64,
    grad_theta: Vec<f64>,
    grad_eps_bb: Vec<f64>,
    from_masked: bool,
}

/// Evaluates observables at `params`, with the exact sparse yield Jacobian and blind-safe BB-lite sensitivities of the
/// model (`ARCH-02`, `INF-08`).
struct Evaluator<'a> {
    model: &'a Model,
    params: &'a [f64],
    jacobian: SparseYieldJacobian,
    bb: Vec<BbBinSens>,
}

impl<'a> Evaluator<'a> {
    fn new(model: &'a Model, params: &'a [f64]) -> Self {
        let jacobian = model.sparse_yield_jacobian(params);
        let sensitivity =
            |b: usize| model.bb_bin_sensitivity(b, jacobian.nu_b[b], jacobian.t_b[b], false);
        Evaluator {
            model,
            params,
            bb: (0..model.bins.len()).map(sensitivity).collect(),
            jacobian,
        }
    }

    fn zero(&self) -> EvaluatedObservable {
        EvaluatedObservable {
            value: 0.0,
            grad_theta: vec![0.0; self.model.names.len()],
            grad_eps_bb: vec![0.0; self.model.bins.len()],
            from_masked: false,
        }
    }

    /// The summed post-fit yield of `cells`, each with its share of the BB-lite shift.
    fn sum(&self, cells: impl Iterator<Item = usize>) -> EvaluatedObservable {
        let mut total = self.zero();
        for cell in cells {
            total.from_masked |= self.model.channel_mask[self.model.cell_bin[cell]];
            self.jacobian.accumulate_cell_postfit(
                self.model,
                &self.bb,
                cell,
                &mut total.value,
                &mut total.grad_theta,
                &mut total.grad_eps_bb,
            );
        }
        total
    }

    /// The cells of a channel, given by its name or by that of one of its bins.
    fn cells_of(&self, channel: &str) -> Vec<usize> {
        let model = self.model;
        let is_inside = |cell: &usize| {
            let b = model.cell_bin[*cell];
            model.channel_of[b] == channel || model.bins[b] == channel
        };
        (0..model.cells.len()).filter(is_inside).collect()
    }

    fn eval(&self, spec: &DerivedObservableSpec) -> Result<EvaluatedObservable, String> {
        let model = self.model;
        let keeps = |signal: bool, background: bool| {
            move |cell: &usize| {
                if model.is_signal[*cell] {
                    signal
                } else {
                    background
                }
            }
        };
        match spec {
            DerivedObservableSpec::ChannelTotal {
                name,
                channel,
                include_signal,
                include_background,
            } => {
                let cells = self.cells_of(channel);
                if cells.is_empty() {
                    return Err(format!(
                        "propagate_masked_observables: observable '{name}' references unknown channel '{channel}'"
                    ));
                }
                let kept = keeps(*include_signal, *include_background);
                Ok(self.sum(cells.into_iter().filter(kept)))
            }
            DerivedObservableSpec::ProcessYield {
                name,
                channel,
                process,
            } => {
                let mut cells = self.cells_of(channel);
                cells.retain(|&cell| model.cells[cell].1 == *process);
                if cells.is_empty() {
                    return Err(format!(
                        "propagate_masked_observables: observable '{name}' found no cells for channel '{channel}', process '{process}'"
                    ));
                }
                Ok(self.sum(cells.into_iter()))
            }
            DerivedObservableSpec::BinTotal {
                name,
                bin,
                include_signal,
                include_background,
            } => {
                let b = model.bins.iter().position(|b| b == bin).ok_or_else(|| {
                    format!(
                        "propagate_masked_observables: observable '{name}' references unknown bin '{bin}'"
                    )
                })?;
                let cells = (0..model.cells.len()).filter(|&cell| model.cell_bin[cell] == b);
                Ok(self.sum(cells.filter(keeps(*include_signal, *include_background))))
            }
            DerivedObservableSpec::Ratio {
                name,
                numerator,
                denominator,
            } => {
                let (num, den) = (self.eval(numerator)?, self.eval(denominator)?);
                if den.value == 0.0 || !den.value.is_finite() {
                    return Err(format!(
                        "propagate_masked_observables: ratio '{name}' has zero or non-finite denominator ({})",
                        den.value
                    ));
                }
                let inverse = 1.0 / den.value;
                let ratio = num.value * inverse;
                let derivatives = |num: &[f64], den: &[f64]| -> Vec<f64> {
                    let pairs = num.iter().zip(den);
                    pairs.map(|(n, d)| (n - ratio * d) * inverse).collect()
                };
                Ok(EvaluatedObservable {
                    value: ratio,
                    grad_theta: derivatives(&num.grad_theta, &den.grad_theta),
                    grad_eps_bb: derivatives(&num.grad_eps_bb, &den.grad_eps_bb),
                    from_masked: num.from_masked || den.from_masked,
                })
            }
            DerivedObservableSpec::Expr { name, expr, args } => self.eval_expr(name, expr, args),
        }
    }

    fn eval_expr(
        &self,
        name: &str,
        expr: &Expr,
        args: &[ObservableArg],
    ) -> Result<EvaluatedObservable, String> {
        let error = |e: String| format!("propagate_masked_observables: expr '{name}'{e}");
        expr.check().map_err(|e| error(format!(": {e}")))?;
        if let Some(max) = expr.max_arg().filter(|max| *max >= args.len()) {
            return Err(error(format!(
                " references @{max}, but only {} arguments were provided",
                args.len()
            )));
        }
        let evaluate = |arg: &ObservableArg| match arg {
            ObservableArg::Param(param) => {
                let k = self
                    .model
                    .index(param)
                    .ok_or_else(|| error(format!(" references unknown parameter '{param}'")))?;
                let mut own = self.zero();
                own.value = self.params[k];
                own.grad_theta[k] = 1.0;
                Ok(own)
            }
            ObservableArg::Observable(spec) => self.eval(spec),
        };
        let args: Vec<EvaluatedObservable> =
            args.iter().map(evaluate).collect::<Result<_, String>>()?;
        let values: Vec<f64> = args.iter().map(|arg| arg.value).collect();
        let (value, slopes) = expr.eval_grad(&values);
        if !value.is_finite() {
            return Err(error(format!(" evaluated to non-finite value {value}")));
        }
        let mut result = self.zero();
        result.value = value;
        result.from_masked = args.iter().any(|arg| arg.from_masked);
        let add = |sum: &mut [f64], slope: f64, terms: &[f64]| {
            for (sum, term) in sum.iter_mut().zip(terms) {
                *sum += slope * term;
            }
        };
        for (arg, &slope) in args.iter().zip(&slopes).filter(|(_, slope)| **slope != 0.0) {
            add(&mut result.grad_theta, slope, &arg.grad_theta);
            add(&mut result.grad_eps_bb, slope, &arg.grad_eps_bb);
        }
        Ok(result)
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
    let evaluator = Evaluator::new(model, params);
    let evals: Vec<EvaluatedObservable> = specs
        .iter()
        .map(|spec| evaluator.eval(spec))
        .collect::<Result<_, _>>()?;

    // the parameters' covariance times every gradient
    let shifts: Vec<Vec<f64>> = if let Some(cov) = covariance {
        let free = free_parameters(model, fixed);
        let rows = covariance_rows(cov, n, &free, "propagate_masked_observables")?;
        let shift = |grad: &[f64]| {
            let mut shift = vec![0.0; n];
            for &(k, row) in &rows {
                for &(j, column) in rows.iter().filter(|(j, _)| grad[*j] != 0.0) {
                    shift[k] += cov[(row, column)] * grad[j];
                }
            }
            shift
        };
        evals.iter().map(|e| shift(&e.grad_theta)).collect()
    } else {
        let solve = |e: &EvaluatedObservable| {
            let purpose = "during matrix-free propagation";
            solve_matrix_free(model, params, fixed, &e.grad_theta, 1e-10, purpose)
                .map_err(|e| format!("propagate_masked_observables: {e}"))
        };
        evals.iter().map(solve).collect::<Result<_, _>>()?
    };

    let m = specs.len();
    let mut covariance = DMatrix::zeros(m, m);
    let mut observables = Vec::with_capacity(m);
    for (a, eval) in evals.iter().enumerate() {
        let from_params = |b: usize| -> f64 {
            let pairs = eval.grad_theta.iter().zip(&shifts[b]);
            pairs.map(|(grad, shift)| grad * shift).sum()
        };
        // the independent part of the MC statistics
        let from_mc = |b: usize| -> f64 {
            let bins = eval.grad_eps_bb.iter().zip(&evals[b].grad_eps_bb);
            let term = |((x, y), bb): ((&f64, &f64), &BbBinSens)| {
                let sigma = bb.cond_var.sqrt();
                if sigma > 0.0 {
                    x * y * sigma * sigma
                } else {
                    0.0
                }
            };
            bins.zip(&evaluator.bb).map(term).sum()
        };
        for b in a..m {
            covariance[(a, b)] = from_params(b) + from_mc(b);
            covariance[(b, a)] = covariance[(a, b)];
        }
        let (param_var, mc_var) = (from_params(a), from_mc(a));
        observables.push(PropagatedObservable {
            name: specs[a].name().to_string(),
            value: eval.value,
            error: (param_var + mc_var).max(0.0).sqrt(),
            param_error: param_var.max(0.0).sqrt(),
            mc_stat_error: mc_var.max(0.0).sqrt(),
            from_masked_channel: eval.from_masked,
        });
    }
    let correlation = DMatrix::from_fn(m, m, |a, b| {
        let (sa, sb) = (observables[a].error, observables[b].error);
        if !(sa > 0.0 && sb > 0.0) {
            0.0
        } else if a == b {
            1.0
        } else {
            (covariance[(a, b)] / (sa * sb)).clamp(-1.0, 1.0)
        }
    });
    Ok(PropagatedObservables {
        observables,
        covariance,
        correlation,
    })
}

/// Convenience wrapper propagating `specs` directly from a [`FitResult`].
pub fn propagate_masked_observables_from_fit(
    model: &Model,
    fit: &FitResult,
    specs: &[DerivedObservableSpec],
) -> Result<PropagatedObservables, String> {
    let fixed = held_in_fit(model, &fit.names, &fit.at_bound);
    let covariance = full_covariance(model, fit);
    let usable = covariance.iter().all(|v| v.is_finite());
    let covariance = usable.then_some(&covariance);
    propagate_masked_observables(model, &fit.point, &fixed, covariance, specs)
}

/// Automatically discover all masked channels in `model` and propagate each masked channel's
/// `TotalBkg`, `TotalSig`, `TotalProcs`, and per-process integrated yields.
pub fn propagate_all_masked_channels(
    model: &Model,
    params: &[f64],
    fixed: &[usize],
    covariance: Option<&DMatrix<f64>>,
) -> Result<PropagatedObservables, String> {
    let mut channels: Vec<&String> = Vec::new();
    for (channel, &masked) in model.channel_of.iter().zip(&model.channel_mask) {
        if masked && !channels.contains(&channel) {
            channels.push(channel);
        }
    }
    type Spec = DerivedObservableSpec;
    let mut specs = Vec::new();
    for channel in channels {
        let name = |what: &str| format!("{channel}/{what}");
        specs.push(Spec::channel_background(name("TotalBkg"), channel));
        specs.push(Spec::channel_signal(name("TotalSig"), channel));
        specs.push(Spec::channel_total(name("TotalProcs"), channel));
        let mut processes: Vec<&String> = Vec::new();
        for ((_, process), &b) in model.cells.iter().zip(&model.cell_bin) {
            if model.channel_of[b] == *channel && !processes.contains(&process) {
                processes.push(process);
            }
        }
        let one = |process: &String| Spec::process_yield(name(process), channel, process);
        specs.extend(processes.into_iter().map(one));
    }
    propagate_masked_observables(model, params, fixed, covariance, &specs)
}
