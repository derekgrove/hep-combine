//! `RooMultiPdf` discrete profiling, envelope optimization & single-command `bias-study` (`G2.06`, `REV-STAT-13`).
//!
//! Built directly on top of [`crate::parametric`] and [`crate::pdfs`] with `#![forbid(unsafe_code)]`
//! and zero duplicated likelihood or optimizer code:
//! - [`DiscreteCandidate`], [`DiscreteSlot`], and [`DiscreteModel`] manage multi-category discrete
//!   background model families (`RooMultiPdf`), automatically inferring candidate-exclusive shape
//!   parameters (`own_params`) so inactive parameters are frozen during each fit (preventing flat
//!   directions and singular Hessians) and computing CMS Combine's exact AIC-style penalty
//!   $\Delta\mathrm{NLL}_{\text{pen}}(\vec k) = \sum_s c_s N_{\text{param}, s, k_s}$ (default $c_s = 0.5$,
//!   corresponding to $+N_{\text{param}}$ on $2\mathrm{NLL}$).
//! - Four envelope solvers ([`EnvelopeStrategy`]):
//!   - [`EnvelopeStrategy::Exhaustive`]: exact enumeration over $\prod_s K_s$ combinations;
//!   - [`EnvelopeStrategy::CoordDescent`]: CMS Combine's `CascadeMinimizer` discrete coordinate descent;
//!   - [`EnvelopeStrategy::BranchAndBound`]: *Beyond Combine* branch-and-bound pruning using
//!     per-channel uncoupled lower bounds (exact *conditional* on each non-convex relaxation
//!     sub-fit attaining its global minimum via multi-start search, with automatic leaf bound
//!     verification and exhaustive fallback on any detected violation);
//!   - [`EnvelopeStrategy::Auto`]: `Exhaustive` for $\le 2048$ combos (guaranteeing exact envelope
//!     optima and full-space AIC/profile-NLL model-averaging weights), else `CoordDescent`
//!     (explicitly flagged as heuristic).
//! - Smooth AIC / penalized profile-NLL model-averaging diagnostics (`REV-STAT-13`): exact
//!   overflow-free Akaike weights $w_{\vec k} \propto \exp(-\Delta\mathrm{NLL}_{\text{pen}}(\vec k))$
//!   and smooth log-sum-exp curve
//!   $2\Delta\mathrm{NLL}_{\text{AIC}}(\mu) = 2\bigl(\mathrm{FE}(\mu) - \min_{\mu'}\mathrm{FE}(\mu')\bigr)$
//!   where $\mathrm{FE}(\mu) = -\ln\sum_{\vec k}\exp(-\mathrm{NLL}_{\text{pen}}(\mu; \vec k))$
//!   (normalized to `0` at its minimum over $\mu$, without a Laplace Hessian-determinant or
//!   prior-volume Occam factor) alongside the exact discrete lower envelope.
//! - Full statistical drivers: [`fit_discrete`], parallel [`profile_envelope_1d`] (with exact
//!   switching points and 68%/95% crossings), [`envelope_significance`], [`envelope_limits`],
//!   stat-only discrete floating ([`DiscreteModel::freeze_constrained_nuisances_keeping_discrete`]),
//!   index locking ([`DiscreteModel::lock_index`]), and single-command [`run_bias_study`].

use std::collections::{BTreeSet, HashMap, HashSet};

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
use serde_json::{json, Map, Value};
use statrs::function::erf::erfc_inv;
use statrs::function::gamma::ln_gamma;

use crate::error::{EngineError, EngineResult};
use crate::fit::{hessian_fg, FitResult, Rng};
use crate::likelihood::{asymptotic_limits_generic, significance_generic, DiscreteLikelihood};
use crate::multidim::{DELTA_NLL_1SIGMA, DELTA_NLL_95_1D};
use crate::parametric::{
    fit_parametric_with, generate_asimov_parametric_at, generate_toy_parametric, CountConstraint,
    CountConstraintKind, ParametricChannel, ParametricFitOptions, ParametricModel,
};
use crate::pdfs::special::{erf, erfc, erfcx};
use crate::pdfs::{ParamRef, Pdf};
use crate::roots::brentq;
use crate::stats::{Limits, LimitsOptions, Significance, SignificanceOptions};

/// Minimum safety floor for Branch-and-Bound pruning and leaf bound-invariant verification.
const BNB_PRUNE_SAFETY_FLOOR: f64 = 1e-4;

/// Compute a conservative, scale- and tolerance-adaptive safety margin for Branch-and-Bound
/// pruning and leaf lower-bound verification (`EXT-02`).
///
/// Combines:
/// - an absolute term scaled to the optimizer EDM tolerance (`fit_tol`) and the number of summed
///   relaxation sub-problems (`n_subproblems`), floored at [`BNB_PRUNE_SAFETY_FLOOR`];
/// - a relative term proportional to objective magnitude (`max(1, |lower_bound|, |ref_nll|)`) so
///   large-NLL datasets never suffer false pruning from floating-point or finite-step Hessian noise.
#[inline]
fn bnb_prune_margin(fit_tol: f64, n_subproblems: usize, lower_bound: f64, ref_nll: f64) -> f64 {
    let tol = if fit_tol.is_finite() && fit_tol > 0.0 {
        fit_tol
    } else {
        1e-6
    };
    let n_sub = n_subproblems.max(1) as f64;
    let scale = 1.0_f64
        .max(if lower_bound.is_finite() {
            lower_bound.abs()
        } else {
            1.0
        })
        .max(if ref_nll.is_finite() {
            ref_nll.abs()
        } else {
            1.0
        });
    let abs_term = (50.0 * n_sub * tol).max(BNB_PRUNE_SAFETY_FLOOR);
    let rel_term = 1e-9_f64.max(1e-3 * tol) * scale;
    abs_term.max(rel_term)
}

/// Deterministic SplitMix64 mixing helper for bit-reproducible per-toy RNG seeds in parallel runs.
#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Derive an independent deterministic seed from `(base_seed, truth_idx, mu_idx, toy_idx)`.
#[inline]
fn derive_toy_seed(base_seed: u64, truth_idx: usize, mu_idx: usize, toy_idx: usize) -> u64 {
    let mut s = splitmix64(base_seed ^ 0xD15C_2E7E_B1A5_0001);
    s = splitmix64(s ^ (truth_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    s = splitmix64(s ^ (mu_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    splitmix64(s ^ (toy_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
}

// ============================================================================
// 1. Core Discrete Model Structures
// ============================================================================

/// One candidate PDF inside a [`DiscreteSlot`] (`RooMultiPdf` member).
#[derive(Debug, Clone, PartialEq)]
pub struct DiscreteCandidate {
    /// Human-readable candidate PDF name (e.g., `"bkg_exp"`, `"bkg_bern2"`, `"bkg_pow"`).
    pub name: String,
    /// Differentiable shape PDF replacing the slot's target component PDF when active.
    pub pdf: Pdf,
    /// Optional replacement expected-yield reference; if `None`, keeps the component's existing `yield_ref`.
    pub yield_ref: Option<ParamRef>,
    /// Effective free parameter count $N_{\text{param}}$ for the discrete profiling penalty.
    /// If `None`, automatically computed as `pdf.n_free_shape_params(Some(&constant_mask)) as f64`.
    pub n_params: Option<f64>,
    /// Global parameter indices belonging exclusively to this candidate PDF.
    /// If empty, automatically inferred by [`DiscreteModel::new`] as the set difference of this
    /// candidate's active parameters against shared and other-candidate parameters.
    pub own_params: Vec<usize>,
}

impl DiscreteCandidate {
    /// Construct a candidate PDF with automatic `n_params` counting, inherited `yield_ref`,
    /// and automatic `own_params` inference.
    pub fn new(name: impl Into<String>, pdf: Pdf) -> Self {
        Self {
            name: name.into(),
            pdf,
            yield_ref: None,
            n_params: None,
            own_params: Vec::new(),
        }
    }

    /// Override the component's `yield_ref` when this candidate is active.
    pub fn with_yield_ref(mut self, yield_ref: ParamRef) -> Self {
        self.yield_ref = Some(yield_ref);
        self
    }

    /// Explicitly set the effective parameter count $N_{\text{param}}$ used in the penalty term.
    pub fn with_n_params(mut self, n_params: f64) -> Self {
        self.n_params = Some(n_params);
        self
    }

    /// Explicitly set candidate-exclusive parameter indices.
    pub fn with_own_params(mut self, own_params: Vec<usize>) -> Self {
        self.own_params = own_params;
        self
    }

    /// Collect all global parameter indices referenced by this candidate's `pdf` and optional `yield_ref`.
    fn referenced_params(&self) -> Vec<usize> {
        let mut refs = self.pdf.active_params();
        if let Some(yr) = &self.yield_ref {
            yr.collect_params(&mut refs);
        }
        refs.sort_unstable();
        refs.dedup();
        refs
    }
}

/// One discrete model-choice index (`RooMultiPdf` + `RooCategory` `pdfindex`) attached to a
/// specific `(channel_idx, component_idx)` of a [`ParametricModel`].
#[derive(Debug, Clone, PartialEq)]
pub struct DiscreteSlot {
    /// Discrete index name (e.g., `"pdfindex_cat0"`).
    pub index_name: String,
    /// Target channel index in [`DiscreteModel::base`]`::channels`.
    pub channel_idx: usize,
    /// Target component index inside that channel's `components` vector.
    pub component_idx: usize,
    /// Penalty factor $c$ per free parameter on NLL (default `0.5`, matching CMS Combine's
    /// `RooMultiPdf::cFactor = 0.5`, i.e., $+2c N_{\text{param}} = +N_{\text{param}}$ on $2\mathrm{NLL}$).
    pub correction: f64,
    /// Candidate PDFs indexed `0..candidates.len()`.
    pub candidates: Vec<DiscreteCandidate>,
    /// Default candidate index (used for initial state and pre-fit Asimov generation).
    pub default_index: usize,
    /// Optional locked candidate index (matching `--setParameters pdfindex=i --freezeParameters pdfindex`).
    pub frozen_index: Option<usize>,
}

impl DiscreteSlot {
    /// Construct a discrete slot with CMS Combine's default penalty factor `correction = 0.5`,
    /// `default_index = 0`, and `frozen_index = None`.
    pub fn new(
        index_name: impl Into<String>,
        channel_idx: usize,
        component_idx: usize,
        candidates: Vec<DiscreteCandidate>,
    ) -> Self {
        Self {
            index_name: index_name.into(),
            channel_idx,
            component_idx,
            correction: 0.5,
            candidates,
            default_index: 0,
            frozen_index: None,
        }
    }

    /// Active candidate indices for this slot (`vec![i]` if frozen, else `0..candidates.len()`).
    pub fn active_indices(&self) -> Vec<usize> {
        match self.frozen_index {
            Some(idx) => vec![idx],
            None => (0..self.candidates.len()).collect(),
        }
    }

    /// Effective parameter count $N_{\text{param}}$ for candidate `cand_idx`.
    ///
    /// [`DiscreteModel::new`] freezes `cand.n_params` at model construction time (matching CMS
    /// Combine `RooMultiPdf` construction-time freeze across both binary and declarative paths,
    /// `PAR-17`); the `constant_mask` fallback applies only if a standalone `DiscreteSlot` is
    /// queried directly before construction.
    pub fn effective_n_params(&self, cand_idx: usize, constant_mask: &[bool]) -> f64 {
        match self.candidates.get(cand_idx) {
            Some(cand) => cand
                .n_params
                .unwrap_or_else(|| cand.pdf.n_free_shape_params(Some(constant_mask)) as f64),
            None => 0.0,
        }
    }

    /// Exact NLL penalty contribution $c \cdot N_{\text{param}}$ for candidate `cand_idx`.
    pub fn penalty_for(&self, cand_idx: usize, constant_mask: &[bool]) -> f64 {
        self.correction * self.effective_n_params(cand_idx, constant_mask)
    }

    /// Flatten a nested discrete choice tree (`WS-05`: e.g. a `RooMultiPdf` whose branches contain
    /// inner `RooMultiPdf`s) into a single canonical [`DiscreteSlot`] with `correction = 1.0` and
    /// exact precomputed per-candidate penalty contributions in `cand.n_params`.
    ///
    /// Each entry in `branches` is `(branch_penalty_offset, candidates)` where
    /// `branch_penalty_offset` is any additional outer-level NLL penalty for that branch and each
    /// `(cand, inner_correction)` carries its inner penalty multiplier.
    pub fn from_nested_branches(
        index_name: impl Into<String>,
        channel_idx: usize,
        component_idx: usize,
        branches: Vec<(f64, Vec<(DiscreteCandidate, f64)>)>,
        default_flat_index: usize,
        constant_mask: &[bool],
    ) -> Result<Self, String> {
        let mut flat = Vec::new();
        for (outer_pen, cands) in branches {
            if !outer_pen.is_finite() || outer_pen < 0.0 {
                return Err(format!(
                    "from_nested_branches: invalid outer penalty {outer_pen}"
                ));
            }
            for (mut cand, inner_corr) in cands {
                if !inner_corr.is_finite() || inner_corr < 0.0 {
                    return Err(format!(
                        "from_nested_branches: invalid inner correction {inner_corr}"
                    ));
                }
                let eff_n = cand
                    .n_params
                    .unwrap_or_else(|| cand.pdf.n_free_shape_params(Some(constant_mask)) as f64);
                cand.n_params = Some(outer_pen + inner_corr * eff_n);
                flat.push(cand);
            }
        }
        if flat.is_empty() {
            return Err("from_nested_branches: requires at least one candidate".into());
        }
        let default_index = default_flat_index.min(flat.len() - 1);
        Ok(Self {
            index_name: index_name.into(),
            channel_idx,
            component_idx,
            correction: 1.0,
            candidates: flat,
            default_index,
            frozen_index: None,
        })
    }
}

/// Simultaneous parametric statistical model augmented with one or more [`DiscreteSlot`]s
/// (`RooMultiPdf` discrete profiling envelope).
#[derive(Debug, Clone)]
pub struct DiscreteModel {
    /// Underlying simultaneous parametric/hybrid likelihood model.
    pub base: ParametricModel,
    /// Discrete PDF-choice slots attached to channel components.
    pub slots: Vec<DiscreteSlot>,
}

impl DiscreteModel {
    /// Typed variant of [`Self::from_compiled`] returning [`EngineResult`].
    pub fn from_compiled_typed(
        compiled: &crate::workspace::compile::CompiledWorkspace,
    ) -> EngineResult<Self> {
        Self::from_compiled(compiled)
            .map_err(|e| EngineError::invalid_argument("DiscreteModel::from_compiled", e))
    }

    /// Build a [`DiscreteModel`] directly from a [`crate::workspace::compile::CompiledWorkspace`],
    /// unfreezing all candidate-exclusive parameters so [`Self::materialize`] dynamically holds
    /// inactive candidates constant per combination.
    pub fn from_compiled(
        compiled: &crate::workspace::compile::CompiledWorkspace,
    ) -> Result<Self, String> {
        let base = compiled.model_with_unfrozen_discrete_params();
        let slots = compiled
            .discrete_slots
            .iter()
            .map(|slot| DiscreteSlot {
                index_name: slot.index_name.clone(),
                channel_idx: slot.channel_idx,
                component_idx: slot.component_idx,
                correction: slot.correction,
                candidates: slot
                    .candidates
                    .iter()
                    .map(|c| DiscreteCandidate {
                        name: c.name.clone(),
                        pdf: c.pdf.clone(),
                        yield_ref: c.yield_ref.clone(),
                        n_params: c.n_params,
                        own_params: c.own_params.clone(),
                    })
                    .collect(),
                default_index: slot.default_index,
                frozen_index: None,
            })
            .collect();
        Self::new(base, slots)
    }

    /// Construct and validate a [`DiscreteModel`], automatically inferring `own_params` for any
    /// candidate whose `own_params` is empty and synchronizing `base.discrete_indices`.
    pub fn new(mut base: ParametricModel, mut slots: Vec<DiscreteSlot>) -> Result<Self, String> {
        base.validate()?;
        validate_slots(&base, &slots)?;

        // Collect all parameters referenced outside discrete slots (POIs, non-slot components,
        // BinnedTemplate channels, and base yield_ref of slot components when inherited).
        let base_shared = collect_non_slot_params(&base, &slots);

        // Precompute union of referenced params per slot across all its candidates.
        let slot_cand_refs: Vec<Vec<Vec<usize>>> = slots
            .iter()
            .map(|slot| {
                slot.candidates
                    .iter()
                    .map(DiscreteCandidate::referenced_params)
                    .collect()
            })
            .collect();

        for (s_idx, slot) in slots.iter_mut().enumerate() {
            for (c_idx, cand) in slot.candidates.iter_mut().enumerate() {
                if !cand.own_params.is_empty() {
                    cand.own_params.sort_unstable();
                    cand.own_params.dedup();
                    continue;
                }
                let mut used_elsewhere = base_shared.clone();
                // Parameters used by other candidates in the same slot.
                for (other_c, other_refs) in slot_cand_refs[s_idx].iter().enumerate() {
                    if other_c != c_idx {
                        used_elsewhere.extend(other_refs.iter().copied());
                    }
                }
                // Parameters used by any candidate in any other slot.
                for (other_s, other_slot_refs) in slot_cand_refs.iter().enumerate() {
                    if other_s != s_idx {
                        for rlist in other_slot_refs {
                            used_elsewhere.extend(rlist.iter().copied());
                        }
                    }
                }
                cand.own_params = slot_cand_refs[s_idx][c_idx]
                    .iter()
                    .copied()
                    .filter(|p| !used_elsewhere.contains(p))
                    .collect();
                cand.own_params.sort_unstable();
                cand.own_params.dedup();
            }
        }

        // Freeze effective `n_params` at model construction time (PAR-17) so declarative and binary
        // workspace paths use a consistent construction-time penalty count even if parameter
        // constancy changes later (matching Combine's `RooMultiPdf` convention).
        let mut init_const_mask = vec![false; base.names.len()];
        for &idx in &base.constant {
            if let Some(flag) = init_const_mask.get_mut(idx) {
                *flag = true;
            }
        }
        for slot in &mut slots {
            for cand in &mut slot.candidates {
                if cand.n_params.is_none() {
                    cand.n_params =
                        Some(cand.pdf.n_free_shape_params(Some(&init_const_mask)) as f64);
                }
            }
        }

        base.discrete_indices = slots
            .iter()
            .map(|s| {
                (
                    s.index_name.clone(),
                    s.frozen_index.unwrap_or(s.default_index),
                )
            })
            .collect();

        Ok(Self { base, slots })
    }

    /// Validate structural invariants of `base` and all `slots`.
    pub fn validate(&self) -> Result<(), String> {
        self.base.validate()?;
        validate_slots(&self.base, &self.slots)
    }

    /// Constant-parameter boolean mask parallel to `self.base.names`.
    pub fn constant_mask(&self) -> Vec<bool> {
        let mut mask = vec![false; self.base.names.len()];
        for &idx in &self.base.constant {
            if let Some(flag) = mask.get_mut(idx) {
                *flag = true;
            }
        }
        mask
    }

    /// Total number of active discrete combinations $\prod_s K_s^{\text{active}}$ (saturating).
    pub fn total_combinations(&self) -> usize {
        self.slots.iter().fold(1usize, |acc, s| {
            acc.saturating_mul(s.active_indices().len())
        })
    }

    /// Default candidate combination (respecting any `frozen_index`).
    pub fn default_combo(&self) -> Vec<usize> {
        self.slots
            .iter()
            .map(|s| s.frozen_index.unwrap_or(s.default_index))
            .collect()
    }

    /// Lexicographic enumeration of all active discrete combinations (respecting `frozen_index`).
    pub fn enumerate_combinations(&self) -> Vec<Vec<usize>> {
        let mut combos: Vec<Vec<usize>> = vec![Vec::with_capacity(self.slots.len())];
        for slot in &self.slots {
            let active = slot.active_indices();
            let mut next = Vec::with_capacity(combos.len().saturating_mul(active.len()));
            for prefix in &combos {
                for &idx in &active {
                    let mut row = Vec::with_capacity(prefix.len() + 1);
                    row.extend_from_slice(prefix);
                    row.push(idx);
                    next.push(row);
                }
            }
            combos = next;
        }
        combos
    }

    /// Candidate names for each slot in `combo`.
    pub fn combo_names(&self, combo: &[usize]) -> Vec<String> {
        self.slots
            .iter()
            .zip(combo)
            .map(|(slot, &idx)| {
                slot.candidates
                    .get(idx)
                    .map(|c| c.name.clone())
                    .unwrap_or_else(|| format!("idx{idx}"))
            })
            .collect()
    }

    /// Compact human-readable label for a combination (`cand.name` for 1 slot, `"c0 / c1 / ..."` for multi-slot).
    pub fn combo_label(&self, combo: &[usize]) -> String {
        let names = self.combo_names(combo);
        if names.is_empty() {
            "base".to_string()
        } else {
            names.join(" / ")
        }
    }

    /// Total discrete profiling NLL penalty $\Delta\mathrm{NLL}_{\text{pen}}(\vec k) = \sum_s c_s N_{\text{param}, s, k_s}$.
    pub fn penalty(&self, combo: &[usize]) -> Result<f64, String> {
        if combo.len() != self.slots.len() {
            return Err(format!(
                "combo length ({}) does not match slot count ({})",
                combo.len(),
                self.slots.len()
            ));
        }
        let mask = self.constant_mask();
        let mut total = 0.0_f64;
        for (s, &cand_idx) in combo.iter().enumerate() {
            let slot = &self.slots[s];
            if cand_idx >= slot.candidates.len() {
                return Err(format!(
                    "slot '{}' candidate index {cand_idx} out of range (len={})",
                    slot.index_name,
                    slot.candidates.len()
                ));
            }
            total += slot.penalty_for(cand_idx, &mask);
        }
        Ok(total)
    }

    /// Materialize a concrete [`ParametricModel`] for discrete combination `combo`:
    /// - Swaps each slot's component PDF (and optional `yield_ref`) into a cloned [`ParametricModel`];
    /// - Updates `discrete_indices` on the materialized model;
    /// - Collects ALL exclusive / unused parameters of **inactive** candidates into `inactive_fixed`
    ///   at their initial values so the Hessian is strictly non-singular and L-BFGS never drifts on
    ///   flat directions;
    /// - Returns `(materialized_model, inactive_fixed, total_penalty)`.
    #[allow(clippy::type_complexity)]
    pub fn materialize(
        &self,
        combo: &[usize],
    ) -> Result<(ParametricModel, Vec<(String, f64)>, f64), String> {
        self.validate()?;
        if combo.len() != self.slots.len() {
            return Err(format!(
                "materialize: combo length ({}) does not match slot count ({})",
                combo.len(),
                self.slots.len()
            ));
        }

        let mask = self.constant_mask();
        let mut model = self.base.clone();
        let mut total_penalty = 0.0_f64;
        let mut active_used = collect_non_slot_params(&self.base, &self.slots);

        for (s, &cand_idx) in combo.iter().enumerate() {
            let slot = &self.slots[s];
            let cand = slot.candidates.get(cand_idx).ok_or_else(|| {
                format!(
                    "materialize: slot '{}' candidate index {cand_idx} out of range (len={})",
                    slot.index_name,
                    slot.candidates.len()
                )
            })?;

            // Swap PDF (and optional yield_ref) into the cloned ParametricModel.
            let ch = model.channels.get_mut(slot.channel_idx).ok_or_else(|| {
                format!(
                    "materialize: slot '{}' channel_idx {} out of range",
                    slot.index_name, slot.channel_idx
                )
            })?;
            let comps = match ch {
                ParametricChannel::Unbinned { components, .. }
                | ParametricChannel::BinnedParametric { components, .. } => components,
                ParametricChannel::BinnedTemplate { name, .. } => {
                    return Err(format!(
                        "materialize: slot '{}' cannot target BinnedTemplate channel '{name}'",
                        slot.index_name
                    ));
                }
            };
            let comp = comps.get_mut(slot.component_idx).ok_or_else(|| {
                format!(
                    "materialize: slot '{}' component_idx {} out of range",
                    slot.index_name, slot.component_idx
                )
            })?;
            comp.pdf = cand.pdf.clone();
            if let Some(yr) = &cand.yield_ref {
                comp.yield_ref = yr.clone();
            }

            // Record active parameters used by the chosen candidate (and component yield_ref).
            for p in cand.referenced_params() {
                active_used.insert(p);
            }
            let mut yr_refs = Vec::new();
            comp.yield_ref.collect_params(&mut yr_refs);
            for p in yr_refs {
                active_used.insert(p);
            }

            total_penalty += slot.penalty_for(cand_idx, &mask);
        }

        model.discrete_indices = self
            .slots
            .iter()
            .zip(combo)
            .map(|(s, &idx)| (s.index_name.clone(), idx))
            .collect();

        // Collect all inactive candidate parameters not needed by any active component/POI.
        let mut inactive_indices = BTreeSet::new();
        for (s, &active_idx) in combo.iter().enumerate() {
            let slot = &self.slots[s];
            for (c_idx, cand) in slot.candidates.iter().enumerate() {
                if c_idx == active_idx {
                    continue;
                }
                for &p in &cand.own_params {
                    if !active_used.contains(&p) {
                        inactive_indices.insert(p);
                    }
                }
                for p in cand.referenced_params() {
                    if !active_used.contains(&p) {
                        inactive_indices.insert(p);
                    }
                }
            }
        }

        let inactive_fixed: Vec<(String, f64)> = inactive_indices
            .into_iter()
            .filter_map(|p| {
                let name = self.base.names.get(p)?;
                let val = self.base.initial.get(p).copied()?;
                Some((name.clone(), val))
            })
            .collect();

        Ok((model, inactive_fixed, total_penalty))
    }

    /// Return `(name, value)` pairs freezing ALL constrained systematic nuisances (Gaussian,
    /// bifurcated-Gaussian, formula constraints, and embedded template constraints) at their
    /// global observables / initial values while keeping ALL discrete indices AND active
    /// unconstrained background shape/yield parameters floating!
    ///
    /// Matches CMS Combine's `--freezeParameters allConstrainedNuisances` rule for stat-only
    /// discrete profiling (`G2.06`).
    pub fn freeze_constrained_nuisances_keeping_discrete(&self) -> Vec<(String, f64)> {
        let indices = self.constrained_nuisance_indices();
        indices
            .into_iter()
            .filter_map(|idx| {
                let name = self.base.names.get(idx)?;
                let val = self
                    .base
                    .gobs
                    .get(idx)
                    .copied()
                    .filter(|v| v.is_finite())
                    .or_else(|| self.base.initial.get(idx).copied())?;
                Some((name.clone(), val))
            })
            .collect()
    }

    /// Like [`DiscreteModel::freeze_constrained_nuisances_keeping_discrete`], but freezes each
    /// constrained nuisance at its post-fit value in `point` (matching Combine's post-fit
    /// `--snapshotName MultiDimFit --freezeParameters allConstrainedNuisances` breakdown).
    pub fn freeze_constrained_nuisances_at(
        &self,
        point: &[f64],
    ) -> Result<Vec<(String, f64)>, String> {
        if point.len() != self.base.names.len() {
            return Err(format!(
                "freeze_constrained_nuisances_at: point length ({}) does not match model ({})",
                point.len(),
                self.base.names.len()
            ));
        }
        let indices = self.constrained_nuisance_indices();
        let mut out = Vec::with_capacity(indices.len());
        for idx in indices {
            if let (Some(name), Some(&val)) = (self.base.names.get(idx), point.get(idx)) {
                out.push((name.clone(), val));
            }
        }
        Ok(out)
    }

    /// Sorted, deduplicated indices of all constrained nuisance parameters (excluding POIs).
    fn constrained_nuisance_indices(&self) -> BTreeSet<usize> {
        let mut indices = BTreeSet::new();
        for c in &self.base.constraints {
            if !self.base.pois.contains(&c.index) {
                indices.insert(c.index);
            }
        }
        for fc in &self.base.formula_constraints {
            for &k in &fc.args {
                if !self.base.pois.contains(&k) {
                    indices.insert(k);
                }
            }
        }
        for cc in &self.base.count_constraints {
            let mut tmp = Vec::new();
            cc.collect_params(&mut tmp);
            for k in tmp {
                if !self.base.pois.contains(&k) {
                    indices.insert(k);
                }
            }
        }
        for mvg in &self.base.multivar_constraints {
            let mut tmp = Vec::new();
            mvg.collect_params(&mut tmp);
            for k in tmp {
                if !self.base.pois.contains(&k) {
                    indices.insert(k);
                }
            }
        }
        for ch in &self.base.channels {
            if let ParametricChannel::BinnedTemplate {
                model, param_map, ..
            } = ch
            {
                for c in &model.constraints {
                    if !model.is_constraint_ignored(c.index) {
                        if let Some(&global_idx) = param_map.get(c.index) {
                            if !self.base.pois.contains(&global_idx) {
                                indices.insert(global_idx);
                            }
                        }
                    }
                }
                for &k in &model.poisson {
                    if !model.is_constraint_ignored(k) {
                        if let Some(&global_idx) = param_map.get(k) {
                            if !self.base.pois.contains(&global_idx) {
                                indices.insert(global_idx);
                            }
                        }
                    }
                }
                for fc in &model.formula_constraints {
                    for &k in &fc.args {
                        if let Some(&global_idx) = param_map.get(k) {
                            if !self.base.pois.contains(&global_idx) {
                                indices.insert(global_idx);
                            }
                        }
                    }
                }
            }
        }
        indices
    }

    /// Lock discrete index `index_name` to candidate `idx`
    /// (matching `--setParameters <index_name>=<idx> --freezeParameters <index_name>`).
    pub fn lock_index(&mut self, index_name: &str, idx: usize) -> Result<(), String> {
        let pos = self
            .slots
            .iter()
            .position(|s| s.index_name == index_name)
            .ok_or_else(|| format!("lock_index: unknown discrete index '{index_name}'"))?;
        let n_cand = self.slots[pos].candidates.len();
        if idx >= n_cand {
            return Err(format!(
                "lock_index: index {idx} out of range for '{index_name}' (has {n_cand} candidates)"
            ));
        }
        self.slots[pos].frozen_index = Some(idx);
        if let Some(entry) = self.base.discrete_indices.get_mut(pos) {
            entry.1 = idx;
        }
        Ok(())
    }

    /// Unlock a previously locked discrete index so all its candidates float again.
    pub fn unlock_index(&mut self, index_name: &str) -> Result<(), String> {
        let pos = self
            .slots
            .iter()
            .position(|s| s.index_name == index_name)
            .ok_or_else(|| format!("unlock_index: unknown discrete index '{index_name}'"))?;
        self.slots[pos].frozen_index = None;
        if let Some(entry) = self.base.discrete_indices.get_mut(pos) {
            entry.1 = self.slots[pos].default_index;
        }
        Ok(())
    }

    /// Wrap this discrete model with an explicit [`EnvelopeStrategy`] for polymorphic use through
    /// the [`crate::likelihood::ProfileableLikelihood`] inference engine.
    pub fn with_strategy(&self, strategy: EnvelopeStrategy) -> DiscreteLikelihood {
        DiscreteLikelihood::new(self.clone(), strategy)
    }

    /// Generate an Asimov [`DiscreteModel`] from combination `gen_combo` at parameter vector
    /// `gen_params`, replacing channel data and `gobs` while keeping all discrete slots intact.
    pub fn with_asimov_from(
        &self,
        gen_combo: &[usize],
        gen_params: &[f64],
    ) -> Result<DiscreteModel, String> {
        let (gen_model, _, _) = self.materialize(gen_combo)?;
        let asimov_mat = generate_asimov_parametric_at(&gen_model, gen_params)?;
        Ok(self.clone_with_datasets_from(&asimov_mat))
    }

    /// Generate a deterministic frequentist toy [`DiscreteModel`] from combination `gen_combo` at
    /// `gen_params`, replacing channel data and `gobs` while keeping all discrete slots intact.
    pub fn with_toy_from(
        &self,
        gen_combo: &[usize],
        gen_params: &[f64],
        rng: &mut Rng,
    ) -> Result<DiscreteModel, String> {
        let (gen_model, _, _) = self.materialize(gen_combo)?;
        let toy_mat = generate_toy_parametric(&gen_model, gen_params, rng)?;
        Ok(self.clone_with_datasets_from(&toy_mat))
    }

    /// Copy channel datasets and global observables from a materialized model back onto `self`.
    fn clone_with_datasets_from(&self, src: &ParametricModel) -> DiscreteModel {
        let mut out = self.clone();
        out.base.gobs = src.gobs.clone();
        out.base.formula_constraint_gobs = src.formula_constraint_gobs.clone();
        out.base.count_constraints = src.count_constraints.clone();
        out.base.multivar_constraints = src.multivar_constraints.clone();
        for (dst_ch, src_ch) in out.base.channels.iter_mut().zip(&src.channels) {
            match (dst_ch, src_ch) {
                (
                    ParametricChannel::Unbinned { data: dst, .. },
                    ParametricChannel::Unbinned { data: s, .. },
                ) => {
                    *dst = s.clone();
                }
                (
                    ParametricChannel::BinnedParametric { data: dst, .. },
                    ParametricChannel::BinnedParametric { data: s, .. },
                ) => {
                    *dst = s.clone();
                }
                (
                    ParametricChannel::BinnedTemplate { model: dst, .. },
                    ParametricChannel::BinnedTemplate { model: s, .. },
                ) => {
                    *dst = s.clone();
                }
                _ => {}
            }
        }
        out
    }
}

fn validate_slots(base: &ParametricModel, slots: &[DiscreteSlot]) -> Result<(), String> {
    let n_params = base.names.len();
    let mut seen_names = BTreeSet::new();
    let mut seen_targets = BTreeSet::new();

    for slot in slots {
        if slot.index_name.is_empty() {
            return Err("DiscreteSlot index_name cannot be empty".into());
        }
        if !seen_names.insert(slot.index_name.clone()) {
            return Err(format!(
                "duplicate DiscreteSlot index_name '{}'",
                slot.index_name
            ));
        }
        if !slot.correction.is_finite() || slot.correction < 0.0 {
            return Err(format!(
                "DiscreteSlot '{}' correction must be finite >= 0, got {}",
                slot.index_name, slot.correction
            ));
        }
        let ch = base.channels.get(slot.channel_idx).ok_or_else(|| {
            format!(
                "DiscreteSlot '{}' channel_idx {} out of range (model has {} channels)",
                slot.index_name,
                slot.channel_idx,
                base.channels.len()
            )
        })?;
        let n_comp = match ch {
            ParametricChannel::Unbinned { components, .. }
            | ParametricChannel::BinnedParametric { components, .. } => components.len(),
            ParametricChannel::BinnedTemplate { name, .. } => {
                return Err(format!(
                    "DiscreteSlot '{}' cannot attach to BinnedTemplate channel '{name}'",
                    slot.index_name
                ));
            }
        };
        if slot.component_idx >= n_comp {
            return Err(format!(
                "DiscreteSlot '{}' component_idx {} out of range (channel has {n_comp} components)",
                slot.index_name, slot.component_idx
            ));
        }
        if !seen_targets.insert((slot.channel_idx, slot.component_idx)) {
            return Err(format!(
                "multiple DiscreteSlots target the same (channel_idx={}, component_idx={})",
                slot.channel_idx, slot.component_idx
            ));
        }
        if slot.candidates.is_empty() {
            return Err(format!(
                "DiscreteSlot '{}' requires at least one candidate PDF",
                slot.index_name
            ));
        }
        if slot.default_index >= slot.candidates.len() {
            return Err(format!(
                "DiscreteSlot '{}' default_index {} out of range (len={})",
                slot.index_name,
                slot.default_index,
                slot.candidates.len()
            ));
        }
        if let Some(fi) = slot.frozen_index {
            if fi >= slot.candidates.len() {
                return Err(format!(
                    "DiscreteSlot '{}' frozen_index {fi} out of range (len={})",
                    slot.index_name,
                    slot.candidates.len()
                ));
            }
        }
        for (c_idx, cand) in slot.candidates.iter().enumerate() {
            if cand.name.is_empty() {
                return Err(format!(
                    "DiscreteSlot '{}' candidate {c_idx} has an empty name",
                    slot.index_name
                ));
            }
            if let Some(np) = cand.n_params {
                if !np.is_finite() || np < 0.0 {
                    return Err(format!(
                        "DiscreteSlot '{}' candidate '{}' has invalid n_params {np}",
                        slot.index_name, cand.name
                    ));
                }
            }
            for p in cand.referenced_params() {
                if p >= n_params {
                    return Err(format!(
                        "DiscreteSlot '{}' candidate '{}' references param index {p} out of range (n={n_params})",
                        slot.index_name, cand.name
                    ));
                }
            }
            for &p in &cand.own_params {
                if p >= n_params {
                    return Err(format!(
                        "DiscreteSlot '{}' candidate '{}' own_params index {p} out of range (n={n_params})",
                        slot.index_name, cand.name
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Collect parameter indices used outside discrete-slot candidate PDFs (POIs, non-slot components,
/// embedded template channels, and inherited component yield references).
fn collect_non_slot_params(base: &ParametricModel, slots: &[DiscreteSlot]) -> BTreeSet<usize> {
    let mut used = BTreeSet::new();
    for &p in &base.pois {
        used.insert(p);
    }
    for cc in &base.count_constraints {
        let mut tmp = Vec::new();
        cc.collect_params(&mut tmp);
        for p in tmp {
            used.insert(p);
        }
    }
    for mvg in &base.multivar_constraints {
        let mut tmp = Vec::new();
        mvg.collect_params(&mut tmp);
        for p in tmp {
            used.insert(p);
        }
    }
    for (ch_idx, ch) in base.channels.iter().enumerate() {
        match ch {
            ParametricChannel::Unbinned { components, .. }
            | ParametricChannel::BinnedParametric { components, .. } => {
                for (comp_idx, comp) in components.iter().enumerate() {
                    let slot_opt = slots
                        .iter()
                        .find(|s| s.channel_idx == ch_idx && s.component_idx == comp_idx);
                    match slot_opt {
                        None => {
                            for p in comp.pdf.active_params() {
                                used.insert(p);
                            }
                            let mut yr = Vec::new();
                            comp.yield_ref.collect_params(&mut yr);
                            for p in yr {
                                used.insert(p);
                            }
                        }
                        Some(slot) => {
                            // If any candidate inherits the base component's yield_ref, it is shared.
                            if slot.candidates.iter().any(|c| c.yield_ref.is_none()) {
                                let mut yr = Vec::new();
                                comp.yield_ref.collect_params(&mut yr);
                                for p in yr {
                                    used.insert(p);
                                }
                            }
                        }
                    }
                }
            }
            ParametricChannel::BinnedTemplate { param_map, .. } => {
                for &p in param_map {
                    used.insert(p);
                }
            }
        }
    }
    used
}

// ============================================================================
// 2. Envelope Solver Strategies & Laplace-BMA Weights
// ============================================================================

/// Discrete profiling envelope optimization strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EnvelopeStrategy {
    /// Exact enumeration over all $\prod_s K_s$ active candidate combinations.
    Exhaustive,
    /// CMS Combine's `CascadeMinimizer` discrete coordinate descent (cyclic single-slot sweeps
    /// to a fixed point with deterministic lowest-index tie-breaking).
    CoordDescent,
    /// Depth-first branch-and-bound pruning using per-channel uncoupled lower bounds
    /// (`min_{k_s} [NLL_channel_s + pen_s(k_s)]`), exact *conditional* on each non-convex
    /// per-channel relaxation sub-fit attaining its global minimum via multi-start 1D screening
    /// (with dual warm+cold leaf fits and automatic leaf bound-violation fallback to
    /// [`EnvelopeStrategy::Exhaustive`]; pruned subtrees are not exhaustively audited, `PAR-10`).
    /// Requires $\ge 2$ discrete slots and $> 1$ active combination; otherwise falls back to
    /// `Exhaustive` with an explicit warning.
    BranchAndBound,
    /// Automatic selection: `Exhaustive` when $\prod K_s \le 2048$ (guaranteeing exact envelope
    /// optima and full-space AIC/profile-NLL model-averaging weights), else `CoordDescent`
    /// (heuristic, explicitly flagged).
    #[default]
    Auto,
}

impl EnvelopeStrategy {
    /// Resolve [`EnvelopeStrategy::Auto`] into a concrete solver for `total_combos`.
    pub fn resolve(self, total_combos: usize) -> Self {
        match self {
            Self::Auto => {
                if total_combos <= 2048 {
                    Self::Exhaustive
                } else {
                    Self::CoordDescent
                }
            }
            other => other,
        }
    }

    /// Return `true` if this strategy is heuristic (not guaranteed to find the global optimum).
    pub fn is_heuristic(self) -> bool {
        matches!(self, Self::CoordDescent)
    }
}

/// Result of a discrete-profiled fit ([`fit_discrete`]).
#[derive(Debug, Clone)]
pub struct DiscreteFitResult {
    /// Winning candidate index per discrete slot.
    pub best_combo: Vec<usize>,
    /// Winning candidate name per discrete slot.
    pub best_labels: Vec<String>,
    /// Full [`FitResult`] of the winning candidate combination (with covariance when requested).
    pub best_fit: FitResult,
    /// Minimum penalized NLL: `raw_nll + penalty`.
    pub penalized_nll: f64,
    /// Unpenalized NLL of the winning candidate combination.
    pub raw_nll: f64,
    /// Total discrete profiling penalty $\sum_s c_s N_{\text{param}, s, k_s}$ of the winning combo.
    pub penalty: f64,
    /// Number of full-model candidate combinations evaluated by the solver.
    pub candidates_evaluated: usize,
    /// Per-evaluated-combination record: `(combo, penalized_nll, raw_nll, converged)`.
    pub per_combo_nll: Vec<(Vec<usize>, f64, f64, bool)>,
    /// Normalized penalized profile-NLL model-averaging weights
    /// $w_{\vec k} \propto \exp(-\Delta\mathrm{NLL}_{\text{pen}}(\vec k))$ across all finite
    /// evaluated combinations (`sum == 1.0`), using each slot's configured `correction` factor
    /// (default $c = 0.5$, CMS Combine's `PVAL` scheme; or true Akaike weights when $c = 1.0$).
    /// Does NOT include a Laplace Hessian-determinant or prior-volume Occam factor (`PAR-08`, `REV-25`).
    ///
    /// Exact over the full discrete space iff [`Self::bma_is_exact`] is `true` (`EXT-10`).
    pub bma_weights: Vec<(Vec<usize>, f64)>,
    /// Model-averaging weighting scheme corresponding to [`Self::bma_weights`]:
    /// [`ModelAveragingMethod::PenalizedProfile`] for Combine's default $c = 0.5$ (`PVAL`), or
    /// [`ModelAveragingMethod::Aic`] when all discrete slots use $c = 1.0$ (`REV-25`).
    pub averaging_method: ModelAveragingMethod,
    /// Concrete [`EnvelopeStrategy`] actually executed (after resolving `Auto` and any safety
    /// fallback to `Exhaustive`).
    pub resolved_strategy: EnvelopeStrategy,
    /// `true` when the executed solver is heuristic (i.e. [`EnvelopeStrategy::CoordDescent`]),
    /// meaning the returned combination is a local optimum rather than a guaranteed global minimum.
    pub is_heuristic: bool,
    /// `true` iff `bma_weights` and [`Self::bma_free_energy`] were computed over all active
    /// combinations (`resolved_strategy == EnvelopeStrategy::Exhaustive`). When `false`, model
    /// averaging is restricted to the evaluated subset and depends on the solver strategy (`EXT-10`).
    pub bma_is_exact: bool,
    /// Diagnostic warnings emitted during discrete optimization (e.g., heuristic search,
    /// non-exact subset model averaging, single-slot BnB fallback, or Branch-and-Bound
    /// bound-violation fallback).
    pub warnings: Vec<String>,
}

impl DiscreteFitResult {
    /// Smooth penalized profile-NLL model-averaged effective NLL
    /// $-\ln \sum_{\vec k} \exp(-\mathrm{NLL}_{\text{pen}}(\vec k))$ (without a Laplace
    /// Hessian-determinant Occam factor, `PAR-08`, `REV-25`), evaluated overflow-free via
    /// log-sum-exp over all finite combinations in `per_combo_nll`.
    pub fn bma_free_energy(&self) -> f64 {
        penalized_model_avg_free_energy(&self.per_combo_nll)
    }

    /// Explicitly labelled alias for [`Self::bma_free_energy`], identifying it as penalized
    /// profile-NLL averaging (Combine's `PVAL` $c = 0.5$ by default, or `AIC` when $c = 1.0$,
    /// without Laplace Hessian-determinant Occam factor, `PAR-08`, `REV-25`).
    pub fn penalized_free_energy(&self) -> f64 {
        self.bma_free_energy()
    }

    /// Explicitly labelled alias for [`Self::bma_weights`], identifying them as penalized
    /// profile-NLL weights (`PAR-08`, `REV-25`).
    pub fn penalized_weights(&self) -> &[(Vec<usize>, f64)] {
        &self.bma_weights
    }

    /// Model-averaging method used to populate [`Self::bma_weights`]:
    /// [`ModelAveragingMethod::PenalizedProfile`] for Combine's default $c = 0.5$ (`PVAL`), or
    /// [`ModelAveragingMethod::Aic`] when all slots use $c = 1.0$. Call [`model_average_discrete`]
    /// with [`ModelAveragingMethod::LaplaceEvidence`] for box-integrated Laplace Bayesian evidence
    /// (`REV-25`).
    pub fn model_averaging_method(&self) -> ModelAveragingMethod {
        self.averaging_method
    }
}

/// Infer whether a [`DiscreteModel`]'s slot correction factors correspond to true AIC ($c = 1.0$
/// on all slots) or Combine's penalized profile-NLL scheme (`PVAL`, default $c = 0.5$).
fn infer_fit_averaging_method(model: &DiscreteModel) -> ModelAveragingMethod {
    if !model.slots.is_empty()
        && model
            .slots
            .iter()
            .all(|s| (s.correction - 1.0).abs() <= 1e-12)
    {
        ModelAveragingMethod::Aic
    } else {
        ModelAveragingMethod::PenalizedProfile
    }
}

/// Model-averaging weighting scheme for discrete background families (`PAR-07`, `PAR-08`, `REV-25`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelAveragingMethod {
    /// Combine's `PVAL` penalized profile-NLL weights
    /// $w_m \propto \exp(-\mathrm{NLL}_{\mathrm{pen}, m}) = \exp(-(\mathrm{NLL}_m + \sum_s c_s k_{s,m}))$
    /// using each slot's configured `correction` factor (default $c = 0.5$). Does NOT include a
    /// Hessian-determinant or prior-volume Occam factor (`PAR-08`, `REV-25`).
    PenalizedProfile,
    /// True Akaike Information Criterion (AIC) weights
    /// $w_m \propto \exp(-\tfrac{1}{2}\mathrm{AIC}_m) = \exp(-(\mathrm{NLL}_m + k_m))$
    /// always using $c = 1.0$ per effective free parameter (`REV-25`).
    Aic,
    /// Box-integrated Laplace marginal-likelihood evidence approximation using the local Hessian
    /// determinant, gradient/box truncation mass $P_{\mathrm{box}}$, and explicitly specified
    /// priors $\pi_m$ (`PAR-07`, `REV-13`).
    LaplaceEvidence,
}

impl ModelAveragingMethod {
    /// Canonical lowercase identifier for logs and JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PenalizedProfile => "penalized_profile",
            Self::Aic => "aic",
            Self::LaplaceEvidence => "laplace_evidence",
        }
    }
}

/// Explicit per-parameter prior density $\pi(\theta)$ used in [`ModelAveragingMethod::LaplaceEvidence`]
/// (`PAR-07`: priors are always explicit and never hidden).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum ParameterPrior {
    /// Uniform prior over the closed finite box `[lo, hi]`, with constant density
    /// $\pi(\theta) = 1 / (\mathrm{hi} - \mathrm{lo})$ and $\ln \pi(\theta) = -\ln(\mathrm{hi} - \mathrm{lo})$.
    UniformBox { lo: f64, hi: f64 },
    /// Normalized Gaussian prior $\mathcal{N}(\mathrm{mean}, \sigma^2)$ with
    /// $\ln \pi(\theta) = -\tfrac{1}{2}\ln(2\pi\sigma^2) - \tfrac{(\theta - \mathrm{mean})^2}{2\sigma^2}$.
    Gaussian { mean: f64, sigma: f64 },
}

impl ParameterPrior {
    /// Evaluate $\ln \pi(\theta)$ and return a human-readable prior label.
    fn eval_log_density(&self, val: f64, name: &str) -> Result<(f64, String), String> {
        match *self {
            ParameterPrior::UniformBox { lo, hi } => {
                if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                    return Err(format!(
                        "LaplacePriorSpec: UniformBox for '{name}' requires finite lo < hi, got [{lo}, {hi}]"
                    ));
                }
                let span = hi - lo;
                let tol = 1e-9 * span.max(1.0);
                let log_p = if val < lo - tol || val > hi + tol {
                    f64::NEG_INFINITY
                } else {
                    -span.ln()
                };
                Ok((log_p, format!("Uniform([{lo:.6}, {hi:.6}])")))
            }
            ParameterPrior::Gaussian { mean, sigma } => {
                if !mean.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
                    return Err(format!(
                        "LaplacePriorSpec: Gaussian prior for '{name}' requires finite mean and sigma > 0, got mean={mean}, sigma={sigma}"
                    ));
                }
                let z = (val - mean) / sigma;
                let log_p = -0.5 * (2.0 * std::f64::consts::PI).ln() - sigma.ln() - 0.5 * z * z;
                Ok((log_p, format!("Normal({mean:.6}, {sigma:.6}^2)")))
            }
        }
    }
}

/// Explicit prior specification for [`ModelAveragingMethod::LaplaceEvidence`] (`PAR-07`).
///
/// By default (`default_box_uniform = true`), every free parameter without an explicit override in
/// `param_priors` receives a uniform prior over its declared finite box `[lo, hi]` from
/// `DiscreteModel::base.bounds` ($\ln\pi = -\sum_j \ln(\mathrm{hi}_j - \mathrm{lo}_j)$). Any free
/// parameter with an unbounded limit (`±inf`) and no override in `param_priors` returns an explicit
/// error rather than silently assuming an improper/hidden prior.
#[derive(Debug, Clone, PartialEq)]
pub struct LaplacePriorSpec {
    /// When `true` (default), free parameters not present in `param_priors` use a uniform prior
    /// over their finite box `[lo, hi]` declared on the model.
    pub default_box_uniform: bool,
    /// Optional explicit per-parameter prior overrides keyed by parameter name.
    pub param_priors: HashMap<String, ParameterPrior>,
    /// Optional explicit prior probabilities $P(M_m)$ over discrete combinations (`None` = uniform
    /// prior $P(M_m) = 1 / M$ across all active combinations).
    pub model_prior_weights: Option<Vec<(Vec<usize>, f64)>>,
    /// When `true` (default), integrates over ALL free active parameters of candidate $m$ (shared
    /// + candidate-exclusive); when `false`, integrates only over candidate-exclusive `own_params`.
    pub include_shared_params: bool,
}

impl Default for LaplacePriorSpec {
    fn default() -> Self {
        Self {
            default_box_uniform: true,
            param_priors: HashMap::new(),
            model_prior_weights: None,
            include_shared_params: true,
        }
    }
}

impl LaplacePriorSpec {
    /// Attach an explicit prior for parameter `name`.
    pub fn with_param_prior(mut self, name: impl Into<String>, prior: ParameterPrior) -> Self {
        self.param_priors.insert(name.into(), prior);
        self
    }

    /// Set explicit prior probabilities over discrete combinations.
    pub fn with_model_priors(mut self, weights: Vec<(Vec<usize>, f64)>) -> Self {
        self.model_prior_weights = Some(weights);
        self
    }

    /// Control whether shared free parameters are included in the Laplace marginal integral.
    pub fn with_include_shared_params(mut self, include: bool) -> Self {
        self.include_shared_params = include;
        self
    }
}

/// Per-combination marginal-likelihood evidence and posterior weight record produced by
/// [`model_average_discrete`].
#[derive(Debug, Clone)]
pub struct CandidateEvidence {
    /// Active discrete combination indices.
    pub combo: Vec<usize>,
    /// Candidate PDF names per slot.
    pub labels: Vec<String>,
    /// Unpenalized best-fit NLL $\mathrm{NLL}_m(\hat{\theta}_m)$.
    pub raw_nll: f64,
    /// Discrete profiling AIC penalty $\sum_s c_s N_{\text{param}, s, k_s}$.
    pub penalty: f64,
    /// Penalized NLL `raw_nll + penalty`.
    pub penalized_nll: f64,
    /// Dimension $d_m$ of the integrated free parameter space for candidate $m$.
    pub n_free_params: usize,
    /// $\ln\det H_m(\hat{\theta}_m)$ from Cholesky / symmetric eigendecomposition (`NaN` if not PD).
    pub log_det_hessian: f64,
    /// Explicit parameter prior log-density $\ln \pi_m(\hat{\theta}_m)$.
    pub log_prior: f64,
    /// Explicit discrete model prior $\ln P(M_m)$.
    pub log_model_prior: f64,
    /// Laplace log-evidence:
    /// $\ln Z_m = -\mathrm{NLL}_m(\hat{\theta}_m) + \frac{d_m}{2}\ln(2\pi) - \frac{1}{2}\ln\det H_m(\hat{\theta}_m) + \ln \pi_m(\hat{\theta}_m)$.
    pub log_evidence: f64,
    /// Unnormalized log posterior $\ln Z_m + \ln P(M_m)$.
    pub log_posterior_unnorm: f64,
    /// Normalized Laplace posterior model probability $w_m^{\mathrm{Laplace}}$.
    pub weight_laplace: f64,
    /// Normalized true Akaike Information Criterion (AIC, $c = 1.0$) weight $w_m^{\mathrm{AIC}}$.
    pub weight_aic: f64,
    /// Normalized penalized profile-NLL (Combine `PVAL`, configured slot `correction`, default $c = 0.5$) weight.
    pub weight_penalized: f64,
    /// Primary POI MLE $\hat{\mu}_m$ under candidate $m$.
    pub poi_estimate: f64,
    /// Within-model primary POI variance $\sigma_{\hat{\mu}, m}^2$ under candidate $m$.
    pub poi_variance: f64,
    /// `true` iff the box-scaled Hessian $D H_m D$ was strictly positive definite and well-conditioned
    /// ($\lambda_{\min}/\lambda_{\max} \ge 10^{-10}$, `REV-13`).
    pub hessian_positive_definite: bool,
    /// `true` iff any integrated free parameter of candidate $m$ sits on a finite box bound (`REV-13`).
    pub at_bound: bool,
    /// Log box-truncation probability $\ln P_{\mathrm{box}} = \ln P[\mathcal{N}(\theta^*, H^{-1}) \in B] \le 0$
    /// (`NaN` for non-Laplace methods, `REV-13`).
    pub log_box_prob: f64,
    /// Whether candidate $m$'s continuous fit converged.
    pub converged: bool,
    /// Explicit per-parameter prior descriptions `(param_name, prior_spec)` (`PAR-07`).
    pub prior_terms: Vec<(String, String)>,
}

/// Complete model-averaging output from [`model_average_discrete`] (`PAR-07`, `PAR-08`, `REV-13`, `REV-25`),
/// including normalized posterior probabilities, combined BMA POI estimate, and Law-of-Total-Variance
/// decomposition (`within + between`).
#[derive(Debug, Clone)]
pub struct ModelAveragingResult {
    /// Weighting method selected (`PenalizedProfile`, `Aic`, or `LaplaceEvidence`).
    pub method: ModelAveragingMethod,
    /// Primary POI name averaged across candidates.
    pub poi_name: String,
    /// `true` when all active combinations were evaluated exhaustively without boundary/weak-curvature
    /// approximation or singular-Hessian exclusions (`REV-13`).
    pub is_exact: bool,
    /// Per-combination evidence and fit summaries in deterministic lexicographic order.
    pub candidates: Vec<CandidateEvidence>,
    /// Normalized model probabilities `(combo, weight)` for the selected `method`.
    pub weights: Vec<(Vec<usize>, f64)>,
    /// Explicitly labelled true Akaike weights `(combo, weight)` ($c = 1.0$, `REV-25`).
    pub aic_weights: Vec<(Vec<usize>, f64)>,
    /// Explicitly labelled penalized profile-NLL weights `(combo, weight)` (Combine `PVAL`,
    /// using each slot's configured `correction`, default $c = 0.5$, `REV-25`).
    pub penalized_weights: Vec<(Vec<usize>, f64)>,
    /// Laplace marginal-likelihood posterior weights `(combo, weight)` (populated for
    /// `LaplaceEvidence`; empty when `method != ModelAveragingMethod::LaplaceEvidence`).
    pub laplace_weights: Vec<(Vec<usize>, f64)>,
    /// Log total marginal evidence $\ln \sum_m P(M_m) Z_m$ (or `-free_energy` for `PenalizedProfile`/`Aic`).
    pub log_total_evidence: f64,
    /// Effective free energy `-log_total_evidence`.
    pub free_energy: f64,
    /// Combined model-averaged POI estimate $\bar{\mu} = \sum_m w_m \hat{\mu}_m$.
    pub bma_poi_estimate: f64,
    /// Within-model variance $V_{\mathrm{within}} = \sum_m w_m \sigma_{\hat{\mu}, m}^2$.
    pub bma_within_variance: f64,
    /// Between-model variance $V_{\mathrm{between}} = \sum_m w_m (\hat{\mu}_m - \bar{\mu})^2$.
    pub bma_between_variance: f64,
    /// Total BMA variance $V_{\mathrm{total}} = V_{\mathrm{within}} + V_{\mathrm{between}}$.
    pub bma_total_variance: f64,
    /// Total BMA POI uncertainty $\sqrt{V_{\mathrm{total}}}$.
    pub bma_poi_err: f64,
    /// Diagnostic warnings (e.g., singular/ill-conditioned Hessians excluded, active bounds, or
    /// weak-parameter box truncation in Laplace evidence).
    pub warnings: Vec<String>,
}

impl ModelAveragingResult {
    /// Serialize this model-averaging result to RFC 8259 compliant JSON [`Value`].
    pub fn to_json(&self) -> Value {
        let opt_num = |v: f64| -> Value {
            if v.is_finite() {
                json!(v)
            } else {
                Value::Null
            }
        };
        let cands: Vec<Value> = self
            .candidates
            .iter()
            .map(|c| {
                let priors: Map<String, Value> = c
                    .prior_terms
                    .iter()
                    .map(|(k, v)| (k.clone(), json!(v)))
                    .collect();
                json!({
                    "combo": c.combo,
                    "labels": c.labels,
                    "raw_nll": opt_num(c.raw_nll),
                    "penalty": opt_num(c.penalty),
                    "penalized_nll": opt_num(c.penalized_nll),
                    "n_free_params": c.n_free_params,
                    "log_det_hessian": opt_num(c.log_det_hessian),
                    "log_prior": opt_num(c.log_prior),
                    "log_model_prior": opt_num(c.log_model_prior),
                    "log_evidence": opt_num(c.log_evidence),
                    "log_box_prob": opt_num(c.log_box_prob),
                    "weight_laplace": opt_num(c.weight_laplace),
                    "weight_aic": opt_num(c.weight_aic),
                    "weight_penalized": opt_num(c.weight_penalized),
                    "poi_estimate": opt_num(c.poi_estimate),
                    "poi_variance": opt_num(c.poi_variance),
                    "hessian_positive_definite": c.hessian_positive_definite,
                    "at_bound": c.at_bound,
                    "converged": c.converged,
                    "priors": Value::Object(priors),
                })
            })
            .collect();
        json!({
            "method": self.method.as_str(),
            "poi_name": self.poi_name,
            "is_exact": self.is_exact,
            "log_total_evidence": opt_num(self.log_total_evidence),
            "free_energy": opt_num(self.free_energy),
            "bma_poi_estimate": opt_num(self.bma_poi_estimate),
            "bma_within_variance": opt_num(self.bma_within_variance),
            "bma_between_variance": opt_num(self.bma_between_variance),
            "bma_total_variance": opt_num(self.bma_total_variance),
            "bma_poi_err": opt_num(self.bma_poi_err),
            "warnings": self.warnings,
            "candidates": cands,
        })
    }
}

/// Minimum allowed eigenvalue ratio $\lambda_{\min}/\lambda_{\max}$ of the box-scaled Hessian
/// $D H D$ for Laplace evidence (`REV-13`); candidates below this threshold have a flat or
/// unidentified direction and are rejected rather than credited with a diverging Gaussian volume.
const LAPLACE_COND_MIN_RATIO: f64 = 1e-10;

/// Outward pull threshold (in marginal posterior standard deviations) above which an active
/// box bound switches from the truncated-Gaussian integral to the first-order asymptotic boundary
/// expansion (`REV-13`).
const LAPLACE_BOUND_ASYMPTOTIC_Z: f64 = 8.0;

/// Interior clearance (in marginal posterior standard deviations) above which all finite box bounds
/// lie deep in the Gaussian tail ($2\Phi(-8) < 1.3\times 10^{-15}$), so $\ln P_{\mathrm{box}} = 0$
/// is exact to IEEE 754 double precision.
const LAPLACE_INTERIOR_SAFE_SIGMA: f64 = 8.0;

/// Deterministic Halton QMC draw count for the GHK sequential truncated-normal simulator in $d > 1$.
const LAPLACE_GHK_SAMPLES: usize = 16_384;

/// Underflow-safe, cancellation-free log probability $\ln P(z_{\mathrm{lo}} \le Z \le z_{\mathrm{hi}})$
/// for $Z \sim \mathcal{N}(0, 1)$, supporting infinite endpoints (`REV-13`).
fn log_norm_interval_prob(z_lo: f64, z_hi: f64) -> f64 {
    use std::f64::consts::{FRAC_1_SQRT_2, LN_2, PI};
    if z_lo.is_nan() || z_hi.is_nan() || z_lo >= z_hi {
        return f64::NEG_INFINITY;
    }
    if z_lo == f64::NEG_INFINITY && z_hi == f64::INFINITY {
        return 0.0;
    }
    // Reflect positive-tail intervals [z_lo, z_hi] with z_lo > 0 to [-z_hi, -z_lo] <= 0.
    let (a, b) = if z_lo > 0.0 {
        (-z_hi, -z_lo)
    } else {
        (z_lo, z_hi)
    };
    if a <= 0.0 && b > 0.0 {
        // Interval straddles 0: zero cancellation in both regimes.
        if a < -1.0 && b > 1.0 {
            let tail_lo = if a.is_finite() {
                0.5 * erfc(-a * FRAC_1_SQRT_2)
            } else {
                0.0
            };
            let tail_hi = if b.is_finite() {
                0.5 * erfc(b * FRAC_1_SQRT_2)
            } else {
                0.0
            };
            let tail = tail_lo + tail_hi;
            return (-tail).ln_1p();
        }
        let p_hi = if b.is_finite() {
            0.5 * erf(b * FRAC_1_SQRT_2)
        } else {
            0.5
        };
        let p_lo = if a.is_finite() {
            0.5 * erf(-a * FRAC_1_SQRT_2)
        } else {
            0.5
        };
        let p = p_hi + p_lo;
        return if p > 0.0 { p.ln() } else { f64::NEG_INFINITY };
    }

    // Both endpoints lie in the left half-line: a < b <= 0. Set 0 <= u < v <= +inf.
    let u = -b;
    let v = -a;
    if v == f64::INFINITY {
        let ex = erfcx(u * FRAC_1_SQRT_2);
        return if ex > 0.0 && ex.is_finite() {
            -0.5 * u * u - LN_2 + ex.ln()
        } else {
            f64::NEG_INFINITY
        };
    }

    let quad_small = |u0: f64, v0: f64| -> f64 {
        // 4-point Gauss-Legendre quadrature on [u0, v0] for int exp(-0.5*(t^2 - u0^2)) dt.
        const X4: [f64; 4] = [
            -0.861_136_311_594_052_6,
            -0.339_981_043_584_856_26,
            0.339_981_043_584_856_26,
            0.861_136_311_594_052_6,
        ];
        const W4: [f64; 4] = [
            0.347_854_845_137_453_85,
            0.652_145_154_862_546_1,
            0.652_145_154_862_546_1,
            0.347_854_845_137_453_85,
        ];
        let mid = 0.5 * (u0 + v0);
        let half = 0.5 * (v0 - u0);
        let mut s = 0.0_f64;
        for (&xi, &wi) in X4.iter().zip(&W4) {
            let t = mid + half * xi;
            let exponent = -0.5 * (t - u0) * (t + u0);
            s += wi * exponent.exp();
        }
        let integral = half * s;
        if integral > 0.0 && integral.is_finite() {
            -0.5 * u0 * u0 - 0.5 * (2.0 * PI).ln() + integral.ln()
        } else {
            f64::NEG_INFINITY
        }
    };

    if (v - u) < 1e-4 / (1.0 + u) {
        return quad_small(u, v);
    }

    let e_u = erfcx(u * FRAC_1_SQRT_2);
    let delta = 0.5 * (v - u) * (v + u);
    let term_v = if delta > 745.0 {
        0.0
    } else {
        (-delta).exp() * erfcx(v * FRAC_1_SQRT_2)
    };
    let diff = e_u - term_v;
    if diff > 1e-12 * e_u && diff.is_finite() {
        -0.5 * u * u - LN_2 + diff.ln()
    } else {
        quad_small(u, v)
    }
}

/// Exact inverse-CDF draw from the standard normal truncated to `[a, b]` at `u in (0, 1)`,
/// using `erfc_inv` directly on tail probabilities to remain accurate deep into $\pm 35\sigma$ tails.
fn sample_trunc_std_normal(a: f64, b: f64, u_raw: f64) -> f64 {
    use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};
    let u = u_raw.clamp(1e-12, 1.0 - 1e-12);
    if a >= b {
        return if a.is_finite() && b.is_finite() {
            0.5 * (a + b)
        } else if a.is_finite() {
            a
        } else {
            b
        };
    }
    if a > 0.0 {
        return -sample_trunc_std_normal(-b, -a, 1.0 - u);
    }
    if b > 0.0 {
        let p_a = if a.is_finite() {
            0.5 * erfc(-a * FRAC_1_SQRT_2)
        } else {
            0.0
        };
        let q_b = if b.is_finite() {
            0.5 * erfc(b * FRAC_1_SQRT_2)
        } else {
            0.0
        };
        let mass = if a < -1.0 && b > 1.0 {
            (1.0 - p_a - q_b).max(0.0)
        } else {
            let p_hi = if b.is_finite() {
                0.5 * erf(b * FRAC_1_SQRT_2)
            } else {
                0.5
            };
            let p_lo = if a.is_finite() {
                0.5 * erf(-a * FRAC_1_SQRT_2)
            } else {
                0.5
            };
            p_hi + p_lo
        };
        let z = if u * mass <= 0.5 - p_a {
            let p = (p_a + u * mass).clamp(1e-300, 0.5);
            -SQRT_2 * erfc_inv(2.0 * p)
        } else {
            let q = (q_b + (1.0 - u) * mass).clamp(1e-300, 0.5);
            SQRT_2 * erfc_inv(2.0 * q)
        };
        return z.clamp(a, b);
    }

    // Both endpoints <= 0: a < b <= 0.
    if b >= -35.0 {
        let p_a = if a.is_finite() {
            0.5 * erfc(-a * FRAC_1_SQRT_2)
        } else {
            0.0
        };
        let p_b = 0.5 * erfc(-b * FRAC_1_SQRT_2);
        let p = p_a + u * (p_b - p_a);
        if p > 1e-300 && p <= 0.5 {
            return (-SQRT_2 * erfc_inv(2.0 * p)).clamp(a, b);
        }
    }
    // Ultra-deep tail (b < -35): Rayleigh-tail exponential quantile in [v, w].
    let v = -b;
    let w = -a;
    let q = 1.0 - u;
    let delta = if w.is_finite() {
        0.5 * (w - v) * (w + v)
    } else {
        f64::INFINITY
    };
    let factor = if delta > 700.0 {
        1.0
    } else {
        -(-delta).exp_m1()
    };
    let inner = (1.0 - q * factor).clamp(1e-300, 1.0);
    let rad = v * v - 2.0 * inner.ln();
    let t = if rad > 0.0 { rad.sqrt() } else { v };
    (-t).clamp(a, b)
}

/// Deterministic radical-inverse Halton QMC coordinate in `(0, 1)`.
#[inline]
fn halton_value(mut index: usize, base: usize) -> f64 {
    let mut f = 1.0_f64;
    let mut r = 0.0_f64;
    let bf = base as f64;
    while index > 0 {
        f /= bf;
        r += f * ((index % base) as f64);
        index /= base;
    }
    r
}

/// Return the first `n` prime numbers deterministically.
fn first_n_primes(n: usize) -> Vec<usize> {
    let mut primes = Vec::with_capacity(n);
    let mut cand = 2usize;
    while primes.len() < n {
        let is_prime = primes
            .iter()
            .take_while(|&&p| p * p <= cand)
            .all(|&p| !cand.is_multiple_of(p));
        if is_prime {
            primes.push(cand);
        }
        cand += 1;
    }
    primes
}

/// Compute $\ln P[\mathcal{N}(\mu, \Sigma) \in \prod_k [a_k, b_k]] \le 0$ (`REV-13`):
/// - Exact closed form in 1D (underflow-safe via `erfcx`);
/// - Exact `0.0` when all finite bounds lie $> 8\sigma$ from $\mu$;
/// - Exact product of 1D intervals when $\Sigma$ is diagonal;
/// - Deterministic Halton-QMC GHK (Genz separation-of-variables) sequential truncated-normal
///   simulator for general correlated $d > 1$.
fn mvn_log_box_prob(mu: &[f64], sigma_mat: &DMatrix<f64>, bounds: &[(f64, f64)]) -> f64 {
    let d = mu.len();
    if d == 0 {
        return 0.0;
    }
    if d == 1 {
        let v = sigma_mat[(0, 0)];
        if !v.is_finite() || v <= 0.0 {
            return f64::NAN;
        }
        let sd = v.sqrt();
        let z_lo = if bounds[0].0.is_finite() {
            (bounds[0].0 - mu[0]) / sd
        } else {
            f64::NEG_INFINITY
        };
        let z_hi = if bounds[0].1.is_finite() {
            (bounds[0].1 - mu[0]) / sd
        } else {
            f64::INFINITY
        };
        return log_norm_interval_prob(z_lo, z_hi).min(0.0);
    }

    let mut sds = Vec::with_capacity(d);
    let mut all_interior = true;
    for k in 0..d {
        let v = sigma_mat[(k, k)];
        if !v.is_finite() || v <= 0.0 {
            return f64::NAN;
        }
        let sd = v.sqrt();
        sds.push(sd);
        if bounds[k].0.is_finite() && (mu[k] - bounds[k].0) / sd <= LAPLACE_INTERIOR_SAFE_SIGMA {
            all_interior = false;
        }
        if bounds[k].1.is_finite() && (bounds[k].1 - mu[k]) / sd <= LAPLACE_INTERIOR_SAFE_SIGMA {
            all_interior = false;
        }
    }
    if all_interior {
        return 0.0;
    }

    // Fast exact diagonal path (independent coordinates: zero QMC error!).
    let mut is_diag = true;
    'diag: for i in 0..d {
        for j in (i + 1)..d {
            let corr = sigma_mat[(i, j)].abs() / (sds[i] * sds[j]);
            if !corr.is_finite() || corr > 1e-13 {
                is_diag = false;
                break 'diag;
            }
        }
    }
    if is_diag {
        let mut total = 0.0_f64;
        for k in 0..d {
            let z_lo = if bounds[k].0.is_finite() {
                (bounds[k].0 - mu[k]) / sds[k]
            } else {
                f64::NEG_INFINITY
            };
            let z_hi = if bounds[k].1.is_finite() {
                (bounds[k].1 - mu[k]) / sds[k]
            } else {
                f64::INFINITY
            };
            let lp = log_norm_interval_prob(z_lo, z_hi);
            if !lp.is_finite() {
                return f64::NEG_INFINITY;
            }
            total += lp;
        }
        return total.min(0.0);
    }

    // Genz & Bretz variable ordering: tightest standardized intervals first, unbounded last.
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&i, &j| {
        let wi = if bounds[i].0.is_finite() && bounds[i].1.is_finite() {
            (bounds[i].1 - bounds[i].0) / sds[i]
        } else if bounds[i].0.is_finite() || bounds[i].1.is_finite() {
            1e100
        } else {
            f64::INFINITY
        };
        let wj = if bounds[j].0.is_finite() && bounds[j].1.is_finite() {
            (bounds[j].1 - bounds[j].0) / sds[j]
        } else if bounds[j].0.is_finite() || bounds[j].1.is_finite() {
            1e100
        } else {
            f64::INFINITY
        };
        wi.total_cmp(&wj).then_with(|| i.cmp(&j))
    });

    // Drop trailing completely unbounded coordinates (their conditional probability is identically 1).
    let mut d_eff = d;
    while d_eff > 0 {
        let idx = order[d_eff - 1];
        if !bounds[idx].0.is_finite() && !bounds[idx].1.is_finite() {
            d_eff -= 1;
        } else {
            break;
        }
    }
    if d_eff == 0 {
        return 0.0;
    }

    let mut mu_p = Vec::with_capacity(d_eff);
    let mut bnd_p = Vec::with_capacity(d_eff);
    let mut sig_p = DMatrix::zeros(d_eff, d_eff);
    for r in 0..d_eff {
        let ir = order[r];
        mu_p.push(mu[ir]);
        bnd_p.push(bounds[ir]);
        for c in 0..d_eff {
            let ic = order[c];
            sig_p[(r, c)] = 0.5 * (sigma_mat[(ir, ic)] + sigma_mat[(ic, ir)]);
        }
    }
    let Some(chol) = sig_p.cholesky() else {
        return f64::NAN;
    };
    let c_mat = chol.l();
    for i in 0..d_eff {
        if !c_mat[(i, i)].is_finite() || c_mat[(i, i)] <= 0.0 {
            return f64::NAN;
        }
    }

    let primes = first_n_primes(d_eff.saturating_sub(1).max(1));
    let shifts: Vec<f64> = (0..d_eff)
        .map(|j| {
            let bits =
                splitmix64(0x1A91_ACE0_0001 ^ (j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            ((bits >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        })
        .collect();

    let n_draws = LAPLACE_GHK_SAMPLES;
    let mut log_weights = Vec::with_capacity(n_draws);
    let mut max_lw = f64::NEG_INFINITY;
    let mut z = vec![0.0_f64; d_eff];

    for s in 1..=n_draws {
        let mut lw = 0.0_f64;
        for i in 0..d_eff {
            let mut shift = 0.0_f64;
            for j in 0..i {
                shift += c_mat[(i, j)] * z[j];
            }
            let diag = c_mat[(i, i)];
            let alpha = if bnd_p[i].0.is_finite() {
                (bnd_p[i].0 - mu_p[i] - shift) / diag
            } else {
                f64::NEG_INFINITY
            };
            let beta = if bnd_p[i].1.is_finite() {
                (bnd_p[i].1 - mu_p[i] - shift) / diag
            } else {
                f64::INFINITY
            };
            let li = log_norm_interval_prob(alpha, beta);
            if !li.is_finite() {
                lw = f64::NEG_INFINITY;
                break;
            }
            lw += li;
            if i + 1 < d_eff {
                let raw_u = halton_value(s, primes[i]) + shifts[i];
                let u = raw_u - raw_u.floor();
                z[i] = sample_trunc_std_normal(alpha, beta, u);
            }
        }
        if lw > max_lw {
            max_lw = lw;
        }
        log_weights.push(lw);
    }

    if !max_lw.is_finite() {
        return f64::NEG_INFINITY;
    }
    let sum_exp: f64 = log_weights
        .iter()
        .filter(|lw| lw.is_finite())
        .map(|lw| (lw - max_lw).exp())
        .sum();
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return f64::NEG_INFINITY;
    }
    (max_lw + sum_exp.ln() - (n_draws as f64).ln()).min(0.0)
}

/// Build 32-bit Sobol direction numbers for `d <= 8` dimensions (Joe & Kuo 2008 primitive
/// polynomials over GF(2)), yielding an exact base-2 digital net at every power-of-two sample size.
fn sobol_direction_numbers(d: usize) -> Vec<[u32; 32]> {
    // (degree s, coeff bits a, initial odd m_1..m_s) for dimensions 1..7.
    const SPEC: [(usize, u32, &[u32]); 7] = [
        (1, 0, &[1]),
        (2, 1, &[1, 3]),
        (3, 1, &[1, 3, 1]),
        (3, 2, &[1, 1, 1]),
        (4, 1, &[1, 1, 3, 3]),
        (4, 4, &[1, 3, 5, 13]),
        (5, 2, &[1, 1, 5, 5, 17]),
    ];
    let mut dirs = Vec::with_capacity(d);
    if d == 0 {
        return dirs;
    }
    // Dim 0: van der Corput base 2.
    let mut v0 = [0u32; 32];
    for (k, slot) in v0.iter_mut().enumerate() {
        *slot = 1u32 << (31 - k);
    }
    dirs.push(v0);

    for j in 1..d {
        let (s, a, m_init) = SPEC[j - 1];
        let mut v = [0u32; 32];
        for k in 0..s {
            v[k] = m_init[k] << (31 - k);
        }
        for k in s..32 {
            let mut val = v[k - s] ^ (v[k - s] >> s);
            for i in 1..s {
                if ((a >> (s - 1 - i)) & 1) != 0 {
                    val ^= v[k - i];
                }
            }
            v[k] = val;
        }
        dirs.push(v);
    }
    dirs
}

/// Deterministic Sobol-QMC GHK importance-sampling refinement for box-integrated Laplace
/// evidence when a parameter has weak curvature relative to its prior box (`REV-13` / Q4).
///
/// Uses a centered $N = 2^{13} = 8192$ base-2 Sobol net (exact 1D midpoint stratification in every
/// coordinate and low-discrepancy 2D+ projections) with defensive scale inflation $\tau = 1.25$
/// and the exact identity
/// $$Z = (2\pi)^{d/2} \tau^d (\det \tilde H)^{-1/2} e^{C_\pi}\,
///       \mathbb{E}_{\mathrm{GHK}}\!\left[W_{\mathrm{GHK}}(z)\,\exp\!\left(-U(\theta) + \tfrac{1}{2}\|z\|^2\right)\right]$$
/// where $\theta = \tilde\theta^* + (\tau C) z \in B$ with $C C^\top = \tilde H^{-1}$.
#[allow(clippy::too_many_arguments)]
fn ghk_is_refine_log_z(
    theta_star: &[f64],
    sigma_eff: &DMatrix<f64>,
    log_det_h_eff: f64,
    int_bounds: &[(f64, f64)],
    prior_prec: &[f64],
    prior_mean: &[f64],
    c_pi: f64,
    eval_nll: &impl Fn(&[f64]) -> f64,
) -> Option<(f64, f64)> {
    use std::f64::consts::PI;
    let d = theta_star.len();
    if d == 0 || d > 8 {
        return None;
    }
    let mut sds = Vec::with_capacity(d);
    for k in 0..d {
        let v = sigma_eff[(k, k)];
        if !v.is_finite() || v <= 0.0 {
            return None;
        }
        sds.push(v.sqrt());
    }
    // Order coordinates by ascending standardized interval width (tightest bounds first).
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&i, &j| {
        let wi = if int_bounds[i].0.is_finite() && int_bounds[i].1.is_finite() {
            (int_bounds[i].1 - int_bounds[i].0) / sds[i]
        } else if int_bounds[i].0.is_finite() || int_bounds[i].1.is_finite() {
            1e100
        } else {
            f64::INFINITY
        };
        let wj = if int_bounds[j].0.is_finite() && int_bounds[j].1.is_finite() {
            (int_bounds[j].1 - int_bounds[j].0) / sds[j]
        } else if int_bounds[j].0.is_finite() || int_bounds[j].1.is_finite() {
            1e100
        } else {
            f64::INFINITY
        };
        wi.total_cmp(&wj).then_with(|| i.cmp(&j))
    });

    let mut mu_p = Vec::with_capacity(d);
    let mut bnd_p = Vec::with_capacity(d);
    let mut sig_p = DMatrix::zeros(d, d);
    for r in 0..d {
        let ir = order[r];
        mu_p.push(theta_star[ir]);
        bnd_p.push(int_bounds[ir]);
        for c in 0..d {
            let ic = order[c];
            sig_p[(r, c)] = 0.5 * (sigma_eff[(ir, ic)] + sigma_eff[(ic, ir)]);
        }
    }
    let chol = sig_p.cholesky()?;
    // Defensive scale inflation tau = 1.25 ensures heavier tails than any local curvature drift
    // across the box (bounded importance weights w(z) -> 0 as |z| -> inf, eliminating QMC tail bias).
    const PROPOSAL_SCALE: f64 = 1.25;
    let c_mat = chol.l() * PROPOSAL_SCALE;
    for i in 0..d {
        if !c_mat[(i, i)].is_finite() || c_mat[(i, i)] <= 0.0 {
            return None;
        }
    }

    const N_IS_DRAWS: usize = 8_192; // 2^13: exact base-2 digital net in every dimension!
    const INV_2POW32: f64 = 1.0 / 4_294_967_296.0;
    const HALF_STEP: f64 = 0.5 / (N_IS_DRAWS as f64);
    let dirs = sobol_direction_numbers(d);
    let mut state = vec![0u32; d];
    let mut log_terms = Vec::with_capacity(N_IS_DRAWS);
    let mut max_lt = f64::NEG_INFINITY;
    let mut z = vec![0.0_f64; d];
    let mut x_orig = vec![0.0_f64; d];

    for idx in 0..N_IS_DRAWS {
        if idx > 0 {
            let tz = idx.trailing_zeros() as usize;
            for j in 0..d {
                state[j] ^= dirs[j][tz];
            }
        }
        let mut lw_ghk = 0.0_f64;
        let mut norm_z2 = 0.0_f64;
        let mut ok = true;
        for i in 0..d {
            let mut shift = 0.0_f64;
            for j in 0..i {
                shift += c_mat[(i, j)] * z[j];
            }
            let diag = c_mat[(i, i)];
            let alpha = if bnd_p[i].0.is_finite() {
                (bnd_p[i].0 - mu_p[i] - shift) / diag
            } else {
                f64::NEG_INFINITY
            };
            let beta = if bnd_p[i].1.is_finite() {
                (bnd_p[i].1 - mu_p[i] - shift) / diag
            } else {
                f64::INFINITY
            };
            let li = log_norm_interval_prob(alpha, beta);
            if !li.is_finite() {
                ok = false;
                break;
            }
            lw_ghk += li;
            let u = (state[i] as f64) * INV_2POW32 + HALF_STEP;
            let zi = sample_trunc_std_normal(alpha, beta, u);
            z[i] = zi;
            norm_z2 += zi * zi;
            let theta_p_i = mu_p[i] + shift + diag * zi;
            x_orig[order[i]] = theta_p_i;
        }
        if !ok {
            log_terms.push(f64::NEG_INFINITY);
            continue;
        }
        let nll_val = eval_nll(&x_orig);
        if !nll_val.is_finite() {
            log_terms.push(f64::NEG_INFINITY);
            continue;
        }
        let mut u_val = nll_val;
        for k in 0..d {
            let p = prior_prec[k];
            if p > 0.0 {
                let diff = x_orig[k] - prior_mean[k];
                u_val += 0.5 * p * diff * diff;
            }
        }
        let lt = lw_ghk - u_val + 0.5 * norm_z2;
        if lt.is_finite() && lt > max_lt {
            max_lt = lt;
        }
        log_terms.push(lt);
    }

    if !max_lt.is_finite() {
        return None;
    }
    let mut sum_w = 0.0_f64;
    let mut sum_w2 = 0.0_f64;
    for &lt in &log_terms {
        if lt.is_finite() {
            let w = (lt - max_lt).exp();
            sum_w += w;
            sum_w2 += w * w;
        }
    }
    if !(sum_w > 0.0 && sum_w2 > 0.0 && sum_w.is_finite() && sum_w2.is_finite()) {
        return None;
    }
    let ess = (sum_w * sum_w) / sum_w2;
    let log_mean = max_lt + sum_w.ln() - (N_IS_DRAWS as f64).ln();
    let log_z = 0.5 * (d as f64) * (2.0 * PI).ln() + (d as f64) * PROPOSAL_SCALE.ln()
        - 0.5 * log_det_h_eff
        + c_pi
        + log_mean;
    if log_z.is_finite() && ess.is_finite() {
        Some((log_z, ess))
    } else {
        None
    }
}

/// Output of box-integrated Laplace evidence evaluation for a single candidate (`REV-13`).
struct LaplaceBoxEval {
    pd: bool,
    log_det_h: f64,
    log_evidence: f64,
    log_box_prob: f64,
    at_bound: bool,
    exact_regime: bool,
    warnings: Vec<String>,
}

/// Scalar NLL evaluator on the integrated free-parameter subspace.
type FreeNllFn<'a> = &'a dyn Fn(&[f64]) -> f64;

/// Compute box-integrated Laplace log-evidence with box-scaled Hessian conditioning check,
/// active-bound truncation (and first-order asymptotic boundary form for extreme $z > 8\sigma$),
/// weak-parameter detection with GHK importance-sampling refinement, and physical upper-bound
/// enforcement (`REV-13`).
#[allow(clippy::too_many_arguments)]
fn compute_laplace_box_evidence(
    raw_nll: f64,
    x_hat: &[f64],
    grad_nll: &[f64],
    hess_nll: &DMatrix<f64>,
    priors: &[ParameterPrior],
    fit_bounds: &[(f64, f64)],
    param_names: &[String],
    combo_tag: &str,
    eval_nll: Option<FreeNllFn<'_>>,
) -> LaplaceBoxEval {
    use std::f64::consts::PI;
    let d = x_hat.len();
    if !raw_nll.is_finite() {
        return LaplaceBoxEval {
            pd: false,
            log_det_h: f64::NAN,
            log_evidence: f64::NAN,
            log_box_prob: f64::NAN,
            at_bound: false,
            exact_regime: false,
            warnings: vec![format!(
                "{combo_tag}: rejected from Laplace evidence (non-finite NLL)"
            )],
        };
    }
    if d == 0 {
        return LaplaceBoxEval {
            pd: true,
            log_det_h: 0.0,
            log_evidence: -raw_nll,
            log_box_prob: 0.0,
            at_bound: false,
            exact_regime: true,
            warnings: Vec::new(),
        };
    }
    if hess_nll.nrows() != d
        || hess_nll.ncols() != d
        || !hess_nll.iter().all(|v| v.is_finite())
        || !grad_nll.iter().all(|v| v.is_finite())
    {
        return LaplaceBoxEval {
            pd: false,
            log_det_h: f64::NAN,
            log_evidence: f64::NAN,
            log_box_prob: f64::NAN,
            at_bound: false,
            exact_regime: false,
            warnings: vec![format!(
                "{combo_tag}: rejected from Laplace evidence (non-finite Hessian or gradient)"
            )],
        };
    }

    // 1. Resolve per-coordinate integration box, prior scale D_k, Gaussian precision, and constant log-prior.
    let mut int_bounds: Vec<(f64, f64)> = Vec::with_capacity(d);
    let mut scales: Vec<f64> = Vec::with_capacity(d);
    let mut prior_prec: Vec<f64> = Vec::with_capacity(d);
    let mut prior_mean: Vec<f64> = Vec::with_capacity(d);
    let mut c_pi = 0.0_f64;
    for k in 0..d {
        match priors[k] {
            ParameterPrior::UniformBox { lo, hi } => {
                let w = hi - lo;
                int_bounds.push((lo, hi));
                scales.push(w);
                prior_prec.push(0.0);
                prior_mean.push(0.0);
                c_pi -= w.ln();
            }
            ParameterPrior::Gaussian { mean, sigma } => {
                let (flo, fhi) = fit_bounds[k];
                int_bounds.push((flo, fhi));
                let sc = if flo.is_finite() && fhi.is_finite() && fhi > flo {
                    sigma.min(fhi - flo)
                } else {
                    sigma
                };
                scales.push(sc);
                prior_prec.push(1.0 / (sigma * sigma));
                prior_mean.push(mean);
                c_pi += -0.5 * (2.0 * PI).ln() - sigma.ln();
            }
        }
    }

    // 2. Box-scaled Hessian conditioning check: S = D H D, reject if non-PD or lambda_min/lambda_max < 1e-10.
    let h_sym = (hess_nll + hess_nll.transpose()) * 0.5;
    let mut s_mat = DMatrix::zeros(d, d);
    for i in 0..d {
        for j in 0..d {
            s_mat[(i, j)] = scales[i] * h_sym[(i, j)] * scales[j];
        }
    }
    let eig_s = s_mat.symmetric_eigen();
    let mut lam_min = f64::INFINITY;
    let mut lam_max = f64::NEG_INFINITY;
    let mut log_det_s = 0.0_f64;
    for &lam in eig_s.eigenvalues.iter() {
        if !lam.is_finite() {
            return LaplaceBoxEval {
                pd: false,
                log_det_h: f64::NAN,
                log_evidence: f64::NAN,
                log_box_prob: f64::NAN,
                at_bound: false,
                exact_regime: false,
                warnings: vec![format!(
                    "{combo_tag}: rejected from Laplace evidence (non-finite box-scaled Hessian eigenvalue)"
                )],
            };
        }
        if lam < lam_min {
            lam_min = lam;
        }
        if lam > lam_max {
            lam_max = lam;
        }
        if lam > 0.0 {
            log_det_s += lam.ln();
        }
    }
    let cond_ratio = if lam_max > 0.0 && lam_min > 0.0 {
        lam_min / lam_max
    } else {
        0.0
    };
    if lam_min <= 0.0 || lam_max <= 0.0 || cond_ratio < LAPLACE_COND_MIN_RATIO {
        return LaplaceBoxEval {
            pd: false,
            log_det_h: f64::NAN,
            log_evidence: f64::NAN,
            log_box_prob: f64::NAN,
            at_bound: false,
            exact_regime: false,
            warnings: vec![format!(
                "{combo_tag}: rejected from Laplace evidence — box-scaled Hessian is singular or ill-conditioned (lambda_min={lam_min:.3e}, lambda_max={lam_max:.3e}, ratio={cond_ratio:.3e} < {LAPLACE_COND_MIN_RATIO:.0e}; flat or unidentified direction)"
            )],
        };
    }

    // Exact log det H (prefer Cholesky on H when clean; fallback to box-scaled eigenvalue sum).
    let log_det_h = if let Some(chol_h) = h_sym.clone().cholesky() {
        let l = chol_h.l();
        let mut ld = 0.0_f64;
        let mut ok = true;
        for i in 0..d {
            let diag = l[(i, i)];
            if !diag.is_finite() || diag <= 0.0 {
                ok = false;
                break;
            }
            ld += 2.0 * diag.ln();
        }
        if ok && ld.is_finite() {
            ld
        } else {
            log_det_s - 2.0 * scales.iter().map(|s| s.ln()).sum::<f64>()
        }
    } else {
        log_det_s - 2.0 * scales.iter().map(|s| s.ln()).sum::<f64>()
    };
    if !log_det_h.is_finite() {
        return LaplaceBoxEval {
            pd: false,
            log_det_h: f64::NAN,
            log_evidence: f64::NAN,
            log_box_prob: f64::NAN,
            at_bound: false,
            exact_regime: false,
            warnings: vec![format!(
                "{combo_tag}: rejected from Laplace evidence (non-finite log det H)"
            )],
        };
    }

    // 3. Combine local quadratic NLL with any explicit Gaussian priors into effective posterior (U, g_eff, H_eff).
    let mut u_hat = raw_nll;
    let mut g_eff = vec![0.0_f64; d];
    let mut h_eff = h_sym.clone();
    for k in 0..d {
        let p = prior_prec[k];
        if p > 0.0 {
            let diff = x_hat[k] - prior_mean[k];
            u_hat += 0.5 * p * diff * diff;
            g_eff[k] = grad_nll[k] + p * diff;
            h_eff[(k, k)] += p;
        } else {
            g_eff[k] = grad_nll[k];
        }
    }
    let Some(chol_eff) = h_eff.clone().cholesky() else {
        return LaplaceBoxEval {
            pd: false,
            log_det_h: f64::NAN,
            log_evidence: f64::NAN,
            log_box_prob: f64::NAN,
            at_bound: false,
            exact_regime: false,
            warnings: vec![format!(
                "{combo_tag}: rejected from Laplace evidence (effective posterior Hessian Cholesky failed)"
            )],
        };
    };
    let l_eff = chol_eff.l();
    let mut log_det_h_eff = 0.0_f64;
    for i in 0..d {
        let diag = l_eff[(i, i)];
        if !diag.is_finite() || diag <= 0.0 {
            return LaplaceBoxEval {
                pd: false,
                log_det_h: f64::NAN,
                log_evidence: f64::NAN,
                log_box_prob: f64::NAN,
                at_bound: false,
                exact_regime: false,
                warnings: vec![format!(
                    "{combo_tag}: rejected from Laplace evidence (non-positive effective Hessian Cholesky diagonal)"
                )],
            };
        }
        log_det_h_eff += 2.0 * diag.ln();
    }

    let sigma_eff_raw = chol_eff.inverse();
    let sigma_eff = (&sigma_eff_raw + sigma_eff_raw.transpose()) * 0.5;
    let g_vec = DVector::from_column_slice(&g_eff);
    let h_inv_g = chol_eff.solve(&g_vec);
    let quad_shift = 0.5 * g_vec.dot(&h_inv_g);
    let theta_star: Vec<f64> = (0..d).map(|k| x_hat[k] - h_inv_g[k]).collect();
    let u_star = u_hat - quad_shift;

    // 4. Detect active box bounds, compute marginal posterior widths, and flag asymptotic active bounds (z > 8 sigma).
    let mut warnings: Vec<String> = Vec::new();
    let mut at_bound = false;
    let mut exact_regime = true;
    let mut sds = vec![f64::NAN; d];
    let mut asymptotic_active: Vec<usize> = Vec::new();

    for k in 0..d {
        let var_k = sigma_eff[(k, k)];
        let sd_k = if var_k.is_finite() && var_k > 0.0 {
            var_k.sqrt()
        } else {
            f64::NAN
        };
        sds[k] = sd_k;

        let btol = 1e-6 * scales[k].max(1.0);
        let at_lo = int_bounds[k].0.is_finite() && (x_hat[k] - int_bounds[k].0).abs() <= btol;
        let at_hi = int_bounds[k].1.is_finite() && (int_bounds[k].1 - x_hat[k]).abs() <= btol;
        if at_lo || at_hi {
            at_bound = true;
            exact_regime = false;
            let side = if at_lo { "lower" } else { "upper" };
            let z_out = if sd_k.is_finite() && sd_k > 0.0 {
                if at_lo {
                    ((int_bounds[k].0 - theta_star[k]) / sd_k).max(0.0)
                } else {
                    ((theta_star[k] - int_bounds[k].1) / sd_k).max(0.0)
                }
            } else {
                0.0
            };
            warnings.push(format!(
                "{combo_tag}: parameter '{}' sits on its {side} bound (x={:.6}, outward pull z={:.2}sigma); box-truncated Laplace evidence applied",
                param_names[k], x_hat[k], z_out
            ));
            let outward_grad = (at_lo && g_eff[k] > 0.0) || (at_hi && g_eff[k] < 0.0);
            if z_out > LAPLACE_BOUND_ASYMPTOTIC_Z && outward_grad {
                asymptotic_active.push(k);
            }
        }
    }

    // 5. Evaluate box-integrated log-evidence (or first-order boundary asymptotic form when z > 8 sigma).
    let (mut log_z, log_box_prob) = if asymptotic_active.is_empty() {
        let lpb = mvn_log_box_prob(&theta_star, &sigma_eff, &int_bounds);
        let lz = if lpb.is_finite() && u_star.is_finite() {
            -u_star + 0.5 * (d as f64) * (2.0 * PI).ln() - 0.5 * log_det_h_eff + c_pi + lpb
        } else {
            f64::NAN
        };
        (lz, lpb)
    } else {
        let active_names: Vec<&str> = asymptotic_active
            .iter()
            .map(|&k| param_names[k].as_str())
            .collect();
        warnings.push(format!(
            "{combo_tag}: active bound(s) [{}] exceed {LAPLACE_BOUND_ASYMPTOTIC_Z:.0}sigma outward pull; using first-order boundary asymptotic form",
            active_names.join(", ")
        ));
        let mut ln_active = 0.0_f64;
        for &k in &asymptotic_active {
            let g_abs = g_eff[k].abs();
            let w_k = if int_bounds[k].0.is_finite() && int_bounds[k].1.is_finite() {
                int_bounds[k].1 - int_bounds[k].0
            } else {
                f64::INFINITY
            };
            let term = if w_k.is_finite() && g_abs * w_k < 40.0 {
                (-(-g_abs * w_k).exp_m1()).ln() - g_abs.ln()
            } else {
                -g_abs.ln()
            };
            ln_active += term;
        }
        let free_sub: Vec<usize> = (0..d).filter(|k| !asymptotic_active.contains(k)).collect();
        if free_sub.is_empty() {
            (-u_hat + c_pi + ln_active, 0.0)
        } else {
            let df = free_sub.len();
            let mut h_ff = DMatrix::zeros(df, df);
            let mut g_f = Vec::with_capacity(df);
            let mut x_f = Vec::with_capacity(df);
            let mut b_f = Vec::with_capacity(df);
            for (r, &ir) in free_sub.iter().enumerate() {
                g_f.push(g_eff[ir]);
                x_f.push(x_hat[ir]);
                b_f.push(int_bounds[ir]);
                for (c, &ic) in free_sub.iter().enumerate() {
                    h_ff[(r, c)] = h_eff[(ir, ic)];
                }
            }
            if let Some(chol_ff) = h_ff.cholesky() {
                let l_ff = chol_ff.l();
                let mut ld_ff = 0.0_f64;
                for i in 0..df {
                    ld_ff += 2.0 * l_ff[(i, i)].ln();
                }
                let sig_ff_raw = chol_ff.inverse();
                let sig_ff = (&sig_ff_raw + sig_ff_raw.transpose()) * 0.5;
                let gf_vec = DVector::from_column_slice(&g_f);
                let step_f = chol_ff.solve(&gf_vec);
                let u_shift_f = 0.5 * gf_vec.dot(&step_f);
                let theta_f: Vec<f64> = (0..df).map(|i| x_f[i] - step_f[i]).collect();
                let lpb_f = mvn_log_box_prob(&theta_f, &sig_ff, &b_f);
                let lz = if lpb_f.is_finite() {
                    -(u_hat - u_shift_f) + 0.5 * (df as f64) * (2.0 * PI).ln() - 0.5 * ld_ff
                        + c_pi
                        + ln_active
                        + lpb_f
                } else {
                    f64::NAN
                };
                (lz, lpb_f)
            } else {
                (f64::NAN, f64::NAN)
            }
        }
    };

    // 6. Warn on weak parameters whose posterior width approaches or exceeds their prior box width,
    //    and apply GHK importance-sampling refinement when non-quadratic variation across the box
    //    can be material (`unconstrained_occam > 0.5`, `REV-13` / Q4).
    let mut has_weak_param = false;
    for k in 0..d {
        if let ParameterPrior::UniformBox { lo, hi } = priors[k] {
            let width = hi - lo;
            let sd_k = sds[k];
            if sd_k.is_finite() && width > 0.0 {
                let unconstrained_occam = (2.0 * PI).sqrt() * sd_k / width;
                if unconstrained_occam > 0.5 {
                    has_weak_param = true;
                }
                if unconstrained_occam > 1.0 {
                    exact_regime = false;
                    warnings.push(format!(
                        "{combo_tag}: parameter '{}' has weak curvature relative to prior box (sigma_post={sd_k:.4}, box_width={width:.4}, unconstrained Occam={unconstrained_occam:.3} > 1); truncated Gaussian box integral applied",
                        param_names[k]
                    ));
                }
            }
        }
    }
    if has_weak_param && asymptotic_active.is_empty() && d <= 8 {
        if let Some(nll_fn) = eval_nll {
            if let Some((lz_is, ess)) = ghk_is_refine_log_z(
                &theta_star,
                &sigma_eff,
                log_det_h_eff,
                &int_bounds,
                &prior_prec,
                &prior_mean,
                c_pi,
                &nll_fn,
            ) {
                if ess >= 100.0 && lz_is.is_finite() {
                    log_z = lz_is;
                }
            }
        }
    }
    if log_box_prob.is_finite() && log_box_prob < -1e-3 && !at_bound {
        exact_regime = false;
    }

    // 7. Enforce universal physical upper bound ln Z <= -NLL_min for proper priors (int pi <= 1).
    let upper_bound = -raw_nll;
    if log_z.is_finite() && log_z > upper_bound + 1e-9 {
        exact_regime = false;
        warnings.push(format!(
            "{combo_tag}: Laplace log_evidence ({log_z:.6}) exceeded physical upper bound -NLL_min ({upper_bound:.6}); clamped to -NLL_min"
        ));
        log_z = upper_bound;
    }

    LaplaceBoxEval {
        pd: true,
        log_det_h,
        log_evidence: log_z,
        log_box_prob,
        at_bound,
        exact_regime,
        warnings,
    }
}

/// Perform discrete model averaging over all active combinations of `model` using:
/// - [`ModelAveragingMethod::PenalizedProfile`]: Combine's `PVAL` penalized profile-NLL weights
///   using each slot's configured `correction` (default $c = 0.5$);
/// - [`ModelAveragingMethod::Aic`]: true Akaike Information Criterion weights ($c = 1.0$);
/// - [`ModelAveragingMethod::LaplaceEvidence`]: box-integrated Laplace marginal-likelihood evidence
///   with box-scaled Hessian conditioning checks, boundary truncation, and explicit priors
///   (`PAR-07`, `PAR-08`, `REV-13`, `REV-25`).
pub fn model_average_discrete(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    method: ModelAveragingMethod,
    prior_spec: &LaplacePriorSpec,
    fit_opts: &ParametricFitOptions,
    log: &dyn Fn(&str),
) -> Result<ModelAveragingResult, String> {
    model.validate()?;
    for (name, val) in fixed {
        if model.base.index(name).is_none() {
            return Err(format!(
                "model_average_discrete: unknown fixed parameter '{name}'"
            ));
        }
        if !val.is_finite() {
            return Err(format!(
                "model_average_discrete: fixed parameter '{name}' has non-finite value {val}"
            ));
        }
    }

    let poi_idx = model.base.primary_poi()?;
    let poi_name = model.base.names[poi_idx].clone();
    let poi_fixed_val = fixed.iter().find(|(n, _)| n == &poi_name).map(|(_, v)| *v);

    let combos: Vec<Vec<usize>> = if model.slots.is_empty() {
        vec![Vec::new()]
    } else {
        model.enumerate_combinations()
    };
    let n_models = combos.len();
    if n_models == 0 {
        return Err("model_average_discrete: no active discrete combinations".into());
    }

    // Resolve explicit discrete model priors P(M_m) (uniform 1/M unless explicitly specified).
    let model_priors: Vec<f64> = if let Some(ref custom) = prior_spec.model_prior_weights {
        let mut raw = Vec::with_capacity(n_models);
        for c in &combos {
            let w = custom
                .iter()
                .find(|(k, _)| k == c)
                .map(|(_, v)| *v)
                .ok_or_else(|| {
                    format!(
                        "model_average_discrete: model_prior_weights missing active combination {c:?}"
                    )
                })?;
            if !w.is_finite() || w < 0.0 {
                return Err(format!(
                    "model_average_discrete: invalid model prior weight {w} for combination {c:?}"
                ));
            }
            raw.push(w);
        }
        let sum_w: f64 = raw.iter().sum();
        if !(sum_w > 0.0 && sum_w.is_finite()) {
            return Err(
                "model_average_discrete: model_prior_weights must have positive sum".into(),
            );
        }
        raw.into_iter().map(|w| w / sum_w).collect()
    } else {
        vec![1.0 / (n_models as f64); n_models]
    };

    let cov_opts = ParametricFitOptions {
        compute_covariance: true,
        ..*fit_opts
    };
    let const_mask = model.constant_mask();

    // Evaluate every active combination in parallel with full covariance and (for Laplace) exact
    // box-integrated Hessian determinant + explicit prior density.
    type CandBuildOut = (CandidateEvidence, f64, bool, Vec<String>);
    let raw_results: Vec<Result<CandBuildOut, String>> = combos
        .par_iter()
        .zip(model_priors.par_iter())
        .map(|(combo, &p_model)| -> Result<CandBuildOut, String> {
            let (mat, inactive_fixed, penalty) = if model.slots.is_empty() {
                (model.base.clone(), Vec::new(), 0.0)
            } else {
                model.materialize(combo)?
            };
            let merged = merge_fixed(fixed, &inactive_fixed);
            let fit = fit_parametric_with(&mat, &merged, None, &cov_opts, &crate::quiet)?;
            let raw_nll = fit.nll;
            let penalized_nll = if raw_nll.is_finite() {
                raw_nll + penalty
            } else {
                f64::INFINITY
            };
            // True AIC score (c = 1.0 per effective free shape parameter): NLL + k.
            let aic_penalty: f64 = model
                .slots
                .iter()
                .zip(combo.iter())
                .map(|(slot, &ci)| slot.effective_n_params(ci, &const_mask))
                .sum();
            let aic_nll = if raw_nll.is_finite() {
                raw_nll + aic_penalty
            } else {
                f64::INFINITY
            };
            let labels = if model.slots.is_empty() {
                Vec::new()
            } else {
                model.combo_names(combo)
            };

            let (poi_estimate, poi_variance) = if let Some(v) = poi_fixed_val {
                (v, 0.0)
            } else if let Some((val, err)) = extract_poi_val_err(&fit, &poi_name, poi_idx) {
                (val, err * err)
            } else {
                let val = fit.point.get(poi_idx).copied().unwrap_or(f64::NAN);
                (val, f64::NAN)
            };

            let log_model_prior = if p_model > 0.0 {
                p_model.ln()
            } else {
                f64::NEG_INFINITY
            };

            if method != ModelAveragingMethod::LaplaceEvidence {
                return Ok((
                    CandidateEvidence {
                        combo: combo.clone(),
                        labels,
                        raw_nll,
                        penalty,
                        penalized_nll,
                        n_free_params: fit.names.len(),
                        log_det_hessian: f64::NAN,
                        log_prior: f64::NAN,
                        log_model_prior,
                        log_evidence: f64::NAN,
                        log_posterior_unnorm: f64::NAN,
                        weight_laplace: f64::NAN,
                        weight_aic: 0.0,
                        weight_penalized: 0.0,
                        poi_estimate,
                        poi_variance,
                        hessian_positive_definite: fit.converged,
                        at_bound: false,
                        log_box_prob: f64::NAN,
                        converged: fit.converged,
                        prior_terms: Vec::new(),
                    },
                    aic_nll,
                    true,
                    Vec::new(),
                ));
            }

            // Collect integrated free parameter indices for candidate `combo`.
            let own_set: BTreeSet<usize> = if prior_spec.include_shared_params {
                BTreeSet::new()
            } else {
                let mut set = BTreeSet::new();
                for (slot, &c_idx) in model.slots.iter().zip(combo.iter()) {
                    for &p in &slot.candidates[c_idx].own_params {
                        set.insert(p);
                    }
                }
                set
            };
            let mut free_indices: Vec<usize> = Vec::with_capacity(fit.names.len());
            for name in &fit.names {
                if let Some(idx) = mat.index(name) {
                    if prior_spec.include_shared_params || own_set.contains(&idx) {
                        free_indices.push(idx);
                    }
                }
            }
            let d = free_indices.len();

            // Evaluate explicit parameter prior density pi_m(theta_hat) (`PAR-07`) and collect prior specs.
            let mut log_prior = 0.0_f64;
            let mut prior_terms: Vec<(String, String)> = Vec::with_capacity(d);
            let mut resolved_priors: Vec<ParameterPrior> = Vec::with_capacity(d);
            let mut free_names: Vec<String> = Vec::with_capacity(d);
            for &p_idx in &free_indices {
                let pname = &mat.names[p_idx];
                let val = fit.point[p_idx];
                let prior = if let Some(explicit) = prior_spec.param_priors.get(pname) {
                    explicit.clone()
                } else if prior_spec.default_box_uniform {
                    let (lo, hi) = mat.bounds[p_idx];
                    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                        return Err(format!(
                            "model_average_discrete(LaplaceEvidence): free parameter '{pname}' has non-finite or degenerate bounds [{lo}, {hi}] and no explicit entry in LaplacePriorSpec::param_priors; supply finite bounds or an explicit ParameterPrior (no hidden priors, PAR-07)"
                        ));
                    }
                    ParameterPrior::UniformBox { lo, hi }
                } else {
                    return Err(format!(
                        "model_average_discrete(LaplaceEvidence): default_box_uniform=false and no explicit prior provided for free parameter '{pname}'"
                    ));
                };
                let (lp, desc) = prior.eval_log_density(val, pname)?;
                log_prior += lp;
                prior_terms.push((pname.clone(), desc));
                resolved_priors.push(prior);
                free_names.push(pname.clone());
            }

            let combo_tag = format!("candidate {:?} [{}]", combo, labels.join(" / "));
            let x_free: Vec<f64> = free_indices.iter().map(|&idx| fit.point[idx]).collect();
            let free_bounds: Vec<(f64, f64)> =
                free_indices.iter().map(|&idx| mat.bounds[idx]).collect();

            let lap_eval = if !raw_nll.is_finite() {
                LaplaceBoxEval {
                    pd: false,
                    log_det_h: f64::NAN,
                    log_evidence: f64::NAN,
                    log_box_prob: f64::NAN,
                    at_bound: false,
                    exact_regime: false,
                    warnings: vec![format!(
                        "{combo_tag}: excluded from Laplace evidence (non-finite NLL)"
                    )],
                }
            } else if d == 0 {
                compute_laplace_box_evidence(
                    raw_nll,
                    &[],
                    &[],
                    &DMatrix::zeros(0, 0),
                    &[],
                    &[],
                    &[],
                    &combo_tag,
                    None,
                )
            } else {
                let base_point = fit.point.clone();
                let (_, grad_full_at_hat) = mat.nll_and_grad(&base_point);
                let grad_free: Vec<f64> = free_indices
                    .iter()
                    .map(|&idx| grad_full_at_hat[idx])
                    .collect();
                let fg = |x: &[f64]| -> (f64, Vec<f64>) {
                    let mut full = base_point.clone();
                    for (&idx, &xv) in free_indices.iter().zip(x.iter()) {
                        full[idx] = xv;
                    }
                    let (val, grad_full) = mat.nll_and_grad(&full);
                    let gf: Vec<f64> = free_indices.iter().map(|&idx| grad_full[idx]).collect();
                    (val, gf)
                };
                let nll_only = |x: &[f64]| -> f64 {
                    let mut full = base_point.clone();
                    for (&idx, &xv) in free_indices.iter().zip(x.iter()) {
                        full[idx] = xv;
                    }
                    mat.nll(&full)
                };
                let h = hessian_fg(&fg, &x_free, 1e-5, Some(&free_bounds));
                compute_laplace_box_evidence(
                    raw_nll,
                    &x_free,
                    &grad_free,
                    &h,
                    &resolved_priors,
                    &free_bounds,
                    &free_names,
                    &combo_tag,
                    Some(&nll_only),
                )
            };

            let log_evidence = if lap_eval.pd && lap_eval.log_evidence.is_finite() {
                lap_eval.log_evidence
            } else {
                f64::NAN
            };
            let log_posterior_unnorm = if log_evidence.is_finite() && log_model_prior.is_finite() {
                log_evidence + log_model_prior
            } else {
                f64::NAN
            };

            Ok((
                CandidateEvidence {
                    combo: combo.clone(),
                    labels,
                    raw_nll,
                    penalty,
                    penalized_nll,
                    n_free_params: d,
                    log_det_hessian: lap_eval.log_det_h,
                    log_prior,
                    log_model_prior,
                    log_evidence,
                    log_posterior_unnorm,
                    weight_laplace: 0.0,
                    weight_aic: 0.0,
                    weight_penalized: 0.0,
                    poi_estimate,
                    poi_variance,
                    hessian_positive_definite: lap_eval.pd,
                    at_bound: lap_eval.at_bound,
                    log_box_prob: lap_eval.log_box_prob,
                    converged: fit.converged,
                    prior_terms,
                },
                aic_nll,
                lap_eval.exact_regime,
                lap_eval.warnings,
            ))
        })
        .collect();

    let mut rows: Vec<CandBuildOut> = Vec::with_capacity(n_models);
    for r in raw_results {
        rows.push(r?);
    }
    rows.sort_by(|a, b| a.0.combo.cmp(&b.0.combo));

    let mut candidates: Vec<CandidateEvidence> = Vec::with_capacity(n_models);
    let mut aic_records: Vec<(Vec<usize>, f64, f64, bool)> = Vec::with_capacity(n_models);
    let mut penalized_records: Vec<(Vec<usize>, f64, f64, bool)> = Vec::with_capacity(n_models);
    let mut warnings: Vec<String> = Vec::new();
    let mut is_exact = true;

    for (cand, aic_nll, cand_exact, cand_warns) in rows {
        if !cand_exact {
            is_exact = false;
        }
        warnings.extend(cand_warns);
        penalized_records.push((
            cand.combo.clone(),
            cand.penalized_nll,
            cand.raw_nll,
            cand.converged,
        ));
        aic_records.push((cand.combo.clone(), aic_nll, cand.raw_nll, cand.converged));
        candidates.push(cand);
    }

    // Penalized profile-NLL weights (Combine PVAL, configured slot correction) AND true AIC weights (c = 1.0).
    let penalized_weights = compute_penalized_model_weights(&penalized_records);
    let penalized_fe = penalized_model_avg_free_energy(&penalized_records);
    let aic_weights = compute_penalized_model_weights(&aic_records);
    let aic_fe = penalized_model_avg_free_energy(&aic_records);
    for ((c, (_, wa)), (_, wp)) in candidates
        .iter_mut()
        .zip(&aic_weights)
        .zip(&penalized_weights)
    {
        c.weight_aic = *wa;
        c.weight_penalized = *wp;
    }

    // Selected-method normalized posterior model probabilities.
    let (weights, laplace_weights, log_total_evidence, free_energy) = match method {
        ModelAveragingMethod::PenalizedProfile => (
            penalized_weights.clone(),
            Vec::new(),
            -penalized_fe,
            penalized_fe,
        ),
        ModelAveragingMethod::Aic => (aic_weights.clone(), Vec::new(), -aic_fe, aic_fe),
        ModelAveragingMethod::LaplaceEvidence => {
            for c in &candidates {
                if !c.hessian_positive_definite || !c.log_posterior_unnorm.is_finite() {
                    is_exact = false;
                    let already_noted = warnings
                        .iter()
                        .any(|w| w.starts_with(&format!("candidate {:?} [", c.combo)));
                    if !already_noted {
                        warnings.push(format!(
                            "candidate {:?} [{}] excluded from Laplace evidence (converged={}, hessian_pd={}, logZ={:.4})",
                            c.combo,
                            c.labels.join(" / "),
                            c.converged,
                            c.hessian_positive_definite,
                            c.log_evidence
                        ));
                    }
                }
            }
            let max_lp = candidates
                .iter()
                .map(|c| c.log_posterior_unnorm)
                .filter(|v| v.is_finite())
                .fold(f64::NEG_INFINITY, f64::max);
            if !max_lp.is_finite() {
                return Err(
                    "model_average_discrete(LaplaceEvidence): no candidate had a finite positive-definite Laplace log-evidence"
                        .into(),
                );
            }
            let unnorm: Vec<f64> = candidates
                .iter()
                .map(|c| {
                    if c.log_posterior_unnorm.is_finite() {
                        (c.log_posterior_unnorm - max_lp).exp()
                    } else {
                        0.0
                    }
                })
                .collect();
            let sum_u: f64 = unnorm.iter().sum();
            let log_tot = max_lp + sum_u.ln();
            let mut lw = Vec::with_capacity(candidates.len());
            for (c, u) in candidates.iter_mut().zip(unnorm) {
                let w = if sum_u > 0.0 && sum_u.is_finite() {
                    u / sum_u
                } else {
                    0.0
                };
                c.weight_laplace = w;
                lw.push((c.combo.clone(), w));
            }
            (lw.clone(), lw, log_tot, -log_tot)
        }
    };

    // Law of Total Variance: BMA combined POI estimate + within-model + between-model variance.
    let active_w_sum: f64 = candidates
        .iter()
        .zip(&weights)
        .filter(|(c, (_, w))| *w > 0.0 && c.poi_estimate.is_finite())
        .map(|(_, (_, w))| *w)
        .sum();
    let (
        bma_poi_estimate,
        bma_within_variance,
        bma_between_variance,
        bma_total_variance,
        bma_poi_err,
    ) = if active_w_sum > 0.0 {
        let mu_bar: f64 = candidates
            .iter()
            .zip(&weights)
            .filter(|(c, (_, w))| *w > 0.0 && c.poi_estimate.is_finite())
            .map(|(c, (_, w))| (*w / active_w_sum) * c.poi_estimate)
            .sum();
        let v_between: f64 = candidates
            .iter()
            .zip(&weights)
            .filter(|(c, (_, w))| *w > 0.0 && c.poi_estimate.is_finite())
            .map(|(c, (_, w))| (*w / active_w_sum) * (c.poi_estimate - mu_bar).powi(2))
            .sum();
        let all_within_finite = candidates
            .iter()
            .zip(&weights)
            .filter(|(_, (_, w))| *w > 1e-12)
            .all(|(c, _)| c.poi_variance.is_finite() && c.poi_variance >= 0.0);
        let v_within = if all_within_finite {
            candidates
                .iter()
                .zip(&weights)
                .filter(|(c, (_, w))| *w > 0.0 && c.poi_variance.is_finite())
                .map(|(c, (_, w))| (*w / active_w_sum) * c.poi_variance)
                .sum()
        } else {
            f64::NAN
        };
        let v_tot = if v_within.is_finite() {
            v_within + v_between
        } else {
            f64::NAN
        };
        let err = if v_tot.is_finite() && v_tot >= 0.0 {
            v_tot.sqrt()
        } else {
            f64::NAN
        };
        (mu_bar, v_within, v_between, v_tot, err)
    } else {
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    };

    log(&format!(
        "discrete model-averaging ({}): {poi_name} = {:.5} +/- {:.5} (V_within={:.5}, V_between={:.5}, logZ={:.5})",
        method.as_str(),
        bma_poi_estimate,
        bma_poi_err,
        bma_within_variance,
        bma_between_variance,
        log_total_evidence
    ));

    Ok(ModelAveragingResult {
        method,
        poi_name,
        is_exact,
        candidates,
        weights,
        aic_weights,
        penalized_weights,
        laplace_weights,
        log_total_evidence,
        free_energy,
        bma_poi_estimate,
        bma_within_variance,
        bma_between_variance,
        bma_total_variance,
        bma_poi_err,
        warnings,
    })
}

/// Overflow-free penalized profile-NLL / AIC log-sum-exp $-\ln \sum_i \exp(-v_i)$ from
/// `(combo, pen_nll, raw_nll, converged)` records (no Laplace Hessian-determinant factor, `PAR-08`).
fn penalized_model_avg_free_energy(records: &[(Vec<usize>, f64, f64, bool)]) -> f64 {
    let min_pen = records
        .iter()
        .map(|(_, pen, _, _)| *pen)
        .filter(|v| v.is_finite())
        .fold(f64::INFINITY, f64::min);
    if !min_pen.is_finite() {
        return f64::NAN;
    }
    let sum_exp: f64 = records
        .iter()
        .filter(|(_, pen, _, _)| pen.is_finite())
        .map(|(_, pen, _, _)| (-(*pen - min_pen)).exp())
        .sum();
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return min_pen;
    }
    min_pen - sum_exp.ln()
}

/// Exact penalized profile-NLL / Akaike model-averaging weights
/// $w_{\vec k} \propto \exp(-(\mathrm{NLL}_{\text{pen}}(\vec k) - m))$ (no Laplace
/// Hessian-determinant or prior-volume Occam factor, `PAR-08`, `REV-25`).
fn compute_penalized_model_weights(
    records: &[(Vec<usize>, f64, f64, bool)],
) -> Vec<(Vec<usize>, f64)> {
    let min_pen = records
        .iter()
        .map(|(_, pen, _, _)| *pen)
        .filter(|v| v.is_finite())
        .fold(f64::INFINITY, f64::min);
    if !min_pen.is_finite() {
        return records
            .iter()
            .map(|(c, _, _, _)| (c.clone(), 0.0))
            .collect();
    }
    let unnorm: Vec<f64> = records
        .iter()
        .map(|(_, pen, _, _)| {
            if pen.is_finite() {
                (-(*pen - min_pen)).exp()
            } else {
                0.0
            }
        })
        .collect();
    let total: f64 = unnorm.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        return records
            .iter()
            .map(|(c, _, _, _)| (c.clone(), 0.0))
            .collect();
    }
    records
        .iter()
        .zip(unnorm)
        .map(|((combo, _, _, _), w)| (combo.clone(), w / total))
        .collect()
}

/// Merge user `fixed` parameters with `inactive_fixed` (user `fixed` always wins on name collisions).
fn merge_fixed(
    user_fixed: &[(String, f64)],
    inactive_fixed: &[(String, f64)],
) -> Vec<(String, f64)> {
    let mut out = Vec::with_capacity(user_fixed.len() + inactive_fixed.len());
    for (name, val) in inactive_fixed {
        if !user_fixed.iter().any(|(un, _)| un == name) {
            out.push((name.clone(), *val));
        }
    }
    for (name, val) in user_fixed {
        out.push((name.clone(), *val));
    }
    out
}

/// Single evaluated combination payload during discrete optimization.
struct ComboEval {
    combo: Vec<usize>,
    fit: FitResult,
    raw_nll: f64,
    penalty: f64,
    penalized_nll: f64,
}

/// Fit one discrete combination with safe fallback from `start_hint` to `model.base.initial`.
fn evaluate_combo(
    model: &DiscreteModel,
    combo: &[usize],
    fixed: &[(String, f64)],
    start_hint: Option<&[f64]>,
    fit_opts: &ParametricFitOptions,
) -> Result<ComboEval, String> {
    let (mat, inactive_fixed, penalty) = model.materialize(combo)?;
    let merged = merge_fixed(fixed, &inactive_fixed);
    let mut fit = fit_parametric_with(&mat, &merged, start_hint, fit_opts, &crate::quiet)?;
    if start_hint.is_some() && (!fit.converged || !fit.nll.is_finite()) {
        let retry = fit_parametric_with(&mat, &merged, None, fit_opts, &crate::quiet)?;
        if retry.nll.is_finite() && (!fit.nll.is_finite() || retry.nll < fit.nll) {
            fit = retry;
        }
    }
    let raw_nll = fit.nll;
    let penalized_nll = if raw_nll.is_finite() {
        raw_nll + penalty
    } else {
        f64::INFINITY
    };
    Ok(ComboEval {
        combo: combo.to_vec(),
        fit,
        raw_nll,
        penalty,
        penalized_nll,
    })
}

/// Deterministic comparison: returns true if `cand` is strictly better than `incumbent`,
/// breaking exact ties (within `1e-12`) in favor of lexicographically smaller `combo`.
fn is_better_combo(
    cand_pen: f64,
    cand_combo: &[usize],
    best_pen: f64,
    best_combo: &[usize],
) -> bool {
    if !cand_pen.is_finite() {
        return false;
    }
    if !best_pen.is_finite() {
        return true;
    }
    if cand_pen < best_pen - 1e-12 {
        true
    } else if (cand_pen - best_pen).abs() <= 1e-12 {
        cand_combo < best_combo
    } else {
        false
    }
}

/// Fit a [`DiscreteModel`] over all active discrete combinations using `strategy` with default
/// [`ParametricFitOptions`] (covariance computed on the winning combination).
pub fn fit_discrete(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    strategy: EnvelopeStrategy,
    log: &dyn Fn(&str),
) -> Result<DiscreteFitResult, String> {
    fit_discrete_with(
        model,
        fixed,
        None,
        &ParametricFitOptions::default(),
        strategy,
        log,
    )
}

/// Fit a [`DiscreteModel`] with explicit start hint and [`ParametricFitOptions`].
pub fn fit_discrete_with(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    start_hint: Option<&[f64]>,
    fit_opts: &ParametricFitOptions,
    strategy: EnvelopeStrategy,
    log: &dyn Fn(&str),
) -> Result<DiscreteFitResult, String> {
    fit_discrete_with_evals(
        model, fixed, start_hint, None, fit_opts, strategy, false, log,
    )
    .map(|(res, _)| res)
}

/// Internal discrete fit returning both the [`DiscreteFitResult`] and every evaluated [`ComboEval`]
/// (used by [`profile_envelope_1d`] for per-combo warm-starting / safe bracket pruning and by
/// [`run_bias_study`] to reuse envelope evaluations without refitting, `PAR-09` & `PAR-18`).
#[allow(clippy::too_many_arguments)]
fn fit_discrete_with_evals(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    start_hint: Option<&[f64]>,
    per_combo_hints: Option<&HashMap<Vec<usize>, Vec<f64>>>,
    fit_opts: &ParametricFitOptions,
    strategy: EnvelopeStrategy,
    compute_cov_for_all_evals: bool,
    log: &dyn Fn(&str),
) -> Result<(DiscreteFitResult, Vec<ComboEval>), String> {
    model.validate()?;

    // Validate all user-supplied fixed parameter names upfront.
    for (name, val) in fixed {
        if model.base.index(name).is_none() {
            return Err(format!("fit_discrete: unknown fixed parameter '{name}'"));
        }
        if !val.is_finite() {
            return Err(format!(
                "fit_discrete: fixed parameter '{name}' has non-finite value {val}"
            ));
        }
    }

    // Degenerate case: no discrete slots -> delegate directly to fit_parametric_with.
    if model.slots.is_empty() {
        let fit = fit_parametric_with(&model.base, fixed, start_hint, fit_opts, log)?;
        let raw_nll = fit.nll;
        let per = vec![(Vec::new(), raw_nll, raw_nll, fit.converged)];
        let bma = compute_penalized_model_weights(&per);
        let eval = ComboEval {
            combo: Vec::new(),
            fit: fit.clone(),
            raw_nll,
            penalty: 0.0,
            penalized_nll: raw_nll,
        };
        return Ok((
            DiscreteFitResult {
                best_combo: Vec::new(),
                best_labels: Vec::new(),
                best_fit: fit,
                penalized_nll: raw_nll,
                raw_nll,
                penalty: 0.0,
                candidates_evaluated: 1,
                per_combo_nll: per,
                bma_weights: bma,
                averaging_method: infer_fit_averaging_method(model),
                resolved_strategy: EnvelopeStrategy::Exhaustive,
                is_heuristic: false,
                bma_is_exact: true,
                warnings: Vec::new(),
            },
            vec![eval],
        ));
    }

    let total_combos = model.total_combinations();
    let requested_resolved = strategy.resolve(total_combos);
    let search_opts = if compute_cov_for_all_evals {
        *fit_opts
    } else {
        ParametricFitOptions {
            compute_covariance: false,
            ..*fit_opts
        }
    };

    let mut warnings: Vec<String> = Vec::new();
    let (mut evals, resolved_strategy) = match requested_resolved {
        EnvelopeStrategy::Exhaustive => {
            let evs = if let Some(hints) = per_combo_hints {
                let combos = model.enumerate_combinations();
                evaluate_combos_parallel(model, &combos, fixed, start_hint, hints, &search_opts)?
            } else {
                solve_exhaustive(model, fixed, start_hint, &search_opts)?
            };
            (evs, EnvelopeStrategy::Exhaustive)
        }
        EnvelopeStrategy::CoordDescent => {
            if matches!(strategy, EnvelopeStrategy::Auto) {
                warnings.push(format!(
                    "Auto strategy resolved to heuristic CoordDescent for {total_combos} combinations (> 2048); returned winner is a local optimum rather than a guaranteed global minimum"
                ));
            } else {
                warnings.push(
                    "CoordDescent is a heuristic local search; returned winner is not guaranteed to be the global envelope minimum"
                        .to_string(),
                );
            }
            (
                solve_coord_descent(model, fixed, start_hint, &search_opts)?,
                EnvelopeStrategy::CoordDescent,
            )
        }
        EnvelopeStrategy::BranchAndBound => {
            let bnb_out = solve_branch_and_bound(model, fixed, start_hint, &search_opts)?;
            warnings.extend(bnb_out.warnings);
            let actual = if bnb_out.fell_back_to_exhaustive {
                EnvelopeStrategy::Exhaustive
            } else {
                EnvelopeStrategy::BranchAndBound
            };
            (bnb_out.evals, actual)
        }
        EnvelopeStrategy::Auto => unreachable!("Auto is resolved above"),
    };

    if evals.is_empty() {
        return Err("fit_discrete: no discrete candidate combinations evaluated".into());
    }

    // Find best combination deterministically.
    let mut best_pos = 0usize;
    for i in 1..evals.len() {
        if is_better_combo(
            evals[i].penalized_nll,
            &evals[i].combo,
            evals[best_pos].penalized_nll,
            &evals[best_pos].combo,
        ) {
            best_pos = i;
        }
    }

    let candidates_evaluated = evals.len();
    let mut per_combo_nll: Vec<(Vec<usize>, f64, f64, bool)> = evals
        .iter()
        .map(|e| (e.combo.clone(), e.penalized_nll, e.raw_nll, e.fit.converged))
        .collect();
    per_combo_nll.sort_by(|a, b| a.0.cmp(&b.0));

    let best_combo = evals[best_pos].combo.clone();
    let best_labels = model.combo_names(&best_combo);

    // If covariance was requested and not already computed for all evals, polish/compute Hesse
    // covariance ONCE on the winning combo.
    let (best_fit, raw_nll, penalty, penalized_nll) =
        if fit_opts.compute_covariance && !compute_cov_for_all_evals {
            let polished = evaluate_combo(
                model,
                &best_combo,
                fixed,
                Some(&evals[best_pos].fit.point),
                fit_opts,
            )?;
            // Update per_combo_nll and evals[best_pos] if polishing slightly improved the winner.
            if let Some(rec) = per_combo_nll
                .iter_mut()
                .find(|(c, _, _, _)| *c == best_combo)
            {
                rec.1 = polished.penalized_nll;
                rec.2 = polished.raw_nll;
                rec.3 = polished.fit.converged;
            }
            let out = (
                polished.fit.clone(),
                polished.raw_nll,
                polished.penalty,
                polished.penalized_nll,
            );
            evals[best_pos] = polished;
            out
        } else {
            let best_eval = &evals[best_pos];
            (
                best_eval.fit.clone(),
                best_eval.raw_nll,
                best_eval.penalty,
                best_eval.penalized_nll,
            )
        };

    let is_heuristic = resolved_strategy.is_heuristic();
    let bma_is_exact = resolved_strategy == EnvelopeStrategy::Exhaustive;
    if !bma_is_exact {
        warnings.push(format!(
            "BMA weights and free energy were computed over the {candidates_evaluated}/{total_combos} combinations evaluated by {resolved_strategy:?} and are not exact over the full discrete space; use EnvelopeStrategy::Exhaustive for exact BMA"
        ));
    }

    let bma_weights = compute_penalized_model_weights(&per_combo_nll);
    log(&format!(
        "discrete fit ({resolved_strategy:?}): winner [{}] pen_nll={penalized_nll:.6} (raw={raw_nll:.6} + pen={penalty:.3}), evaluated {candidates_evaluated}/{total_combos}",
        best_labels.join(" / ")
    ));
    for w in &warnings {
        log(&format!("  warning: {w}"));
    }

    Ok((
        DiscreteFitResult {
            best_combo,
            best_labels,
            best_fit,
            penalized_nll,
            raw_nll,
            penalty,
            candidates_evaluated,
            per_combo_nll,
            bma_weights,
            averaging_method: infer_fit_averaging_method(model),
            resolved_strategy,
            is_heuristic,
            bma_is_exact,
            warnings,
        },
        evals,
    ))
}

/// Solver 1: Exact exhaustive enumeration over all active candidate combinations in parallel
/// (`PAR-09`), preserving exact deterministic output ordering matching `combos`.
fn solve_exhaustive(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    start_hint: Option<&[f64]>,
    fit_opts: &ParametricFitOptions,
) -> Result<Vec<ComboEval>, String> {
    let combos = model.enumerate_combinations();
    combos
        .par_iter()
        .map(|combo| evaluate_combo(model, combo, fixed, start_hint, fit_opts))
        .collect()
}

/// Evaluate an explicit subset of discrete combinations in parallel with optional per-combo warm
/// starts, preserving exact input ordering (`PAR-09`).
fn evaluate_combos_parallel(
    model: &DiscreteModel,
    combos: &[Vec<usize>],
    fixed: &[(String, f64)],
    default_hint: Option<&[f64]>,
    per_combo_hints: &HashMap<Vec<usize>, Vec<f64>>,
    fit_opts: &ParametricFitOptions,
) -> Result<Vec<ComboEval>, String> {
    combos
        .par_iter()
        .map(|combo| {
            let hint = per_combo_hints
                .get(combo)
                .map(Vec::as_slice)
                .or(default_hint);
            evaluate_combo(model, combo, fixed, hint, fit_opts)
        })
        .collect()
}

/// Solver 2: CMS Combine's `CascadeMinimizer` discrete coordinate descent with full evaluation cache
/// and deterministic lowest-index tie-breaking (parallelizing uncached candidates per slot sweep).
fn solve_coord_descent(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    start_hint: Option<&[f64]>,
    fit_opts: &ParametricFitOptions,
) -> Result<Vec<ComboEval>, String> {
    let mut cache: HashMap<Vec<usize>, usize> = HashMap::new();
    let mut evals: Vec<ComboEval> = Vec::new();

    let mut current = model.default_combo();
    let init_ev = evaluate_combo(model, &current, fixed, start_hint, fit_opts)?;
    cache.insert(current.clone(), 0);
    evals.push(init_ev);
    let mut best_idx = 0usize;
    let max_sweeps = model.slots.len().saturating_mul(8).max(8);

    for _sweep in 0..max_sweeps {
        let mut improved = false;
        for s in 0..model.slots.len() {
            let active = model.slots[s].active_indices();
            if active.len() <= 1 {
                continue;
            }
            let current_best_slot = current[s];
            let warm = evals[best_idx].fit.point.clone();

            // Gather uncached trial combinations for this slot sweep and evaluate in parallel.
            let mut uncached_trials: Vec<Vec<usize>> = Vec::new();
            for &cand_idx in &active {
                if cand_idx == current_best_slot {
                    continue;
                }
                let mut trial = current.clone();
                trial[s] = cand_idx;
                if !cache.contains_key(&trial) {
                    uncached_trials.push(trial);
                }
            }
            if !uncached_trials.is_empty() {
                let batch: Vec<ComboEval> = uncached_trials
                    .par_iter()
                    .map(|trial| evaluate_combo(model, trial, fixed, Some(&warm), fit_opts))
                    .collect::<Result<Vec<_>, _>>()?;
                for ev in batch {
                    let idx = evals.len();
                    cache.insert(ev.combo.clone(), idx);
                    evals.push(ev);
                }
            }

            let mut slot_best_cand = current_best_slot;
            let mut slot_best_idx = best_idx;
            for &cand_idx in &active {
                if cand_idx == current_best_slot {
                    continue;
                }
                let mut trial = current.clone();
                trial[s] = cand_idx;
                if let Some(&trial_idx) = cache.get(&trial) {
                    if is_better_combo(
                        evals[trial_idx].penalized_nll,
                        &evals[trial_idx].combo,
                        evals[slot_best_idx].penalized_nll,
                        &evals[slot_best_idx].combo,
                    ) {
                        slot_best_cand = cand_idx;
                        slot_best_idx = trial_idx;
                    }
                }
            }

            if slot_best_cand != current_best_slot {
                current[s] = slot_best_cand;
                best_idx = slot_best_idx;
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }

    Ok(evals)
}

/// Return `true` iff `ch` is a masked `BinnedTemplate` channel with at least one active private
/// constraint term (non-skipped Gaussian constraint, `gmN` Poisson constraint, or formula constraint)
/// that `ParametricModel::nll` still evaluates while the channel's data bins are masked (`EXT-01`).
fn masked_template_has_private_terms(ch: &ParametricChannel) -> bool {
    match ch {
        ParametricChannel::BinnedTemplate {
            model,
            skip_constraints,
            masked: true,
            ..
        } => {
            let has_priv_gauss = model.constraints.iter().enumerate().any(|(ci, c)| {
                !model.is_constraint_ignored(c.index) && !skip_constraints.contains(&ci)
            });
            let has_priv_poisson = model
                .poisson
                .iter()
                .any(|&k| !model.is_constraint_ignored(k));
            let has_priv_formula = !model.formula_constraints.is_empty();
            has_priv_gauss || has_priv_poisson || has_priv_formula
        }
        _ => false,
    }
}

/// Active parameter indices referenced by channel `ch_idx` inside its single-channel relaxation:
/// - Unmasked channels: every parameter referenced by the channel's components or template `param_map`;
/// - Base-masked `BinnedTemplate` channels: ONLY parameters referenced by active private constraints
///   (non-skipped Gaussian, `gmN` Poisson, or template formula constraints);
/// - Base-masked `Unbinned` / `BinnedParametric` channels: empty (they contribute identically `0`).
fn channel_relaxation_params(model: &ParametricModel, ch_idx: usize) -> BTreeSet<usize> {
    let mut used = BTreeSet::new();
    let Some(ch) = model.channels.get(ch_idx) else {
        return used;
    };
    match ch {
        ParametricChannel::Unbinned {
            components, masked, ..
        }
        | ParametricChannel::BinnedParametric {
            components, masked, ..
        } => {
            if !*masked {
                for comp in components {
                    for p in comp.pdf.active_params() {
                        used.insert(p);
                    }
                    let mut yr = Vec::new();
                    comp.yield_ref.collect_params(&mut yr);
                    for p in yr {
                        used.insert(p);
                    }
                }
            }
        }
        ParametricChannel::BinnedTemplate {
            model: tm,
            param_map,
            skip_constraints,
            masked,
            ..
        } => {
            if !*masked {
                for &p in param_map {
                    used.insert(p);
                }
            } else {
                for (ci, c) in tm.constraints.iter().enumerate() {
                    if !tm.is_constraint_ignored(c.index) && !skip_constraints.contains(&ci) {
                        if let Some(&global_idx) = param_map.get(c.index) {
                            used.insert(global_idx);
                        }
                    }
                }
                for &k in &tm.poisson {
                    if !tm.is_constraint_ignored(k) {
                        if let Some(&global_idx) = param_map.get(k) {
                            used.insert(global_idx);
                        }
                    }
                }
                for fc in &tm.formula_constraints {
                    for &k in &fc.args {
                        if let Some(&global_idx) = param_map.get(k) {
                            used.insert(global_idx);
                        }
                    }
                }
            }
        }
    }
    used
}

/// Resolve a conservative finite/infinite interval `[lo, hi]` for a [`ParamRef`] over the
/// model's parameter box (honoring `fixed` overrides and `base.constant`). Returns `None` if
/// the expression depends on non-constant free parameters whose range cannot be bounded directly.
fn param_ref_domain_interval(
    pref: &ParamRef,
    base: &ParametricModel,
    fixed: &[(String, f64)],
) -> Option<(f64, f64)> {
    match pref {
        ParamRef::Const(v) => v.is_finite().then_some((*v, *v)),
        ParamRef::Param(p) => {
            let name = base.names.get(*p)?;
            if let Some((_, fv)) = fixed.iter().rfind(|(n, _)| n == name) {
                return fv.is_finite().then_some((*fv, *fv));
            }
            let init = base.initial.get(*p).copied()?;
            if base.constant.contains(p) {
                return init.is_finite().then_some((init, init));
            }
            let (lo, hi) = base.bounds.get(*p).copied()?;
            let eff_lo = if init.is_finite() { lo.min(init) } else { lo };
            let eff_hi = if init.is_finite() { hi.max(init) } else { hi };
            Some((eff_lo, eff_hi))
        }
        ParamRef::Obs(_) | ParamRef::MixedExpr(_, _) => None,
        _ => {
            let mut refs = Vec::new();
            pref.collect_params(&mut refs);
            let mut pt = base.initial.clone();
            for &p in &refs {
                let name = base.names.get(p)?;
                if let Some((_, fv)) = fixed.iter().rfind(|(n, _)| n == name) {
                    if !fv.is_finite() {
                        return None;
                    }
                    pt[p] = *fv;
                } else if base.constant.contains(&p) {
                    if !pt[p].is_finite() {
                        return None;
                    }
                } else {
                    return None;
                }
            }
            let val = pref.eval(&pt);
            val.is_finite().then_some((val, val))
        }
    }
}

/// Exact analytic lower bound (infimum) of a unit-weight [`CountConstraint`] NLL over the
/// parameter domain (`REV-24` / `DISC-10`).
///
/// - `Poisson` deviance is strictly $\ge 0$, so its infimum is `0.0`.
/// - `Gamma` NLL is $u - (\gamma - 1)\ln u + \ln\Gamma(\gamma) + \ln\beta$ with $u = (x - \mu)/\beta > 0$,
///   which is a normalized negative log-density and can be negative whenever the density exceeds `1`.
///   For fixed $\gamma > 1, \beta > 0$ it is strictly convex in $u$ with unique global minimum at
///   $u^* = \gamma - 1$ (clamped to the feasible $[u_{\mathrm{lo}}, u_{\mathrm{hi}}]$ interval when
///   $\mu$ has known box bounds). When the infimum is unbounded below (e.g. $0 < \gamma < 1$ with
///   $u \to 0^+$) or bounds cannot be certified, returns `f64::NEG_INFINITY` so Branch-and-Bound
///   never prunes unsafely.
fn count_constraint_analytic_infimum(
    cc: &CountConstraint,
    base: &ParametricModel,
    fixed: &[(String, f64)],
) -> f64 {
    if !cc.weight.is_finite() || cc.weight < 0.0 {
        return f64::NEG_INFINITY;
    }
    if cc.weight == 0.0 {
        return 0.0;
    }
    match &cc.kind {
        CountConstraintKind::Poisson { .. } => 0.0,
        CountConstraintKind::Gamma {
            obs,
            gamma,
            beta,
            mu,
        } => {
            if !obs.is_finite() {
                return f64::NEG_INFINITY;
            }
            let Some((g_lo, g_hi)) = param_ref_domain_interval(gamma, base, fixed) else {
                return f64::NEG_INFINITY;
            };
            let Some((b_lo, b_hi)) = param_ref_domain_interval(beta, base, fixed) else {
                return f64::NEG_INFINITY;
            };
            if !g_lo.is_finite() || !b_lo.is_finite() || g_lo <= 0.0 || b_lo <= 0.0 {
                return f64::NEG_INFINITY;
            }

            if g_hi.is_finite()
                && b_hi.is_finite()
                && (g_hi - g_lo).abs() <= 1e-15 * g_lo.max(1.0)
                && (b_hi - b_lo).abs() <= 1e-15 * b_lo.max(1.0)
            {
                let g = g_lo;
                let b = b_lo;
                let ln_b = b.ln();
                let ln_gam = ln_gamma(g);
                let eval_u = |u: f64| -> f64 { u - (g - 1.0) * u.ln() + ln_gam + ln_b };

                if let Some((m_lo, m_hi)) = param_ref_domain_interval(mu, base, fixed) {
                    if m_lo.is_finite() && m_hi.is_finite() && m_lo <= m_hi {
                        let y_hi = *obs - m_lo;
                        let y_lo = *obs - m_hi;
                        if y_hi <= 0.0 {
                            return if y_hi == 0.0 && (g - 1.0).abs() == 0.0 {
                                ln_b
                            } else {
                                // Entire domain has y <= 0 (NLL = +inf); 0.0 is a valid lower bound.
                                0.0
                            };
                        }
                        let u_hi = y_hi / b;
                        let u_lo = if y_lo > 0.0 { y_lo / b } else { 0.0 };
                        return if g > 1.0 {
                            let u_opt = (g - 1.0).clamp(u_lo.max(1e-300), u_hi);
                            eval_u(u_opt)
                        } else if (g - 1.0).abs() == 0.0 {
                            u_lo + ln_b
                        } else if u_lo > 0.0 {
                            eval_u(u_lo)
                        } else {
                            f64::NEG_INFINITY
                        };
                    }
                }
                // Unknown or unbounded `mu` interval: use exact global infimum over all u > 0.
                return if g > 1.0 {
                    eval_u(g - 1.0)
                } else if (g - 1.0).abs() == 0.0 {
                    ln_b
                } else {
                    f64::NEG_INFINITY
                };
            }

            // Varying gamma/beta: h(g) = (g-1) - (g-1)ln(g-1) + lnGamma(g) is strictly increasing
            // for g >= 1 (since h'(g) = digamma(g) - ln(g-1) > 0), and ln(b) is increasing in b.
            if g_lo >= 1.0 {
                let h_min = if g_lo > 1.0 {
                    (g_lo - 1.0) - (g_lo - 1.0) * (g_lo - 1.0).ln() + ln_gamma(g_lo)
                } else {
                    0.0
                };
                h_min + b_lo.ln()
            } else {
                f64::NEG_INFINITY
            }
        }
    }
}

/// Build a single-channel relaxation of `base` containing **ONLY** `base.channels[target_ch]`
/// (preserving its `masked` flag so base-masked `BinnedTemplate` channels evaluate only their
/// private constraints and never leak into any other channel's relaxation — `EXT-01`), fixing
/// unused parameters, splitting every global constraint referenced by `target_ch` evenly across
/// the `constraint_shares` / `formula_shares` / `count_shares` relaxations that can reference it,
/// and returning the exact analytic lower bound `dropped_cc_lb` for any shared count constraint
/// owned by `target_ch_union` that was dropped for this specific candidate (`REV-24` / `DISC-10`).
fn build_single_channel_relaxation(
    base: &ParametricModel,
    target_ch: usize,
    target_ch_union: &BTreeSet<usize>,
    constraint_shares: &[usize],
    formula_shares: &[usize],
    count_shares: &[usize],
    fixed: &[(String, f64)],
) -> (ParametricModel, Vec<(String, f64)>, f64) {
    let used = channel_relaxation_params(base, target_ch);

    let mut relaxed = base.clone();
    // Retain ONLY `target_ch` so masked `BinnedTemplate` channels from other indices are never
    // present in this sub-problem and cannot multiply-count private gmN / formula constraints.
    relaxed.channels = vec![base.channels[target_ch].clone()];

    // Retain ONLY global constraints whose parameters are active in `target_ch`, scaled by 1 / k
    // (sigma -> sigma * sqrt(k)) where k is the number of channel relaxations referencing it.
    relaxed.constraints = base
        .constraints
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            if !used.contains(&c.index) {
                return None;
            }
            let k = constraint_shares.get(i).copied().unwrap_or(1).max(1) as f64;
            let scale = k.sqrt();
            let mut scaled = *c;
            scaled.sigma_down *= scale;
            scaled.sigma_up *= scale;
            Some(scaled)
        })
        .collect();

    relaxed.formula_constraints = base
        .formula_constraints
        .iter()
        .enumerate()
        .filter_map(|(i, fc)| {
            if !fc.args.iter().all(|a| used.contains(a)) {
                return None;
            }
            let k = formula_shares.get(i).copied().unwrap_or(1).max(1) as f64;
            let mut scaled = fc.clone();
            scaled.sigma *= k.sqrt();
            Some(scaled)
        })
        .collect();

    let mut dropped_cc_lb = 0.0_f64;
    relaxed.count_constraints = base
        .count_constraints
        .iter()
        .enumerate()
        .filter_map(|(i, cc)| {
            let mut refs = Vec::new();
            cc.collect_params(&mut refs);
            if refs.is_empty() {
                return None;
            }
            if refs.iter().all(|a| used.contains(a)) {
                let k = count_shares.get(i).copied().unwrap_or(1).max(1) as f64;
                let mut scaled = cc.clone();
                scaled.weight /= k;
                Some(scaled)
            } else {
                // If this channel owns a 1/k share of `cc` (referenced by another candidate in
                // this channel), dropping it without its infimum breaks the lower bound when the
                // normalized Gamma density exceeds 1 (NLL < 0, `REV-24`). Add (weight / k) * inf.
                let shares = count_shares.get(i).copied().unwrap_or(0);
                if shares > 0
                    && refs.iter().all(|a| target_ch_union.contains(a))
                    && cc.weight != 0.0
                {
                    let inf_val = count_constraint_analytic_infimum(cc, base, fixed);
                    dropped_cc_lb += (cc.weight / (shares as f64)) * inf_val;
                }
                None
            }
        })
        .collect();
    // Correlated multivariate Gaussian terms are non-negative (P > 0), so dropping them from
    // per-channel relaxations preserves a valid lower bound without cross-channel double-counting.
    relaxed.multivar_constraints.clear();

    let unused_fixed: Vec<(String, f64)> = (0..relaxed.names.len())
        .filter(|p| !used.contains(p))
        .map(|p| (relaxed.names[p].clone(), relaxed.initial[p]))
        .collect();
    (relaxed, unused_fixed, dropped_cc_lb)
}

/// Count how many active channel relaxations may reference each global constraint (across any
/// active discrete candidate), return the per-channel parameter unions, and collect the set of
/// parameters shared across `>= 2` channels.
///
/// Raw share counts may be `0` when a global constraint belongs exclusively to a masked channel
/// (handled separately by [`orphan_constraints_lb`] and orphan count-constraint relaxations).
#[allow(clippy::type_complexity)]
fn compute_constraint_shares(
    model: &DiscreteModel,
) -> (
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Vec<BTreeSet<usize>>,
    BTreeSet<usize>,
) {
    let n_ch = model.base.channels.len();
    let mut per_ch_union: Vec<BTreeSet<usize>> = (0..n_ch)
        .map(|ci| channel_relaxation_params(&model.base, ci))
        .collect();
    for slot in &model.slots {
        if let Some(set) = per_ch_union.get_mut(slot.channel_idx) {
            if !model.base.channels[slot.channel_idx].is_masked() {
                for &ci in &slot.active_indices() {
                    if let Some(cand) = slot.candidates.get(ci) {
                        for p in cand.referenced_params() {
                            set.insert(p);
                        }
                    }
                }
            }
        }
    }

    let c_shares: Vec<usize> = model
        .base
        .constraints
        .iter()
        .map(|c| per_ch_union.iter().filter(|s| s.contains(&c.index)).count())
        .collect();
    let fc_shares: Vec<usize> = model
        .base
        .formula_constraints
        .iter()
        .map(|fc| {
            per_ch_union
                .iter()
                .filter(|s| fc.args.iter().all(|a| s.contains(a)))
                .count()
        })
        .collect();
    let cc_shares: Vec<usize> = model
        .base
        .count_constraints
        .iter()
        .map(|cc| {
            let mut refs = Vec::new();
            cc.collect_params(&mut refs);
            if refs.is_empty() {
                0
            } else {
                per_ch_union
                    .iter()
                    .filter(|s| refs.iter().all(|a| s.contains(a)))
                    .count()
            }
        })
        .collect();

    let mut shared_params = BTreeSet::new();
    for p in 0..model.base.names.len() {
        let count = per_ch_union.iter().filter(|s| s.contains(&p)).count();
        if count >= 2 {
            shared_params.insert(p);
        }
    }

    (c_shares, fc_shares, cc_shares, per_ch_union, shared_params)
}

/// Exact analytic lower bound contributed by any global Gaussian constraints in `base.constraints`
/// not referenced by any active channel relaxation (`raw_c_shares[i] == 0`), e.g. a pulled `lnN`
/// promoted from a masked counting channel (`EXT-01`).
fn orphan_constraints_lb(
    base: &ParametricModel,
    raw_c_shares: &[usize],
    fixed: &[(String, f64)],
) -> f64 {
    let mut total = 0.0_f64;
    for (i, c) in base.constraints.iter().enumerate() {
        if raw_c_shares.get(i).copied().unwrap_or(0) != 0 {
            continue;
        }
        let gobs = base.gobs[c.index];
        let name = &base.names[c.index];
        let v_star = if let Some((_, fv)) = fixed.iter().rfind(|(n, _)| n == name) {
            *fv
        } else if base.constant.contains(&c.index) {
            base.initial[c.index]
        } else {
            let (lo, hi) = base.bounds[c.index];
            gobs.clamp(lo, hi)
        };
        let (cnll, _) = c.nll_and_grad(v_star, gobs);
        if cnll.is_finite() {
            total += cnll;
        }
    }
    total
}

/// Multi-start optimization for a single-channel relaxation sub-problem (`EXT-02`, `EXT-33`):
/// 1. Nominal start (`relaxed.initial`);
/// 2. Caller `start_hint` and incumbent full-model optimum `incumbent_hint` when provided;
/// 3. Coarse 1D screening over floating shared non-POI parameters — including **constrained**
///    shared parameters screened over `[lo, hi] ∩ [mean - 5*sigma, mean + 5*sigma]` (e.g.,
///    floating constrained/unconstrained signal mass `MH` with multiple narrow bumps) to localize
///    deep global basins cheaply;
/// 4. Three deterministic stratified diverse starts spanning all free parameters of `relaxed`.
///
/// Soundness guard: if a non-converged start reaches a strictly deeper feasible point than the
/// best converged minimum, polishes once from it and (if still non-converged) marks the sub-fit
/// unconverged so a provably shallower local minimum is never mistaken for a valid lower bound.
fn fit_relaxation_multistart(
    relaxed: &ParametricModel,
    merged: &[(String, f64)],
    start_hint: Option<&[f64]>,
    incumbent_hint: Option<&[f64]>,
    shared_params: &BTreeSet<usize>,
    fit_opts: &ParametricFitOptions,
    seed: u64,
) -> Result<FitResult, String> {
    let mut best = fit_parametric_with(relaxed, merged, None, fit_opts, &crate::quiet)?;

    // Determine free parameter indices (excluding model.constant and merged fixed params).
    let free_indices: Vec<usize> = (0..relaxed.names.len())
        .filter(|&p| {
            !relaxed.constant.contains(&p) && !merged.iter().any(|(n, _)| n == &relaxed.names[p])
        })
        .collect();
    if free_indices.is_empty() {
        return Ok(best);
    }

    let accept_candidate = |best: &mut FitResult, cand: FitResult| {
        if !cand.nll.is_finite() {
            return;
        }
        if !best.nll.is_finite() {
            *best = cand;
            return;
        }
        if cand.converged {
            // Never replace a strictly deeper non-converged feasible point by a shallower
            // converged local minimum (which would turn an invalid bound back into converged).
            if cand.nll < best.nll || (!best.converged && cand.nll <= best.nll + 1e-6) {
                *best = cand;
            }
        } else if cand.nll < best.nll - 1e-6 {
            // Discovered a feasible point strictly deeper than `best`: polish once from it; if
            // still non-converged, adopt it so `best.converged == false` prevents an unsound bound.
            if let Ok(pol) =
                fit_parametric_with(relaxed, merged, Some(&cand.point), fit_opts, &crate::quiet)
            {
                if pol.nll.is_finite()
                    && pol.nll <= cand.nll + 1e-6
                    && (pol.converged || pol.nll < cand.nll)
                {
                    *best = pol;
                    return;
                }
            }
            *best = cand;
        }
    };

    let try_start = |best: &mut FitResult, pt: &[f64]| {
        if let Ok(cand) = fit_parametric_with(relaxed, merged, Some(pt), fit_opts, &crate::quiet) {
            accept_candidate(best, cand);
        }
    };

    // 1. Warm starts from caller hint and current full-model incumbent.
    if let Some(hint) = start_hint {
        try_start(&mut best, hint);
    }
    if let Some(inc) = incumbent_hint {
        let same_as_hint = start_hint.is_some_and(|h| {
            h.len() == inc.len() && h.iter().zip(inc).all(|(a, b)| (a - b).abs() <= 1e-12)
        });
        if !same_as_hint {
            try_start(&mut best, inc);
        }
    }

    // 2. Coarse 1D screening over floating shared non-POI parameters (both unconstrained bounded
    //    AND Gaussian-constrained over `[lo, hi] ∩ [mean - 5*sigma, mean + 5*sigma]`, `EXT-33`).
    let scan_params: Vec<(usize, f64, f64)> = free_indices
        .iter()
        .copied()
        .filter_map(|p| {
            if !shared_params.contains(&p) || relaxed.pois.contains(&p) {
                return None;
            }
            let (b_lo, b_hi) = relaxed.bounds[p];
            let (lo, hi) = if let Some(c) = relaxed.constraints.iter().find(|c| c.index == p) {
                let mean = relaxed.gobs[p];
                if !mean.is_finite() {
                    return None;
                }
                let s_dn = c.sigma_down.abs();
                let s_up = c.sigma_up.abs();
                let slo = if s_dn.is_finite() && s_dn > 0.0 {
                    b_lo.max(mean - 5.0 * s_dn)
                } else {
                    b_lo
                };
                let shi = if s_up.is_finite() && s_up > 0.0 {
                    b_hi.min(mean + 5.0 * s_up)
                } else {
                    b_hi
                };
                (slo, shi)
            } else {
                (b_lo, b_hi)
            };
            (lo.is_finite() && hi.is_finite() && hi > lo).then_some((p, lo, hi))
        })
        .take(8)
        .collect();

    if !scan_params.is_empty() {
        let mut base_pt = if best.point.len() == relaxed.names.len() {
            best.point.clone()
        } else {
            relaxed.initial.clone()
        };
        for (name, val) in merged {
            if let Some(idx) = relaxed.index(name) {
                base_pt[idx] = *val;
            }
        }
        let free_poi = free_indices
            .iter()
            .copied()
            .find(|p| relaxed.pois.contains(p));

        let mut templates: Vec<Vec<f64>> = vec![base_pt.clone()];
        if let Some(r_idx) = free_poi {
            let (r_lo, r_hi) = relaxed.bounds[r_idx];
            let pos_r = if relaxed.initial[r_idx] > 0.0 {
                relaxed.initial[r_idx]
            } else {
                1.0
            }
            .clamp(r_lo, r_hi);
            if (pos_r - base_pt[r_idx]).abs() > 1e-3 {
                let mut tp = base_pt.clone();
                tp[r_idx] = pos_r;
                templates.push(tp);
            }
            if r_lo < 0.0 {
                let neg_r = (-1.0_f64).clamp(r_lo, r_hi);
                if templates.iter().all(|t| (t[r_idx] - neg_r).abs() > 1e-3) {
                    let mut tn = base_pt.clone();
                    tn[r_idx] = neg_r;
                    templates.push(tn);
                }
            }
        }

        const N_GRID: usize = 33;
        for (p, lo, hi) in scan_params {
            let mut grid_vals = vec![f64::INFINITY; N_GRID];
            let mut grid_pts: Vec<Option<Vec<f64>>> = vec![None; N_GRID];
            for j in 0..N_GRID {
                let x = lo + ((j as f64) + 0.5) / (N_GRID as f64) * (hi - lo);
                let mut best_v = f64::INFINITY;
                let mut best_vec: Option<Vec<f64>> = None;
                for tpl in &templates {
                    let mut probe = tpl.clone();
                    probe[p] = x;
                    let v = relaxed.nll(&probe);
                    if v.is_finite() && v < best_v {
                        best_v = v;
                        best_vec = Some(probe);
                    }
                }
                grid_vals[j] = best_v;
                grid_pts[j] = best_vec;
            }
            // Rank local 1D minima ahead of non-minima so multiple distinct narrow bumps are all
            // explored before adjacent slope points of the deepest basin.
            let mut ranked: Vec<(bool, f64, usize)> = (0..N_GRID)
                .filter(|&j| grid_pts[j].is_some() && grid_vals[j].is_finite())
                .map(|j| {
                    let v = grid_vals[j];
                    let left_ok = j == 0 || v <= grid_vals[j - 1];
                    let right_ok = j + 1 == N_GRID || v <= grid_vals[j + 1];
                    (left_ok && right_ok, v, j)
                })
                .collect();
            ranked.sort_by(|a, b| {
                b.0.cmp(&a.0)
                    .then_with(|| a.1.total_cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });

            let mut chosen_j: Vec<usize> = Vec::new();
            for (_, _, j) in ranked {
                if chosen_j.iter().any(|&cj| cj.abs_diff(j) < 2) {
                    continue;
                }
                if let Some(ref pt) = grid_pts[j] {
                    chosen_j.push(j);
                    try_start(&mut best, pt);
                    if chosen_j.len() >= 4 {
                        break;
                    }
                }
            }
        }
    }

    // 3. Three deterministic stratified diverse starts spanning all free parameters of `relaxed`.
    let mut rng = Rng::new(splitmix64(seed ^ 0xB2B2_57A2_7001));
    let poi_offsets = [-2.0_f64, 0.0, 2.5];
    let n_diverse = poi_offsets.len();
    for (s, &poi_offset) in poi_offsets.iter().enumerate() {
        let mut pt = relaxed.initial.clone();
        for (name, val) in merged {
            if let Some(idx) = relaxed.index(name) {
                pt[idx] = *val;
            }
        }
        for &p in &free_indices {
            let v0 = relaxed.initial[p];
            let (lo, hi) = relaxed.bounds[p];
            let sampled = if let Some(c) = relaxed.constraints.iter().find(|c| c.index == p) {
                let sigma = 0.5 * (c.sigma_down + c.sigma_up);
                (relaxed.gobs[p] + rng.normal(0.0, sigma)).clamp(lo, hi)
            } else if lo.is_finite() && hi.is_finite() && hi > lo {
                if lo > 0.0 && v0 > lo && hi / v0 >= 5.0 && v0 / lo >= 5.0 {
                    // Wide positive yield/scale parameter: multiplicative stratum in ~[0.5, 2.0].
                    let u = (s as f64 + rng.uniform()) / (n_diverse as f64);
                    let fac = ((u - 0.5) * 1.4).exp();
                    (v0 * fac).clamp(lo, hi)
                } else if relaxed.pois.contains(&p) && (hi - lo) > 20.0 {
                    // Wide-bounded POI: probe negative, near-zero, and positive signal regimes.
                    (v0 + poi_offset + rng.normal(0.0, 0.75)).clamp(lo, hi)
                } else {
                    // Bounded shape / location parameter: stratified across interior of (lo, hi).
                    let inset = 0.02 * (hi - lo);
                    let (alo, ahi) = (lo + inset, hi - inset);
                    let u = (s as f64 + rng.uniform()) / (n_diverse as f64);
                    (alo + u * (ahi - alo)).clamp(lo, hi)
                }
            } else {
                let scale = v0.abs().max(1.0);
                (v0 + rng.normal(0.0, 0.5 * scale)).clamp(lo, hi)
            };
            pt[p] = sampled;
        }
        try_start(&mut best, &pt);
    }

    Ok(best)
}

/// Options controlling discrete-profiled optimization and optional Branch-and-Bound pruned-leaf
/// certification (`PAR-10`).
#[derive(Debug, Clone)]
pub struct DiscreteFitOptions {
    /// Continuous optimizer options forwarded to each candidate fit.
    pub fit_opts: ParametricFitOptions,
    /// Discrete envelope solver strategy (`Auto`, `Exhaustive`, `CoordDescent`, `BranchAndBound`).
    pub strategy: EnvelopeStrategy,
    /// When `true` and using `BranchAndBound`, explicitly evaluate pruned leaves post-hoc to
    /// certify `false_prune_count == 0` and measure `worst_bound_slack` (`PAR-10`).
    pub audit_pruned_leaves: bool,
    /// Optional cap on how many pruned leaves to evaluate during auditing (`None` = audit ALL
    /// pruned leaves exhaustively; `Some(k)` = deterministically sample up to `k` pruned leaves).
    pub max_audit_leaves: Option<usize>,
    /// Deterministic RNG seed used when `max_audit_leaves` sub-samples pruned leaves.
    pub audit_seed: u64,
}

impl Default for DiscreteFitOptions {
    fn default() -> Self {
        Self {
            fit_opts: ParametricFitOptions::default(),
            strategy: EnvelopeStrategy::Auto,
            audit_pruned_leaves: false,
            max_audit_leaves: None,
            audit_seed: 0xB4BA_0D17,
        }
    }
}

impl DiscreteFitOptions {
    /// Select the envelope strategy.
    pub fn with_strategy(mut self, strategy: EnvelopeStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// Enable or disable post-hoc Branch-and-Bound pruned-leaf auditing (`PAR-10`).
    pub fn with_audit_pruned_leaves(mut self, audit: bool) -> Self {
        self.audit_pruned_leaves = audit;
        self
    }

    /// Cap the number of pruned leaves audited (`None` = exhaustive audit of every pruned leaf).
    pub fn with_max_audit_leaves(mut self, max_leaves: Option<usize>) -> Self {
        self.max_audit_leaves = max_leaves;
        self
    }

    /// Set the continuous optimizer options.
    pub fn with_fit_opts(mut self, fit_opts: ParametricFitOptions) -> Self {
        self.fit_opts = fit_opts;
        self
    }
}

/// Numerical audit certificate for a Branch-and-Bound discrete profiling fit (`PAR-10`).
#[derive(Debug, Clone, PartialEq)]
pub struct BnbAuditReport {
    /// Total active candidate combinations $\prod_s K_s$ in the discrete space.
    pub total_leaves: usize,
    /// Exact number of full-model leaves evaluated by Branch-and-Bound.
    pub evaluated_leaves: usize,
    /// Exact number of leaves pruned by Branch-and-Bound (`total_leaves - evaluated_leaves` when
    /// BnB completed without fallback, `0` when Exhaustive ran).
    pub pruned_leaves: usize,
    /// `true` if Branch-and-Bound fell back to `Exhaustive` (e.g., `< 2` slots or detected
    /// relaxation bound violation on an evaluated leaf).
    pub fell_back_to_exhaustive: bool,
    /// Minimum pruning gap $\min_{\text{pruned } c}(\mathrm{LB}(c) - \mathrm{NLL}_{\text{best}})$
    /// across all pruned subtrees (`f64::INFINITY` if `pruned_leaves == 0`).
    pub min_prune_gap: f64,
    /// Number of pruned leaves explicitly evaluated during post-hoc auditing (`0` if auditing was
    /// not enabled or `pruned_leaves == 0`).
    pub audited_pruned_leaves: usize,
    /// Number of audited pruned leaves whose true full-model `penalized_nll` strictly beat the
    /// Branch-and-Bound winning combination (`0` for a sound run).
    pub false_prune_count: usize,
    /// Number of audited pruned leaves where the relaxation lower bound exceeded the achieved
    /// penalized NLL by more than `bnb_prune_margin`.
    pub bound_violation_count: usize,
    /// Minimum slack $\min_{c \in \text{audited}}(\mathrm{NLL}_{\text{achieved}}(c) - \mathrm{LB}(c))$
    /// across audited pruned leaves (`>= 0` proves the lower bound was strictly valid on every
    /// audited leaf; `f64::NAN` if `audited_pruned_leaves == 0`).
    pub worst_bound_slack: f64,
    /// Minimum winner margin
    /// $\min_{c \in \text{audited}}(\mathrm{NLL}_{\text{achieved}}(c) - \mathrm{NLL}_{\text{winner}})$
    /// across audited pruned leaves (`> 0` confirms every audited pruned leaf was strictly worse
    /// than the BnB winner; `f64::NAN` if `audited_pruned_leaves == 0`).
    pub worst_winner_gap: f64,
    /// `true` iff EVERY pruned leaf was audited (`audited_pruned_leaves == pruned_leaves`) AND
    /// zero false prunes and zero bound violations occurred (`false_prune_count == 0 &&
    /// bound_violation_count == 0`, `REV-24`). Partial sampled audits never set `certified = true`.
    pub certified: bool,
}

impl BnbAuditReport {
    /// Serialize this Branch-and-Bound audit certificate to RFC 8259 compliant JSON [`Value`].
    pub fn to_json(&self) -> Value {
        let opt_num = |v: f64| -> Value {
            if v.is_finite() {
                json!(v)
            } else {
                Value::Null
            }
        };
        json!({
            "total_leaves": self.total_leaves,
            "evaluated_leaves": self.evaluated_leaves,
            "pruned_leaves": self.pruned_leaves,
            "fell_back_to_exhaustive": self.fell_back_to_exhaustive,
            "min_prune_gap": opt_num(self.min_prune_gap),
            "audited_pruned_leaves": self.audited_pruned_leaves,
            "false_prune_count": self.false_prune_count,
            "bound_violation_count": self.bound_violation_count,
            "worst_bound_slack": opt_num(self.worst_bound_slack),
            "worst_winner_gap": opt_num(self.worst_winner_gap),
            "certified": self.certified,
        })
    }
}

/// Combined output of [`fit_discrete_bnb_audited`]: standard [`DiscreteFitResult`] paired with its
/// concrete numerical [`BnbAuditReport`] certificate (`PAR-10`).
#[derive(Debug, Clone)]
pub struct AuditedBnbFitResult {
    /// Discrete-profiled fit result.
    pub fit: DiscreteFitResult,
    /// Exact leaf-count, pruning-gap, and pruned-leaf verification certificate.
    pub audit: BnbAuditReport,
}

/// Fit a [`DiscreteModel`] with [`DiscreteFitOptions`], returning both the [`DiscreteFitResult`]
/// and (when `EnvelopeStrategy::BranchAndBound` is active) a concrete [`BnbAuditReport`] (`PAR-10`).
pub fn fit_discrete_bnb_audited(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    start_hint: Option<&[f64]>,
    opts: &DiscreteFitOptions,
    log: &dyn Fn(&str),
) -> Result<AuditedBnbFitResult, String> {
    model.validate()?;
    for (name, val) in fixed {
        if model.base.index(name).is_none() {
            return Err(format!(
                "fit_discrete_bnb_audited: unknown fixed parameter '{name}'"
            ));
        }
        if !val.is_finite() {
            return Err(format!(
                "fit_discrete_bnb_audited: fixed parameter '{name}' has non-finite value {val}"
            ));
        }
    }

    let total_leaves = if model.slots.is_empty() {
        1
    } else {
        model.total_combinations()
    };

    if model.slots.is_empty() {
        let fit = fit_discrete_with(
            model,
            fixed,
            start_hint,
            &opts.fit_opts,
            EnvelopeStrategy::Exhaustive,
            log,
        )?;
        let audit = BnbAuditReport {
            total_leaves: 1,
            evaluated_leaves: 1,
            pruned_leaves: 0,
            fell_back_to_exhaustive: true,
            min_prune_gap: f64::INFINITY,
            audited_pruned_leaves: 0,
            false_prune_count: 0,
            bound_violation_count: 0,
            worst_bound_slack: f64::NAN,
            worst_winner_gap: f64::NAN,
            certified: true,
        };
        return Ok(AuditedBnbFitResult { fit, audit });
    }

    let search_opts = ParametricFitOptions {
        compute_covariance: false,
        ..opts.fit_opts
    };

    let bnb_out = solve_branch_and_bound_with_audit(
        model,
        fixed,
        start_hint,
        &search_opts,
        opts.audit_pruned_leaves,
        opts.max_audit_leaves,
        opts.audit_seed,
    )?;

    let mut warnings = bnb_out.warnings;
    let resolved_strategy = if bnb_out.fell_back_to_exhaustive {
        EnvelopeStrategy::Exhaustive
    } else {
        EnvelopeStrategy::BranchAndBound
    };
    let mut evals = bnb_out.evals;
    let audit = bnb_out.audit;

    if evals.is_empty() {
        return Err("fit_discrete_bnb_audited: no discrete combinations evaluated".into());
    }
    let mut best_pos = 0usize;
    for i in 1..evals.len() {
        if is_better_combo(
            evals[i].penalized_nll,
            &evals[i].combo,
            evals[best_pos].penalized_nll,
            &evals[best_pos].combo,
        ) {
            best_pos = i;
        }
    }

    let candidates_evaluated = evals.len();
    let mut per_combo_nll: Vec<(Vec<usize>, f64, f64, bool)> = evals
        .iter()
        .map(|e| (e.combo.clone(), e.penalized_nll, e.raw_nll, e.fit.converged))
        .collect();
    per_combo_nll.sort_by(|a, b| a.0.cmp(&b.0));

    let best_combo = evals[best_pos].combo.clone();
    let best_labels = model.combo_names(&best_combo);

    let (best_fit, raw_nll, penalty, penalized_nll) = if opts.fit_opts.compute_covariance {
        let polished = evaluate_combo(
            model,
            &best_combo,
            fixed,
            Some(&evals[best_pos].fit.point),
            &opts.fit_opts,
        )?;
        if let Some(rec) = per_combo_nll
            .iter_mut()
            .find(|(c, _, _, _)| *c == best_combo)
        {
            rec.1 = polished.penalized_nll;
            rec.2 = polished.raw_nll;
            rec.3 = polished.fit.converged;
        }
        let out = (
            polished.fit.clone(),
            polished.raw_nll,
            polished.penalty,
            polished.penalized_nll,
        );
        evals[best_pos] = polished;
        out
    } else {
        let best_eval = &evals[best_pos];
        (
            best_eval.fit.clone(),
            best_eval.raw_nll,
            best_eval.penalty,
            best_eval.penalized_nll,
        )
    };

    let bma_is_exact = resolved_strategy == EnvelopeStrategy::Exhaustive;
    if !bma_is_exact {
        warnings.push(format!(
            "BMA weights and free energy were computed over the {candidates_evaluated}/{total_leaves} combinations evaluated by {resolved_strategy:?} and are not exact over the full discrete space; use EnvelopeStrategy::Exhaustive or model_average_discrete for exact BMA"
        ));
    }
    if audit.false_prune_count > 0 && !warnings.iter().any(|w| w.contains("false prune")) {
        warnings.push(format!(
            "BranchAndBound pruned-leaf audit detected {} false prune(s) out of {} audited pruned leaves (worst_winner_gap = {:.6})",
            audit.false_prune_count, audit.audited_pruned_leaves, audit.worst_winner_gap
        ));
    }
    if audit.bound_violation_count > 0
        && !warnings.iter().any(|w| w.contains("lower-bound violation"))
    {
        warnings.push(format!(
            "BranchAndBound pruned-leaf audit detected {} relaxation lower-bound violation(s) (worst_bound_slack = {:.6})",
            audit.bound_violation_count, audit.worst_bound_slack
        ));
    }

    let bma_weights = compute_penalized_model_weights(&per_combo_nll);
    log(&format!(
        "discrete fit ({resolved_strategy:?}, audited={}): winner [{}] pen_nll={penalized_nll:.6}, evaluated {}/{}, pruned={}, false_prunes={}",
        audit.audited_pruned_leaves,
        best_labels.join(" / "),
        audit.evaluated_leaves,
        audit.total_leaves,
        audit.pruned_leaves,
        audit.false_prune_count
    ));

    Ok(AuditedBnbFitResult {
        fit: DiscreteFitResult {
            best_combo,
            best_labels,
            best_fit,
            penalized_nll,
            raw_nll,
            penalty,
            candidates_evaluated,
            per_combo_nll,
            bma_weights,
            averaging_method: infer_fit_averaging_method(model),
            resolved_strategy,
            is_heuristic: resolved_strategy.is_heuristic(),
            bma_is_exact,
            warnings,
        },
        audit,
    })
}

/// Output of [`solve_branch_and_bound`], tracking any safety fallback to `Exhaustive` and an
/// exact [`BnbAuditReport`].
struct BnbOutcome {
    evals: Vec<ComboEval>,
    fell_back_to_exhaustive: bool,
    warnings: Vec<String>,
    audit: BnbAuditReport,
}

fn solve_branch_and_bound(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    start_hint: Option<&[f64]>,
    fit_opts: &ParametricFitOptions,
) -> Result<BnbOutcome, String> {
    solve_branch_and_bound_with_audit(model, fixed, start_hint, fit_opts, false, None, 0xB4BA_0D17)
}

/// Merge BnB-evaluated leaves with audited pruned leaves and exhaustively evaluate any remaining
/// unvisited combinations when the audit detects a false prune or lower-bound violation (`REV-24`).
fn merge_audited_and_complete_exhaustive(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    start_hint: Option<&[f64]>,
    fit_opts: &ParametricFitOptions,
    bnb_evals: Vec<ComboEval>,
    audited_evals: Vec<ComboEval>,
) -> Result<Vec<ComboEval>, String> {
    let total_combos = model.total_combinations();
    let mut merged_map: HashMap<Vec<usize>, ComboEval> = HashMap::with_capacity(total_combos);
    for ev in bnb_evals.into_iter().chain(audited_evals) {
        let replace = match merged_map.get(&ev.combo) {
            None => true,
            Some(prev) => {
                is_better_combo(ev.penalized_nll, &ev.combo, prev.penalized_nll, &prev.combo)
            }
        };
        if replace {
            merged_map.insert(ev.combo.clone(), ev);
        }
    }
    let remaining: Vec<Vec<usize>> = model
        .enumerate_combinations()
        .into_iter()
        .filter(|c| !merged_map.contains_key(c))
        .collect();
    if !remaining.is_empty() {
        let extra: Vec<ComboEval> = remaining
            .par_iter()
            .map(|leaf| evaluate_combo(model, leaf, fixed, start_hint, fit_opts))
            .collect::<Result<Vec<_>, _>>()?;
        for ev in extra {
            merged_map.insert(ev.combo.clone(), ev);
        }
    }
    let mut full_evals: Vec<ComboEval> = merged_map.into_values().collect();
    full_evals.sort_by(|a, b| a.combo.cmp(&b.combo));
    Ok(full_evals)
}

/// Solver 3 (*Beyond Combine*): Depth-first branch-and-bound pruning using per-channel uncoupled
/// lower bounds, with exact pruned-leaf accounting and optional post-hoc pruned-leaf certification
/// (`PAR-10`).
fn solve_branch_and_bound_with_audit(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    start_hint: Option<&[f64]>,
    fit_opts: &ParametricFitOptions,
    audit_pruned_leaves: bool,
    max_audit_leaves: Option<usize>,
    audit_seed: u64,
) -> Result<BnbOutcome, String> {
    let total_combos = model.total_combinations();
    let exhaustive_audit = |n_eval: usize| BnbAuditReport {
        total_leaves: total_combos,
        evaluated_leaves: n_eval,
        pruned_leaves: 0,
        fell_back_to_exhaustive: true,
        min_prune_gap: f64::INFINITY,
        audited_pruned_leaves: 0,
        false_prune_count: 0,
        bound_violation_count: 0,
        worst_bound_slack: f64::NAN,
        worst_winner_gap: f64::NAN,
        certified: true,
    };
    if model.slots.len() <= 1 || total_combos <= 1 {
        let evals = solve_exhaustive(model, fixed, start_hint, fit_opts)?;
        let n_ev = evals.len();
        return Ok(BnbOutcome {
            evals,
            fell_back_to_exhaustive: true,
            warnings: vec![format!(
                "BranchAndBound requires >= 2 discrete slots and > 1 active combinations (found {} slot(s), {total_combos} active combination(s)); falling back to Exhaustive evaluation",
                model.slots.len()
            )],
            audit: exhaustive_audit(n_ev),
        });
    }

    let (constraint_shares, formula_shares, count_shares, per_ch_union, shared_params) =
        compute_constraint_shares(model);

    // Group slots by their target channel_idx.
    let mut channel_slots: HashMap<usize, Vec<usize>> = HashMap::new();
    for (s_idx, slot) in model.slots.iter().enumerate() {
        channel_slots
            .entry(slot.channel_idx)
            .or_default()
            .push(s_idx);
    }

    // Evaluate the default combination upfront to obtain a real full-model incumbent (seeding
    // both the multi-start sub-fits and the DFS upper bound without wasted re-evaluation).
    let default_combo = model.default_combo();
    let default_eval = evaluate_combo(model, &default_combo, fixed, start_hint, fit_opts)?;
    let incumbent_hint: Option<&[f64]> =
        if default_eval.fit.converged && default_eval.penalized_nll.is_finite() {
            Some(default_eval.fit.point.as_slice())
        } else {
            None
        };

    // Single-channel relaxations never need covariance even when full-model leaves do.
    let relax_opts = ParametricFitOptions {
        compute_covariance: false,
        ..*fit_opts
    };

    // 1. Lower bound for every non-discrete channel that contributes to the full NLL:
    //    - every unmasked non-discrete channel (counted once),
    //    - every base-masked `BinnedTemplate` channel with active private constraints (counted once),
    //    - plus analytic exact minima of any unreferenced global Gaussian constraints.
    let mut fixed_channels_lb = 0.0_f64;
    let mut n_subproblems = 0usize;
    for (ch_idx, ch) in model.base.channels.iter().enumerate() {
        if channel_slots.contains_key(&ch_idx) {
            continue;
        }
        if ch.is_masked() && !masked_template_has_private_terms(ch) {
            continue;
        }
        let (relaxed, unused_fixed, dropped_cc_lb) = build_single_channel_relaxation(
            &model.base,
            ch_idx,
            &per_ch_union[ch_idx],
            &constraint_shares,
            &formula_shares,
            &count_shares,
            fixed,
        );
        let merged = merge_fixed(fixed, &unused_fixed);
        let seed = splitmix64(0xF1ED_0001 ^ (ch_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let res = fit_relaxation_multistart(
            &relaxed,
            &merged,
            start_hint,
            incumbent_hint,
            &shared_params,
            &relax_opts,
            seed,
        )?;
        if !res.converged || !res.nll.is_finite() || !dropped_cc_lb.is_finite() {
            let warn = format!(
                "BranchAndBound non-discrete channel {} ('{}') relaxation failed to converge; falling back to Exhaustive",
                ch_idx,
                ch.name()
            );
            let evals = solve_exhaustive(model, fixed, start_hint, fit_opts)?;
            let n_ev = evals.len();
            return Ok(BnbOutcome {
                evals,
                fell_back_to_exhaustive: true,
                warnings: vec![warn],
                audit: exhaustive_audit(n_ev),
            });
        }
        fixed_channels_lb += res.nll + dropped_cc_lb;
        n_subproblems += 1;
    }
    fixed_channels_lb += orphan_constraints_lb(&model.base, &constraint_shares, fixed);
    for (cc_idx, cc) in model.base.count_constraints.iter().enumerate() {
        if count_shares.get(cc_idx).copied().unwrap_or(0) != 0 {
            continue;
        }
        let mut refs = Vec::new();
        cc.collect_params(&mut refs);
        let used: BTreeSet<usize> = refs.into_iter().collect();
        let mut solo = model.base.clone();
        solo.channels.clear();
        solo.constraints.clear();
        solo.formula_constraints.clear();
        solo.multivar_constraints.clear();
        solo.count_constraints = vec![cc.clone()];
        let unused_fixed: Vec<(String, f64)> = (0..solo.names.len())
            .filter(|p| !used.contains(p))
            .map(|p| (solo.names[p].clone(), solo.initial[p]))
            .collect();
        let merged = merge_fixed(fixed, &unused_fixed);
        let seed = splitmix64(0xCC01_0001 ^ (cc_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let res = fit_relaxation_multistart(
            &solo,
            &merged,
            start_hint,
            incumbent_hint,
            &shared_params,
            &relax_opts,
            seed,
        )?;
        if res.converged && res.nll.is_finite() {
            fixed_channels_lb += res.nll;
            n_subproblems += 1;
        } else {
            let warn = format!(
                "BranchAndBound orphan count constraint {} ('{}') relaxation failed to converge; falling back to Exhaustive",
                cc_idx, cc.name
            );
            let evals = solve_exhaustive(model, fixed, start_hint, fit_opts)?;
            let n_ev = evals.len();
            return Ok(BnbOutcome {
                evals,
                fell_back_to_exhaustive: true,
                warnings: vec![warn],
                audit: exhaustive_audit(n_ev),
            });
        }
    }

    // 2. Per-channel uncoupled lower bounds for every discrete channel group.
    struct GroupBounds {
        slot_indices: Vec<usize>,
        /// `(local_choices_for_slots, lower_bound)` sorted ascending by `lower_bound`.
        options: Vec<(Vec<usize>, f64)>,
        min_lb: f64,
        spread: f64,
    }

    let mask = model.constant_mask();
    let mut groups: Vec<GroupBounds> = Vec::with_capacity(channel_slots.len());

    let mut sorted_channels: Vec<usize> = channel_slots.keys().copied().collect();
    sorted_channels.sort_unstable();

    for ch_idx in sorted_channels {
        let Some(slot_indices) = channel_slots.get(&ch_idx) else {
            continue;
        };
        let is_masked = model
            .base
            .channels
            .get(ch_idx)
            .is_none_or(ParametricChannel::is_masked);

        // Enumerate local Cartesian product for slots sharing this channel (normally 1 slot!).
        let mut local_combos: Vec<Vec<usize>> = vec![Vec::with_capacity(slot_indices.len())];
        for &s_idx in slot_indices {
            let active = model.slots[s_idx].active_indices();
            let mut next = Vec::with_capacity(local_combos.len().saturating_mul(active.len()));
            for pref in &local_combos {
                for &c_idx in &active {
                    let mut row = Vec::with_capacity(pref.len() + 1);
                    row.extend_from_slice(pref);
                    row.push(c_idx);
                    next.push(row);
                }
            }
            local_combos = next;
        }
        if local_combos.len() > 64 {
            let warn = format!(
                "BranchAndBound channel {} has {} local slot combinations (> 64); falling back to Exhaustive",
                ch_idx,
                local_combos.len()
            );
            let evals = solve_exhaustive(model, fixed, start_hint, fit_opts)?;
            let n_ev = evals.len();
            return Ok(BnbOutcome {
                evals,
                fell_back_to_exhaustive: true,
                warnings: vec![warn],
                audit: exhaustive_audit(n_ev),
            });
        }
        if !is_masked {
            n_subproblems += 1;
        }

        let mut options: Vec<(Vec<usize>, f64)> = local_combos
            .into_par_iter()
            .enumerate()
            .map(|(opt_idx, local)| -> Result<(Vec<usize>, f64), String> {
                let mut pen = 0.0_f64;
                for (&s_idx, &c_idx) in slot_indices.iter().zip(&local) {
                    pen += model.slots[s_idx].penalty_for(c_idx, &mask);
                }
                if is_masked {
                    return Ok((local, pen));
                }
                // Swap the channel's candidate PDF(s) into a cloned base model and build its 1-channel relaxation.
                let mut swapped = model.base.clone();
                if let Some(
                    ParametricChannel::Unbinned { components, .. }
                    | ParametricChannel::BinnedParametric { components, .. },
                ) = swapped.channels.get_mut(ch_idx)
                {
                    for (&s_idx, &c_idx) in slot_indices.iter().zip(&local) {
                        let slot = &model.slots[s_idx];
                        let cand = &slot.candidates[c_idx];
                        components[slot.component_idx].pdf = cand.pdf.clone();
                        if let Some(yr) = &cand.yield_ref {
                            components[slot.component_idx].yield_ref = yr.clone();
                        }
                    }
                }
                let (relaxed, unused_fixed, dropped_cc_lb) = build_single_channel_relaxation(
                    &swapped,
                    ch_idx,
                    &per_ch_union[ch_idx],
                    &constraint_shares,
                    &formula_shares,
                    &count_shares,
                    fixed,
                );
                let merged = merge_fixed(fixed, &unused_fixed);

                let seed = splitmix64(
                    0xD15C_0001
                        ^ (ch_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ (opt_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9),
                );
                let res = fit_relaxation_multistart(
                    &relaxed,
                    &merged,
                    start_hint,
                    incumbent_hint,
                    &shared_params,
                    &relax_opts,
                    seed,
                )?;
                let lb = if res.converged && res.nll.is_finite() && dropped_cc_lb.is_finite() {
                    res.nll + pen + dropped_cc_lb
                } else {
                    f64::NEG_INFINITY
                };
                Ok((local, lb))
            })
            .collect::<Result<Vec<_>, _>>()?;

        options.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let min_lb = options.first().map_or(f64::NEG_INFINITY, |(_, v)| *v);
        let max_lb = options
            .iter()
            .map(|(_, v)| *v)
            .filter(|v| v.is_finite())
            .fold(min_lb, f64::max);
        let spread = if min_lb.is_finite() && max_lb.is_finite() {
            (max_lb - min_lb).max(0.0)
        } else {
            0.0
        };
        groups.push(GroupBounds {
            slot_indices: slot_indices.clone(),
            options,
            min_lb,
            spread,
        });
    }

    // Order channel groups by descending spread so the tightest bounds prune highest in the tree.
    groups.sort_by(|a, b| b.spread.total_cmp(&a.spread));

    // Immediate leaf-bound invariant check on the already-evaluated `default_combo` (`EXT-02`).
    let mut default_lb = fixed_channels_lb;
    for grp in &groups {
        let local: Vec<usize> = grp.slot_indices.iter().map(|&s| default_combo[s]).collect();
        if let Some((_, opt_lb)) = grp.options.iter().find(|(l, _)| *l == local) {
            default_lb += *opt_lb;
        } else {
            default_lb = f64::NEG_INFINITY;
        }
    }
    let default_margin = bnb_prune_margin(
        fit_opts.tolerance,
        n_subproblems,
        default_lb,
        default_eval.penalized_nll,
    );
    if default_eval.penalized_nll.is_finite()
        && default_lb.is_finite()
        && default_lb > default_eval.penalized_nll + default_margin
    {
        let warn = format!(
            "BranchAndBound detected lower-bound violation on default combo {:?} (lower_bound={:.6} > achieved={:.6} + margin={:.3e}); falling back to Exhaustive",
            default_combo, default_lb, default_eval.penalized_nll, default_margin
        );
        let evals = solve_exhaustive(model, fixed, start_hint, fit_opts)?;
        let n_ev = evals.len();
        return Ok(BnbOutcome {
            evals,
            fell_back_to_exhaustive: true,
            warnings: vec![warn],
            audit: exhaustive_audit(n_ev),
        });
    }

    // Precompute suffix sums of minimum achievable lower bounds and suffix leaf counts.
    let n_groups = groups.len();
    let mut suffix_min = vec![0.0_f64; n_groups + 1];
    let mut suffix_leaves = vec![1usize; n_groups + 1];
    for d in (0..n_groups).rev() {
        suffix_min[d] = suffix_min[d + 1] + groups[d].min_lb;
        suffix_leaves[d] = suffix_leaves[d + 1].saturating_mul(groups[d].options.len());
    }

    struct PrunedSubtree {
        depth: usize,
        prefix_combo: Vec<usize>,
        accum_lb: f64,
        prune_gap: f64,
    }

    // Depth-first branch-and-bound search with per-leaf bound verification and exact pruned-subtree recording.
    struct SearchState<'a> {
        model: &'a DiscreteModel,
        fixed: &'a [(String, f64)],
        start_hint: Option<&'a [f64]>,
        fit_opts: &'a ParametricFitOptions,
        groups: &'a [GroupBounds],
        suffix_min: &'a [f64],
        fixed_channels_lb: f64,
        n_subproblems: usize,
        default_combo: &'a [usize],
        best_pen: f64,
        best_point: Option<Vec<f64>>,
        evals: Vec<ComboEval>,
        pruned_subtrees: Vec<PrunedSubtree>,
        violation: Option<(Vec<usize>, f64, f64, f64)>,
    }

    fn dfs(
        st: &mut SearchState<'_>,
        depth: usize,
        accum_lb: f64,
        combo: &mut [usize],
    ) -> Result<(), String> {
        if st.violation.is_some() {
            return Ok(());
        }
        let lower_bound = st.fixed_channels_lb + accum_lb + st.suffix_min[depth];
        let prune_margin = bnb_prune_margin(
            st.fit_opts.tolerance,
            st.n_subproblems,
            lower_bound,
            st.best_pen,
        );
        // Conditional pruning test (PAR-10): record every pruned subtree for exact leaf accounting
        // and optional post-hoc verification.
        if st.best_pen.is_finite()
            && lower_bound.is_finite()
            && lower_bound - prune_margin > st.best_pen
        {
            st.pruned_subtrees.push(PrunedSubtree {
                depth,
                prefix_combo: combo.to_vec(),
                accum_lb,
                prune_gap: lower_bound - st.best_pen,
            });
            return Ok(());
        }

        if depth == st.groups.len() {
            if combo == st.default_combo {
                // Already evaluated and invariant-checked before DFS.
                return Ok(());
            }
            // Run both cold/caller start AND incumbent warm-start (when available), taking the
            // strictly lower penalized NLL so leaves never get trapped in a worse local minimum
            // due to warm-starting from an unrelated combination's incumbent (`EXT-33`).
            let ev_cold = evaluate_combo(st.model, combo, st.fixed, st.start_hint, st.fit_opts)?;
            let ev = if let Some(warm_pt) = st.best_point.as_deref() {
                let same_as_hint = st.start_hint.is_some_and(|h| {
                    h.len() == warm_pt.len()
                        && h.iter().zip(warm_pt).all(|(a, b)| (a - b).abs() <= 1e-12)
                });
                if same_as_hint {
                    ev_cold
                } else {
                    let ev_warm =
                        evaluate_combo(st.model, combo, st.fixed, Some(warm_pt), st.fit_opts)?;
                    let warm_better = ev_warm.penalized_nll.is_finite()
                        && (!ev_cold.penalized_nll.is_finite()
                            || ev_warm.penalized_nll < ev_cold.penalized_nll - 1e-9
                            || ((ev_warm.penalized_nll - ev_cold.penalized_nll).abs() <= 1e-9
                                && ev_warm.fit.converged
                                && !ev_cold.fit.converged));
                    if warm_better {
                        ev_warm
                    } else {
                        ev_cold
                    }
                }
            } else {
                ev_cold
            };
            let leaf_margin = bnb_prune_margin(
                st.fit_opts.tolerance,
                st.n_subproblems,
                lower_bound,
                ev.penalized_nll,
            );
            if ev.penalized_nll.is_finite()
                && lower_bound.is_finite()
                && lower_bound > ev.penalized_nll + leaf_margin
            {
                st.violation = Some((combo.to_vec(), lower_bound, ev.penalized_nll, leaf_margin));
                return Ok(());
            }
            if ev.penalized_nll.is_finite() && ev.penalized_nll < st.best_pen {
                st.best_pen = ev.penalized_nll;
                st.best_point = Some(ev.fit.point.clone());
            }
            st.evals.push(ev);
            return Ok(());
        }

        let grp = &st.groups[depth];
        for (opt_idx, (local, lb)) in grp.options.iter().enumerate() {
            if st.violation.is_some() {
                break;
            }
            let next_lb = st.fixed_channels_lb + accum_lb + *lb + st.suffix_min[depth + 1];
            let next_margin = bnb_prune_margin(
                st.fit_opts.tolerance,
                st.n_subproblems,
                next_lb,
                st.best_pen,
            );
            if st.best_pen.is_finite() && next_lb.is_finite() && next_lb - next_margin > st.best_pen
            {
                // Options are sorted ascending by `lb`: record all pruned remaining siblings.
                for (rem_local, rem_lb) in &grp.options[opt_idx..] {
                    let mut pref = combo.to_vec();
                    for (&s_idx, &c_idx) in grp.slot_indices.iter().zip(rem_local) {
                        pref[s_idx] = c_idx;
                    }
                    let sib_lb =
                        st.fixed_channels_lb + accum_lb + *rem_lb + st.suffix_min[depth + 1];
                    st.pruned_subtrees.push(PrunedSubtree {
                        depth: depth + 1,
                        prefix_combo: pref,
                        accum_lb: accum_lb + *rem_lb,
                        prune_gap: sib_lb - st.best_pen,
                    });
                }
                break;
            }
            for (&s_idx, &c_idx) in grp.slot_indices.iter().zip(local) {
                combo[s_idx] = c_idx;
            }
            dfs(st, depth + 1, accum_lb + *lb, combo)?;
        }
        Ok(())
    }

    let init_best_pen = default_eval.penalized_nll;
    let init_best_point = if default_eval.penalized_nll.is_finite() {
        Some(default_eval.fit.point.clone())
    } else {
        None
    };

    let mut state = SearchState {
        model,
        fixed,
        start_hint,
        fit_opts,
        groups: &groups,
        suffix_min: &suffix_min,
        fixed_channels_lb,
        n_subproblems: n_subproblems.max(1),
        default_combo: &default_combo,
        best_pen: init_best_pen,
        best_point: init_best_point,
        evals: vec![default_eval],
        pruned_subtrees: Vec::new(),
        violation: None,
    };
    let mut combo = model.default_combo();
    dfs(&mut state, 0, 0.0, &mut combo)?;

    if let Some((bad_combo, lb, achieved, margin)) = state.violation {
        let warn = format!(
            "BranchAndBound detected lower-bound violation on combo {:?} (lower_bound={:.6} > achieved={:.6} + margin={:.3e}); falling back to Exhaustive",
            bad_combo, lb, achieved, margin
        );
        let evals = solve_exhaustive(model, fixed, start_hint, fit_opts)?;
        let n_ev = evals.len();
        return Ok(BnbOutcome {
            evals,
            fell_back_to_exhaustive: true,
            warnings: vec![warn],
            audit: exhaustive_audit(n_ev),
        });
    }

    // Exact pruned-leaf accounting (excluding `default_combo` if it lies inside a pruned subtree
    // because `default_combo` was already evaluated upfront before DFS).
    let subtree_contains_default = |sub: &PrunedSubtree| -> bool {
        for grp in &groups[..sub.depth] {
            for &s_idx in &grp.slot_indices {
                if sub.prefix_combo[s_idx] != default_combo[s_idx] {
                    return false;
                }
            }
        }
        true
    };

    let mut subtree_counts: Vec<usize> = Vec::with_capacity(state.pruned_subtrees.len());
    let mut pruned_leaves = 0usize;
    let mut min_prune_gap = f64::INFINITY;
    for sub in &state.pruned_subtrees {
        let raw_count = suffix_leaves[sub.depth];
        let eff_count = if subtree_contains_default(sub) {
            raw_count.saturating_sub(1)
        } else {
            raw_count
        };
        subtree_counts.push(eff_count);
        pruned_leaves = pruned_leaves.saturating_add(eff_count);
        if eff_count > 0 && sub.prune_gap.is_finite() && sub.prune_gap < min_prune_gap {
            min_prune_gap = sub.prune_gap;
        }
    }

    let evaluated_leaves = state.evals.len();

    // Determine BnB winning combination for post-hoc false-prune verification.
    let mut winner_pos = 0usize;
    for i in 1..state.evals.len() {
        if is_better_combo(
            state.evals[i].penalized_nll,
            &state.evals[i].combo,
            state.evals[winner_pos].penalized_nll,
            &state.evals[winner_pos].combo,
        ) {
            winner_pos = i;
        }
    }
    let winner_pen = state.evals[winner_pos].penalized_nll;
    let winner_combo = state.evals[winner_pos].combo.clone();
    let winner_point: Option<&[f64]> = if winner_pen.is_finite() {
        Some(state.evals[winner_pos].fit.point.as_slice())
    } else {
        None
    };

    // Optional post-hoc audit of pruned leaves (`PAR-10`): evaluate all pruned leaves (or a
    // deterministic SplitMix64 sample of size `max_audit_leaves`) to certify 0 false prunes.
    let mut audited_pruned_leaves = 0usize;
    let mut false_prune_count = 0usize;
    let mut bound_violation_count = 0usize;
    let mut worst_bound_slack = f64::NAN;
    let mut worst_winner_gap = f64::NAN;

    if audit_pruned_leaves && pruned_leaves > 0 {
        // Mixed-radix unranking helper: map raw index `k in 0..suffix_leaves[sub.depth]` inside
        // `sub` to its exact `(combo, exact_leaf_lb)`.
        let unrank_leaf = |sub: &PrunedSubtree, mut k: usize| -> (Vec<usize>, f64) {
            let mut leaf = sub.prefix_combo.clone();
            let mut lb = fixed_channels_lb + sub.accum_lb;
            for d in sub.depth..n_groups {
                let stride = suffix_leaves[d + 1].max(1);
                let opt_i = k / stride;
                k %= stride;
                let (ref local, opt_lb) = groups[d].options[opt_i];
                for (&s_idx, &c_idx) in groups[d].slot_indices.iter().zip(local) {
                    leaf[s_idx] = c_idx;
                }
                lb += opt_lb;
            }
            (leaf, lb)
        };

        let target_count = match max_audit_leaves {
            Some(cap) => cap.min(pruned_leaves),
            None => pruned_leaves,
        };

        let mut audit_targets: Vec<(Vec<usize>, f64)> = Vec::with_capacity(target_count);
        if target_count >= pruned_leaves {
            // Exhaustive audit of every pruned leaf.
            for sub in &state.pruned_subtrees {
                let raw_n = suffix_leaves[sub.depth];
                for k in 0..raw_n {
                    let (leaf, lb) = unrank_leaf(sub, k);
                    if leaf != default_combo {
                        audit_targets.push((leaf, lb));
                    }
                }
            }
        } else if target_count > 0 {
            // Deterministic uniform sample of `target_count` distinct pruned leaf ranks in `0..pruned_leaves`.
            let mut chosen: HashSet<usize> = HashSet::with_capacity(target_count * 2);
            let mut step = 0u64;
            while chosen.len() < target_count {
                let r = splitmix64(audit_seed ^ step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let rank = (r as usize) % pruned_leaves;
                chosen.insert(rank);
                step = step.wrapping_add(1);
            }
            let mut sorted_ranks: Vec<usize> = chosen.into_iter().collect();
            sorted_ranks.sort_unstable();

            // Build cumulative effective leaf counts per pruned subtree.
            let mut prefix_sums = Vec::with_capacity(subtree_counts.len() + 1);
            prefix_sums.push(0usize);
            for &cnt in &subtree_counts {
                prefix_sums.push(prefix_sums[prefix_sums.len() - 1] + cnt);
            }
            for rank in sorted_ranks {
                let sub_i = prefix_sums
                    .partition_point(|&s| s <= rank)
                    .saturating_sub(1);
                let sub = &state.pruned_subtrees[sub_i];
                let local_rank = rank - prefix_sums[sub_i];
                if !subtree_contains_default(sub) {
                    audit_targets.push(unrank_leaf(sub, local_rank));
                } else {
                    // Find default_combo's raw index inside `sub` and skip it cleanly.
                    let mut def_raw = 0usize;
                    let mut matched = true;
                    for d in sub.depth..n_groups {
                        let local_def: Vec<usize> = groups[d]
                            .slot_indices
                            .iter()
                            .map(|&s| default_combo[s])
                            .collect();
                        if let Some(pos) =
                            groups[d].options.iter().position(|(l, _)| *l == local_def)
                        {
                            def_raw += pos * suffix_leaves[d + 1];
                        } else {
                            matched = false;
                            break;
                        }
                    }
                    let raw_k = if matched && local_rank >= def_raw {
                        local_rank + 1
                    } else {
                        local_rank
                    };
                    audit_targets.push(unrank_leaf(sub, raw_k));
                }
            }
        }

        let n_sub_eff = n_subproblems.max(1);
        let audit_evals: Vec<(f64, ComboEval)> = audit_targets
            .par_iter()
            .map(|(leaf, leaf_lb)| -> Result<(f64, ComboEval), String> {
                let ev_cold = evaluate_combo(model, leaf, fixed, start_hint, fit_opts)?;
                let ev_best = if let Some(wp) = winner_point {
                    let ev_warm = evaluate_combo(model, leaf, fixed, Some(wp), fit_opts)?;
                    if ev_warm.penalized_nll.is_finite()
                        && (!ev_cold.penalized_nll.is_finite()
                            || ev_warm.penalized_nll < ev_cold.penalized_nll)
                    {
                        ev_warm
                    } else {
                        ev_cold
                    }
                } else {
                    ev_cold
                };
                Ok((*leaf_lb, ev_best))
            })
            .collect::<Result<Vec<_>, _>>()?;

        audited_pruned_leaves = audit_evals.len();
        let mut min_slack = f64::INFINITY;
        let mut min_wgap = f64::INFINITY;
        let mut audited_combo_evals: Vec<ComboEval> = Vec::with_capacity(audit_evals.len());
        for (leaf_lb, ev) in audit_evals {
            let achieved_pen = ev.penalized_nll;
            if achieved_pen.is_finite() && leaf_lb.is_finite() {
                let slack = achieved_pen - leaf_lb;
                if slack < min_slack {
                    min_slack = slack;
                }
                let margin = bnb_prune_margin(fit_opts.tolerance, n_sub_eff, leaf_lb, achieved_pen);
                if leaf_lb > achieved_pen + margin {
                    bound_violation_count += 1;
                }
            }
            if achieved_pen.is_finite() && winner_pen.is_finite() {
                let wgap = achieved_pen - winner_pen;
                if wgap < min_wgap {
                    min_wgap = wgap;
                }
                if is_better_combo(achieved_pen, &ev.combo, winner_pen, &winner_combo) {
                    false_prune_count += 1;
                }
            }
            audited_combo_evals.push(ev);
        }
        if min_slack.is_finite() {
            worst_bound_slack = min_slack;
        }
        if min_wgap.is_finite() {
            worst_winner_gap = min_wgap;
        }

        // REV-24 / DISC-04: if the audit detected ANY false prune or relaxation bound violation,
        // merge all audited leaves AND evaluate any remaining unvisited leaves exhaustively so
        // `fit_discrete_bnb_audited` NEVER returns a winner refuted by its own audit!
        if false_prune_count > 0 || bound_violation_count > 0 {
            let full_evals = merge_audited_and_complete_exhaustive(
                model,
                fixed,
                start_hint,
                fit_opts,
                state.evals,
                audited_combo_evals,
            )?;
            let n_full = full_evals.len();
            let mut fallback_warnings = Vec::new();
            if false_prune_count > 0 {
                fallback_warnings.push(format!(
                    "BranchAndBound pruned-leaf audit detected {false_prune_count} false prune(s) out of {audited_pruned_leaves} audited pruned leaves (worst_winner_gap = {worst_winner_gap:.6}); merged audited leaves and fell back to Exhaustive"
                ));
            }
            if bound_violation_count > 0 {
                fallback_warnings.push(format!(
                    "BranchAndBound pruned-leaf audit detected {bound_violation_count} relaxation lower-bound violation(s) (worst_bound_slack = {worst_bound_slack:.6}); merged audited leaves and fell back to Exhaustive"
                ));
            }
            return Ok(BnbOutcome {
                evals: full_evals,
                fell_back_to_exhaustive: true,
                warnings: fallback_warnings,
                audit: BnbAuditReport {
                    total_leaves: total_combos,
                    evaluated_leaves: n_full,
                    pruned_leaves,
                    fell_back_to_exhaustive: true,
                    min_prune_gap,
                    audited_pruned_leaves,
                    false_prune_count,
                    bound_violation_count,
                    worst_bound_slack,
                    worst_winner_gap,
                    certified: false,
                },
            });
        }
    }

    // REV-24 / DISC-11: certify ONLY when EVERY single pruned leaf was audited with zero
    // false prunes and zero bound violations.
    let certified = audited_pruned_leaves == pruned_leaves
        && false_prune_count == 0
        && bound_violation_count == 0;

    Ok(BnbOutcome {
        evals: state.evals,
        fell_back_to_exhaustive: false,
        warnings: Vec::new(),
        audit: BnbAuditReport {
            total_leaves: total_combos,
            evaluated_leaves,
            pruned_leaves,
            fell_back_to_exhaustive: false,
            min_prune_gap,
            audited_pruned_leaves,
            false_prune_count,
            bound_violation_count,
            worst_bound_slack,
            worst_winner_gap,
            certified,
        },
    })
}

// ============================================================================
// 3. 1D Profile Envelope Scan, Significance, and Asymptotic Limits
// ============================================================================

/// One evaluated POI coordinate along a 1D discrete-profiled likelihood envelope scan.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvelopePoint {
    /// Scanned POI coordinate value.
    pub poi_val: f64,
    /// Exact lower-envelope $2\Delta\mathrm{NLL}_{\text{env}}(\mu) \ge 0$.
    pub delta_2nll: f64,
    /// Smooth AIC / penalized profile-NLL model-averaged $2\Delta\mathrm{NLL}(\mu) \ge 0$
    /// (`REV-STAT-13`, `PAR-07`/`PAR-08`), anchored to `0` at $\min_\mu \mathrm{FE}(\mu)$ across
    /// the scan (note: pure Akaike weighting without a Laplace Hessian-determinant factor).
    pub bma_delta_2nll: f64,
    /// Winning discrete combination at this POI value.
    pub winning_combo: Vec<usize>,
    /// Human-readable label of the winning discrete combination.
    pub winning_label: String,
    /// Individual penalized $2\Delta\mathrm{NLL}(\mu; \vec k)$ for each combination in
    /// [`EnvelopeScanResult::combo_labels`] (`NaN` if a combination was pruned / not evaluated).
    pub per_combo_delta_2nll: Vec<f64>,
}

/// Complete output of [`profile_envelope_1d`].
#[derive(Debug, Clone)]
pub struct EnvelopeScanResult {
    /// Scanned POI parameter name.
    pub poi: String,
    /// Global unconstrained discrete best fit (re-zeroed if any scan point found a deeper minimum).
    pub best_fit: DiscreteFitResult,
    /// Evaluated scan points in the order requested.
    pub points: Vec<EnvelopePoint>,
    /// Exact POI values where the winning PDF combination switches: `(poi_switch, left_combo, right_combo)`.
    pub switching_points: Vec<(f64, Vec<usize>, Vec<usize>)>,
    /// Exact 68% CL ($2\Delta\mathrm{NLL}_{\text{env}} = 1.0$) envelope interval `(lo, hi)`.
    pub interval_68: Option<(f64, f64)>,
    /// Exact 95% CL ($2\Delta\mathrm{NLL}_{\text{env}} = 3.8415$) envelope interval `(lo, hi)`.
    pub interval_95: Option<(f64, f64)>,
    /// Labels of every active combination, aligned with [`EnvelopePoint::per_combo_delta_2nll`].
    pub combo_labels: Vec<String>,
    /// Concrete [`EnvelopeStrategy`] resolved for the scan's global best fit.
    pub resolved_strategy: EnvelopeStrategy,
    /// `true` iff every evaluated point (including the global fit) used an exact full-space
    /// strategy (`Exhaustive`), so `bma_delta_2nll` and `best_fit.bma_weights` are exact (`EXT-10`).
    pub bma_is_exact: bool,
    /// Diagnostic warnings collected from the global fit and scan points.
    pub warnings: Vec<String>,
}

impl EnvelopeScanResult {
    /// Serialize the full envelope scan (best fit, per-point envelope & BMA curves, per-candidate
    /// curves, switching points, and 68%/95% intervals) as RFC 8259 JSON.
    pub fn to_json(&self) -> String {
        let opt_num = |v: f64| -> Value {
            if v.is_finite() {
                json!(v)
            } else {
                Value::Null
            }
        };
        let best_poi = self
            .best_fit
            .best_fit
            .names
            .iter()
            .position(|n| n == &self.poi)
            .and_then(|i| self.best_fit.best_fit.values.get(i).copied())
            .unwrap_or(f64::NAN);

        let points_json: Vec<Value> = self
            .points
            .iter()
            .map(|p| {
                json!({
                    "poi_val": opt_num(p.poi_val),
                    "delta_2nll": opt_num(p.delta_2nll),
                    "bma_delta_2nll": opt_num(p.bma_delta_2nll),
                    "winning_combo": p.winning_combo,
                    "winning_label": p.winning_label,
                    "per_combo_delta_2nll": p.per_combo_delta_2nll.iter().map(|&v| opt_num(v)).collect::<Vec<_>>(),
                })
            })
            .collect();

        let switches_json: Vec<Value> = self
            .switching_points
            .iter()
            .map(|(x, left, right)| {
                json!({
                    "poi_val": opt_num(*x),
                    "left_combo": left,
                    "right_combo": right,
                })
            })
            .collect();

        let bma_json: Vec<Value> = self
            .best_fit
            .bma_weights
            .iter()
            .map(|(combo, w)| json!({ "combo": combo, "weight": opt_num(*w) }))
            .collect();

        let root = json!({
            "poi": self.poi,
            "best_poi": opt_num(best_poi),
            "best_combo": self.best_fit.best_combo,
            "best_labels": self.best_fit.best_labels,
            "penalized_nll": opt_num(self.best_fit.penalized_nll),
            "raw_nll": opt_num(self.best_fit.raw_nll),
            "penalty": opt_num(self.best_fit.penalty),
            "resolved_strategy": format!("{:?}", self.resolved_strategy),
            "is_heuristic": self.best_fit.is_heuristic,
            "bma_is_exact": self.bma_is_exact,
            "warnings": self.warnings,
            "interval_68": self.interval_68.map(|(a, b)| json!([opt_num(a), opt_num(b)])),
            "interval_95": self.interval_95.map(|(a, b)| json!([opt_num(a), opt_num(b)])),
            "combo_labels": self.combo_labels,
            "bma_weights": bma_json,
            "switching_points": switches_json,
            "points": points_json,
        });
        serde_json::to_string_pretty(&root).unwrap_or_else(|_| "{}".to_string())
    }
}

/// Per-combination parameter warm-start lookup table (`PAR-09`).
type ComboHintMap = HashMap<Vec<usize>, Vec<f64>>;

/// Lightweight per-combination summary retained from discrete grid evaluations (`PAR-09`).
#[derive(Clone)]
struct ComboPointSummary {
    penalized_nll: f64,
    converged: bool,
    point: Vec<f64>,
}

/// Cached discrete envelope evaluation at one POI coordinate, used to reuse grid endpoints,
/// warm-start active combinations, and safely prune dominated combinations inside crossing
/// brackets (`PAR-09`).
#[derive(Clone)]
struct GridPointInfo {
    poi_val: f64,
    penalized_nll: f64,
    delta_2nll: f64,
    best_combo: Vec<usize>,
    best_point: Vec<f64>,
    combo_evals: HashMap<Vec<usize>, ComboPointSummary>,
    all_combos_evaluated: bool,
}

fn summarize_combo_evals(evals: &[ComboEval]) -> HashMap<Vec<usize>, ComboPointSummary> {
    evals
        .iter()
        .map(|e| {
            (
                e.combo.clone(),
                ComboPointSummary {
                    penalized_nll: e.penalized_nll,
                    converged: e.fit.converged,
                    point: e.fit.point.clone(),
                },
            )
        })
        .collect()
}

fn build_grid_point_info(
    poi_val: f64,
    res: &DiscreteFitResult,
    combo_evals: HashMap<Vec<usize>, ComboPointSummary>,
    min_pen_nll: f64,
    total_combos: usize,
) -> GridPointInfo {
    let delta_2nll = if res.penalized_nll.is_finite() {
        (2.0 * (res.penalized_nll - min_pen_nll)).max(0.0)
    } else {
        f64::NAN
    };
    let all_combos_evaluated =
        res.resolved_strategy == EnvelopeStrategy::Exhaustive && combo_evals.len() == total_combos;
    GridPointInfo {
        poi_val,
        penalized_nll: res.penalized_nll,
        delta_2nll,
        best_combo: res.best_combo.clone(),
        best_point: res.best_fit.point.clone(),
        combo_evals,
        all_combos_evaluated,
    }
}

/// Evaluate a 1D discrete-profiled likelihood envelope scan across `points` in parallel (`rayon`),
/// returning individual candidate curves, exact lower envelope, smooth AIC / profile-NLL model-averaged
/// curve (anchored to `0` at its scan minimum), exact
/// PDF switching points, and exact 68% / 95% envelope intervals.
pub fn profile_envelope_1d(
    model: &DiscreteModel,
    poi: &str,
    points: &[f64],
    fixed: &[(String, f64)],
    strategy: EnvelopeStrategy,
    log: &dyn Fn(&str),
) -> Result<EnvelopeScanResult, String> {
    model.validate()?;
    let poi_idx = model
        .base
        .index(poi)
        .ok_or_else(|| format!("profile_envelope_1d: unknown POI '{poi}'"))?;
    if points.iter().any(|p| !p.is_finite()) {
        return Err("profile_envelope_1d: all scan points must be finite".into());
    }

    let (mut best_fit, best_evals_raw) = fit_discrete_with_evals(
        model,
        fixed,
        None,
        None,
        &ParametricFitOptions::default(),
        strategy,
        false,
        log,
    )?;
    if !best_fit.penalized_nll.is_finite() {
        return Err(format!(
            "profile_envelope_1d: global discrete fit failed ({})",
            best_fit.best_fit.message
        ));
    }
    let mut best_combo_summaries = summarize_combo_evals(&best_evals_raw);
    let best_per_combo_hints: HashMap<Vec<usize>, Vec<f64>> = best_combo_summaries
        .iter()
        .filter(|(_, s)| s.converged && s.penalized_nll.is_finite())
        .map(|(c, s)| (c.clone(), s.point.clone()))
        .collect();

    let all_combos = model.enumerate_combinations();
    let total_combos = all_combos.len();
    let combo_labels: Vec<String> = all_combos.iter().map(|c| model.combo_label(c)).collect();
    let combo_index: HashMap<Vec<usize>, usize> = all_combos
        .iter()
        .enumerate()
        .map(|(i, c)| (c.clone(), i))
        .collect();

    let scan_opts = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };

    // Evaluate every scan point in parallel via rayon, warm-starting each combination from its
    // own global best-fit parameters and retaining per-combo fitted points for endpoint reuse,
    // per-combo warm-starting, and safe bracket pruning (`PAR-09`).
    let raw_pairs: Vec<(DiscreteFitResult, HashMap<Vec<usize>, ComboPointSummary>)> = points
        .par_iter()
        .map(
            |&poi_val| -> Result<(DiscreteFitResult, HashMap<Vec<usize>, ComboPointSummary>), String> {
                let mut f = fixed.to_vec();
                f.push((poi.to_string(), poi_val));
                let (res, evals) = fit_discrete_with_evals(
                    model,
                    &f,
                    Some(&best_fit.best_fit.point),
                    Some(&best_per_combo_hints),
                    &scan_opts,
                    strategy,
                    false,
                    &crate::quiet,
                )?;
                Ok((res, summarize_combo_evals(&evals)))
            },
        )
        .collect::<Result<Vec<_>, _>>()?;

    // Re-zero check: if any scan point found a strictly deeper penalized minimum, polish global fit!
    if let Some((deeper_res, deeper_summaries)) = raw_pairs
        .iter()
        .filter(|(r, _)| r.penalized_nll.is_finite())
        .min_by(|(a, _), (b, _)| a.penalized_nll.total_cmp(&b.penalized_nll))
    {
        if deeper_res.penalized_nll + 1e-6 < best_fit.penalized_nll {
            let deeper_hints: HashMap<Vec<usize>, Vec<f64>> = deeper_summaries
                .iter()
                .filter(|(_, s)| s.converged && s.penalized_nll.is_finite())
                .map(|(c, s)| (c.clone(), s.point.clone()))
                .collect();
            let (polished_res, polished_evals) = fit_discrete_with_evals(
                model,
                fixed,
                Some(&deeper_res.best_fit.point),
                Some(&deeper_hints),
                &ParametricFitOptions::default(),
                strategy,
                false,
                log,
            )?;
            if polished_res.penalized_nll.is_finite()
                && polished_res.penalized_nll < best_fit.penalized_nll
            {
                best_fit = polished_res;
                best_combo_summaries = summarize_combo_evals(&polished_evals);
            }
            // Ensure `best_fit` is never strictly worse than a discovered scan point.
            if deeper_res.penalized_nll < best_fit.penalized_nll {
                best_fit = deeper_res.clone();
                best_combo_summaries = deeper_summaries.clone();
            }
        }
    }

    // Anchor the envelope curve to the global minimum penalized NLL, and anchor the AIC/profile-NLL
    // model-averaged curve `bma_delta_2nll` to `min_mu FE(mu)` across the fixed-mu scan points
    // (NOT to the unconstrained `best_fit.bma_free_energy()`, where each candidate minimizes at its
    // own POI and shifts the curve strictly above 0 everywhere, PAR-07).
    let mut min_pen_nll = best_fit.penalized_nll;
    let mut min_bma_fe = f64::INFINITY;
    for (res, _) in &raw_pairs {
        if res.penalized_nll.is_finite() && res.penalized_nll < min_pen_nll {
            min_pen_nll = res.penalized_nll;
        }
        let fe = res.bma_free_energy();
        if fe.is_finite() && fe < min_bma_fe {
            min_bma_fe = fe;
        }
    }

    let mut env_points = Vec::with_capacity(points.len());
    let mut grid_infos = Vec::with_capacity(points.len());
    for (&poi_val, (res, summaries)) in points.iter().zip(raw_pairs.iter()) {
        let delta_2nll = if res.penalized_nll.is_finite() {
            (2.0 * (res.penalized_nll - min_pen_nll)).max(0.0)
        } else {
            f64::NAN
        };
        let bma_fe = res.bma_free_energy();
        let bma_delta_2nll = if bma_fe.is_finite() && min_bma_fe.is_finite() {
            (2.0 * (bma_fe - min_bma_fe)).max(0.0)
        } else {
            f64::NAN
        };
        let mut per_combo = vec![f64::NAN; all_combos.len()];
        for (combo, pen, _, _) in &res.per_combo_nll {
            if let Some(&ci) = combo_index.get(combo) {
                if pen.is_finite() {
                    per_combo[ci] = (2.0 * (*pen - min_pen_nll)).max(0.0);
                }
            }
        }
        env_points.push(EnvelopePoint {
            poi_val,
            delta_2nll,
            bma_delta_2nll,
            winning_combo: res.best_combo.clone(),
            winning_label: model.combo_label(&res.best_combo),
            per_combo_delta_2nll: per_combo,
        });
        grid_infos.push(build_grid_point_info(
            poi_val,
            res,
            summaries.clone(),
            min_pen_nll,
            total_combos,
        ));
    }

    // Refine exact switching points between adjacent sorted scan points where the winner changes
    // (in parallel, reusing grid endpoint NLLs and per-combo warm starts).
    let mut order: Vec<usize> = (0..env_points.len()).collect();
    order.sort_by(|&a, &b| env_points[a].poi_val.total_cmp(&env_points[b].poi_val));

    let switch_pairs: Vec<(usize, usize)> = order
        .windows(2)
        .filter_map(|win| {
            let (ia, ib) = (win[0], win[1]);
            let (pa, pb) = (&env_points[ia], &env_points[ib]);
            if pa.winning_combo != pb.winning_combo
                && !pa.winning_combo.is_empty()
                && !pb.winning_combo.is_empty()
                && pb.poi_val > pa.poi_val
            {
                Some((ia, ib))
            } else {
                None
            }
        })
        .collect();
    let switching_points: Vec<(f64, Vec<usize>, Vec<usize>)> = switch_pairs
        .par_iter()
        .map(|&(ia, ib)| {
            let (pa, pb) = (&env_points[ia], &env_points[ib]);
            let x_sw = refine_switching_point(
                model,
                poi,
                fixed,
                &pa.winning_combo,
                &pb.winning_combo,
                &grid_infos[ia],
                &grid_infos[ib],
                &best_fit.best_fit.point,
                &scan_opts,
            );
            (x_sw, pa.winning_combo.clone(), pb.winning_combo.clone())
        })
        .collect();

    // Exact 68% (2*dNLL = 1.0) and 95% (2*dNLL = 3.8415) envelope intervals via parallel Brent
    // root-finding across all 4 one-sided crossings (`PAR-09`):
    // - reuses already-evaluated grid endpoints (0 redundant endpoint fits),
    // - safely prunes combinations far above the envelope at both bracket endpoints (with
    //   automatic fallback to full evaluation if the envelope approaches the prune threshold),
    // - warm-starts every active combination from its own nearest fitted parameter vector.
    let best_x = best_fit.best_fit.point[poi_idx];
    let (lo_bound, hi_bound) = model.base.bounds[poi_idx];
    let best_grid_info = build_grid_point_info(
        best_x,
        &best_fit,
        best_combo_summaries,
        min_pen_nll,
        total_combos,
    );
    let sorted_grid_infos: Vec<GridPointInfo> = order
        .iter()
        .filter(|&&i| grid_infos[i].delta_2nll.is_finite())
        .map(|&i| grid_infos[i].clone())
        .collect();

    let crossing_specs = [
        (2.0 * DELTA_NLL_1SIGMA, -1.0_f64, lo_bound),
        (2.0 * DELTA_NLL_1SIGMA, 1.0_f64, hi_bound),
        (2.0 * DELTA_NLL_95_1D, -1.0_f64, lo_bound),
        (2.0 * DELTA_NLL_95_1D, 1.0_f64, hi_bound),
    ];
    let crossings: Vec<Option<f64>> = crossing_specs
        .par_iter()
        .map(|&(target_2dnll, dir, bound)| {
            find_one_sided_envelope_crossing(
                model,
                poi,
                fixed,
                best_x,
                min_pen_nll,
                &best_grid_info,
                &sorted_grid_infos,
                &all_combos,
                bound,
                dir,
                target_2dnll,
                strategy,
                &scan_opts,
            )
        })
        .collect();
    let interval_68 = crossings[0].zip(crossings[1]);
    let interval_95 = crossings[2].zip(crossings[3]);

    let resolved_strategy = best_fit.resolved_strategy;
    let bma_is_exact = best_fit.bma_is_exact && raw_pairs.iter().all(|(r, _)| r.bma_is_exact);
    let mut warnings = best_fit.warnings.clone();
    for (res, _) in &raw_pairs {
        for w in &res.warnings {
            if !warnings.contains(w) {
                warnings.push(w.clone());
            }
        }
    }
    if !bma_is_exact && !warnings.iter().any(|w| w.contains("bma_delta_2nll")) {
        warnings.push(format!(
            "bma_delta_2nll curve was computed over strategy-dependent evaluated subsets ({resolved_strategy:?}) rather than all {} combinations; use EnvelopeStrategy::Exhaustive for exact BMA",
            all_combos.len()
        ));
    }

    Ok(EnvelopeScanResult {
        poi: poi.to_string(),
        best_fit,
        points: env_points,
        switching_points,
        interval_68,
        interval_95,
        combo_labels,
        resolved_strategy,
        bma_is_exact,
        warnings,
    })
}

/// Refine the exact POI value in `[info_lo.poi_val, info_hi.poi_val]` where
/// `pen_nll(combo_left, x) == pen_nll(combo_right, x)`, reusing endpoint evaluations and
/// warm-starting both candidates from their nearer endpoint fitted points.
#[allow(clippy::too_many_arguments)]
fn refine_switching_point(
    model: &DiscreteModel,
    poi: &str,
    fixed: &[(String, f64)],
    combo_left: &[usize],
    combo_right: &[usize],
    info_lo: &GridPointInfo,
    info_hi: &GridPointInfo,
    fallback_hint: &[f64],
    opts: &ParametricFitOptions,
) -> f64 {
    let x_lo = info_lo.poi_val;
    let x_hi = info_hi.poi_val;
    let fast_opts = ParametricFitOptions {
        compute_covariance: false,
        ..*opts
    };

    let mut cache: Vec<(f64, f64)> = Vec::with_capacity(8);
    let mut left_hints: Vec<(f64, Vec<f64>)> = Vec::with_capacity(8);
    let mut right_hints: Vec<(f64, Vec<f64>)> = Vec::with_capacity(8);

    for info in [info_lo, info_hi] {
        if let Some(el) = info.combo_evals.get(combo_left) {
            if el.converged && el.penalized_nll.is_finite() {
                left_hints.push((info.poi_val, el.point.clone()));
            }
        }
        if let Some(er) = info.combo_evals.get(combo_right) {
            if er.converged && er.penalized_nll.is_finite() {
                right_hints.push((info.poi_val, er.point.clone()));
            }
        }
        if let (Some(el), Some(er)) = (
            info.combo_evals.get(combo_left),
            info.combo_evals.get(combo_right),
        ) {
            if el.penalized_nll.is_finite() && er.penalized_nll.is_finite() {
                cache.push((info.poi_val, el.penalized_nll - er.penalized_nll));
            }
        }
    }

    let nearest_hint = |x: f64, hints: &[(f64, Vec<f64>)]| -> Vec<f64> {
        hints
            .iter()
            .min_by(|a, b| (a.0 - x).abs().total_cmp(&(b.0 - x).abs()))
            .map(|(_, pt)| pt.clone())
            .unwrap_or_else(|| fallback_hint.to_vec())
    };

    let mut diff_at = |x: f64| -> f64 {
        if let Some(&(_, v)) = cache.iter().find(|&&(cx, _)| cx == x) {
            return v;
        }
        let mut f = fixed.to_vec();
        f.push((poi.to_string(), x));
        let lh = nearest_hint(x, &left_hints);
        let rh = nearest_hint(x, &right_hints);
        let (left_res, right_res) = rayon::join(
            || evaluate_combo(model, combo_left, &f, Some(&lh), &fast_opts),
            || evaluate_combo(model, combo_right, &f, Some(&rh), &fast_opts),
        );
        let left = match left_res {
            Ok(ev) => {
                if ev.fit.converged && ev.penalized_nll.is_finite() {
                    left_hints.push((x, ev.fit.point));
                }
                ev.penalized_nll
            }
            Err(_) => f64::NAN,
        };
        let right = match right_res {
            Ok(ev) => {
                if ev.fit.converged && ev.penalized_nll.is_finite() {
                    right_hints.push((x, ev.fit.point));
                }
                ev.penalized_nll
            }
            Err(_) => f64::NAN,
        };
        let val = left - right;
        cache.push((x, val));
        val
    };

    let fa = diff_at(x_lo);
    let fb = diff_at(x_hi);
    if fa.is_finite() && fb.is_finite() && fa * fb <= 0.0 {
        if let Ok(root) = brentq(&mut diff_at, x_lo, x_hi, 1e-6, 1e-5, 40) {
            return root;
        }
        let denom = fb - fa;
        if denom.abs() > 1e-15 {
            return (x_lo + (x_hi - x_lo) * (-fa / denom)).clamp(x_lo, x_hi);
        }
    }
    0.5 * (x_lo + x_hi)
}

/// Conservative NLL pruning margin (`25.0` NLL = `50.0` in `2ΔNLL`) for skipping clearly
/// dominated discrete combinations inside a crossing search bracket (`PAR-09`).
const CROSSING_PRUNE_MARGIN_NLL: f64 = 25.0;

/// Safety buffer (`5.0` NLL = `10.0` in `2ΔNLL`): if the active-subset envelope at any trial point
/// rises within this buffer of the lowest pruned endpoint NLL, automatically evaluate all pruned
/// combinations so global envelope optimality is guaranteed (`PAR-09`).
const CROSSING_PRUNE_FALLBACK_BUFFER_NLL: f64 = 5.0;

#[allow(clippy::too_many_arguments)]
fn find_one_sided_envelope_crossing(
    model: &DiscreteModel,
    poi: &str,
    fixed: &[(String, f64)],
    best_x: f64,
    min_pen_nll: f64,
    best_grid_info: &GridPointInfo,
    sorted_grid_infos: &[GridPointInfo],
    all_combos: &[Vec<usize>],
    bound: f64,
    dir: f64,
    target_2dnll: f64,
    strategy: EnvelopeStrategy,
    opts: &ParametricFitOptions,
) -> Option<f64> {
    let fast_opts = ParametricFitOptions {
        compute_covariance: false,
        ..*opts
    };
    let total_combos = all_combos.len();

    // 1. Try to bracket tightly using the already-evaluated scan grid points (reusing both endpoints!).
    let mut inner_info: &GridPointInfo = best_grid_info;
    let mut bracket: Option<(GridPointInfo, GridPointInfo)> = None;
    if dir < 0.0 {
        for info in sorted_grid_infos.iter().rev() {
            if info.poi_val >= best_x {
                continue;
            }
            if info.delta_2nll >= target_2dnll {
                bracket = Some((info.clone(), inner_info.clone()));
                break;
            }
            inner_info = info;
        }
    } else {
        for info in sorted_grid_infos {
            if info.poi_val <= best_x {
                continue;
            }
            if info.delta_2nll >= target_2dnll {
                bracket = Some((inner_info.clone(), info.clone()));
                break;
            }
            inner_info = info;
        }
    }

    // 2. If not bracketed by the scan points, probe outward up to `bound`.
    if bracket.is_none() {
        let span = if sorted_grid_infos.len() >= 2 {
            (sorted_grid_infos[sorted_grid_infos.len() - 1].poi_val - sorted_grid_infos[0].poi_val)
                .abs()
                .max(0.5)
        } else {
            best_x.abs().max(1.0)
        };
        let mut step = (span * 0.25).max(1e-3);
        let mut prev_info = inner_info.clone();
        for _ in 0..24 {
            let raw = prev_info.poi_val + dir * step;
            let cand = if dir < 0.0 {
                raw.max(bound)
            } else {
                raw.min(bound)
            };
            if (cand - prev_info.poi_val).abs() <= 1e-14 {
                break;
            }
            let mut f = fixed.to_vec();
            f.push((poi.to_string(), cand));
            let prev_hints: HashMap<Vec<usize>, Vec<f64>> = prev_info
                .combo_evals
                .iter()
                .filter(|(_, s)| s.converged && s.penalized_nll.is_finite())
                .map(|(c, s)| (c.clone(), s.point.clone()))
                .collect();
            let cand_info = match fit_discrete_with_evals(
                model,
                &f,
                Some(&prev_info.best_point),
                Some(&prev_hints),
                &fast_opts,
                strategy,
                false,
                &crate::quiet,
            ) {
                Ok((res, evals)) if res.penalized_nll.is_finite() => build_grid_point_info(
                    cand,
                    &res,
                    summarize_combo_evals(&evals),
                    min_pen_nll,
                    total_combos,
                ),
                _ => {
                    if (dir < 0.0 && cand <= bound) || (dir > 0.0 && cand >= bound) {
                        break;
                    }
                    step *= 2.0;
                    continue;
                }
            };
            let val = cand_info.delta_2nll - target_2dnll;
            if val.is_finite() && val >= 0.0 {
                bracket = Some(if dir < 0.0 {
                    (cand_info, prev_info)
                } else {
                    (prev_info, cand_info)
                });
                break;
            }
            if (dir < 0.0 && cand <= bound) || (dir > 0.0 && cand >= bound) {
                break;
            }
            prev_info = cand_info;
            step *= 2.0;
        }
    }

    let (raw_lo, raw_hi) = bracket?;
    let fa_raw = raw_lo.delta_2nll - target_2dnll;
    let fb_raw = raw_hi.delta_2nll - target_2dnll;
    if !fa_raw.is_finite() || !fb_raw.is_finite() {
        return None;
    }

    let (lo_info, hi_info) = if fa_raw * fb_raw <= 0.0 {
        (raw_lo, raw_hi)
    } else if dir < 0.0 && fa_raw >= 0.0 {
        (raw_lo, best_grid_info.clone())
    } else if dir > 0.0 && fb_raw >= 0.0 {
        (best_grid_info.clone(), raw_hi)
    } else {
        return None;
    };

    let a = lo_info.poi_val;
    let b = hi_info.poi_val;
    let fa = lo_info.delta_2nll - target_2dnll;
    let fb = hi_info.delta_2nll - target_2dnll;
    if !fa.is_finite() || !fb.is_finite() {
        return None;
    }
    if fa == 0.0 {
        return Some(a);
    }
    if fb == 0.0 {
        return Some(b);
    }
    if fa * fb > 0.0 {
        return None;
    }

    // 3. Determine active vs safely-pruned combinations inside `[a, b]` when both bracket
    //    endpoints evaluated all combinations exhaustively (`PAR-09`).
    let resolved_exhaustive =
        !model.slots.is_empty() && strategy.resolve(total_combos) == EnvelopeStrategy::Exhaustive;
    let can_prune = resolved_exhaustive
        && total_combos > 1
        && lo_info.all_combos_evaluated
        && hi_info.all_combos_evaluated;

    let mut active_combos: Vec<Vec<usize>> = Vec::new();
    let mut pruned_combos: Vec<Vec<usize>> = Vec::new();
    let mut min_pruned_nll = f64::INFINITY;

    if can_prune {
        let mut pruned_with_nll: Vec<(Vec<usize>, f64)> = Vec::new();
        for combo in all_combos {
            let is_endpoint_winner = combo == &lo_info.best_combo || combo == &hi_info.best_combo;
            let prunable = !is_endpoint_winner
                && match (
                    lo_info.combo_evals.get(combo),
                    hi_info.combo_evals.get(combo),
                ) {
                    (Some(ea), Some(eb)) => {
                        ea.converged
                            && eb.converged
                            && ea.penalized_nll.is_finite()
                            && eb.penalized_nll.is_finite()
                            && ea.penalized_nll > lo_info.penalized_nll + CROSSING_PRUNE_MARGIN_NLL
                            && eb.penalized_nll > hi_info.penalized_nll + CROSSING_PRUNE_MARGIN_NLL
                    }
                    _ => false,
                };
            if prunable {
                let endpoint_min = match (
                    lo_info.combo_evals.get(combo),
                    hi_info.combo_evals.get(combo),
                ) {
                    (Some(ea), Some(eb)) => ea.penalized_nll.min(eb.penalized_nll),
                    _ => f64::INFINITY,
                };
                pruned_with_nll.push((combo.clone(), endpoint_min));
            } else {
                active_combos.push(combo.clone());
            }
        }
        // Always retain at least 2 active combinations when total_combos >= 2.
        if active_combos.len() < 2 && !pruned_with_nll.is_empty() {
            pruned_with_nll.sort_by(|x, y| x.1.total_cmp(&y.1).then_with(|| x.0.cmp(&y.0)));
            let need = 2usize.saturating_sub(active_combos.len());
            let mut promoted = 0usize;
            for (combo, pen_min) in pruned_with_nll {
                if promoted < need {
                    active_combos.push(combo);
                    promoted += 1;
                } else {
                    if pen_min < min_pruned_nll {
                        min_pruned_nll = pen_min;
                    }
                    pruned_combos.push(combo);
                }
            }
        } else {
            for (combo, pen_min) in pruned_with_nll {
                if pen_min < min_pruned_nll {
                    min_pruned_nll = pen_min;
                }
                pruned_combos.push(combo);
            }
        }
    } else if resolved_exhaustive {
        active_combos = all_combos.to_vec();
    }

    // Endpoint function-value cache: brentq queries `a` and `b` immediately and gets O(1) hits!
    let mut f_cache: Vec<(f64, f64)> = vec![(a, fa), (b, fb)];
    if best_x != a && best_x != b && best_grid_info.delta_2nll.is_finite() {
        f_cache.push((best_x, best_grid_info.delta_2nll - target_2dnll));
    }

    // Per-combo warm-start history seeded from both bracket endpoints (and updated on every Brent step).
    let extract_warm_map = |info: &GridPointInfo| -> ComboHintMap {
        info.combo_evals
            .iter()
            .filter(|(_, s)| s.converged && s.penalized_nll.is_finite())
            .map(|(c, s)| (c.clone(), s.point.clone()))
            .collect()
    };
    let mut warm_history: Vec<(f64, ComboHintMap)> = vec![
        (a, extract_warm_map(&lo_info)),
        (b, extract_warm_map(&hi_info)),
    ];
    let mut best_pt_history: Vec<(f64, Vec<f64>)> = vec![
        (a, lo_info.best_point.clone()),
        (b, hi_info.best_point.clone()),
    ];

    let mut eval_bracket = |x: f64| -> f64 {
        if let Some(&(_, cached)) = f_cache.iter().find(|&&(cx, _)| cx == x) {
            return cached;
        }
        let mut f = fixed.to_vec();
        f.push((poi.to_string(), x));

        let nearest_best_pt = best_pt_history
            .iter()
            .min_by(|u, v| (u.0 - x).abs().total_cmp(&(v.0 - x).abs()))
            .map(|(_, pt)| pt.as_slice())
            .unwrap_or(best_grid_info.best_point.as_slice());

        if resolved_exhaustive {
            let build_hints_for = |combos: &[Vec<usize>]| -> HashMap<Vec<usize>, Vec<f64>> {
                let mut hints = HashMap::with_capacity(combos.len());
                for combo in combos {
                    let mut best_dist = f64::INFINITY;
                    let mut best_pt: Option<&Vec<f64>> = None;
                    for (hx, hmap) in &warm_history {
                        let d = (hx - x).abs();
                        if d < best_dist {
                            if let Some(pt) = hmap.get(combo) {
                                best_dist = d;
                                best_pt = Some(pt);
                            }
                        }
                    }
                    if let Some(pt) = best_pt {
                        hints.insert(combo.clone(), pt.clone());
                    }
                }
                hints
            };

            let active_hints = build_hints_for(&active_combos);
            let mut evals = match evaluate_combos_parallel(
                model,
                &active_combos,
                &f,
                Some(nearest_best_pt),
                &active_hints,
                &fast_opts,
            ) {
                Ok(v) => v,
                Err(_) => return f64::NAN,
            };

            let best_eval_idx = |slice: &[ComboEval]| -> Option<usize> {
                if slice.is_empty() {
                    return None;
                }
                let mut bp = 0usize;
                for i in 1..slice.len() {
                    if is_better_combo(
                        slice[i].penalized_nll,
                        &slice[i].combo,
                        slice[bp].penalized_nll,
                        &slice[bp].combo,
                    ) {
                        bp = i;
                    }
                }
                Some(bp)
            };

            let active_best_pos = best_eval_idx(&evals);
            let (active_best_pen, active_best_conv) = match active_best_pos {
                Some(bp) => (evals[bp].penalized_nll, evals[bp].fit.converged),
                None => (f64::INFINITY, false),
            };

            // Safety fallback: if pruned combos exist and the active envelope failed, did not
            // converge, or rose close to the lowest pruned endpoint NLL, evaluate ALL combos!
            let need_fallback = !pruned_combos.is_empty()
                && (!active_best_pen.is_finite()
                    || !active_best_conv
                    || active_best_pen > min_pruned_nll - CROSSING_PRUNE_FALLBACK_BUFFER_NLL);
            if need_fallback {
                let pruned_hints = build_hints_for(&pruned_combos);
                if let Ok(extra) = evaluate_combos_parallel(
                    model,
                    &pruned_combos,
                    &f,
                    Some(nearest_best_pt),
                    &pruned_hints,
                    &fast_opts,
                ) {
                    evals.extend(extra);
                }
            }

            let Some(bp) = best_eval_idx(&evals) else {
                return f64::NAN;
            };
            let best_pen = evals[bp].penalized_nll;
            if !best_pen.is_finite() {
                return f64::NAN;
            }
            best_pt_history.push((x, evals[bp].fit.point.clone()));
            let mut new_warm = HashMap::with_capacity(evals.len());
            for ev in evals {
                if ev.fit.converged && ev.penalized_nll.is_finite() {
                    new_warm.insert(ev.combo, ev.fit.point);
                }
            }
            warm_history.push((x, new_warm));

            let fv = (2.0 * (best_pen - min_pen_nll)).max(0.0) - target_2dnll;
            f_cache.push((x, fv));
            fv
        } else {
            match fit_discrete_with(
                model,
                &f,
                Some(nearest_best_pt),
                &fast_opts,
                strategy,
                &crate::quiet,
            ) {
                Ok(res) if res.penalized_nll.is_finite() => {
                    best_pt_history.push((x, res.best_fit.point));
                    let fv = (2.0 * (res.penalized_nll - min_pen_nll)).max(0.0) - target_2dnll;
                    f_cache.push((x, fv));
                    fv
                }
                _ => f64::NAN,
            }
        }
    };

    brentq(&mut eval_bracket, a, b, 1e-7, 1e-6, 60).ok()
}

/// Exact discrete-profiled discovery significance (`Combine -M Significance` with `RooMultiPdf`),
/// computing $q_0 = 2(\mathrm{NLL}_{\text{env}}(\mu_0) - \mathrm{NLL}_{\text{env}}(\hat\mu))$
/// with support for capped (`Z >= 0`), uncapped signed (`--uncapped 1`), expected (`-t -1`), and
/// arbitrary null signal (`--signalForSignificance`).
///
/// Delegates to the unified [`crate::likelihood::significance_generic`] engine via
/// [`DiscreteLikelihood`].
pub fn envelope_significance(
    model: &DiscreteModel,
    opts: &SignificanceOptions,
    strategy: EnvelopeStrategy,
    log: &dyn Fn(&str),
) -> Result<Significance, String> {
    significance_generic(&model.with_strategy(strategy), opts, log)
}

/// Exact discrete-profiled asymptotic upper limits (`Combine -M AsymptoticLimits` with `RooMultiPdf`),
/// supporting `qtilde=1/0`, `CLs`/`Pmu`, `blind`, `expected_only`, `observed_only`, and
/// `signal_for_expected`.
///
/// Matches CMS Combine's exact procedure: builds the B-only Asimov from the best-fit B-only
/// discrete candidate (or default candidate when `blind`), then profiles all discrete slots on both
/// the Asimov and observed datasets. Delegates to the unified
/// [`crate::likelihood::asymptotic_limits_generic`] engine via [`DiscreteLikelihood`].
pub fn envelope_limits(
    model: &DiscreteModel,
    opts: &LimitsOptions,
    strategy: EnvelopeStrategy,
    log: &dyn Fn(&str),
) -> Result<Limits, String> {
    asymptotic_limits_generic(&model.with_strategy(strategy), opts, log)
}

// ============================================================================
// 4. Single-Command `bias-study` Engine (`G2.06` + `REV-STAT-13`)
// ============================================================================

/// Configuration for [`run_bias_study`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct BiasStudyConfig {
    /// Truth discrete combinations to generate toys from. If empty, uses ALL active combinations
    /// of the model for a full $M \times M$ cross-check matrix.
    pub truth_combos: Vec<Vec<usize>>,
    /// If `true`, fits BOTH the discrete envelope AND every fixed active candidate combination on
    /// every toy for a full $M \times M$ (+ envelope) bias matrix; if `false`, fits only `"envelope"`.
    pub fit_fixed_combos: bool,
    /// Injected signal strengths $\mu_{\text{inj}}$ to test (e.g., `vec![0.0, 1.0]`).
    pub injected_signals: Vec<f64>,
    /// Number of frequentist toys per `(truth_combo, injected_mu)` cell.
    pub n_toys: usize,
    /// Base deterministic seed (each toy receives an independent SplitMix64 seed so `rayon`
    /// execution is bit-reproducible regardless of thread count).
    pub seed: u64,
    /// Envelope optimization strategy used when fitting `"envelope"`.
    pub strategy: EnvelopeStrategy,
    /// Pass criterion on $|\text{median pull}|$ (default `0.14`, CMS $H\to\gamma\gamma$ bias criterion).
    pub pull_threshold: f64,
}

impl Default for BiasStudyConfig {
    fn default() -> Self {
        Self {
            truth_combos: Vec::new(),
            fit_fixed_combos: true,
            injected_signals: vec![0.0, 1.0],
            n_toys: 200,
            seed: 42,
            strategy: EnvelopeStrategy::Auto,
            pull_threshold: 0.14,
        }
    }
}

impl BiasStudyConfig {
    /// Set explicit truth discrete combinations to generate toys from.
    pub fn with_truth_combos(mut self, truth_combos: Vec<Vec<usize>>) -> Self {
        self.truth_combos = truth_combos;
        self
    }

    /// Enable or disable fitting every fixed candidate combination in addition to `"envelope"`.
    pub fn with_fit_fixed_combos(mut self, fit_fixed_combos: bool) -> Self {
        self.fit_fixed_combos = fit_fixed_combos;
        self
    }

    /// Set the injected signal strengths $\mu_{\text{inj}}$ to test.
    pub fn with_injected_signals(mut self, injected_signals: Vec<f64>) -> Self {
        self.injected_signals = injected_signals;
        self
    }

    /// Set the number of frequentist toys per `(truth_combo, injected_mu)` cell.
    pub fn with_n_toys(mut self, n_toys: usize) -> Self {
        self.n_toys = n_toys;
        self
    }

    /// Set the deterministic base seed for SplitMix64 per-toy streams.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set the envelope optimization strategy used when fitting `"envelope"`.
    pub fn with_strategy(mut self, strategy: EnvelopeStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// Set the pass criterion on $|\text{median pull}|$.
    pub fn with_pull_threshold(mut self, pull_threshold: f64) -> Self {
        self.pull_threshold = pull_threshold;
        self
    }
}

/// Three-state statistical verdict for a bias-study cell accounting for the finite-toy
/// standard error of the median pull $\mathrm{SE}_{\text{med}} = \sqrt{\pi/2}\,\sigma_{\text{pull}} / \sqrt{N}$
/// (`PAR-06`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BiasVerdict {
    /// $|\text{median pull}| < \text{pull\_threshold}$.
    Pass,
    /// $|\text{median pull}| \ge \text{pull\_threshold}$ but within $2\,\mathrm{SE}_{\text{med}}$
    /// of the threshold (not statistically significant; increase `--toys` to resolve).
    Inconclusive,
    /// Statistically significant bias ($|\text{median pull}| > \text{pull\_threshold} + 2\,\mathrm{SE}_{\text{med}}$)
    /// or zero converged toys.
    Fail,
}

impl BiasVerdict {
    /// Compact status tag for ASCII tables.
    pub fn as_table_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Inconclusive => "INCONC",
            Self::Fail => "FAIL",
        }
    }

    /// Lower-case JSON string representation.
    pub fn as_json_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Inconclusive => "inconclusive",
            Self::Fail => "fail",
        }
    }
}

/// Summary statistics for one `(truth_label, fit_label, injected_mu)` cell of a bias study.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct BiasCellSummary {
    /// Label of the generating truth PDF combination.
    pub truth_label: String,
    /// Label of the fitting model (`"envelope"` or a fixed candidate combination label).
    pub fit_label: String,
    /// Injected true signal strength $\mu_{\text{inj}}$.
    pub injected_mu: f64,
    /// Number of toys with finite global and constrained envelope fits (denominator for coverage and bias).
    pub n_converged: usize,
    /// Total number of toys generated for this cell.
    pub n_toys: usize,
    /// Number of converged toys whose best-fit POI $\hat\mu$ sat on a finite POI bound (`REV-12`).
    pub n_at_poi_bound: usize,
    /// Number of converged toys with finite coverage where no one-sided $1\sigma$ crossing toward
    /// $\mu_{\mathrm{inj}}$ existed inside the POI range (included in coverage, excluded from pulls, `REV-12`).
    pub n_no_crossing: usize,
    /// Sample mean of pulls $(\hat\mu - \mu_{\text{inj}}) / \sigma_{\hat\mu}$.
    /// For `"envelope"` cells, uses the true asymmetric 1σ envelope error toward $\mu_{\text{inj}}$ (`PAR-05`).
    pub mean_pull: f64,
    /// Standard error of `mean_pull`: $\sigma_{\text{pull}} / \sqrt{N_{\text{conv}}}$ (`PAR-06`).
    pub mean_pull_err: f64,
    /// Sample median of pulls $(\hat\mu - \mu_{\text{inj}}) / \sigma_{\hat\mu}$.
    /// For `"envelope"` cells, uses the true asymmetric 1σ envelope error toward $\mu_{\text{inj}}$ (`PAR-05`).
    pub median_pull: f64,
    /// Asymptotic standard error of the median pull:
    /// $\sqrt{\pi/2} \cdot \text{pull\_width} / \sqrt{N_{\text{conv}}} \approx 1.2533 \cdot \sigma_{\text{pull}} / \sqrt{N}$
    /// (`PAR-06`).
    pub median_pull_se: f64,
    /// Alias of [`Self::median_pull_se`] for uniform `*_err` naming across all summaries (`PAR-06`).
    pub median_pull_err: f64,
    /// Sample standard deviation of pulls.
    pub pull_width: f64,
    /// Asymptotic standard error of `pull_width` (fourth-moment / kurtosis-adjusted SE of sample SD,
    /// falling back to $\sigma_{\text{pull}} / \sqrt{2(N_{\text{conv}} - 1)}$ when $N < 4$, `PAR-06`).
    pub pull_width_err: f64,
    /// Mean raw signal-strength bias $\langle \hat\mu - \mu_{\text{inj}} \rangle$.
    pub mean_bias_mu: f64,
    /// Standard error of raw signal-strength bias `mean_bias_mu`: $\sigma_{\text{bias}} / \sqrt{N_{\text{conv}}}$ (`PAR-06`).
    pub bias_err: f64,
    /// Empirical 68% coverage. For `"envelope"` cells, computed from the exact constrained
    /// envelope test $2(\mathrm{NLL}_{\text{env}}(\mu_{\text{inj}}) - \mathrm{NLL}_{\text{env}}(\hat\mu)) \le 1.0$ (`PAR-05`).
    pub coverage_68: f64,
    /// Exact binomial standard error on `coverage_68` (with 68.3% Clopper–Pearson boundary guard when $k \in \{0, N\}$, `PAR-06`).
    pub coverage_68_err: f64,
    /// Empirical 95% coverage. For `"envelope"` cells, computed from the exact constrained
    /// envelope test $2(\mathrm{NLL}_{\text{env}}(\mu_{\text{inj}}) - \mathrm{NLL}_{\text{env}}(\hat\mu)) \le 3.8415$ (`PAR-05`).
    pub coverage_95: f64,
    /// Exact binomial standard error on `coverage_95` (with 68.3% Clopper–Pearson boundary guard when $k \in \{0, N\}$, `PAR-06`).
    pub coverage_95_err: f64,
    /// Profile-likelihood envelope 68% coverage (`coverage_68` for `"envelope"` cells, `PAR-05`).
    pub envelope_coverage_68: f64,
    /// Standard error on `envelope_coverage_68` (`PAR-05`, `PAR-06`).
    pub envelope_coverage_68_err: f64,
    /// Profile-likelihood envelope median pull (`median_pull` for `"envelope"` cells, `PAR-05`).
    pub envelope_median_pull: f64,
    /// Profile-likelihood envelope mean pull (`mean_pull` for `"envelope"` cells, `PAR-05`).
    pub envelope_mean_pull: f64,
    /// Standard error on `envelope_mean_pull` (`PAR-05`, `PAR-06`).
    pub envelope_mean_pull_err: f64,
    /// Diagnostic winning-candidate Hesse median pull (equals `median_pull` for fixed-combo cells;
    /// lets `"envelope"` cells be compared directly against the naive winner-Hesse approximation, `PAR-05`).
    pub hesse_median_pull: f64,
    /// Diagnostic winning-candidate Hesse 68% coverage (equals `coverage_68` for fixed-combo cells, `PAR-05`).
    pub hesse_coverage_68: f64,
    /// Exact binomial standard error on `hesse_coverage_68` (`PAR-06`).
    pub hesse_coverage_68_err: f64,
    /// Three-state statistical verdict (`Pass`, `Inconclusive`, `Fail`) incorporating `median_pull_se` (`PAR-06`).
    pub verdict: BiasVerdict,
    /// `true` iff `|median_pull| > pull_threshold + 2 * median_pull_se` (statistically significant exceedance, `PAR-06`).
    pub statistically_significant_bias: bool,
    /// `true` iff `verdict == BiasVerdict::Pass` (`Inconclusive` and `Fail` both give `false`, `REV-27`).
    pub passed: bool,
    /// All per-toy pulls $(\hat\mu - \mu_{\text{inj}}) / \sigma_{\hat\mu}$ with a defined $\sigma_{\hat\mu}$,
    /// in toy-index order.
    pub pulls: Vec<f64>,
}

/// Aggregated result of [`run_bias_study`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct BiasStudyResult {
    /// Primary POI name (e.g., `"r"`).
    pub poi: String,
    /// Bias pass criterion on $|\text{median pull}|$ used to evaluate `verdict` / `passed`.
    pub pull_threshold: f64,
    /// All evaluated `(truth, fit, injected_mu)` cells.
    pub cells: Vec<BiasCellSummary>,
    /// Three-state overall verdict across `"envelope"` cells (or all cells if no `"envelope"` cells
    /// exist): `Pass` iff all cells `Pass`, `Fail` if any cell `Fail`, else `Inconclusive` (`REV-27`).
    pub overall_verdict: BiasVerdict,
    /// `true` iff `overall_verdict == BiasVerdict::Pass` (`REV-27`).
    pub all_passed: bool,
    /// Diagnostic warnings (e.g., low toy count where `median_pull_se > pull_threshold / 3`, `PAR-06`,
    /// or toys hitting POI bounds / truncated crossings, `REV-12`).
    pub warnings: Vec<String>,
}

impl BiasStudyResult {
    /// Serialize the complete bias study (including per-cell pull arrays) to RFC 8259 JSON.
    pub fn to_json(&self) -> String {
        let opt_num = |v: f64| -> Value {
            if v.is_finite() {
                json!(v)
            } else {
                Value::Null
            }
        };
        let cells_json: Vec<Value> = self
            .cells
            .iter()
            .map(|c| {
                let mut obj = Map::new();
                obj.insert("truth_label".into(), json!(c.truth_label));
                obj.insert("fit_label".into(), json!(c.fit_label));
                obj.insert("injected_mu".into(), opt_num(c.injected_mu));
                obj.insert("n_converged".into(), json!(c.n_converged));
                obj.insert("n_toys".into(), json!(c.n_toys));
                obj.insert("n_at_poi_bound".into(), json!(c.n_at_poi_bound));
                obj.insert("n_no_crossing".into(), json!(c.n_no_crossing));
                obj.insert("mean_pull".into(), opt_num(c.mean_pull));
                obj.insert("mean_pull_err".into(), opt_num(c.mean_pull_err));
                obj.insert("median_pull".into(), opt_num(c.median_pull));
                obj.insert("median_pull_se".into(), opt_num(c.median_pull_se));
                obj.insert("median_pull_err".into(), opt_num(c.median_pull_err));
                obj.insert("pull_width".into(), opt_num(c.pull_width));
                obj.insert("pull_width_err".into(), opt_num(c.pull_width_err));
                obj.insert("mean_bias_mu".into(), opt_num(c.mean_bias_mu));
                obj.insert("bias_err".into(), opt_num(c.bias_err));
                obj.insert("coverage_68".into(), opt_num(c.coverage_68));
                obj.insert("coverage_68_err".into(), opt_num(c.coverage_68_err));
                obj.insert("coverage_95".into(), opt_num(c.coverage_95));
                obj.insert("coverage_95_err".into(), opt_num(c.coverage_95_err));
                obj.insert(
                    "envelope_coverage_68".into(),
                    opt_num(c.envelope_coverage_68),
                );
                obj.insert(
                    "envelope_coverage_68_err".into(),
                    opt_num(c.envelope_coverage_68_err),
                );
                obj.insert(
                    "envelope_median_pull".into(),
                    opt_num(c.envelope_median_pull),
                );
                obj.insert("envelope_mean_pull".into(), opt_num(c.envelope_mean_pull));
                obj.insert(
                    "envelope_mean_pull_err".into(),
                    opt_num(c.envelope_mean_pull_err),
                );
                obj.insert("hesse_median_pull".into(), opt_num(c.hesse_median_pull));
                obj.insert("hesse_coverage_68".into(), opt_num(c.hesse_coverage_68));
                obj.insert(
                    "hesse_coverage_68_err".into(),
                    opt_num(c.hesse_coverage_68_err),
                );
                obj.insert("verdict".into(), json!(c.verdict.as_json_str()));
                obj.insert(
                    "statistically_significant_bias".into(),
                    json!(c.statistically_significant_bias),
                );
                obj.insert("passed".into(), json!(c.passed));
                obj.insert(
                    "pulls".into(),
                    Value::Array(c.pulls.iter().map(|&p| opt_num(p)).collect()),
                );
                Value::Object(obj)
            })
            .collect();

        let root = json!({
            "poi": self.poi,
            "pull_threshold": opt_num(self.pull_threshold),
            "overall_verdict": self.overall_verdict.as_json_str(),
            "all_passed": self.all_passed,
            "warnings": self.warnings,
            "cells": cells_json,
        });
        serde_json::to_string_pretty(&root).unwrap_or_else(|_| "{}".to_string())
    }

    /// Format a crisp human-readable ASCII summary table of all bias-study cells.
    pub fn summary_table(&self) -> String {
        let mut lines = Vec::with_capacity(self.cells.len() + self.warnings.len() + 4);
        lines.push(format!(
            "{:<18} {:<18} {:>7} {:>9} {:>10} {:>17} {:>8} {:>9} {:>7} {:>7}",
            "Truth",
            "Fit",
            "mu_inj",
            "Conv",
            "MeanPull",
            "MedPull +/- SE",
            "Width",
            "MeanBias",
            "Cov68",
            "Status"
        ));
        lines.push("-".repeat(120));
        for c in &self.cells {
            let med_str = if c.median_pull_se.is_finite() {
                format!("{:>+7.3} +/- {:<5.3}", c.median_pull, c.median_pull_se)
            } else {
                format!("{:>+17.4}", c.median_pull)
            };
            lines.push(format!(
                "{:<18} {:<18} {:>7.2} {:>4}/{:<4} {:>+10.4} {:>17} {:>8.3} {:>+9.4} {:>6.1}% {:>7}",
                truncate_label(&c.truth_label, 18),
                truncate_label(&c.fit_label, 18),
                c.injected_mu,
                c.n_converged,
                c.n_toys,
                c.mean_pull,
                med_str,
                c.pull_width,
                c.mean_bias_mu,
                c.coverage_68 * 100.0,
                c.verdict.as_table_str()
            ));
        }
        let overall_tag = match self.overall_verdict {
            BiasVerdict::Pass => "PASS",
            BiasVerdict::Inconclusive => "INCONCLUSIVE",
            BiasVerdict::Fail => "FAIL",
        };
        lines.push(format!(
            "Overall envelope bias check (|median pull| < {:.2}): {}",
            self.pull_threshold, overall_tag
        ));
        for w in &self.warnings {
            lines.push(format!("  warning: {w}"));
        }
        lines.join("\n")
    }
}

fn truncate_label(s: &str, max_len: usize) -> String {
    if s.chars().count() <= max_len {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_len.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

/// Extract `(r_hat, r_err)` from a [`FitResult`] for parameter `poi_name` at index `poi_idx`.
fn extract_poi_val_err(fit: &FitResult, poi_name: &str, poi_idx: usize) -> Option<(f64, f64)> {
    if !fit.converged || !fit.nll.is_finite() {
        return None;
    }
    let val = fit.point.get(poi_idx).copied()?;
    let free_pos = fit.names.iter().position(|n| n == poi_name)?;
    let err = fit.errors.get(free_pos).copied()?;
    if val.is_finite() && err.is_finite() && err > 0.0 {
        Some((val, err))
    } else {
        None
    }
}

/// Per-toy sample for bias-study aggregation (`REV-12`).
///
/// Coverage (`covered_68`, `covered_95`) and `bias_mu` are recorded for EVERY toy with finite
/// envelope fits; `pull` is `Some` whenever a one-sided 1σ crossing toward `mu_inj` exists
/// (including toys whose `r_hat` sits on a POI bound, using the interior-side crossing!).
#[derive(Debug, Clone, Copy)]
struct BiasSample {
    bias_mu: f64,
    pull: Option<f64>,
    covered_68: bool,
    covered_95: bool,
    hesse_pull: Option<f64>,
    hesse_cov: Option<bool>,
    at_poi_bound: bool,
    no_crossing: bool,
}

/// Returns `true` iff `r_hat` sits within tolerance of a finite POI bound `(lo_b, hi_b)`.
#[inline]
fn is_at_poi_bound(r_hat: f64, lo_b: f64, hi_b: f64) -> bool {
    let span = if lo_b.is_finite() && hi_b.is_finite() && hi_b > lo_b {
        hi_b - lo_b
    } else {
        1.0
    };
    let tol = 1e-6 * span.max(1.0);
    (lo_b.is_finite() && (r_hat - lo_b).abs() <= tol)
        || (hi_b.is_finite() && (hi_b - r_hat).abs() <= tol)
}

/// Compute exact binomial standard error for coverage count `k` out of `n`, using the exact
/// 68.27% Clopper–Pearson boundary half-width when `k == 0` or `k == n` so coverage SE never
/// falsely collapses to zero at small toy counts (`PAR-06`).
fn binomial_coverage_se(k: usize, n: usize) -> f64 {
    if n == 0 {
        return f64::NAN;
    }
    let nf = n as f64;
    if k == 0 || k >= n {
        1.0 - (1.0 - 0.682_689_492_137_086_f64).powf(1.0 / nf)
    } else {
        let p = (k as f64) / nf;
        let v = p * (1.0 - p) / nf;
        if v > 0.0 {
            v.sqrt()
        } else {
            0.0
        }
    }
}

/// Find a one-sided 1σ crossing `f(x) = 2*DeltaNLL(x) - 1 = 0` from `r_hat` toward `mu_inj`,
/// given `f_inj = f(mu_inj)`. Handles interior points, toys with `r_hat` on a POI bound (via the
/// interior-side crossing without needing Hesse error), and infeasible positivity walls (`NaN`)
/// via inward bisection (`REV-12`).
#[allow(clippy::too_many_arguments)]
fn find_one_sided_crossing_sigma(
    r_hat: f64,
    mu_inj: f64,
    f_inj: f64,
    step_scale: f64,
    lo_b: f64,
    hi_b: f64,
    eval_delta_minus_1: &impl Fn(f64) -> f64,
) -> Option<f64> {
    let target_2dnll = 2.0 * DELTA_NLL_1SIGMA; // 1.0
    let delta_inj = f_inj + target_2dnll;
    let dir = if mu_inj < r_hat { -1.0 } else { 1.0 };
    let bound = if dir < 0.0 { lo_b } else { hi_b };
    let xtol = 1e-3 * step_scale.max(1e-6);

    let mut f_cache: Vec<(f64, f64)> = vec![(r_hat, -target_2dnll), (mu_inj, f_inj)];

    let bracket: Option<(f64, f64)> = if f_inj >= 0.0 {
        if f_inj <= 1e-4 {
            let sigma_env = (mu_inj - r_hat).abs();
            return (sigma_env.is_finite() && sigma_env > 0.0).then_some(sigma_env);
        }
        // Bracketed strictly between r_hat (f = -1) and mu_inj (f > 0).
        let mut x_in = r_hat;
        let mut x_out = mu_inj;
        let x_guess = r_hat + (mu_inj - r_hat) / (delta_inj / target_2dnll).sqrt().max(1.0 + 1e-6);
        if (x_guess - x_in).abs() > xtol && (x_out - x_guess).abs() > xtol {
            let fg = eval_delta_minus_1(x_guess);
            if fg.is_finite() {
                f_cache.push((x_guess, fg));
                if fg.abs() <= 1e-4 {
                    let sigma_env = (x_guess - r_hat).abs();
                    return (sigma_env.is_finite() && sigma_env > 0.0).then_some(sigma_env);
                }
                if fg < 0.0 {
                    x_in = x_guess;
                } else {
                    x_out = x_guess;
                }
            }
        }
        Some((x_in.min(x_out), x_in.max(x_out)))
    } else {
        // mu_inj is inside the 1-sigma interval (f_inj < 0); step outward beyond mu_inj.
        let mut x_in = mu_inj;
        let mut step = step_scale.max((r_hat - mu_inj).abs() * 1.25).max(1e-3);
        let mut found = None;
        for iter in 0..16 {
            let dist = if iter == 0 { 1.15 * step } else { step };
            let raw_x = r_hat + dir * dist;
            let x_try = if dir < 0.0 {
                raw_x.max(bound)
            } else {
                raw_x.min(bound)
            };
            if (x_try - x_in).abs() <= 1e-12 * (1.0 + x_in.abs()) {
                break;
            }
            let ft = eval_delta_minus_1(x_try);
            if ft.is_finite() {
                f_cache.push((x_try, ft));
                if ft >= 0.0 {
                    found = Some((x_in.min(x_try), x_in.max(x_try)));
                    break;
                }
                x_in = x_try;
                if (dir < 0.0 && x_try <= bound) || (dir > 0.0 && x_try >= bound) {
                    break;
                }
                step *= 2.0;
            } else {
                // Positivity wall / infeasible PDF between x_in and x_try: bisect inward to locate
                // the innermost finite point with ft >= 0 instead of stepping deeper into NaN.
                let mut bad = x_try;
                for _ in 0..16 {
                    let mid = 0.5 * (x_in + bad);
                    if (mid - x_in).abs() <= xtol {
                        break;
                    }
                    let fm = eval_delta_minus_1(mid);
                    if fm.is_finite() {
                        f_cache.push((mid, fm));
                        if fm >= 0.0 {
                            found = Some((x_in.min(mid), x_in.max(mid)));
                            break;
                        }
                        x_in = mid;
                    } else {
                        bad = mid;
                    }
                }
                break;
            }
        }
        found
    };

    let (a, b) = bracket?;
    let mut f_wrap = |x: f64| -> f64 {
        if let Some(&(_, v)) = f_cache.iter().find(|&&(cx, _)| cx == x) {
            return v;
        }
        let v = eval_delta_minus_1(x);
        f_cache.push((x, v));
        v
    };
    let x_cross = brentq(&mut f_wrap, a, b, xtol, 1e-3, 16)
        .ok()
        .unwrap_or(0.5 * (a + b));
    let sigma_env = (x_cross - r_hat).abs();
    (sigma_env.is_finite() && sigma_env > 0.0).then_some(sigma_env)
}

/// Compute the true discrete-envelope asymmetric pull and exact 68% & 95% envelope coverage for one toy
/// (`PAR-05`, `REV-12`):
/// - Coverage (`2 * (NLL_env(mu_inj) - NLL_env(r_hat)) <= 1.0` / `<= 3.8415`) is ALWAYS computed
///   for every toy with finite envelope fits — NEVER dropped when `r_hat` sits on a POI bound or a
///   1σ crossing hits a bound!
/// - Pulls keep toys with `r_hat` on a POI bound via the interior-side 1σ envelope crossing
///   (without requiring Hesse error), and set `no_crossing = true` / `pull = None` only when no
///   1σ crossing exists inside the POI range.
#[allow(clippy::too_many_arguments)]
fn compute_envelope_toy_sample(
    toy_model: &DiscreteModel,
    poi_name: &str,
    poi_idx: usize,
    mu_inj: f64,
    r_hat: f64,
    hesse_err: Option<f64>,
    min_pen_nll: f64,
    best_point: &[f64],
    strategy: EnvelopeStrategy,
    fit_opts_fast: &ParametricFitOptions,
) -> Option<BiasSample> {
    if !r_hat.is_finite() || !min_pen_nll.is_finite() {
        return None;
    }

    let (lo_b, hi_b) = toy_model.base.bounds[poi_idx];
    let at_poi_bound = is_at_poi_bound(r_hat, lo_b, hi_b);
    let span = if lo_b.is_finite() && hi_b.is_finite() && hi_b > lo_b {
        hi_b - lo_b
    } else {
        1.0
    };
    let step_scale = hesse_err
        .filter(|e| e.is_finite() && *e > 0.0)
        .unwrap_or_else(|| (0.05 * span).clamp(1e-3, 1.0));

    let bias = r_hat - mu_inj;
    let (hesse_pull, hesse_cov) = match hesse_err {
        Some(e) if e.is_finite() && e > 0.0 => (Some(bias / e), Some(bias.abs() <= e)),
        _ => (None, None),
    };

    if bias.abs() <= 1e-12 * (1.0 + step_scale) {
        return Some(BiasSample {
            bias_mu: bias,
            pull: Some(0.0),
            covered_68: true,
            covered_95: true,
            hesse_pull,
            hesse_cov,
            at_poi_bound,
            no_crossing: false,
        });
    }

    let target_2dnll = 2.0 * DELTA_NLL_1SIGMA; // 1.0 on 2*DeltaNLL (0.5 on DeltaNLL)
    let target_2dnll_95 = 2.0 * DELTA_NLL_95_1D; // 3.8414588 on 2*DeltaNLL
    let eval_delta_minus_1 = |x: f64| -> f64 {
        let fixed = [(poi_name.to_string(), x)];
        match fit_discrete_with(
            toy_model,
            &fixed,
            Some(best_point),
            fit_opts_fast,
            strategy,
            &crate::quiet,
        ) {
            Ok(res) if res.penalized_nll.is_finite() => {
                (2.0 * (res.penalized_nll - min_pen_nll)).max(0.0) - target_2dnll
            }
            _ => f64::NAN,
        }
    };

    // 1. Exact 68% and 95% envelope coverage via ONE constrained envelope evaluation at mu_inj.
    let f_inj = eval_delta_minus_1(mu_inj);
    if !f_inj.is_finite() {
        return None;
    }
    let delta_inj = f_inj + target_2dnll;
    let covered_68 = delta_inj <= target_2dnll;
    let covered_95 = delta_inj <= target_2dnll_95;

    // 2. Exact one-sided 1-sigma envelope crossing toward mu_inj (kept even when r_hat is on a bound).
    let sigma_env = find_one_sided_crossing_sigma(
        r_hat,
        mu_inj,
        f_inj,
        step_scale,
        lo_b,
        hi_b,
        &eval_delta_minus_1,
    );
    let (pull, no_crossing) = match sigma_env {
        Some(s) if s.is_finite() && s > 0.0 => (Some(bias / s), false),
        _ => (None, true),
    };

    Some(BiasSample {
        bias_mu: bias,
        pull,
        covered_68,
        covered_95,
        hesse_pull,
        hesse_cov,
        at_poi_bound,
        no_crossing,
    })
}

/// Build a fixed-combo toy sample without dropping bound toys (`REV-12`).
#[allow(clippy::too_many_arguments)]
fn compute_fixed_toy_sample(
    toy_model: &DiscreteModel,
    fit_combo: &[usize],
    fit: &FitResult,
    poi_name: &str,
    poi_idx: usize,
    mu_inj: f64,
    fit_opts_fast: &ParametricFitOptions,
) -> Option<BiasSample> {
    if !fit.nll.is_finite() {
        return None;
    }
    let r_hat = fit.point.get(poi_idx).copied()?;
    if !r_hat.is_finite() {
        return None;
    }
    let (lo_b, hi_b) = toy_model.base.bounds[poi_idx];
    let at_poi_bound = is_at_poi_bound(r_hat, lo_b, hi_b);
    if let Some((_, r_err)) = extract_poi_val_err(fit, poi_name, poi_idx) {
        let bias = r_hat - mu_inj;
        let pull = bias / r_err;
        let cov = bias.abs() <= r_err;
        let cov95 = bias.abs() <= 1.959_963_984_540_054 * r_err;
        return Some(BiasSample {
            bias_mu: bias,
            pull: Some(pull),
            covered_68: cov,
            covered_95: cov95,
            hesse_pull: Some(pull),
            hesse_cov: Some(cov),
            at_poi_bound,
            no_crossing: false,
        });
    }

    // Bound or missing-Hesse fallback: evaluate exact profile coverage at mu_inj and one-sided
    // profile crossing toward mu_inj so bound toys are never dropped from coverage.
    let bias = r_hat - mu_inj;
    let span = if lo_b.is_finite() && hi_b.is_finite() && hi_b > lo_b {
        hi_b - lo_b
    } else {
        1.0
    };
    let step_scale = (0.05 * span).clamp(1e-3, 1.0);
    if bias.abs() <= 1e-12 * (1.0 + step_scale) {
        return Some(BiasSample {
            bias_mu: bias,
            pull: Some(0.0),
            covered_68: true,
            covered_95: true,
            hesse_pull: None,
            hesse_cov: None,
            at_poi_bound,
            no_crossing: false,
        });
    }
    let min_raw_nll = fit.nll;
    let target_2dnll = 2.0 * DELTA_NLL_1SIGMA;
    let target_2dnll_95 = 2.0 * DELTA_NLL_95_1D;
    let eval_delta_minus_1 = |x: f64| -> f64 {
        let fixed = [(poi_name.to_string(), x)];
        match evaluate_combo(
            toy_model,
            fit_combo,
            &fixed,
            Some(&fit.point),
            fit_opts_fast,
        ) {
            Ok(ev) if ev.raw_nll.is_finite() => {
                (2.0 * (ev.raw_nll - min_raw_nll)).max(0.0) - target_2dnll
            }
            _ => f64::NAN,
        }
    };
    let f_inj = eval_delta_minus_1(mu_inj);
    if !f_inj.is_finite() {
        return None;
    }
    let delta_inj = f_inj + target_2dnll;
    let covered_68 = delta_inj <= target_2dnll;
    let covered_95 = delta_inj <= target_2dnll_95;
    let sigma_prof = find_one_sided_crossing_sigma(
        r_hat,
        mu_inj,
        f_inj,
        step_scale,
        lo_b,
        hi_b,
        &eval_delta_minus_1,
    );
    let (pull, no_crossing) = match sigma_prof {
        Some(s) if s.is_finite() && s > 0.0 => (Some(bias / s), false),
        _ => (None, true),
    };
    Some(BiasSample {
        bias_mu: bias,
        pull,
        covered_68,
        covered_95,
        hesse_pull: None,
        hesse_cov: None,
        at_poi_bound,
        no_crossing,
    })
}

fn sample_median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

/// Summarize collected [`BiasSample`]s for one bias-study cell with exact standard errors on EVERY
/// summary metric (`PAR-05`, `PAR-06`, `REV-12`, `REV-27`).
///
/// Coverage (`coverage_68`, `coverage_95`) and `mean_bias_mu` are computed over ALL `n_converged`
/// toys with finite fits; pull statistics are computed over the subset with a defined `sigma_env`
/// (`n_converged - n_no_crossing`). `Inconclusive` sets `passed = false` (`REV-27`).
fn summarize_bias_cell(
    truth_label: String,
    fit_label: String,
    injected_mu: f64,
    n_toys: usize,
    samples: Vec<BiasSample>,
    pull_threshold: f64,
) -> BiasCellSummary {
    let n_converged = samples.len();
    if n_converged == 0 {
        return BiasCellSummary {
            truth_label,
            fit_label,
            injected_mu,
            n_converged: 0,
            n_toys,
            n_at_poi_bound: 0,
            n_no_crossing: 0,
            mean_pull: f64::NAN,
            mean_pull_err: f64::NAN,
            median_pull: f64::NAN,
            median_pull_se: f64::NAN,
            median_pull_err: f64::NAN,
            pull_width: f64::NAN,
            pull_width_err: f64::NAN,
            mean_bias_mu: f64::NAN,
            bias_err: f64::NAN,
            coverage_68: 0.0,
            coverage_68_err: f64::NAN,
            coverage_95: 0.0,
            coverage_95_err: f64::NAN,
            envelope_coverage_68: 0.0,
            envelope_coverage_68_err: f64::NAN,
            envelope_median_pull: f64::NAN,
            envelope_mean_pull: f64::NAN,
            envelope_mean_pull_err: f64::NAN,
            hesse_median_pull: f64::NAN,
            hesse_coverage_68: 0.0,
            hesse_coverage_68_err: f64::NAN,
            verdict: BiasVerdict::Fail,
            statistically_significant_bias: false,
            passed: false,
            pulls: Vec::new(),
        };
    }

    let nf = n_converged as f64;
    let n_at_poi_bound = samples.iter().filter(|s| s.at_poi_bound).count();
    let n_no_crossing = samples.iter().filter(|s| s.no_crossing).count();

    let biases: Vec<f64> = samples.iter().map(|s| s.bias_mu).collect();
    let pulls: Vec<f64> = samples.iter().filter_map(|s| s.pull).collect();
    let hesse_pulls: Vec<f64> = samples.iter().filter_map(|s| s.hesse_pull).collect();
    let hesse_covs: Vec<bool> = samples.iter().filter_map(|s| s.hesse_cov).collect();

    let mean_bias_mu = biases.iter().sum::<f64>() / nf;
    let n_cov68 = samples.iter().filter(|s| s.covered_68).count();
    let coverage_68 = n_cov68 as f64 / nf;
    let coverage_68_err = binomial_coverage_se(n_cov68, n_converged);
    let n_cov95 = samples.iter().filter(|s| s.covered_95).count();
    let coverage_95 = n_cov95 as f64 / nf;
    let coverage_95_err = binomial_coverage_se(n_cov95, n_converged);

    let (hesse_coverage_68, hesse_coverage_68_err) = if hesse_covs.is_empty() {
        (f64::NAN, f64::NAN)
    } else {
        let nh = hesse_covs.len();
        let kh = hesse_covs.iter().filter(|&&c| c).count();
        (kh as f64 / (nh as f64), binomial_coverage_se(kh, nh))
    };
    let hesse_median_pull = sample_median(&hesse_pulls);

    let n_pulls = pulls.len();
    let npf = n_pulls as f64;
    let mean_pull = if n_pulls > 0 {
        pulls.iter().sum::<f64>() / npf
    } else {
        f64::NAN
    };
    let median_pull = sample_median(&pulls);

    let (pull_width, pull_width_err) = if n_pulls >= 2 {
        let var: f64 = pulls.iter().map(|&p| (p - mean_pull).powi(2)).sum::<f64>() / (npf - 1.0);
        let sd = var.max(0.0).sqrt();
        let se_sd = if n_pulls >= 4 && sd > 1e-15 {
            let mu4: f64 = pulls.iter().map(|&p| (p - mean_pull).powi(4)).sum::<f64>() / npf;
            let var_s2 = (mu4 - ((npf - 3.0) / (npf - 1.0)) * var * var) / npf;
            if var_s2 > 0.0 && var_s2.is_finite() {
                var_s2.sqrt() / (2.0 * sd)
            } else {
                sd / (2.0 * (npf - 1.0)).sqrt()
            }
        } else {
            sd / (2.0 * (npf - 1.0)).sqrt()
        };
        (sd, se_sd)
    } else if n_pulls == 1 {
        (0.0, f64::NAN)
    } else {
        (f64::NAN, f64::NAN)
    };

    let mean_pull_err = if n_pulls >= 2 && pull_width.is_finite() {
        pull_width / npf.sqrt()
    } else {
        f64::NAN
    };

    let bias_err = if n_converged >= 2 {
        let var_b: f64 = biases
            .iter()
            .map(|&b| (b - mean_bias_mu).powi(2))
            .sum::<f64>()
            / (nf - 1.0);
        if var_b > 0.0 && var_b.is_finite() {
            (var_b / nf).sqrt()
        } else {
            0.0
        }
    } else {
        f64::NAN
    };

    // Asymptotic standard error of the median pull: sqrt(pi / 2) * pull_width / sqrt(N_pulls) (`PAR-06`).
    const SQRT_PI_OVER_2: f64 = 1.253_314_137_315_500_1;
    let median_pull_se = if n_pulls >= 2 && pull_width.is_finite() {
        SQRT_PI_OVER_2 * pull_width / npf.sqrt()
    } else {
        f64::NAN
    };
    let median_pull_err = median_pull_se;

    // REV-27: `passed` is true ONLY for `BiasVerdict::Pass` (`Inconclusive` -> `passed = false`).
    let (verdict, statistically_significant_bias) = if !median_pull.is_finite() {
        (BiasVerdict::Fail, false)
    } else if median_pull_se.is_finite() {
        if median_pull.abs() > pull_threshold + 2.0 * median_pull_se {
            (BiasVerdict::Fail, true)
        } else if median_pull.abs() >= pull_threshold {
            (BiasVerdict::Inconclusive, false)
        } else {
            (BiasVerdict::Pass, false)
        }
    } else if median_pull.abs() < pull_threshold {
        (BiasVerdict::Pass, false)
    } else {
        (BiasVerdict::Fail, true)
    };
    let passed = verdict == BiasVerdict::Pass;

    BiasCellSummary {
        truth_label,
        fit_label,
        injected_mu,
        n_converged,
        n_toys,
        n_at_poi_bound,
        n_no_crossing,
        mean_pull,
        mean_pull_err,
        median_pull,
        median_pull_se,
        median_pull_err,
        pull_width,
        pull_width_err,
        mean_bias_mu,
        bias_err,
        coverage_68,
        coverage_68_err,
        coverage_95,
        coverage_95_err,
        envelope_coverage_68: coverage_68,
        envelope_coverage_68_err: coverage_68_err,
        envelope_median_pull: median_pull,
        envelope_mean_pull: mean_pull,
        envelope_mean_pull_err: mean_pull_err,
        hesse_median_pull,
        hesse_coverage_68,
        hesse_coverage_68_err,
        verdict,
        statistically_significant_bias,
        passed,
        pulls,
    }
}

/// Typed variant of [`run_bias_study`] returning [`EngineResult`].
pub fn run_bias_study_typed(
    model: &DiscreteModel,
    cfg: &BiasStudyConfig,
    log: &dyn Fn(&str),
) -> EngineResult<BiasStudyResult> {
    model
        .validate()
        .map_err(|e| EngineError::invalid_argument("run_bias_study", e))?;
    if cfg.n_toys == 0 {
        return Err(EngineError::invalid_argument(
            "run_bias_study",
            "n_toys must be >= 1",
        ));
    }
    if cfg.injected_signals.is_empty() {
        return Err(EngineError::invalid_argument(
            "run_bias_study",
            "injected_signals must not be empty",
        ));
    }
    if cfg.injected_signals.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::invalid_argument(
            "run_bias_study",
            "all injected_signals must be finite",
        ));
    }
    if !cfg.pull_threshold.is_finite() || cfg.pull_threshold <= 0.0 {
        return Err(EngineError::invalid_argument(
            "run_bias_study",
            format!(
                "pull_threshold must be finite > 0, got {}",
                cfg.pull_threshold
            ),
        ));
    }
    let _ = model
        .base
        .primary_poi()
        .map_err(|e| EngineError::invalid_argument("run_bias_study", e))?;
    for tc in &cfg.truth_combos {
        let _ = model
            .penalty(tc)
            .map_err(|e| EngineError::invalid_argument("run_bias_study", e))?;
    }
    run_bias_study(model, cfg, log).map_err(|e| EngineError::non_convergence("run_bias_study", e))
}

/// Run a single-command discrete-profiling bias study (`G2.06` + `REV-STAT-13`):
/// 1. Fits each truth PDF combination to data (at $r = 0$, falling back to best-fit if needed) to
///    obtain realistic background parameters;
/// 2. Injects each $\mu_{\text{inj}} \in \text{cfg.injected\_signals}$ and generates `cfg.n_toys`
///    bit-reproducible frequentist toys in parallel (`rayon`) via SplitMix64 per-toy seeds;
/// 3. Fits the discrete envelope (and, when `cfg.fit_fixed_combos` is `true`, every fixed candidate
///    combination) to each toy;
/// 4. Computes pull $(\hat\mu - \mu_{\text{inj}}) / \sigma_{\hat\mu}$, mean/median pull, pull
///    width, mean bias, empirical 68% coverage, and CMS pass/fail status against `cfg.pull_threshold`.
pub fn run_bias_study(
    model: &DiscreteModel,
    cfg: &BiasStudyConfig,
    log: &dyn Fn(&str),
) -> Result<BiasStudyResult, String> {
    model.validate()?;
    if cfg.n_toys == 0 {
        return Err("run_bias_study: n_toys must be >= 1".into());
    }
    if cfg.injected_signals.is_empty() {
        return Err("run_bias_study: injected_signals must not be empty".into());
    }
    if cfg.injected_signals.iter().any(|v| !v.is_finite()) {
        return Err("run_bias_study: all injected_signals must be finite".into());
    }
    if !cfg.pull_threshold.is_finite() || cfg.pull_threshold <= 0.0 {
        return Err(format!(
            "run_bias_study: pull_threshold must be finite > 0, got {}",
            cfg.pull_threshold
        ));
    }

    let poi_idx = model.base.primary_poi()?;
    let poi_name = model.base.names[poi_idx].clone();
    let all_fit_combos = model.enumerate_combinations();
    let truth_combos = if cfg.truth_combos.is_empty() {
        all_fit_combos.clone()
    } else {
        for tc in &cfg.truth_combos {
            let _ = model.penalty(tc)?;
        }
        cfg.truth_combos.clone()
    };

    let fit_opts_cov = ParametricFitOptions {
        compute_covariance: true,
        ..ParametricFitOptions::default()
    };
    let fit_opts_fast = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };
    let reuse_fixed_for_envelope = cfg.fit_fixed_combos
        && matches!(
            cfg.strategy.resolve(all_fit_combos.len()),
            EnvelopeStrategy::Exhaustive
        );

    let mut cells = Vec::new();

    for (t_idx, truth_combo) in truth_combos.iter().enumerate() {
        let truth_label = model.combo_label(truth_combo);

        // Fit truth combination to data at r = 0 to anchor realistic background parameters.
        let bonly_eval = evaluate_combo(
            model,
            truth_combo,
            &[(poi_name.clone(), 0.0)],
            None,
            &fit_opts_fast,
        )?;
        let base_truth_point = if bonly_eval.fit.nll.is_finite() {
            bonly_eval.fit.point
        } else {
            let uncond = evaluate_combo(model, truth_combo, &[], None, &fit_opts_fast)?;
            if uncond.fit.nll.is_finite() {
                uncond.fit.point
            } else {
                model.base.nominal(0.0)
            }
        };

        // Estimate POI uncertainty scale for this truth combination so toy-fit POI bounds can be
        // widened symmetrically around every injected `mu_inj` whenever a bound lies within 5*sigma
        // (`REV-12`).
        let sigma_est: Option<f64> = {
            let mut probe = model.clone();
            let (lo, hi) = probe.base.bounds[poi_idx];
            if lo.is_finite() && lo >= -1.0 {
                probe.base.bounds[poi_idx].0 = lo - 10.0;
            }
            if hi.is_finite() && hi <= 1.0 {
                probe.base.bounds[poi_idx].1 = hi + 10.0;
            }
            evaluate_combo(
                &probe,
                truth_combo,
                &[],
                Some(&base_truth_point),
                &fit_opts_cov,
            )
            .ok()
            .and_then(|ev| extract_poi_val_err(&ev.fit, &poi_name, poi_idx))
            .map(|(_, err)| err)
        };

        for (m_idx, &mu_inj) in cfg.injected_signals.iter().enumerate() {
            let mut gen_params = base_truth_point.clone();
            gen_params[poi_idx] = mu_inj;

            // REV-12: widen toy-fit POI bounds symmetrically around `mu_inj` whenever either bound
            // lies within `max(5 * sigma_est, 5.0, 5.0 * |mu_inj|)` of `mu_inj`, eliminating
            // bound-dependent truncation bias and verdict flips (e.g. Combine's default r in [0, 20]
            // at `--inject 0,1`).
            let mut fit_template = model.clone();
            let floor_margin = 5.0_f64.max(5.0 * mu_inj.abs());
            let min_margin = match sigma_est {
                Some(s) if s.is_finite() && s > 0.0 => (5.0 * s).max(floor_margin),
                _ => floor_margin,
            };
            let expand_margin = match sigma_est {
                Some(s) if s.is_finite() && s > 0.0 => (10.0 * s).max(10.0).max(2.0 * floor_margin),
                _ => 10.0_f64.max(2.0 * floor_margin),
            };
            if fit_template.base.bounds[poi_idx].0 > mu_inj - min_margin {
                fit_template.base.bounds[poi_idx].0 = fit_template.base.bounds[poi_idx]
                    .0
                    .min(mu_inj - expand_margin);
            }
            if fit_template.base.bounds[poi_idx].1 < mu_inj + min_margin {
                fit_template.base.bounds[poi_idx].1 = fit_template.base.bounds[poi_idx]
                    .1
                    .max(mu_inj + expand_margin);
            }

            // Per-toy parallel generation + fitting.
            // Each toy returns `(envelope_sample, fixed_combo_samples)`.
            // Toy fits start neutrally (`None`, i.e., `toy_model.base.initial`) rather than peeking
            // at `gen_params` (`PAR-05`), and `"envelope"` cells measure true discrete-envelope
            // 68% coverage and asymmetric 1-sigma envelope pull.
            type ToyOutcome = (Option<BiasSample>, Vec<Option<BiasSample>>);
            let outcomes: Vec<ToyOutcome> = (0..cfg.n_toys)
                .into_par_iter()
                .map(|toy_idx| -> Result<ToyOutcome, String> {
                    let toy_seed = derive_toy_seed(cfg.seed, t_idx, m_idx, toy_idx);
                    let mut rng = Rng::new(toy_seed);
                    let toy_model =
                        fit_template.with_toy_from(truth_combo, &gen_params, &mut rng)?;

                    let mut fixed_samples = if cfg.fit_fixed_combos {
                        vec![None; all_fit_combos.len()]
                    } else {
                        Vec::new()
                    };

                    let env_sample = if reuse_fixed_for_envelope {
                        // Fit every candidate combination once (with covariance) and take exact envelope winner.
                        let mut best_pen = f64::INFINITY;
                        let mut best_combo_idx: Option<usize> = None;
                        let mut best_r_hat: Option<f64> = None;
                        let mut best_hesse_err: Option<f64> = None;
                        let mut best_point: Option<Vec<f64>> = None;

                        for (c_idx, fit_combo) in all_fit_combos.iter().enumerate() {
                            let ev =
                                evaluate_combo(&toy_model, fit_combo, &[], None, &fit_opts_cov)?;
                            fixed_samples[c_idx] = compute_fixed_toy_sample(
                                &toy_model,
                                fit_combo,
                                &ev.fit,
                                &poi_name,
                                poi_idx,
                                mu_inj,
                                &fit_opts_fast,
                            );
                            let better = match best_combo_idx {
                                None => ev.penalized_nll.is_finite(),
                                Some(b_idx) => is_better_combo(
                                    ev.penalized_nll,
                                    &ev.combo,
                                    best_pen,
                                    &all_fit_combos[b_idx],
                                ),
                            };
                            if better {
                                best_pen = ev.penalized_nll;
                                best_combo_idx = Some(c_idx);
                                best_r_hat =
                                    ev.fit.point.get(poi_idx).copied().filter(|v| v.is_finite());
                                best_hesse_err = extract_poi_val_err(&ev.fit, &poi_name, poi_idx)
                                    .map(|(_, err)| err);
                                best_point = Some(ev.fit.point);
                            }
                        }

                        match (best_r_hat, best_point.as_deref()) {
                            (Some(r_hat), Some(pt)) if best_pen.is_finite() => {
                                compute_envelope_toy_sample(
                                    &toy_model,
                                    &poi_name,
                                    poi_idx,
                                    mu_inj,
                                    r_hat,
                                    best_hesse_err,
                                    best_pen,
                                    pt,
                                    cfg.strategy,
                                    &fit_opts_fast,
                                )
                            }
                            _ => None,
                        }
                    } else {
                        // Envelope fit via requested strategy, retaining all visited ComboEvals
                        // (with covariance when `fit_fixed_combos` is enabled) so cached combos are
                        // reused directly instead of refitted from scratch (`PAR-18`).
                        let (env_res, env_evals) = fit_discrete_with_evals(
                            &toy_model,
                            &[],
                            None,
                            None,
                            &fit_opts_cov,
                            cfg.strategy,
                            cfg.fit_fixed_combos,
                            &crate::quiet,
                        )?;
                        let r_hat_opt = env_res
                            .best_fit
                            .point
                            .get(poi_idx)
                            .copied()
                            .filter(|v| v.is_finite());
                        let hesse_err_opt =
                            extract_poi_val_err(&env_res.best_fit, &poi_name, poi_idx)
                                .map(|(_, e)| e);
                        let env_s = if let Some(r_hat) = r_hat_opt {
                            compute_envelope_toy_sample(
                                &toy_model,
                                &poi_name,
                                poi_idx,
                                mu_inj,
                                r_hat,
                                hesse_err_opt,
                                env_res.penalized_nll,
                                &env_res.best_fit.point,
                                cfg.strategy,
                                &fit_opts_fast,
                            )
                        } else {
                            None
                        };

                        if cfg.fit_fixed_combos {
                            let mut cached_fits: HashMap<&[usize], &FitResult> =
                                HashMap::with_capacity(env_evals.len() + 1);
                            for ev in &env_evals {
                                cached_fits.insert(ev.combo.as_slice(), &ev.fit);
                            }
                            cached_fits.insert(env_res.best_combo.as_slice(), &env_res.best_fit);

                            for (c_idx, fit_combo) in all_fit_combos.iter().enumerate() {
                                if let Some(cached_fit) = cached_fits.get(fit_combo.as_slice()) {
                                    fixed_samples[c_idx] = compute_fixed_toy_sample(
                                        &toy_model,
                                        fit_combo,
                                        cached_fit,
                                        &poi_name,
                                        poi_idx,
                                        mu_inj,
                                        &fit_opts_fast,
                                    );
                                } else {
                                    let ev = evaluate_combo(
                                        &toy_model,
                                        fit_combo,
                                        &[],
                                        None,
                                        &fit_opts_cov,
                                    )?;
                                    fixed_samples[c_idx] = compute_fixed_toy_sample(
                                        &toy_model,
                                        fit_combo,
                                        &ev.fit,
                                        &poi_name,
                                        poi_idx,
                                        mu_inj,
                                        &fit_opts_fast,
                                    );
                                }
                            }
                        }
                        env_s
                    };

                    Ok((env_sample, fixed_samples))
                })
                .collect::<Result<Vec<_>, _>>()?;

            // Aggregate envelope cell first, then each fixed-combo cell (if requested).
            let env_collected: Vec<BiasSample> = outcomes.iter().filter_map(|(e, _)| *e).collect();
            let env_cell = summarize_bias_cell(
                truth_label.clone(),
                "envelope".to_string(),
                mu_inj,
                cfg.n_toys,
                env_collected,
                cfg.pull_threshold,
            );
            log(&format!(
                "  bias-study truth=[{truth_label}] mu={:.2} fit=[envelope]: med_pull={:+.4}+/-{:.4} width={:.3} cov68={:.1}% (hesse_cov68={:.1}%) ({}/{}) {}",
                mu_inj,
                env_cell.median_pull,
                env_cell.median_pull_se,
                env_cell.pull_width,
                env_cell.coverage_68 * 100.0,
                env_cell.hesse_coverage_68 * 100.0,
                env_cell.n_converged,
                env_cell.n_toys,
                env_cell.verdict.as_table_str()
            ));
            cells.push(env_cell);

            if cfg.fit_fixed_combos {
                for (c_idx, fit_combo) in all_fit_combos.iter().enumerate() {
                    let fit_label = model.combo_label(fit_combo);
                    let collected: Vec<BiasSample> = outcomes
                        .iter()
                        .filter_map(|(_, fixed_v)| fixed_v.get(c_idx).copied().flatten())
                        .collect();
                    let cell = summarize_bias_cell(
                        truth_label.clone(),
                        fit_label,
                        mu_inj,
                        cfg.n_toys,
                        collected,
                        cfg.pull_threshold,
                    );
                    cells.push(cell);
                }
            }
        }
    }

    let env_cells: Vec<&BiasCellSummary> =
        cells.iter().filter(|c| c.fit_label == "envelope").collect();
    let verdict_cells: Vec<&BiasCellSummary> = if env_cells.is_empty() {
        cells.iter().collect()
    } else {
        env_cells.clone()
    };
    let overall_verdict = if verdict_cells.is_empty()
        || verdict_cells.iter().any(|c| c.verdict == BiasVerdict::Fail)
    {
        BiasVerdict::Fail
    } else if verdict_cells.iter().all(|c| c.verdict == BiasVerdict::Pass) {
        BiasVerdict::Pass
    } else {
        BiasVerdict::Inconclusive
    };
    let all_passed = overall_verdict == BiasVerdict::Pass;

    // Warn when median-pull statistical precision is coarse relative to pull_threshold (`PAR-06`)
    // or when toys hit POI bounds / lacked a 1σ crossing inside the POI range (`REV-12`).
    let mut warnings = Vec::new();
    for c in &verdict_cells {
        if c.n_at_poi_bound > 0 || c.n_no_crossing > 0 {
            warnings.push(format!(
                "cell ({} -> {}, mu={:.2}): {} toy(s) had r_hat on a POI bound and {} toy(s) lacked a 1sigma crossing inside the POI range (all {}/{} kept for coverage)",
                c.truth_label,
                c.fit_label,
                c.injected_mu,
                c.n_at_poi_bound,
                c.n_no_crossing,
                c.n_converged,
                c.n_toys
            ));
        }
    }
    let max_se = verdict_cells
        .iter()
        .filter(|c| c.median_pull_se.is_finite())
        .map(|c| c.median_pull_se)
        .fold(0.0_f64, f64::max);
    if max_se > cfg.pull_threshold / 3.0 {
        let min_toys_rec = ((1.2533_f64 * 3.0 / cfg.pull_threshold).powi(2)).ceil() as usize;
        warnings.push(format!(
            "median-pull standard error (up to {:.4}) exceeds pull_threshold/3 ({:.4}) at n_toys={}; increase n_toys (e.g. >= {min_toys_rec}) for a decisive bias verdict",
            max_se,
            cfg.pull_threshold / 3.0,
            cfg.n_toys
        ));
    }

    Ok(BiasStudyResult {
        poi: poi_name,
        pull_threshold: cfg.pull_threshold,
        cells,
        overall_verdict,
        all_passed,
        warnings,
    })
}

// Compile-time thread-safety guarantees (`Send + Sync + Clone + Debug`).
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync + Clone + std::fmt::Debug>() {}
    assert_send_sync::<DiscreteCandidate>();
    assert_send_sync::<DiscreteSlot>();
    assert_send_sync::<DiscreteModel>();
    assert_send_sync::<EnvelopeStrategy>();
    assert_send_sync::<DiscreteFitResult>();
    assert_send_sync::<EnvelopePoint>();
    assert_send_sync::<EnvelopeScanResult>();
    assert_send_sync::<BiasStudyConfig>();
    assert_send_sync::<BiasCellSummary>();
    assert_send_sync::<BiasStudyResult>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parametric::{BinnedParametricData, ParamComponent};
    use crate::pdfs::{Exponential, Gaussian, PowerLaw};

    /// Verify the exact EXT-01 algebraic decomposition identity:
    ///   sum_of_relaxations(theta) == full_materialized_nll(theta)
    /// identically at arbitrary parameter vectors `theta`, across both unmasked and base-masked
    /// `BinnedTemplate` counting channels (`gmN 0, 1, 2, 3, 10` and `lnN`) + shared constraints.
    #[test]
    fn ext01_relaxation_sum_equals_full_objective_identically() {
        let edges: Vec<f64> = (0..=20).map(|i| 100.0 + 4.0 * i as f64).collect();

        for &(kind, mask_cnt, fix_lnn_pull) in &[
            ("gmn0", false, false),
            ("gmn1", false, false),
            ("gmn2", false, false),
            ("gmn3", false, false),
            ("gmn10", false, false),
            ("gmn0", true, false),
            ("gmn1", true, false),
            ("gmn2", true, false),
            ("gmn3", true, false),
            ("gmn10", true, false),
            ("lnn", false, false),
            ("lnn", true, false),
            ("lnn", true, true),
        ] {
            let mut base = ParametricModel::new();
            let r_idx = base.add_poi("r", 1.0, (-10.0, 10.0)).unwrap();
            let lumi_idx = base.add_param("lumi", 0.0, (-5.0, 5.0)).unwrap();
            base.add_gaussian_constraint(lumi_idx, 0.0, 1.0).unwrap();

            let mut slots = Vec::new();
            for cat in 0..3 {
                let nb_idx = base
                    .add_param(format!("nb_{cat}"), 500.0, (1.0, 5000.0))
                    .unwrap();
                let lam_idx = base
                    .add_param(format!("lam_{cat}"), -0.03, (-0.5, -1e-4))
                    .unwrap();
                let alp_idx = base
                    .add_param(format!("alp_{cat}"), -4.0, (-20.0, -0.05))
                    .unwrap();
                let sig_pdf = Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::Const(125.0),
                    sigma: ParamRef::Const(2.0),
                });
                let exp_pdf = Pdf::Exponential(Exponential {
                    obs_idx: 0,
                    lambda: ParamRef::Param(lam_idx),
                });
                let pow_pdf = Pdf::PowerLaw(PowerLaw {
                    obs_idx: 0,
                    alpha: ParamRef::Param(alp_idx),
                });
                let sig_yield =
                    ParamRef::from_expr_str("20.0 * @0 * exp(0.05 * @1)", vec![r_idx, lumi_idx])
                        .unwrap();
                let counts = vec![25.0; 20];
                let data =
                    BinnedParametricData::new(format!("m_{cat}"), edges.clone(), counts).unwrap();
                base.add_channel(ParametricChannel::BinnedParametric {
                    name: format!("cat{cat}"),
                    observable: format!("m_{cat}"),
                    bin_edges: edges.clone(),
                    components: vec![
                        ParamComponent {
                            name: "sig".into(),
                            pdf: sig_pdf,
                            yield_ref: sig_yield,
                            is_signal: true,
                        },
                        ParamComponent {
                            name: "bkg".into(),
                            pdf: exp_pdf.clone(),
                            yield_ref: ParamRef::Param(nb_idx),
                            is_signal: false,
                        },
                    ],
                    data,
                    masked: false,
                })
                .unwrap();
                slots.push(DiscreteSlot::new(
                    format!("pdfindex_{cat}"),
                    cat,
                    1,
                    vec![
                        DiscreteCandidate::new("exp", exp_pdf),
                        DiscreteCandidate::new("pow", pow_pdf),
                    ],
                ));
            }

            // Embedded counting channel with gmN or lnN nuisance.
            let gm: Option<u32> = kind.strip_prefix("gmn").map(|t| t.parse().unwrap());
            let alpha = 0.6_f64;
            let rate = gm.map_or(alpha, |k| alpha * k as f64);
            let nuis = match gm {
                Some(k) => format!("fake_stat0 gmN {k} - - {alpha}\n"),
                None => "fake_stat0 lnN - - 1.5\n".to_string(),
            };
            let card_text = format!(
                "imax 1\njmax 2\nkmax 1\nbin cnt\nobservation 4\nbin cnt cnt cnt\nprocess sig zz fake0\nprocess 0 1 2\nrate 0.5 3.0 {rate}\n{nuis}"
            );
            let card = crate::datacard::parse("unit_cnt.txt", &card_text).unwrap();
            let cnt = crate::model::Model::new(&card, None).unwrap();
            base.add_binned_template("cnt", cnt).unwrap();
            if mask_cnt {
                assert!(base.set_channel_masked("cnt", true));
            }
            let dm = DiscreteModel::new(base, slots).unwrap();
            let (cs, fs, ccs, per_ch_union, _) = compute_constraint_shares(&dm);

            let combo = vec![0, 1, 0];
            let (mat, _, _) = dm.materialize(&combo).unwrap();

            // Build a non-trivial arbitrary parameter vector `theta` (pulled lumi, non-nominal r & fake_stat0).
            let mut theta = mat.initial.clone();
            theta[mat.index("r").unwrap()] = 1.75;
            theta[mat.index("lumi").unwrap()] = -1.35;
            if let Some(fi) = mat.index("fake_stat0") {
                theta[fi] = if kind == "lnn" { 2.2 } else { 3.7 };
            }

            let fixed: Vec<(String, f64)> = if fix_lnn_pull {
                vec![("fake_stat0".to_string(), 2.2)]
            } else {
                Vec::new()
            };

            let full_nll = mat.nll(&theta);

            // Sum every channel relaxation evaluated at the EXACT same `theta`, plus orphan constraints.
            let mut sum_relax = 0.0_f64;
            for (ci, ch) in mat.channels.iter().enumerate() {
                if ch.is_masked() && !masked_template_has_private_terms(ch) {
                    continue;
                }
                let (relaxed, _, dropped_lb) = build_single_channel_relaxation(
                    &mat,
                    ci,
                    &per_ch_union[ci],
                    &cs,
                    &fs,
                    &ccs,
                    &fixed,
                );
                sum_relax += relaxed.nll(&theta) + dropped_lb;
            }
            if fix_lnn_pull {
                sum_relax += orphan_constraints_lb(&mat, &cs, &fixed);
            } else if mask_cnt && kind == "lnn" {
                // Unreferenced free lnN constraint is >= 0, so sum_relax <= full_nll.
                assert!(
                    sum_relax <= full_nll + 1e-12,
                    "case ({kind}, mask={mask_cnt}, fix={fix_lnn_pull}): sum_relax={sum_relax} > full_nll={full_nll}"
                );
                // Adding its exact constraint value at theta gives exact equality!
                let fi = mat.index("fake_stat0").unwrap();
                let c = mat.constraints.iter().find(|c| c.index == fi).unwrap();
                sum_relax += c.nll_and_grad(theta[fi], mat.gobs[fi]).0;
            }

            assert!(
                (sum_relax - full_nll).abs() <= 1e-11 * full_nll.abs().max(1.0),
                "EXT-01 identity failed for ({kind}, mask={mask_cnt}, fix={fix_lnn_pull}): sum_relax={sum_relax:.12} vs full_nll={full_nll:.12} (diff={:.3e})",
                sum_relax - full_nll
            );
        }
    }

    #[test]
    fn bnb_prune_margin_scales_with_tolerance_and_objective_scale() {
        let m_small = bnb_prune_margin(1e-6, 3, 20.0, 22.0);
        assert!(m_small >= BNB_PRUNE_SAFETY_FLOOR);
        assert!(m_small < 1e-3);

        // Large objective scale increases margin proportionally.
        let m_large = bnb_prune_margin(1e-6, 3, 1e8, 1e8);
        assert!(
            m_large > 5e-2,
            "expected scaled margin at NLL=1e8, got {m_large}"
        );

        // Looser fit tolerance scales margin proportionally.
        let m_loose = bnb_prune_margin(1e-3, 4, 20.0, 22.0);
        assert!(
            m_loose >= 0.1,
            "expected margin >= 0.1 at fit_tol=1e-3, got {m_loose}"
        );
    }

    /// Directly verify 0 of 128 bound violations (`lower_bound(k) <= achieved(k) + margin`) on
    /// the exact EXT-01 7-category + `gmN 1` model, and 0 of 4 bound violations on EXT-02.
    #[test]
    fn ext01_and_ext02_zero_leaf_bound_violations_across_all_combos() {
        let edges: Vec<f64> = (0..=80).map(|i| 100.0 + i as f64).collect();
        let make_counts = |n_bkg: f64, f_exp: f64, sigma: f64, bumps: &[(f64, f64)]| -> Vec<f64> {
            let e = Pdf::Exponential(Exponential {
                obs_idx: 0,
                lambda: ParamRef::Const(-0.03),
            });
            let p = Pdf::PowerLaw(PowerLaw {
                obs_idx: 0,
                alpha: ParamRef::Const(-4.083),
            });
            let (pe, _) = e.bin_integrals_and_grad(&edges, &[]).unwrap();
            let (pp, _) = p.bin_integrals_and_grad(&edges, &[]).unwrap();
            let mut c: Vec<f64> = (0..80)
                .map(|b| n_bkg * (f_exp * pe[b] + (1.0 - f_exp) * pp[b]))
                .collect();
            for &(m, y) in bumps {
                let g = Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::Const(m),
                    sigma: ParamRef::Const(sigma),
                });
                let (pg, _) = g.bin_integrals_and_grad(&edges, &[]).unwrap();
                for b in 0..80 {
                    c[b] += y * pg[b];
                }
            }
            c
        };

        let check_all_bounds = |label: &str, dm: &DiscreteModel| {
            let opts = ParametricFitOptions {
                compute_covariance: false,
                ..ParametricFitOptions::default()
            };
            let exh = fit_discrete_with(
                dm,
                &[],
                None,
                &opts,
                EnvelopeStrategy::Exhaustive,
                &crate::quiet,
            )
            .unwrap();
            let (cs, fs, ccs, per_ch_union, shared) = compute_constraint_shares(dm);
            let mut channel_slots: HashMap<usize, Vec<usize>> = HashMap::new();
            for (s, slot) in dm.slots.iter().enumerate() {
                channel_slots.entry(slot.channel_idx).or_default().push(s);
            }
            let default_eval = evaluate_combo(dm, &dm.default_combo(), &[], None, &opts).unwrap();
            let inc = Some(default_eval.fit.point.as_slice());

            let mut fixed_lb = 0.0_f64;
            let mut n_sub = 0usize;
            for (ci, ch) in dm.base.channels.iter().enumerate() {
                if channel_slots.contains_key(&ci)
                    || (ch.is_masked() && !masked_template_has_private_terms(ch))
                {
                    continue;
                }
                let (relaxed, unused, dropped_lb) = build_single_channel_relaxation(
                    &dm.base,
                    ci,
                    &per_ch_union[ci],
                    &cs,
                    &fs,
                    &ccs,
                    &[],
                );
                let res = fit_relaxation_multistart(
                    &relaxed,
                    &unused,
                    None,
                    inc,
                    &shared,
                    &opts,
                    splitmix64(0xF1ED_0001 ^ (ci as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                )
                .unwrap();
                assert!(res.converged && res.nll.is_finite());
                fixed_lb += res.nll + dropped_lb;
                n_sub += 1;
            }
            fixed_lb += orphan_constraints_lb(&dm.base, &cs, &[]);

            let mask = dm.constant_mask();
            let mut per_slot_lbs: Vec<Vec<f64>> = Vec::with_capacity(dm.slots.len());
            for (s_idx, slot) in dm.slots.iter().enumerate() {
                let ci = slot.channel_idx;
                n_sub += 1;
                let mut lbs = Vec::with_capacity(slot.candidates.len());
                for (c_idx, cand) in slot.candidates.iter().enumerate() {
                    let pen = slot.penalty_for(c_idx, &mask);
                    let mut swapped = dm.base.clone();
                    if let ParametricChannel::BinnedParametric { components, .. } =
                        &mut swapped.channels[ci]
                    {
                        components[slot.component_idx].pdf = cand.pdf.clone();
                    }
                    let (relaxed, unused, dropped_lb) = build_single_channel_relaxation(
                        &swapped,
                        ci,
                        &per_ch_union[ci],
                        &cs,
                        &fs,
                        &ccs,
                        &[],
                    );
                    let res = fit_relaxation_multistart(
                        &relaxed,
                        &unused,
                        None,
                        inc,
                        &shared,
                        &opts,
                        splitmix64(
                            0xD15C_0001
                                ^ (ci as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                                ^ (c_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9),
                        ),
                    )
                    .unwrap();
                    assert!(res.converged && res.nll.is_finite());
                    lbs.push(res.nll + pen + dropped_lb);
                }
                assert_eq!(per_slot_lbs.len(), s_idx);
                per_slot_lbs.push(lbs);
            }

            let mut violations = 0usize;
            let mut max_excess = f64::NEG_INFINITY;
            for (combo, achieved, _, _) in &exh.per_combo_nll {
                let mut lb = fixed_lb;
                for (s, &c) in combo.iter().enumerate() {
                    lb += per_slot_lbs[s][c];
                }
                let margin = bnb_prune_margin(opts.tolerance, n_sub, lb, *achieved);
                max_excess = max_excess.max(lb - *achieved);
                if lb > *achieved + margin {
                    violations += 1;
                }
            }
            assert_eq!(
                violations,
                0,
                "{label}: expected 0 bound violations across {} combos, got {violations} (max lb - achieved = {max_excess:+.3e})",
                exh.per_combo_nll.len()
            );
        };

        // 1. Exact EXT-01 7-cat + gmN 1 model (128 combos).
        {
            let mut base = ParametricModel::new();
            let r_idx = base.add_poi("r", 1.0, (-50.0, 50.0)).unwrap();
            let mut slots = Vec::new();
            for i in 0..7 {
                let (tag, f_exp, s, bumps): (String, f64, f64, Vec<(f64, f64)>) = if i < 6 {
                    (format!("A{i}"), 0.5 + 0.05 * i as f64, 50.0, vec![])
                } else {
                    ("B".into(), 1.0, 200.0, vec![(125.0, -160.0)])
                };
                let counts = make_counts(20000.0, f_exp, 2.0, &bumps);
                let nb = base
                    .add_param(format!("nb_{tag}"), 20000.0, (1.0, 4e5))
                    .unwrap();
                let lam = base
                    .add_param(format!("lam_{tag}"), -0.03, (-0.5, -1e-4))
                    .unwrap();
                let alp = base
                    .add_param(format!("alp_{tag}"), -4.083, (-30.0, -0.05))
                    .unwrap();
                let sig = Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::Const(125.0),
                    sigma: ParamRef::Const(2.0),
                });
                let exp_pdf = Pdf::Exponential(Exponential {
                    obs_idx: 0,
                    lambda: ParamRef::Param(lam),
                });
                let pow_pdf = Pdf::PowerLaw(PowerLaw {
                    obs_idx: 0,
                    alpha: ParamRef::Param(alp),
                });
                let data =
                    BinnedParametricData::new(format!("m_{tag}"), edges.clone(), counts).unwrap();
                base.add_channel(ParametricChannel::BinnedParametric {
                    name: format!("cat{tag}"),
                    observable: format!("m_{tag}"),
                    bin_edges: edges.clone(),
                    components: vec![
                        ParamComponent {
                            name: "sig".into(),
                            pdf: sig,
                            yield_ref: ParamRef::from_expr_str(&format!("{s} * @0"), vec![r_idx])
                                .unwrap(),
                            is_signal: true,
                        },
                        ParamComponent {
                            name: "bkg".into(),
                            pdf: exp_pdf.clone(),
                            yield_ref: ParamRef::Param(nb),
                            is_signal: false,
                        },
                    ],
                    data,
                    masked: false,
                })
                .unwrap();
                slots.push(DiscreteSlot::new(
                    format!("idx_{tag}"),
                    i,
                    1,
                    vec![
                        DiscreteCandidate::new("exp", exp_pdf),
                        DiscreteCandidate::new("pow", pow_pdf),
                    ],
                ));
            }
            let card_text = "imax 1\njmax 2\nkmax 1\nbin cnt\nobservation 4\nbin cnt cnt cnt\nprocess sig zz fake0\nprocess 0 1 2\nrate 0.5 3.0 0.6\nfake_stat0 gmN 1 - - 0.6\n";
            let card = crate::datacard::parse("ext01_128.txt", card_text).unwrap();
            let cnt = crate::model::Model::new(&card, None).unwrap();
            base.add_binned_template("cnt", cnt).unwrap();
            let dm = DiscreteModel::new(base, slots).unwrap();
            assert_eq!(dm.total_combinations(), 128);
            check_all_bounds("EXT-01 128 combos", &dm);
        }

        // 2. Exact EXT-02 multimodal floating MH model (4 combos).
        {
            let mut base = ParametricModel::new();
            let r_idx = base.add_poi("r", 1.0, (-50.0, 50.0)).unwrap();
            let mh_idx = base.add_param("MH", 122.0, (110.0, 150.0)).unwrap();
            let mut slots = Vec::new();
            for (ci, (tag, f_exp, s, sig_w, bumps)) in [
                ("A", 0.34, 150.0, 1.0, vec![(121.0, 80.0), (130.0, 150.0)]),
                ("B", 1.0, 600.0, 4.0, vec![(130.0, 600.0)]),
            ]
            .into_iter()
            .enumerate()
            {
                let counts = make_counts(20000.0, f_exp, sig_w, &bumps);
                let nb = base
                    .add_param(format!("nb_{tag}"), 20000.0, (1.0, 4e5))
                    .unwrap();
                let lam = base
                    .add_param(format!("lam_{tag}"), -0.03, (-0.5, -1e-4))
                    .unwrap();
                let alp = base
                    .add_param(format!("alp_{tag}"), -4.083, (-30.0, -0.05))
                    .unwrap();
                let sig = Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::Param(mh_idx),
                    sigma: ParamRef::Const(sig_w),
                });
                let exp_pdf = Pdf::Exponential(Exponential {
                    obs_idx: 0,
                    lambda: ParamRef::Param(lam),
                });
                let pow_pdf = Pdf::PowerLaw(PowerLaw {
                    obs_idx: 0,
                    alpha: ParamRef::Param(alp),
                });
                let data =
                    BinnedParametricData::new(format!("m_{tag}"), edges.clone(), counts).unwrap();
                base.add_channel(ParametricChannel::BinnedParametric {
                    name: format!("cat{tag}"),
                    observable: format!("m_{tag}"),
                    bin_edges: edges.clone(),
                    components: vec![
                        ParamComponent {
                            name: "sig".into(),
                            pdf: sig,
                            yield_ref: ParamRef::from_expr_str(&format!("{s} * @0"), vec![r_idx])
                                .unwrap(),
                            is_signal: true,
                        },
                        ParamComponent {
                            name: "bkg".into(),
                            pdf: exp_pdf.clone(),
                            yield_ref: ParamRef::Param(nb),
                            is_signal: false,
                        },
                    ],
                    data,
                    masked: false,
                })
                .unwrap();
                slots.push(DiscreteSlot::new(
                    format!("idx_{tag}"),
                    ci,
                    1,
                    vec![
                        DiscreteCandidate::new("exp", exp_pdf),
                        DiscreteCandidate::new("pow", pow_pdf),
                    ],
                ));
            }
            let dm = DiscreteModel::new(base, slots).unwrap();
            assert_eq!(dm.total_combinations(), 4);
            check_all_bounds("EXT-02 4 combos", &dm);
        }
    }

    #[test]
    fn rev12_rev27_summarize_bias_cell_bound_no_crossing_and_inconclusive() {
        // 1. Mix of normal, bound-with-pull, and no-crossing toys: coverage must use ALL 10 toys,
        //    while pulls use the 8 toys with defined sigma_env, and counts are reported exactly.
        let mut samples = Vec::new();
        for i in 0..6 {
            samples.push(BiasSample {
                bias_mu: 0.05 * (i as f64 - 2.5),
                pull: Some(0.1 * (i as f64 - 2.5)),
                covered_68: i < 4,
                covered_95: true,
                hesse_pull: Some(0.1 * (i as f64 - 2.5)),
                hesse_cov: Some(i < 4),
                at_poi_bound: false,
                no_crossing: false,
            });
        }
        // 2 toys sitting on a POI bound with valid interior-side pull (no Hesse error).
        for _ in 0..2 {
            samples.push(BiasSample {
                bias_mu: -0.25,
                pull: Some(-1.4),
                covered_68: false,
                covered_95: true,
                hesse_pull: None,
                hesse_cov: None,
                at_poi_bound: true,
                no_crossing: false,
            });
        }
        // 2 covered toys whose 1-sigma crossing toward mu_inj was cut off by the bound.
        for _ in 0..2 {
            samples.push(BiasSample {
                bias_mu: 0.05,
                pull: None,
                covered_68: true,
                covered_95: true,
                hesse_pull: Some(0.2),
                hesse_cov: Some(true),
                at_poi_bound: false,
                no_crossing: true,
            });
        }
        let cell = summarize_bias_cell("exp".into(), "envelope".into(), 0.25, 10, samples, 0.14);
        assert_eq!(cell.n_converged, 10);
        assert_eq!(cell.n_at_poi_bound, 2);
        assert_eq!(cell.n_no_crossing, 2);
        assert_eq!(cell.pulls.len(), 8);
        // 4 + 0 + 2 = 6 covered out of ALL 10 toys = 0.60 (NOT 4/6 = 0.667!)
        assert!((cell.coverage_68 - 0.60).abs() < 1e-12);
        assert!((cell.coverage_95 - 1.0).abs() < 1e-12);

        // 2. REV-27: median pull = 0.25 at N = 50 with SD ~ 1 => SE ~ 0.177, so
        //    0.14 <= 0.25 <= 0.14 + 2*0.177 => Inconclusive, and passed MUST be false!
        let n = 50usize;
        let inc_samples: Vec<BiasSample> = (0..n)
            .map(|i| {
                let z = (i as f64 - 24.5) / 14.5; // symmetric SD ~ 1.0
                let p = 0.25 + z;
                BiasSample {
                    bias_mu: p * 0.5,
                    pull: Some(p),
                    covered_68: p.abs() <= 1.0,
                    covered_95: p.abs() <= 1.96,
                    hesse_pull: Some(p),
                    hesse_cov: Some(p.abs() <= 1.0),
                    at_poi_bound: false,
                    no_crossing: false,
                }
            })
            .collect();
        let inc = summarize_bias_cell("exp".into(), "envelope".into(), 1.0, n, inc_samples, 0.14);
        assert!((inc.median_pull - 0.25).abs() < 1e-12);
        assert_eq!(inc.verdict, BiasVerdict::Inconclusive);
        assert!(!inc.statistically_significant_bias);
        assert!(
            !inc.passed,
            "REV-27: Inconclusive cell must NOT report passed=true"
        );
    }

    #[test]
    fn rev13_log_norm_interval_prob_and_ghk_accuracy() {
        use std::f64::consts::LN_2;
        // Exact half-line and symmetric intervals
        assert!((log_norm_interval_prob(f64::NEG_INFINITY, 0.0) + LN_2).abs() < 1e-15);
        assert!((log_norm_interval_prob(0.0, f64::INFINITY) + LN_2).abs() < 1e-15);
        assert_eq!(
            log_norm_interval_prob(f64::NEG_INFINITY, f64::INFINITY),
            0.0
        );
        // Deep 10-sigma tail stays finite and accurate (no underflow!)
        let lp10 = log_norm_interval_prob(10.0, 20.0);
        assert!(lp10.is_finite() && lp10 < -50.0);
        let lp10_sym = log_norm_interval_prob(-20.0, -10.0);
        assert!((lp10 - lp10_sym).abs() < 1e-14);
        // Tiny interval at 5-sigma (tests quadrature guard)
        let lp_tiny = log_norm_interval_prob(5.0, 5.0 + 1e-7);
        let expected_tiny = -0.5 * 25.0 - 0.5 * (2.0 * std::f64::consts::PI).ln() + (1e-7_f64).ln();
        assert!((lp_tiny - expected_tiny).abs() < 1e-5);

        // Correlated 2D MVN box probability vs midpoint quadrature:
        // rho = 0.6, mu = (0.3, -0.4), box = [-1.0, 0.5] x [-0.5, 1.5]
        let rho = 0.6_f64;
        let sigma = DMatrix::from_row_slice(2, 2, &[1.0, rho, rho, 1.0]);
        let mu = [0.3, -0.4];
        let bounds = [(-1.0, 0.5), (-0.5, 1.5)];
        let ghk_lp = mvn_log_box_prob(&mu, &sigma, &bounds);
        // Reference 2D quadrature
        let n = 400usize;
        let dx = (bounds[0].1 - bounds[0].0) / n as f64;
        let dy = (bounds[1].1 - bounds[1].0) / n as f64;
        let det = 1.0 - rho * rho;
        let norm = 1.0 / (2.0 * std::f64::consts::PI * det.sqrt());
        let mut area = 0.0;
        for i in 0..n {
            let x = bounds[0].0 + (i as f64 + 0.5) * dx - mu[0];
            for j in 0..n {
                let y = bounds[1].0 + (j as f64 + 0.5) * dy - mu[1];
                let q = (x * x - 2.0 * rho * x * y + y * y) / det;
                area += norm * (-0.5 * q).exp();
            }
        }
        let quad_lp = (area * dx * dy).ln();
        assert!(
            (ghk_lp - quad_lp).abs() < 5e-4,
            "2D correlated GHK ln P_box = {ghk_lp:.6} vs quadrature = {quad_lp:.6}"
        );
    }

    #[test]
    fn rev24_gamma_count_constraint_analytic_infimum_exact() {
        let mut base = ParametricModel::new();
        let q = base.add_param("q", 0.998, (0.5, 0.9999)).unwrap();
        let cc = CountConstraint::gamma(
            "g",
            1.0,
            ParamRef::Const(3.0),
            ParamRef::Const(1e-3),
            ParamRef::Param(q),
        );
        let inf = count_constraint_analytic_infimum(&cc, &base, &[]);
        let exact = 2.0 - 2.0 * (2.0_f64).ln() + ln_gamma(3.0) + (1e-3_f64).ln();
        assert!((inf - exact).abs() < 1e-12, "inf={inf} vs exact={exact}");

        // Bounded away from global minimum (q <= 0.99 => y >= 0.01 => u >= 10 > g-1=2):
        let mut base_clipped = ParametricModel::new();
        let q2 = base_clipped.add_param("q2", 0.95, (0.5, 0.99)).unwrap();
        let cc2 = CountConstraint::gamma(
            "g2",
            1.0,
            ParamRef::Const(3.0),
            ParamRef::Const(1e-3),
            ParamRef::Param(q2),
        );
        let inf2 = count_constraint_analytic_infimum(&cc2, &base_clipped, &[]);
        let exact2 = 10.0 - 2.0 * (10.0_f64).ln() + ln_gamma(3.0) + (1e-3_f64).ln();
        assert!(
            (inf2 - exact2).abs() < 1e-12,
            "inf2={inf2} vs exact2={exact2}"
        );

        // 0 < gamma < 1 with u_lo = 0 => unbounded below => -inf (never falsely prunes).
        let mut base_sing = ParametricModel::new();
        let q3 = base_sing.add_param("q3", 0.5, (0.0, 1.0)).unwrap();
        let cc3 = CountConstraint::gamma(
            "g3",
            1.0,
            ParamRef::Const(0.5),
            ParamRef::Const(1.0),
            ParamRef::Param(q3),
        );
        assert_eq!(
            count_constraint_analytic_infimum(&cc3, &base_sing, &[]),
            f64::NEG_INFINITY
        );
    }

    #[test]
    fn rev24_audit_fallback_merges_audited_and_completes_exhaustive() {
        // Build a 2-slot x 2-candidate (4-combo) model and simulate a partial BnB run (1 leaf)
        // plus 1 audited leaf; verify `merge_audited_and_complete_exhaustive` merges both, evaluates
        // the remaining 2 leaves, and selects the exact exhaustive winner.
        let mut rng = Rng::new(42);
        let mut base = ParametricModel::new();
        let r_idx = base.add_poi("r", 1.0, (-5.0, 10.0)).unwrap();
        let mut slots = Vec::new();
        for cat in 0..2 {
            let ev: Vec<f64> = (0..60).map(|_| rng.normal(0.5, 0.5)).collect();
            let m0 = base
                .add_param(format!("m0_{cat}"), 0.0, (-5.0, 5.0))
                .unwrap();
            let m1 = base
                .add_param(format!("m1_{cat}"), 0.0, (-5.0, 5.0))
                .unwrap();
            let p0 = Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::Param(m0),
                sigma: ParamRef::Const(0.5),
            });
            let p1 = Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::Param(m1),
                sigma: ParamRef::Const(1.2),
            });
            let ds = crate::parametric::UnbinnedDataset::from_1d(format!("x_{cat}"), ev).unwrap();
            base.add_channel(ParametricChannel::Unbinned {
                name: format!("c{cat}"),
                observables: vec![format!("x_{cat}")],
                domain: vec![(-10.0, 10.0)],
                components: vec![ParamComponent {
                    name: "bkg".into(),
                    pdf: p0.clone(),
                    yield_ref: ParamRef::from_expr_str("60.0 + 0.0 * @0", vec![r_idx]).unwrap(),
                    is_signal: false,
                }],
                data: ds,
                masked: false,
                extended: false,
            })
            .unwrap();
            slots.push(DiscreteSlot::new(
                format!("idx_{cat}"),
                cat,
                0,
                vec![
                    DiscreteCandidate::new("good", p0),
                    DiscreteCandidate::new("bad", p1),
                ],
            ));
        }
        let dm = DiscreteModel::new(base, slots).unwrap();
        let fixed = [("r".to_string(), 1.0)];
        let opts = ParametricFitOptions::default();
        let bnb_partial = vec![evaluate_combo(&dm, &[1, 1], &fixed, None, &opts).unwrap()];
        let audited_partial = vec![evaluate_combo(&dm, &[0, 1], &fixed, None, &opts).unwrap()];
        let merged = merge_audited_and_complete_exhaustive(
            &dm,
            &fixed,
            None,
            &opts,
            bnb_partial,
            audited_partial,
        )
        .unwrap();
        assert_eq!(merged.len(), 4);
        let best = merged
            .iter()
            .min_by(|a, b| a.penalized_nll.total_cmp(&b.penalized_nll))
            .unwrap();
        let exh = fit_discrete(&dm, &fixed, EnvelopeStrategy::Exhaustive, &crate::quiet).unwrap();
        assert_eq!(best.combo, exh.best_combo);
        assert!((best.penalized_nll - exh.penalized_nll).abs() < 1e-9);
    }
}
