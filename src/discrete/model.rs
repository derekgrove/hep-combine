//! Parametric models whose components have a choice of densities (`RooMultiPdf`).

use std::collections::BTreeSet;

use super::EnvelopeStrategy;
use crate::error::{EngineError, EngineResult};
use crate::fit::Rng;
use crate::likelihood::DiscreteLikelihood;
use crate::parametric::{
    generate_asimov_parametric_at, generate_toy_parametric, ParamComponent, ParametricChannel,
    ParametricModel,
};
use crate::pdfs::{ParamRef, Pdf};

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

    /// The parameters of the density and of the candidate's own yield, each once.
    pub(super) fn referenced_params(&self) -> BTreeSet<usize> {
        let mut used = self.pdf.active_params();
        if let Some(yield_ref) = &self.yield_ref {
            yield_ref.collect_params(&mut used);
        }
        used.into_iter().collect()
    }

    fn effective_n_params(&self, constant_mask: &[bool]) -> f64 {
        let count = || self.pdf.n_free_shape_params(Some(constant_mask)) as f64;
        self.n_params.unwrap_or_else(count)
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
        let candidate = self.candidates.get(cand_idx);
        candidate.map_or(0.0, |c| c.effective_n_params(constant_mask))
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
        for (penalty, candidates) in branches {
            if !penalty.is_finite() || penalty < 0.0 {
                return Err(format!(
                    "from_nested_branches: invalid outer penalty {penalty}"
                ));
            }
            for (candidate, correction) in candidates {
                if !correction.is_finite() || correction < 0.0 {
                    return Err(format!(
                        "from_nested_branches: invalid inner correction {correction}"
                    ));
                }
                let inner = correction * candidate.effective_n_params(constant_mask);
                flat.push(candidate.with_n_params(penalty + inner));
            }
        }
        if flat.is_empty() {
            return Err("from_nested_branches: requires at least one candidate".into());
        }
        Ok(Self {
            correction: 1.0,
            default_index: default_flat_index.min(flat.len() - 1),
            ..Self::new(index_name, channel_idx, component_idx, flat)
        })
    }

    /// Checks the slot in a model.
    fn validate(&self, base: &ParametricModel) -> Result<(), String> {
        let error = |why: String| Err(format!("DiscreteSlot '{}' {why}", self.index_name));
        if self.index_name.is_empty() {
            return Err("DiscreteSlot index_name cannot be empty".into());
        }
        if !self.correction.is_finite() || self.correction < 0.0 {
            return error(format!(
                "correction must be finite >= 0, got {}",
                self.correction
            ));
        }
        let Some(channel) = base.channels.get(self.channel_idx) else {
            return error(format!(
                "channel_idx {} out of range (model has {} channels)",
                self.channel_idx,
                base.channels.len()
            ));
        };
        if let ParametricChannel::BinnedTemplate { name, .. } = channel {
            return error(format!("cannot attach to BinnedTemplate channel '{name}'"));
        }
        if self.component_idx >= channel.components().len() {
            return error(format!(
                "component_idx {} out of range (channel has {} components)",
                self.component_idx,
                channel.components().len()
            ));
        }
        let n = self.candidates.len();
        if n == 0 {
            return error("requires at least one candidate PDF".into());
        }
        let default = Some(("default_index", self.default_index));
        let frozen = self.frozen_index.map(|idx| ("frozen_index", idx));
        for (what, idx) in default.into_iter().chain(frozen) {
            if idx >= n {
                return error(format!("{what} {idx} out of range (len={n})"));
            }
        }
        let n_params = base.names.len();
        for (i, candidate) in self.candidates.iter().enumerate() {
            let name = &candidate.name;
            if name.is_empty() {
                return error(format!("candidate {i} has an empty name"));
            }
            if let Some(count) = candidate.n_params.filter(|n| !n.is_finite() || *n < 0.0) {
                return error(format!("candidate '{name}' has invalid n_params {count}"));
            }
            let used = candidate.referenced_params();
            if let Some(k) = used.iter().find(|k| **k >= n_params) {
                return error(format!(
                    "candidate '{name}' references param index {k} out of range (n={n_params})"
                ));
            }
            if let Some(k) = candidate.own_params.iter().find(|k| **k >= n_params) {
                return error(format!(
                    "candidate '{name}' own_params index {k} out of range (n={n_params})"
                ));
            }
        }
        Ok(())
    }

    /// Put a candidate into its component of `channel`, the one that this slot of a checked model is in.
    pub(super) fn install<'a>(
        &self,
        candidate: usize,
        channel: &'a mut ParametricChannel,
    ) -> &'a mut ParamComponent {
        let candidate = &self.candidates[candidate];
        let component = &mut channel.components_mut()[self.component_idx];
        component.pdf = candidate.pdf.clone();
        if let Some(yield_ref) = &candidate.yield_ref {
            component.yield_ref = yield_ref.clone();
        }
        component
    }
}

fn validate_slots(base: &ParametricModel, slots: &[DiscreteSlot]) -> Result<(), String> {
    base.validate()?;
    let mut names = BTreeSet::new();
    let mut targets = BTreeSet::new();
    for slot in slots {
        slot.validate(base)?;
        if !names.insert(&slot.index_name) {
            return Err(format!(
                "duplicate DiscreteSlot index_name '{}'",
                slot.index_name
            ));
        }
        if !targets.insert((slot.channel_idx, slot.component_idx)) {
            return Err(format!(
                "multiple DiscreteSlots target the same (channel_idx={}, component_idx={})",
                slot.channel_idx, slot.component_idx
            ));
        }
    }
    Ok(())
}

/// All combinations of the active candidates of some slots, in lexicographic order.
pub(super) fn combinations<'a>(
    slots: impl IntoIterator<Item = &'a DiscreteSlot>,
) -> Vec<Vec<usize>> {
    let mut combos = vec![Vec::new()];
    for slot in slots {
        let active = slot.active_indices();
        let with_candidate = |combo: &Vec<usize>, i: usize| [&combo[..], &[i]].concat();
        let extended = |combo| active.iter().map(move |&i| with_candidate(combo, i));
        combos = combos.iter().flat_map(extended).collect();
    }
    combos
}

/// Which parameters a model holds constant.
fn constant_mask(base: &ParametricModel) -> Vec<bool> {
    let mut mask = vec![false; base.names.len()];
    for &k in &base.constant {
        if let Some(is_constant) = mask.get_mut(k) {
            *is_constant = true;
        }
    }
    mask
}

/// The parameters that are used whatever the candidates are: the parameters of interest, and those of constraints, of
/// components without a slot, of embedded datacards, and of yields that a candidate inherits.
fn shared_params(base: &ParametricModel, slots: &[DiscreteSlot]) -> BTreeSet<usize> {
    let mut used = base.pois.clone();
    for constraint in &base.count_constraints {
        constraint.collect_params(&mut used);
    }
    for constraint in &base.multivar_constraints {
        constraint.collect_params(&mut used);
    }
    for (c, channel) in base.channels.iter().enumerate() {
        if let ParametricChannel::BinnedTemplate { param_map, .. } = channel {
            used.extend(param_map);
        }
        for (i, component) in channel.components().iter().enumerate() {
            let is_target = |slot: &&DiscreteSlot| (slot.channel_idx, slot.component_idx) == (c, i);
            let slot = slots.iter().find(is_target);
            if slot.is_none() {
                used.extend(component.pdf.active_params());
            }
            let inherits =
                |slot: &DiscreteSlot| slot.candidates.iter().any(|c| c.yield_ref.is_none());
            if slot.is_none_or(inherits) {
                component.yield_ref.collect_params(&mut used);
            }
        }
    }
    used.into_iter().collect()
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
        let mut slots = Vec::with_capacity(compiled.discrete_slots.len());
        for slot in &compiled.discrete_slots {
            let candidates = slot.candidates.iter().map(|c| DiscreteCandidate {
                name: c.name.clone(),
                pdf: c.pdf.clone(),
                yield_ref: c.yield_ref.clone(),
                n_params: c.n_params,
                own_params: c.own_params.clone(),
            });
            slots.push(DiscreteSlot {
                index_name: slot.index_name.clone(),
                channel_idx: slot.channel_idx,
                component_idx: slot.component_idx,
                correction: slot.correction,
                candidates: candidates.collect(),
                default_index: slot.default_index,
                frozen_index: None,
            });
        }
        Self::new(compiled.model_with_unfrozen_discrete_params(), slots)
    }

    /// Construct and validate a [`DiscreteModel`], automatically inferring `own_params` for any
    /// candidate whose `own_params` is empty and synchronizing `base.discrete_indices`.
    ///
    /// The effective `n_params` are fixed here (`PAR-17`), as Combine's `RooMultiPdf` does when it is made: they do
    /// not change with the parameters that are constant later.
    pub fn new(base: ParametricModel, mut slots: Vec<DiscreteSlot>) -> Result<Self, String> {
        validate_slots(&base, &slots)?;
        let shared = shared_params(&base, &slots);
        let mut n_candidates = vec![0; base.names.len()];
        for candidate in slots.iter().flat_map(|slot| &slot.candidates) {
            for k in candidate.referenced_params() {
                n_candidates[k] += 1;
            }
        }
        let mask = constant_mask(&base);
        for candidate in slots.iter_mut().flat_map(|slot| &mut slot.candidates) {
            candidate.n_params = Some(candidate.effective_n_params(&mask));
            if candidate.own_params.is_empty() {
                let is_own = |k: &usize| n_candidates[*k] == 1 && !shared.contains(k);
                let used = candidate.referenced_params();
                candidate.own_params = used.into_iter().filter(is_own).collect();
            } else {
                candidate.own_params.sort_unstable();
                candidate.own_params.dedup();
            }
        }
        let mut model = Self { base, slots };
        model.base.discrete_indices = model.named_indices(&model.default_combo());
        Ok(model)
    }

    /// Validate structural invariants of `base` and all `slots`.
    pub fn validate(&self) -> Result<(), String> {
        validate_slots(&self.base, &self.slots)
    }

    /// Constant-parameter boolean mask parallel to `self.base.names`.
    pub fn constant_mask(&self) -> Vec<bool> {
        constant_mask(&self.base)
    }

    /// Total number of active discrete combinations $\prod_s K_s^{\text{active}}$ (saturating).
    pub fn total_combinations(&self) -> usize {
        let counts = self.slots.iter().map(|slot| slot.active_indices().len());
        counts.fold(1, usize::saturating_mul)
    }

    /// Default candidate combination (respecting any `frozen_index`).
    pub fn default_combo(&self) -> Vec<usize> {
        let choice = |slot: &DiscreteSlot| slot.frozen_index.unwrap_or(slot.default_index);
        self.slots.iter().map(choice).collect()
    }

    /// Lexicographic enumeration of all active discrete combinations (respecting `frozen_index`).
    pub fn enumerate_combinations(&self) -> Vec<Vec<usize>> {
        combinations(&self.slots)
    }

    /// Candidate names for each slot in `combo`.
    pub fn combo_names(&self, combo: &[usize]) -> Vec<String> {
        let name = |(slot, &i): (&DiscreteSlot, &usize)| match slot.candidates.get(i) {
            Some(candidate) => candidate.name.clone(),
            None => format!("idx{i}"),
        };
        self.slots.iter().zip(combo).map(name).collect()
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

    fn named_indices(&self, combo: &[usize]) -> Vec<(String, usize)> {
        let names = self.slots.iter().map(|slot| slot.index_name.clone());
        names.zip(combo.iter().copied()).collect()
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
        let mut total = 0.0;
        for (slot, &i) in self.slots.iter().zip(combo) {
            if i >= slot.candidates.len() {
                return Err(format!(
                    "slot '{}' candidate index {i} out of range (len={})",
                    slot.index_name,
                    slot.candidates.len()
                ));
            }
            total += slot.penalty_for(i, &mask);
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
        let penalty = self
            .penalty(combo)
            .map_err(|e| format!("materialize: {e}"))?;
        let mut model = self.base.clone();
        model.discrete_indices = self.named_indices(combo);
        let mut used = shared_params(&self.base, &self.slots);
        for (slot, &active) in self.slots.iter().zip(combo) {
            let component = slot.install(active, &mut model.channels[slot.channel_idx]);
            used.extend(slot.candidates[active].referenced_params());
            let mut of_yield = Vec::new();
            component.yield_ref.collect_params(&mut of_yield);
            used.extend(of_yield);
        }

        let mut unused = BTreeSet::new();
        for (slot, &active) in self.slots.iter().zip(combo) {
            for (i, candidate) in slot.candidates.iter().enumerate() {
                if i != active {
                    unused.extend(&candidate.own_params);
                    unused.extend(candidate.referenced_params());
                }
            }
        }
        let unused = unused.difference(&used);
        let held = unused.map(|&k| (self.base.names[k].clone(), self.base.initial[k]));
        Ok((model, held.collect(), penalty))
    }

    /// Return `(name, value)` pairs freezing ALL constrained systematic nuisances (Gaussian,
    /// bifurcated-Gaussian, formula constraints, and embedded template constraints) at their
    /// global observables / initial values while keeping ALL discrete indices AND active
    /// unconstrained background shape/yield parameters floating!
    ///
    /// Matches CMS Combine's `--freezeParameters allConstrainedNuisances` rule for stat-only
    /// discrete profiling (`G2.06`).
    pub fn freeze_constrained_nuisances_keeping_discrete(&self) -> Vec<(String, f64)> {
        let ParametricModel {
            names,
            gobs,
            initial,
            ..
        } = &self.base;
        let value = |k: usize| {
            if gobs[k].is_finite() {
                gobs[k]
            } else {
                initial[k]
            }
        };
        let constrained = self.constrained_nuisances().into_iter();
        constrained.map(|k| (names[k].clone(), value(k))).collect()
    }

    /// Like [`DiscreteModel::freeze_constrained_nuisances_keeping_discrete`], but freezes each
    /// constrained nuisance at its post-fit value in `point` (matching Combine's post-fit
    /// `--snapshotName MultiDimFit --freezeParameters allConstrainedNuisances` breakdown).
    pub fn freeze_constrained_nuisances_at(
        &self,
        point: &[f64],
    ) -> Result<Vec<(String, f64)>, String> {
        let names = &self.base.names;
        if point.len() != names.len() {
            return Err(format!(
                "freeze_constrained_nuisances_at: point length ({}) does not match model ({})",
                point.len(),
                names.len()
            ));
        }
        let constrained = self.constrained_nuisances().into_iter();
        Ok(constrained.map(|k| (names[k].clone(), point[k])).collect())
    }

    /// The parameters with a constraint of any kind that are not of interest.
    fn constrained_nuisances(&self) -> BTreeSet<usize> {
        let base = &self.base;
        let mut constrained: Vec<usize> = base.constraints.iter().map(|c| c.index).collect();
        for constraint in &base.formula_constraints {
            constrained.extend(&constraint.args);
        }
        for constraint in &base.count_constraints {
            constraint.collect_params(&mut constrained);
        }
        for constraint in &base.multivar_constraints {
            constraint.collect_params(&mut constrained);
        }
        for channel in &base.channels {
            let ParametricChannel::BinnedTemplate {
                model, param_map, ..
            } = channel
            else {
                continue;
            };
            let gaussian = model.constraints.iter().map(|c| c.index);
            let single = gaussian.chain(model.poisson.iter().copied());
            let single = single.filter(|&k| !model.is_constraint_ignored(k));
            let formulas = model.formula_constraints.iter();
            let in_formulas = formulas.flat_map(|c| c.args.iter().copied());
            constrained.extend(single.chain(in_formulas).map(|k| param_map[k]));
        }
        constrained.retain(|k| !base.pois.contains(k));
        constrained.into_iter().collect()
    }

    /// Hold the index called `index_name` at a candidate, or let it float.
    fn set_frozen(
        &mut self,
        index_name: &str,
        frozen: Option<usize>,
        caller: &str,
    ) -> Result<(), String> {
        let mut slots = self.slots.iter_mut().enumerate();
        let Some((s, slot)) = slots.find(|(_, slot)| slot.index_name == index_name) else {
            return Err(format!("{caller}: unknown discrete index '{index_name}'"));
        };
        let n = slot.candidates.len();
        if let Some(i) = frozen.filter(|i| *i >= n) {
            return Err(format!(
                "{caller}: index {i} out of range for '{index_name}' (has {n} candidates)"
            ));
        }
        slot.frozen_index = frozen;
        if let Some((_, index)) = self.base.discrete_indices.get_mut(s) {
            *index = frozen.unwrap_or(slot.default_index);
        }
        Ok(())
    }

    /// Lock discrete index `index_name` to candidate `idx`
    /// (matching `--setParameters <index_name>=<idx> --freezeParameters <index_name>`).
    pub fn lock_index(&mut self, index_name: &str, idx: usize) -> Result<(), String> {
        self.set_frozen(index_name, Some(idx), "lock_index")
    }

    /// Unlock a previously locked discrete index so all its candidates float again.
    pub fn unlock_index(&mut self, index_name: &str) -> Result<(), String> {
        self.set_frozen(index_name, None, "unlock_index")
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
        let (model, _, _) = self.materialize(gen_combo)?;
        let asimov = generate_asimov_parametric_at(&model, gen_params)?;
        Ok(self.with_data_of(asimov))
    }

    /// Generate a deterministic frequentist toy [`DiscreteModel`] from combination `gen_combo` at
    /// `gen_params`, replacing channel data and `gobs` while keeping all discrete slots intact.
    pub fn with_toy_from(
        &self,
        gen_combo: &[usize],
        gen_params: &[f64],
        rng: &mut Rng,
    ) -> Result<DiscreteModel, String> {
        let (model, _, _) = self.materialize(gen_combo)?;
        let toy = generate_toy_parametric(&model, gen_params, rng)?;
        Ok(self.with_data_of(toy))
    }

    /// This model with the data and global observables of a materialized one, which differs from it only in these and
    /// in the components with a slot.
    fn with_data_of(&self, mut materialized: ParametricModel) -> DiscreteModel {
        for slot in &self.slots {
            let (channel, component) = (slot.channel_idx, slot.component_idx);
            let original = &self.base.channels[channel].components()[component];
            materialized.channels[channel].components_mut()[component] = original.clone();
        }
        materialized.discrete_indices = self.base.discrete_indices.clone();
        Self {
            base: materialized,
            slots: self.slots.clone(),
        }
    }
}
