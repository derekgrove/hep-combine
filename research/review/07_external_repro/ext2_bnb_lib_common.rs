//! Reviewer b3b shared helpers (included by the other ext_b3b_* examples through `#[path]`).
//!
//! Contents:
//!  1. VERBATIM copies of the private helpers of src/discrete.rs that the branch-and-bound solver
//!     uses (`referenced_params` 122-130, `merge_fixed` 993-1004, `evaluate_combo` 1016-1045,
//!     `build_single_channel_relaxation` 1336-1388, `channel_used_params` 1391-1416,
//!     `compute_constraint_shares` 1419-1469) and an INSTRUMENTED replica of
//!     `solve_branch_and_bound` (1473-1721) that records every relaxation bound, every pruning
//!     decision and every leaf evaluation. The replica is checked against the library on every
//!     model (same evaluated set, bit-identical penalised NLLs) before any of its numbers is used.
//!  2. An independent multi-start brute force over all combinations ("truth").
//!  3. Random model building blocks.
#![allow(dead_code)]
#![allow(clippy::all)]

use std::collections::{BTreeSet, HashMap};

use combine_fit::discrete::{
    fit_discrete_with, DiscreteCandidate, DiscreteFitResult, DiscreteModel, DiscreteSlot,
    EnvelopeStrategy,
};
use combine_fit::fit::{FitResult, Rng};
use combine_fit::parametric::{
    fit_parametric_with, BinnedParametricData, ParamComponent, ParametricChannel,
    ParametricFitOptions, ParametricModel, UnbinnedDataset,
};
use combine_fit::pdfs::{
    Bernstein, Chebychev, Exponential, Gaussian, Laurent, ParamRef, Pdf, PowerLaw, SumExp,
};

pub const BNB_PRUNE_SAFETY: f64 = 1e-4;


// =====================================================================================
// 1. Verbatim copies of private helpers (src/discrete.rs)
// =====================================================================================

/// Copy of `DiscreteCandidate::referenced_params` (discrete.rs:122-130).
pub fn referenced_params(cand: &DiscreteCandidate) -> Vec<usize> {
    let mut refs = cand.pdf.active_params();
    if let Some(yr) = &cand.yield_ref {
        yr.collect_params(&mut refs);
    }
    refs.sort_unstable();
    refs.dedup();
    refs
}

/// Copy of `merge_fixed` (discrete.rs:993-1004).
pub fn merge_fixed(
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

pub struct ComboEval {
    pub combo: Vec<usize>,
    pub fit: FitResult,
    pub raw_nll: f64,
    pub penalty: f64,
    pub penalized_nll: f64,
}

/// Copy of `evaluate_combo` (discrete.rs:1016-1045).
pub fn evaluate_combo(
    model: &DiscreteModel,
    combo: &[usize],
    fixed: &[(String, f64)],
    start_hint: Option<&[f64]>,
    fit_opts: &ParametricFitOptions,
) -> Result<ComboEval, String> {
    let (mat, inactive_fixed, penalty) = model.materialize(combo)?;
    let merged = merge_fixed(fixed, &inactive_fixed);
    let mut fit = fit_parametric_with(&mat, &merged, start_hint, fit_opts, &combine_fit::quiet)?;
    if start_hint.is_some() && (!fit.converged || !fit.nll.is_finite()) {
        let retry = fit_parametric_with(&mat, &merged, None, fit_opts, &combine_fit::quiet)?;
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

/// Copy of `build_single_channel_relaxation` (discrete.rs:1336-1388).
pub fn build_single_channel_relaxation(
    base: &ParametricModel,
    target_ch: usize,
    constraint_shares: &[usize],
    formula_shares: &[usize],
) -> (ParametricModel, Vec<(String, f64)>) {
    let mut relaxed = base.clone();
    for (ci, ch) in relaxed.channels.iter_mut().enumerate() {
        ch.set_masked(ci != target_ch);
    }

    let used = channel_used_params(&relaxed, target_ch);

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

    let unused_fixed: Vec<(String, f64)> = (0..relaxed.names.len())
        .filter(|p| !used.contains(p))
        .map(|p| (relaxed.names[p].clone(), relaxed.initial[p]))
        .collect();
    (relaxed, unused_fixed)
}

/// Copy of `channel_used_params` (discrete.rs:1391-1416).
pub fn channel_used_params(model: &ParametricModel, ch_idx: usize) -> BTreeSet<usize> {
    let mut used = BTreeSet::new();
    if let Some(ch) = model.channels.get(ch_idx) {
        match ch {
            ParametricChannel::Unbinned { components, .. }
            | ParametricChannel::BinnedParametric { components, .. } => {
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
            ParametricChannel::BinnedTemplate { param_map, .. } => {
                for &p in param_map {
                    used.insert(p);
                }
            }
        }
    }
    used
}

/// Copy of `compute_constraint_shares` (discrete.rs:1419-1469).
pub fn compute_constraint_shares(model: &DiscreteModel) -> (Vec<usize>, Vec<usize>) {
    let n_ch = model.base.channels.len();
    let mut per_ch_union: Vec<BTreeSet<usize>> = (0..n_ch)
        .map(|ci| {
            if model.base.channels[ci].is_masked() {
                BTreeSet::new()
            } else {
                channel_used_params(&model.base, ci)
            }
        })
        .collect();
    for slot in &model.slots {
        if let Some(set) = per_ch_union.get_mut(slot.channel_idx) {
            if !model.base.channels[slot.channel_idx].is_masked() {
                for &ci in &slot.active_indices() {
                    if let Some(cand) = slot.candidates.get(ci) {
                        for p in referenced_params(cand) {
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
        .map(|c| {
            per_ch_union
                .iter()
                .filter(|s| s.contains(&c.index))
                .count()
                .max(1)
        })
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
                .max(1)
        })
        .collect();
    (c_shares, fc_shares)
}

// =====================================================================================
// Instrumented replica of solve_branch_and_bound (discrete.rs:1473-1721)
// =====================================================================================

#[derive(Clone, Debug)]
pub struct OptionInfo {
    pub local: Vec<usize>,
    /// Bound exactly as the library computes it (relaxed NLL + penalty, or -inf if not converged).
    pub lb: f64,
    pub pen: f64,
    /// Relaxed-fit NLL actually returned (finite even if not converged).
    pub relax_nll: f64,
    pub converged: bool,
    /// The relaxed model and merged fixed list (kept so a caller can multi-start the relaxation).
    pub relaxed: Option<(ParametricModel, Vec<(String, f64)>)>,
    pub relax_point: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct GroupInfo {
    pub ch_idx: usize,
    pub slot_indices: Vec<usize>,
    pub options: Vec<OptionInfo>,
    pub min_lb: f64,
    pub spread: f64,
}

#[derive(Clone, Debug)]
pub struct PruneRec {
    /// Depth of the node that was cut (number of groups already assigned, counting the cut one).
    pub depth: usize,
    /// Partial assignment `slot -> candidate` of the cut subtree (None = unassigned).
    pub partial: Vec<Option<usize>>,
    /// Bound value used in the test (before subtracting the safety margin).
    pub bound: f64,
    /// Incumbent at the time of the cut.
    pub incumbent: f64,
    /// true = cut by the sibling `break` (covers this and all later siblings).
    pub sibling_break: bool,
}

#[derive(Clone, Debug)]
pub struct LeafRec {
    pub combo: Vec<usize>,
    pub pen_nll: f64,
    pub raw_nll: f64,
    pub converged: bool,
    pub point: Vec<f64>,
    pub leaf_bound: f64,
    pub incumbent_before: f64,
}

#[derive(Clone, Debug, Default)]
pub struct BnbTrace {
    pub fallback: Option<String>,
    pub fixed_channels_lb: f64,
    pub fixed_channel_info: Vec<(usize, f64, bool)>,
    pub groups: Vec<GroupInfo>,
    pub suffix_min: Vec<f64>,
    pub leaves: Vec<LeafRec>,
    pub prunes: Vec<PruneRec>,
    pub n_relax_fits: usize,
}

impl BnbTrace {
    /// Bound the library attaches to a complete combination (sum of per-group option bounds plus
    /// the fixed-channel bound), i.e. the value compared with the incumbent at a leaf.
    pub fn leaf_bound(&self, combo: &[usize]) -> f64 {
        let mut tot = self.fixed_channels_lb;
        for g in &self.groups {
            let local: Vec<usize> = g.slot_indices.iter().map(|&s| combo[s]).collect();
            match g.options.iter().find(|o| o.local == local) {
                Some(o) => tot += o.lb,
                None => return f64::NAN,
            }
        }
        tot
    }

    pub fn best(&self) -> Option<&LeafRec> {
        // Same selection rule as fit_discrete_with (is_better_combo, discrete.rs:1049-1063).
        let mut best: Option<&LeafRec> = None;
        for l in &self.leaves {
            match best {
                None => best = Some(l),
                Some(b) => {
                    if is_better_combo(l.pen_nll, &l.combo, b.pen_nll, &b.combo) {
                        best = Some(l);
                    }
                }
            }
        }
        best
    }
}

/// Copy of `is_better_combo` (discrete.rs:1049-1063).
pub fn is_better_combo(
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

/// Instrumented replica of `solve_branch_and_bound`. Control flow, fit calls, start points and
/// comparison operators are kept identical to discrete.rs:1473-1721; only bookkeeping is added.
/// `keep_models` keeps a clone of each relaxed model for later multi-start checks.
pub fn bnb_replica(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    start_hint: Option<&[f64]>,
    fit_opts: &ParametricFitOptions,
    keep_models: bool,
) -> Result<BnbTrace, String> {
    let mut tr = BnbTrace::default();
    let total_combos = model.total_combinations();
    if model.slots.len() <= 1 || total_combos <= 1 {
        tr.fallback = Some("<=1 slot or <=1 combination".into());
        return Ok(tr);
    }

    let (constraint_shares, formula_shares) = compute_constraint_shares(model);

    let mut channel_slots: HashMap<usize, Vec<usize>> = HashMap::new();
    for (s_idx, slot) in model.slots.iter().enumerate() {
        channel_slots
            .entry(slot.channel_idx)
            .or_default()
            .push(s_idx);
    }

    // 1. Lower bound for every unmasked non-discrete channel.
    let mut fixed_channels_lb = 0.0_f64;
    for (ch_idx, ch) in model.base.channels.iter().enumerate() {
        if ch.is_masked() || channel_slots.contains_key(&ch_idx) {
            continue;
        }
        let (relaxed, unused_fixed) = build_single_channel_relaxation(
            &model.base,
            ch_idx,
            &constraint_shares,
            &formula_shares,
        );
        let merged = merge_fixed(fixed, &unused_fixed);
        let mut res =
            fit_parametric_with(&relaxed, &merged, start_hint, fit_opts, &combine_fit::quiet)?;
        tr.n_relax_fits += 1;
        if start_hint.is_some() && (!res.converged || !res.nll.is_finite()) {
            let retry =
                fit_parametric_with(&relaxed, &merged, None, fit_opts, &combine_fit::quiet)?;
            tr.n_relax_fits += 1;
            if retry.nll.is_finite() && (!res.nll.is_finite() || retry.nll < res.nll) {
                res = retry;
            }
        }
        tr.fixed_channel_info.push((ch_idx, res.nll, res.converged));
        if !res.converged || !res.nll.is_finite() {
            tr.fallback = Some(format!("fixed channel {ch_idx} relaxation not converged"));
            return Ok(tr);
        }
        fixed_channels_lb += res.nll;
    }
    tr.fixed_channels_lb = fixed_channels_lb;

    let mask = model.constant_mask();
    let mut groups: Vec<GroupInfo> = Vec::with_capacity(channel_slots.len());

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
            tr.fallback = Some(format!("channel {ch_idx} has >64 local combinations"));
            return Ok(tr);
        }

        let mut options: Vec<OptionInfo> = Vec::with_capacity(local_combos.len());
        for local in local_combos {
            let mut pen = 0.0_f64;
            for (&s_idx, &c_idx) in slot_indices.iter().zip(&local) {
                pen += model.slots[s_idx].penalty_for(c_idx, &mask);
            }
            if is_masked {
                options.push(OptionInfo {
                    local,
                    lb: pen,
                    pen,
                    relax_nll: 0.0,
                    converged: true,
                    relaxed: None,
                    relax_point: Vec::new(),
                });
                continue;
            }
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
            let (relaxed, unused_fixed) = build_single_channel_relaxation(
                &swapped,
                ch_idx,
                &constraint_shares,
                &formula_shares,
            );
            let merged = merge_fixed(fixed, &unused_fixed);

            let mut res =
                fit_parametric_with(&relaxed, &merged, None, fit_opts, &combine_fit::quiet)?;
            tr.n_relax_fits += 1;
            if let Some(hint) = start_hint {
                let alt = fit_parametric_with(
                    &relaxed,
                    &merged,
                    Some(hint),
                    fit_opts,
                    &combine_fit::quiet,
                )?;
                tr.n_relax_fits += 1;
                if alt.nll.is_finite() && (!res.nll.is_finite() || alt.nll < res.nll) {
                    res = alt;
                }
            }
            let lb = if res.converged && res.nll.is_finite() {
                res.nll + pen
            } else {
                f64::NEG_INFINITY
            };
            options.push(OptionInfo {
                local,
                lb,
                pen,
                relax_nll: res.nll,
                converged: res.converged,
                relaxed: if keep_models {
                    Some((relaxed, merged))
                } else {
                    None
                },
                relax_point: res.point.clone(),
            });
        }

        options.sort_by(|a, b| a.lb.total_cmp(&b.lb).then_with(|| a.local.cmp(&b.local)));
        let min_lb = options.first().map_or(f64::NEG_INFINITY, |o| o.lb);
        let max_lb = options
            .iter()
            .map(|o| o.lb)
            .filter(|v| v.is_finite())
            .fold(min_lb, f64::max);
        let spread = if min_lb.is_finite() && max_lb.is_finite() {
            (max_lb - min_lb).max(0.0)
        } else {
            0.0
        };
        groups.push(GroupInfo {
            ch_idx,
            slot_indices: slot_indices.clone(),
            options,
            min_lb,
            spread,
        });
    }

    groups.sort_by(|a, b| b.spread.total_cmp(&a.spread));

    let n_groups = groups.len();
    let mut suffix_min = vec![0.0_f64; n_groups + 1];
    for d in (0..n_groups).rev() {
        suffix_min[d] = suffix_min[d + 1] + groups[d].min_lb;
    }

    struct SearchState<'a> {
        model: &'a DiscreteModel,
        fixed: &'a [(String, f64)],
        start_hint: Option<&'a [f64]>,
        fit_opts: &'a ParametricFitOptions,
        groups: &'a [GroupInfo],
        suffix_min: &'a [f64],
        fixed_channels_lb: f64,
        best_pen: f64,
        best_point: Option<Vec<f64>>,
        leaves: Vec<LeafRec>,
        prunes: Vec<PruneRec>,
        assigned: Vec<Option<usize>>,
    }

    fn dfs(
        st: &mut SearchState<'_>,
        depth: usize,
        accum_lb: f64,
        combo: &mut [usize],
    ) -> Result<(), String> {
        let lower_bound = st.fixed_channels_lb + accum_lb + st.suffix_min[depth];
        if st.best_pen.is_finite()
            && lower_bound.is_finite()
            && lower_bound - BNB_PRUNE_SAFETY > st.best_pen
        {
            st.prunes.push(PruneRec {
                depth,
                partial: st.assigned.clone(),
                bound: lower_bound,
                incumbent: st.best_pen,
                sibling_break: false,
            });
            return Ok(());
        }

        if depth == st.groups.len() {
            let hint = st.best_point.as_deref().or(st.start_hint);
            let ev = evaluate_combo(st.model, combo, st.fixed, hint, st.fit_opts)?;
            let before = st.best_pen;
            if ev.penalized_nll.is_finite() && ev.penalized_nll < st.best_pen {
                st.best_pen = ev.penalized_nll;
                st.best_point = Some(ev.fit.point.clone());
            }
            st.leaves.push(LeafRec {
                combo: ev.combo.clone(),
                pen_nll: ev.penalized_nll,
                raw_nll: ev.raw_nll,
                converged: ev.fit.converged,
                point: ev.fit.point.clone(),
                leaf_bound: lower_bound,
                incumbent_before: before,
            });
            return Ok(());
        }

        let n_opt = st.groups[depth].options.len();
        for oi in 0..n_opt {
            let (local, lb) = {
                let o = &st.groups[depth].options[oi];
                (o.local.clone(), o.lb)
            };
            let slot_indices = st.groups[depth].slot_indices.clone();
            let next_lb = st.fixed_channels_lb + accum_lb + lb + st.suffix_min[depth + 1];
            if st.best_pen.is_finite()
                && next_lb.is_finite()
                && next_lb - BNB_PRUNE_SAFETY > st.best_pen
            {
                // record one prune record per remaining sibling (they are all cut by the break)
                for oj in oi..n_opt {
                    let o = &st.groups[depth].options[oj];
                    let mut partial = st.assigned.clone();
                    for (&s_idx, &c_idx) in slot_indices.iter().zip(&o.local) {
                        partial[s_idx] = Some(c_idx);
                    }
                    let b = st.fixed_channels_lb + accum_lb + o.lb + st.suffix_min[depth + 1];
                    st.prunes.push(PruneRec {
                        depth: depth + 1,
                        partial,
                        bound: b,
                        incumbent: st.best_pen,
                        sibling_break: true,
                    });
                }
                break;
            }
            for (&s_idx, &c_idx) in slot_indices.iter().zip(&local) {
                combo[s_idx] = c_idx;
                st.assigned[s_idx] = Some(c_idx);
            }
            dfs(st, depth + 1, accum_lb + lb, combo)?;
            for &s_idx in &slot_indices {
                st.assigned[s_idx] = None;
            }
        }
        Ok(())
    }

    let mut state = SearchState {
        model,
        fixed,
        start_hint,
        fit_opts,
        groups: &groups,
        suffix_min: &suffix_min,
        fixed_channels_lb,
        best_pen: f64::INFINITY,
        best_point: None,
        leaves: Vec::new(),
        prunes: Vec::new(),
        assigned: vec![None; model.slots.len()],
    };
    let mut combo = model.default_combo();
    dfs(&mut state, 0, 0.0, &mut combo)?;
    tr.leaves = state.leaves;
    tr.prunes = state.prunes;
    tr.groups = groups;
    tr.suffix_min = suffix_min;
    Ok(tr)
}

// =====================================================================================
// 2. Independent brute force ("truth"): every combination, several starting points
// =====================================================================================

#[derive(Clone, Debug)]
pub struct TruthCombo {
    pub combo: Vec<usize>,
    /// Lowest penalised NLL found over all starts (every finite fit value is the objective at a
    /// feasible point, hence an upper bound of the true per-combination minimum).
    pub pen_nll: f64,
    pub penalty: f64,
    pub point: Vec<f64>,
    /// Penalised NLL of the cold start (model.initial) alone = what Exhaustive computes.
    pub cold_pen_nll: f64,
    pub cold_converged: bool,
    /// Number of distinct basins seen (values differing by > 1e-5).
    pub n_basins: usize,
}

/// Draw a random start inside the box bounds (around the initial value when unbounded).
pub fn random_start(base: &ParametricModel, rng: &mut Rng, spread: f64) -> Vec<f64> {
    let mut p = base.initial.clone();
    for i in 0..p.len() {
        if base.constant.contains(&i) {
            continue;
        }
        let (lo, hi) = base.bounds[i];
        let x0 = base.initial[i];
        let u = rng.uniform();
        let v = if lo.is_finite() && hi.is_finite() {
            // mix: half of the time uniform in the box, otherwise near the initial value
            if rng.uniform() < 0.25 {
                lo + u * (hi - lo)
            } else {
                let w = spread * ((hi - lo) * 0.05).min(2.0 * x0.abs().max(0.5));
                (x0 + (2.0 * u - 1.0) * w).clamp(lo, hi)
            }
        } else {
            let w = spread * x0.abs().max(1.0);
            let v = x0 + (2.0 * u - 1.0) * w;
            v.clamp(lo, hi)
        };
        p[i] = v;
    }
    p
}

pub fn brute_force_truth(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    fit_opts: &ParametricFitOptions,
    n_random: usize,
    seed: u64,
    extra_starts: &[Vec<f64>],
    top_m: usize,
    cold: Option<&[(Vec<usize>, f64, f64, bool)]>,
) -> Result<Vec<TruthCombo>, String> {
    let combos = model.enumerate_combinations();
    let mut rng = Rng::new(seed ^ 0xB3B0_0000_0000_0001);
    let mut out: Vec<TruthCombo> = Vec::with_capacity(combos.len());
    let mut mats = Vec::with_capacity(combos.len());
    // pass 1: cold start (model.initial; taken from the Exhaustive record when supplied, which is
    // the same computation) + the caller's extra starts for EVERY combination
    for combo in &combos {
        let (mat, inactive_fixed, penalty) = model.materialize(combo)?;
        let merged = merge_fixed(fixed, &inactive_fixed);
        let mut vals: Vec<f64> = Vec::new();
        let mut best_nll = f64::INFINITY;
        let mut best_point = model.base.initial.clone();
        let (cold_pen, cold_conv) = match cold.and_then(|c| c.iter().find(|r| r.0 == *combo)) {
            Some((_, pen, raw, conv)) => {
                if raw.is_finite() {
                    best_nll = *raw;
                    vals.push(*raw);
                }
                (*pen, *conv)
            }
            None => {
                let c = fit_parametric_with(&mat, &merged, None, fit_opts, &combine_fit::quiet)?;
                if c.nll.is_finite() {
                    best_nll = c.nll;
                    vals.push(c.nll);
                    best_point = c.point.clone();
                }
                (if c.nll.is_finite() { c.nll + penalty } else { f64::INFINITY }, c.converged)
            }
        };
        for s in extra_starts {
            if let Ok(f) = fit_parametric_with(&mat, &merged, Some(s), fit_opts, &combine_fit::quiet) {
                if f.nll.is_finite() {
                    vals.push(f.nll);
                    if f.nll < best_nll {
                        best_nll = f.nll;
                        best_point = f.point.clone();
                    }
                }
            }
        }
        out.push(TruthCombo {
            combo: combo.clone(),
            pen_nll: if best_nll.is_finite() { best_nll + penalty } else { f64::INFINITY },
            penalty,
            point: best_point,
            cold_pen_nll: cold_pen,
            cold_converged: cold_conv,
            n_basins: count_basins(&mut vals),
        });
        mats.push((mat, merged, vals));
    }
    // pass 2: random starts + cold start, for the top_m combinations
    let mut order: Vec<usize> = (0..out.len()).collect();
    order.sort_by(|&a, &b| out[a].pen_nll.total_cmp(&out[b].pen_nll));
    for &ci in order.iter().take(top_m) {
        let penalty = out[ci].penalty;
        let (mat, merged, vals) = &mut mats[ci];
        let mut starts: Vec<Vec<f64>> = Vec::new();
        for _ in 0..n_random {
            starts.push(random_start(&model.base, &mut rng, 1.0));
        }
        for s in &starts {
            if let Ok(f) = fit_parametric_with(mat, merged, Some(s), fit_opts, &combine_fit::quiet) {
                if f.nll.is_finite() {
                    vals.push(f.nll);
                    if f.nll + penalty < out[ci].pen_nll {
                        out[ci].pen_nll = f.nll + penalty;
                        out[ci].point = f.point.clone();
                    }
                }
            }
        }
        out[ci].n_basins = count_basins(vals);
    }
    Ok(out)
}

fn count_basins(vals: &mut Vec<f64>) -> usize {
    vals.sort_by(|a, b| a.total_cmp(b));
    let mut n_basins = 0usize;
    let mut last = f64::NEG_INFINITY;
    for v in vals.iter() {
        if *v - last > 1e-5 {
            n_basins += 1;
            last = *v;
        }
    }
    n_basins
}

/// Multi-start a relaxed single-channel model; returns the lowest finite NLL found.
pub fn multistart_relaxed(
    relaxed: &ParametricModel,
    merged: &[(String, f64)],
    fit_opts: &ParametricFitOptions,
    n_random: usize,
    seed: u64,
    extra: &[Vec<f64>],
) -> f64 {
    let mut rng = Rng::new(seed ^ 0xB3B0_0000_0000_0002);
    let mut best = f64::INFINITY;
    if let Ok(f) = fit_parametric_with(relaxed, merged, None, fit_opts, &combine_fit::quiet) {
        if f.nll.is_finite() {
            best = best.min(f.nll);
        }
    }
    for _ in 0..n_random {
        let s = random_start(relaxed, &mut rng, 1.0);
        if let Ok(f) = fit_parametric_with(relaxed, merged, Some(&s), fit_opts, &combine_fit::quiet) {
            if f.nll.is_finite() {
                best = best.min(f.nll);
            }
        }
    }
    for s in extra {
        if let Ok(f) = fit_parametric_with(relaxed, merged, Some(s), fit_opts, &combine_fit::quiet) {
            if f.nll.is_finite() {
                best = best.min(f.nll);
            }
        }
    }
    best
}

// =====================================================================================
// 3. Differential comparison of one model
// =====================================================================================

#[derive(Clone, Debug, Default)]
pub struct CaseReport {
    pub label: String,
    pub total: usize,
    pub exh_pen: f64,
    pub exh_combo: Vec<usize>,
    pub exh_converged: bool,
    pub bnb_pen: f64,
    pub bnb_combo: Vec<usize>,
    pub bnb_converged: bool,
    pub bnb_evaluated: usize,
    pub truth_pen: f64,
    pub truth_combo: Vec<usize>,
    pub d_bnb_exh: f64,
    pub d_exh_truth: f64,
    pub d_bnb_truth: f64,
    pub replica_ok: bool,
    pub replica_fallback: Option<String>,
    pub n_prune_events: usize,
    /// min over all complete combinations of truth(k) - leaf_bound(k) (negative = invalid bound).
    pub min_leaf_slack: f64,
    pub min_leaf_slack_combo: Vec<usize>,
    /// min over prune records of (true subtree minimum - bound used).
    pub min_prune_slack: f64,
    /// min over prune records of (true subtree minimum - incumbent): negative = a strictly better
    /// combination was cut.
    pub min_prune_margin: f64,
    /// number of combinations whose library bound exceeds the brute-force value by > 1e-6.
    pub n_invalid_bounds: usize,
    pub max_bound_excess: f64,
    pub truth_multi_basin: usize,
    pub class: String,
    pub max_point_diff: f64,
    pub n_unconverged_relax: usize,
    pub n_groups: usize,
    pub sum_group_slack_at_opt: f64,
    pub t_exh: f64,
    pub t_bnb: f64,
    pub t_truth: f64,
}

pub fn default_search_opts() -> ParametricFitOptions {
    ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    }
}

/// Run Exhaustive, BranchAndBound (library), the instrumented replica and the brute force on
/// one model and classify any discrepancy.
pub fn compare_case(
    label: &str,
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    start_hint: Option<&[f64]>,
    n_random: usize,
    seed: u64,
) -> Result<(CaseReport, BnbTrace, Vec<TruthCombo>, DiscreteFitResult, DiscreteFitResult), String> {
    let opts = default_search_opts();
    let t0 = std::time::Instant::now();
    let exh = fit_discrete_with(model, fixed, start_hint, &opts, EnvelopeStrategy::Exhaustive, &combine_fit::quiet)?;
    let t_exh = t0.elapsed().as_secs_f64();
    let t0 = std::time::Instant::now();
    let bnb = fit_discrete_with(model, fixed, start_hint, &opts, EnvelopeStrategy::BranchAndBound, &combine_fit::quiet)?;
    let t_bnb = t0.elapsed().as_secs_f64();
    let tr = bnb_replica(model, fixed, start_hint, &opts, false)?;

    let mut extra: Vec<Vec<f64>> = Vec::new();
    if exh.best_fit.point.len() == model.base.names.len() {
        extra.push(exh.best_fit.point.clone());
    }
    if bnb.best_fit.point.len() == model.base.names.len() {
        let same = extra.iter().any(|e| {
            e.iter().zip(&bnb.best_fit.point).all(|(a, b)| (a - b).abs() <= 1e-6 * (1.0 + a.abs()))
        });
        if !same {
            extra.push(bnb.best_fit.point.clone());
        }
    }
    if let Some(h) = start_hint {
        extra.push(h.to_vec());
    }
    let t0 = std::time::Instant::now();
    let truth = brute_force_truth(model, fixed, &opts, n_random, seed, &extra, 6, Some(&exh.per_combo_nll))?;
    let t_truth = t0.elapsed().as_secs_f64();

    let mut rep = CaseReport {
        t_exh,
        t_bnb,
        t_truth,
        label: label.to_string(),
        total: model.total_combinations(),
        exh_pen: exh.penalized_nll,
        exh_combo: exh.best_combo.clone(),
        exh_converged: exh.best_fit.converged,
        bnb_pen: bnb.penalized_nll,
        bnb_combo: bnb.best_combo.clone(),
        bnb_converged: bnb.best_fit.converged,
        bnb_evaluated: bnb.candidates_evaluated,
        ..CaseReport::default()
    };

    // fold in every value the two library strategies found (they are feasible-point values too)
    let mut truth_map: HashMap<Vec<usize>, f64> = truth.iter().map(|t| (t.combo.clone(), t.pen_nll)).collect();
    for (c, pen, _, _) in exh.per_combo_nll.iter().chain(bnb.per_combo_nll.iter()) {
        if pen.is_finite() {
            let e = truth_map.entry(c.clone()).or_insert(f64::INFINITY);
            if *pen < *e {
                *e = *pen;
            }
        }
    }
    let (mut t_best, mut t_combo) = (f64::INFINITY, Vec::new());
    for t in &truth {
        let v = truth_map[&t.combo];
        if v < t_best {
            t_best = v;
            t_combo = t.combo.clone();
        }
    }
    rep.truth_pen = t_best;
    rep.truth_combo = t_combo.clone();
    rep.truth_multi_basin = truth.iter().filter(|t| t.n_basins > 1).count();
    rep.d_bnb_exh = rep.bnb_pen - rep.exh_pen;
    rep.d_exh_truth = rep.exh_pen - rep.truth_pen;
    rep.d_bnb_truth = rep.bnb_pen - rep.truth_pen;
    rep.max_point_diff = if exh.best_fit.point.len() == bnb.best_fit.point.len() {
        exh.best_fit
            .point
            .iter()
            .zip(&bnb.best_fit.point)
            .map(|(a, b)| (a - b).abs() / (1.0 + a.abs()))
            .fold(0.0, f64::max)
    } else {
        f64::NAN
    };

    // replica fidelity check
    rep.replica_fallback = tr.fallback.clone();
    if tr.fallback.is_none() {
        let mut rl: Vec<(Vec<usize>, f64)> = tr.leaves.iter().map(|l| (l.combo.clone(), l.pen_nll)).collect();
        rl.sort_by(|a, b| a.0.cmp(&b.0));
        let ll: Vec<(Vec<usize>, f64)> = bnb.per_combo_nll.iter().map(|(c, p, _, _)| (c.clone(), *p)).collect();
        rep.replica_ok = rl.len() == ll.len()
            && rl.iter().zip(&ll).all(|(a, b)| a.0 == b.0 && (a.1 == b.1 || (a.1.is_infinite() && b.1.is_infinite())));
        rep.n_prune_events = tr.prunes.len();
        rep.n_groups = tr.groups.len();
        rep.n_unconverged_relax = tr.groups.iter().flat_map(|g| g.options.iter()).filter(|o| !o.converged).count();

        // leaf slack for every combination
        rep.min_leaf_slack = f64::INFINITY;
        rep.max_bound_excess = f64::NEG_INFINITY;
        for t in &truth {
            let v = truth_map[&t.combo];
            let lb = tr.leaf_bound(&t.combo);
            if lb.is_finite() && v.is_finite() {
                let slack = v - lb;
                if slack < rep.min_leaf_slack {
                    rep.min_leaf_slack = slack;
                    rep.min_leaf_slack_combo = t.combo.clone();
                }
                if -slack > 1e-6 {
                    rep.n_invalid_bounds += 1;
                }
                if -slack > rep.max_bound_excess {
                    rep.max_bound_excess = -slack;
                }
            }
        }
        // prune records: true subtree minimum vs bound and vs incumbent
        rep.min_prune_slack = f64::INFINITY;
        rep.min_prune_margin = f64::INFINITY;
        for p in &tr.prunes {
            let mut sub_min = f64::INFINITY;
            for t in &truth {
                let ok = t.combo.iter().zip(&p.partial).all(|(c, a)| a.map_or(true, |x| x == *c));
                if ok {
                    let v = truth_map[&t.combo];
                    if v < sub_min {
                        sub_min = v;
                    }
                }
            }
            if sub_min.is_finite() && p.bound.is_finite() {
                rep.min_prune_slack = rep.min_prune_slack.min(sub_min - p.bound);
                rep.min_prune_margin = rep.min_prune_margin.min(sub_min - p.incumbent);
            }
        }
        rep.sum_group_slack_at_opt = truth_map[&t_combo] - tr.leaf_bound(&t_combo);
    } else {
        rep.replica_ok = bnb.candidates_evaluated == rep.total;
        rep.min_leaf_slack = f64::NAN;
        rep.min_prune_slack = f64::NAN;
        rep.min_prune_margin = f64::NAN;
    }

    // classification
    let tol = 1e-5;
    let mut class = Vec::new();
    if rep.d_bnb_truth > tol {
        let evaluated = bnb.per_combo_nll.iter().find(|(c, _, _, _)| *c == t_combo);
        match evaluated {
            None => {
                if tr.fallback.is_none() {
                    let lb = tr.leaf_bound(&t_combo);
                    if lb > rep.truth_pen + 1e-6 {
                        class.push("BNB_PRUNED_OPT:invalid-bound(i)".to_string());
                    } else {
                        class.push("BNB_PRUNED_OPT:bound-valid?!".to_string());
                    }
                } else {
                    class.push("BNB_MISSING_OPT:fallback?!".to_string());
                }
            }
            Some((_, pen, _, _)) => {
                if *pen > rep.truth_pen + tol {
                    class.push("BNB_LEAF_LOCALMIN(iv)".to_string());
                } else {
                    class.push("BNB_SELECTION?!".to_string());
                }
            }
        }
    }
    if rep.d_exh_truth > tol {
        class.push("EXH_LOCALMIN(ii)".to_string());
    }
    if rep.d_bnb_exh.abs() > tol && class.is_empty() {
        class.push("DIFF_UNEXPLAINED".to_string());
    }
    if rep.d_bnb_exh.abs() > 1e-6 && rep.d_bnb_exh.abs() <= tol && class.is_empty() {
        class.push("tol(iii)".to_string());
    }
    if rep.n_invalid_bounds > 0 {
        class.push(format!("INVALID_BOUNDS:{}", rep.n_invalid_bounds));
    }
    if class.is_empty() {
        class.push("ok".to_string());
    }
    rep.class = class.join("+");
    Ok((rep, tr, truth, exh, bnb))
}

pub fn fmt_combo(c: &[usize]) -> String {
    let v: Vec<String> = c.iter().map(|x| x.to_string()).collect();
    format!("[{}]", v.join(","))
}

pub fn print_report_line(r: &CaseReport) {
    println!(
        "{:<26} tot={:<5} bnb_eval={:<5} exh={:.6} bnb={:.6} truth={:.6} d(b-e)={:+.2e} d(e-t)={:+.2e} d(b-t)={:+.2e} combo e{} b{} t{} minLeafSlack={:+.3e} minPruneSlack={:+.3e} minPruneMargin={:+.3e} inval={} replica={} t(e/b/t)={:.2}/{:.2}/{:.2}s class={}",
        r.label,
        r.total,
        r.bnb_evaluated,
        r.exh_pen,
        r.bnb_pen,
        r.truth_pen,
        r.d_bnb_exh,
        r.d_exh_truth,
        r.d_bnb_truth,
        fmt_combo(&r.exh_combo),
        fmt_combo(&r.bnb_combo),
        fmt_combo(&r.truth_combo),
        r.min_leaf_slack,
        r.min_prune_slack,
        r.min_prune_margin,
        r.n_invalid_bounds,
        if r.replica_ok { "ok" } else { "MISMATCH" },
        r.t_exh,
        r.t_bnb,
        r.t_truth,
        r.class
    );
}

// =====================================================================================
// 4. Random model building blocks
// =====================================================================================

pub const X_LO: f64 = 105.0;
pub const X_HI: f64 = 160.0;

#[derive(Clone, Debug)]
pub enum Truth {
    Exp(f64),
    Pow(f64),
    TwoExp { l1: f64, l2: f64, f1: f64 },
    /// density proportional to a(1-t)^2 + 2 b t(1-t) + c t^2 on t in [0,1]
    Hump { a: f64, b: f64, c: f64 },
}

impl Truth {
    pub fn density(&self, x: f64) -> f64 {
        // unnormalised
        match self {
            Truth::Exp(l) => (l * (x - X_LO)).exp(),
            Truth::Pow(a) => (x / X_LO).powf(*a),
            Truth::TwoExp { l1, l2, f1 } => {
                let n1 = ((l1 * (X_HI - X_LO)).exp() - 1.0) / l1;
                let n2 = ((l2 * (X_HI - X_LO)).exp() - 1.0) / l2;
                f1 * (l1 * (x - X_LO)).exp() / n1 + (1.0 - f1) * (l2 * (x - X_LO)).exp() / n2
            }
            Truth::Hump { a, b, c } => {
                let t = (x - X_LO) / (X_HI - X_LO);
                a * (1.0 - t) * (1.0 - t) + 2.0 * b * t * (1.0 - t) + c * t * t
            }
        }
    }

    /// Integral of the unnormalised density over [a, b] by composite Simpson (generation only).
    pub fn integral(&self, a: f64, b: f64) -> f64 {
        let n = 64;
        let h = (b - a) / n as f64;
        let mut s = self.density(a) + self.density(b);
        for i in 1..n {
            let x = a + h * i as f64;
            s += if i % 2 == 1 { 4.0 } else { 2.0 } * self.density(x);
        }
        s * h / 3.0
    }

    pub fn sample(&self, rng: &mut Rng) -> f64 {
        // accept-reject against the maximum on a grid (monotone or single hump: grid max * 1.05)
        let mut fmax = 0.0_f64;
        for i in 0..=200 {
            let x = X_LO + (X_HI - X_LO) * i as f64 / 200.0;
            fmax = fmax.max(self.density(x));
        }
        fmax *= 1.05;
        loop {
            let x = X_LO + rng.uniform() * (X_HI - X_LO);
            if rng.uniform() * fmax <= self.density(x) {
                return x;
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Cand {
    Exp,
    Pow,
    /// Bernstein of given degree (c0 fixed to 1, degree free coefficients)
    Bern(usize),
    /// Chebychev with given number of free coefficients
    Cheb(usize),
    /// c1 fixed 1: exp(l1 x) + c2 exp(l2 x)
    SumExp2,
    /// Laurent with given number of terms (first coefficient fixed 1)
    Laurent(usize),
    /// Exponential whose slope is lam_c + a * theta_shape (shared constrained shape nuisance)
    ExpShift(f64),
    /// Power law whose index is alpha_c + a * theta_shape
    PowShift(f64),
    /// Exponential using ONE slope parameter shared by all categories
    ExpGlobal,
    /// A Gaussian "turn-on bump" candidate with free mean and width (deliberately multimodal)
    GausBkg,
    /// Exact duplicate of Exp with its own parameter (ties) and an explicit n_params override
    ExpDup(f64),
    /// Bernstein with squared coefficients (sign-symmetric minima)
    BernSq(usize),
    /// Power law with index a0 + a * theta_shape and NO own parameter
    PowNuis { a0: f64, a: f64 },
    /// Exponential with slope l0 + a * theta_shape and NO own parameter
    ExpNuis { l0: f64, a: f64 },
}

#[derive(Clone, Debug)]
pub struct Bump {
    /// number of injected events (may be negative for binned channels = a local deficit)
    pub n: f64,
    pub mean: f64,
    pub sigma: f64,
}

#[derive(Clone, Debug)]
pub enum BkgNorm {
    /// free normalisation parameter, initial = scale * observed count
    Free { init_scale: f64 },
    /// B0 * exp(kappa * theta_lumi), no free normalisation
    Lumi { b0: f64, kappa: f64 },
    /// tf * nbkg of another category (formula / rateParam coupling); tf is a constrained parameter
    Tied { src_cat: usize, tf0: f64, tf_sigma: f64 },
}

#[derive(Clone, Debug)]
pub struct CatSpec {
    pub n_bkg: f64,
    pub truth: Truth,
    pub bumps: Vec<Bump>,
    pub cands: Vec<Cand>,
    /// 0 = unbinned
    pub n_bins: usize,
    pub sig_s: f64,
    pub sig_mean: f64,
    pub sig_sigma: f64,
    /// signal yield factor exp(kappa_sig * theta_lumi)
    pub kappa_sig: f64,
    /// signal mean = sig_mean + jes_shift * theta_jes
    pub jes_shift: f64,
    pub bkg_norm: BkgNorm,
    /// interference coefficient: yield = s (r^2 + a r) in SigMode::Interf
    pub int_a: f64,
    /// optional second background component with its own slot: (fraction of n_bkg, truth, cands)
    pub extra: Option<(f64, Truth, Vec<Cand>)>,
    /// explicit penalty factor for this category's slot(s)
    pub correction: f64,
    /// Poisson-fluctuate binned counts (false = Asimov-like expected counts rounded to f64)
    pub fluctuate: bool,
}

impl Default for CatSpec {
    fn default() -> Self {
        Self {
            n_bkg: 300.0,
            truth: Truth::Exp(-0.03),
            bumps: Vec::new(),
            cands: vec![Cand::Exp, Cand::Pow],
            n_bins: 40,
            sig_s: 20.0,
            sig_mean: 125.0,
            sig_sigma: 1.8,
            kappa_sig: 0.0,
            jes_shift: 0.0,
            bkg_norm: BkgNorm::Free { init_scale: 1.0 },
            int_a: 0.0,
            extra: None,
            correction: 0.5,
            fluctuate: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum SigMode {
    Linear,
    Quadratic,
    Interf,
}

#[derive(Clone, Debug)]
pub struct ModelSpec {
    pub seed: u64,
    pub cats: Vec<CatSpec>,
    pub poi_init: f64,
    pub poi_bounds: (f64, f64),
    pub sig_mode: SigMode,
    /// Gaussian width of the lumi-like nuisance; None = parameter absent; INFINITY = unconstrained
    pub lumi_sigma: Option<f64>,
    pub lumi_gobs: f64,
    pub jes_sigma: Option<f64>,
    pub jes_gobs: f64,
    /// shared background-shape nuisance used by ExpShift / PowShift candidates
    pub shape_sigma: Option<f64>,
    pub nuis_bounds: (f64, f64),
}

impl Default for ModelSpec {
    fn default() -> Self {
        Self {
            seed: 1,
            cats: Vec::new(),
            poi_init: 1.0,
            poi_bounds: (-5.0, 10.0),
            sig_mode: SigMode::Linear,
            lumi_sigma: None,
            lumi_gobs: 0.0,
            jes_sigma: None,
            jes_gobs: 0.0,
            shape_sigma: None,
            nuis_bounds: (-8.0, 8.0),
        }
    }
}

pub struct Built {
    pub model: DiscreteModel,
    pub n_events: Vec<f64>,
}

fn gen_events(rng: &mut Rng, truth: &Truth, n: usize) -> Vec<f64> {
    (0..n).map(|_| truth.sample(rng)).collect()
}

fn gen_bump(rng: &mut Rng, b: &Bump) -> Vec<f64> {
    let n = if b.n > 0.0 { b.n.round() as usize } else { 0 };
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        let x = rng.normal(b.mean, b.sigma);
        if x > X_LO && x < X_HI {
            v.push(x);
        }
    }
    v
}

fn norm_cdf(z: f64) -> f64 {
    // Abramowitz-Stegun 7.1.26 based (only used to fill expected bump counts in binned generation)
    let t = 1.0 / (1.0 + 0.3275911 * (z.abs() / std::f64::consts::SQRT_2));
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-(z * z) / 2.0).exp();
    if z >= 0.0 {
        0.5 * (1.0 + y)
    } else {
        0.5 * (1.0 - y)
    }
}

/// Build the candidate PDF list for one slot; registers the needed parameters in `base`.
fn make_cands(
    base: &mut ParametricModel,
    tag: &str,
    cands: &[Cand],
    shape_idx: Option<usize>,
    global_lam: &mut Option<usize>,
) -> Vec<DiscreteCandidate> {
    let mut out = Vec::new();
    for (k, c) in cands.iter().enumerate() {
        let t = format!("{tag}_k{k}");
        match c {
            Cand::Exp => {
                let lam = base.add_param(format!("lam_{t}"), -0.03, (-0.5, 0.2)).unwrap();
                out.push(DiscreteCandidate::new(
                    format!("exp{k}"),
                    Pdf::Exponential(Exponential { obs_idx: 0, lambda: ParamRef::Param(lam) }),
                ));
            }
            Cand::ExpDup(np) => {
                let lam = base.add_param(format!("lamd_{t}"), -0.03, (-0.5, 0.2)).unwrap();
                out.push(
                    DiscreteCandidate::new(
                        format!("expdup{k}"),
                        Pdf::Exponential(Exponential { obs_idx: 0, lambda: ParamRef::Param(lam) }),
                    )
                    .with_n_params(*np),
                );
            }
            Cand::ExpGlobal => {
                let lam = match global_lam {
                    Some(i) => *i,
                    None => {
                        let i = base.add_param("lam_global", -0.03, (-0.5, 0.2)).unwrap();
                        *global_lam = Some(i);
                        i
                    }
                };
                out.push(DiscreteCandidate::new(
                    format!("expglob{k}"),
                    Pdf::Exponential(Exponential { obs_idx: 0, lambda: ParamRef::Param(lam) }),
                ));
            }
            Cand::ExpShift(a) => {
                let lam = base.add_param(format!("lams_{t}"), -0.03, (-0.5, 0.2)).unwrap();
                let lref = match shape_idx {
                    Some(si) => ParamRef::from_expr_str(&format!("@0 + ({a}) * @1"), vec![lam, si]).unwrap(),
                    None => ParamRef::Param(lam),
                };
                out.push(DiscreteCandidate::new(
                    format!("expshift{k}"),
                    Pdf::Exponential(Exponential { obs_idx: 0, lambda: lref }),
                ));
            }
            Cand::Pow => {
                let al = base.add_param(format!("alpha_{t}"), -4.0, (-15.0, 5.0)).unwrap();
                out.push(DiscreteCandidate::new(
                    format!("pow{k}"),
                    Pdf::PowerLaw(PowerLaw { obs_idx: 0, alpha: ParamRef::Param(al) }),
                ));
            }
            Cand::PowShift(a) => {
                let al = base.add_param(format!("alphas_{t}"), -4.0, (-15.0, 5.0)).unwrap();
                let aref = match shape_idx {
                    Some(si) => ParamRef::from_expr_str(&format!("@0 + ({a}) * @1"), vec![al, si]).unwrap(),
                    None => ParamRef::Param(al),
                };
                out.push(DiscreteCandidate::new(
                    format!("powshift{k}"),
                    Pdf::PowerLaw(PowerLaw { obs_idx: 0, alpha: aref }),
                ));
            }
            Cand::Bern(d) => {
                let c0 = base.add_constant_param(format!("b0_{t}"), 1.0).unwrap();
                let mut coeffs = vec![ParamRef::Param(c0)];
                for j in 1..=*d {
                    let init = (0.6_f64).powi(j as i32).max(0.05);
                    let ci = base.add_param(format!("b{j}_{t}"), init, (0.001, 20.0)).unwrap();
                    coeffs.push(ParamRef::Param(ci));
                }
                out.push(DiscreteCandidate::new(
                    format!("bern{d}_{k}"),
                    Pdf::Bernstein(Bernstein { obs_idx: 0, x_min: X_LO, x_max: X_HI, coeffs, squared_coeffs: false }),
                ));
            }
            Cand::BernSq(d) => {
                let c0 = base.add_constant_param(format!("q0_{t}"), 1.0).unwrap();
                let mut coeffs = vec![ParamRef::Param(c0)];
                for j in 1..=*d {
                    let init = (0.7_f64).powi(j as i32).max(0.1);
                    let ci = base.add_param(format!("q{j}_{t}"), init, (-5.0, 5.0)).unwrap();
                    coeffs.push(ParamRef::Param(ci));
                }
                out.push(DiscreteCandidate::new(
                    format!("bernsq{d}_{k}"),
                    Pdf::Bernstein(Bernstein { obs_idx: 0, x_min: X_LO, x_max: X_HI, coeffs, squared_coeffs: true }),
                ));
            }
            Cand::Cheb(d) => {
                let mut coeffs = Vec::new();
                for j in 1..=*d {
                    let init = if j == 1 { -0.3 } else { 0.05 };
                    let ci = base.add_param(format!("t{j}_{t}"), init, (-1.5, 1.5)).unwrap();
                    coeffs.push(ParamRef::Param(ci));
                }
                out.push(DiscreteCandidate::new(
                    format!("cheb{d}_{k}"),
                    Pdf::Chebychev(Chebychev { obs_idx: 0, x_min: X_LO, x_max: X_HI, coeffs }),
                ));
            }
            Cand::SumExp2 => {
                let c1 = base.add_constant_param(format!("se_c1_{t}"), 1.0).unwrap();
                let l1 = base.add_param(format!("se_l1_{t}"), -0.02, (-0.5, 0.2)).unwrap();
                let c2 = base.add_param(format!("se_c2_{t}"), 5.0, (0.0, 1e6)).unwrap();
                let l2 = base.add_param(format!("se_l2_{t}"), -0.08, (-0.5, 0.2)).unwrap();
                out.push(DiscreteCandidate::new(
                    format!("sumexp_{k}"),
                    Pdf::SumExp(SumExp {
                        obs_idx: 0,
                        terms: vec![
                            (ParamRef::Param(c1), ParamRef::Param(l1)),
                            (ParamRef::Param(c2), ParamRef::Param(l2)),
                        ],
                    }),
                ));
            }
            Cand::Laurent(n) => {
                let powers = Laurent::cms_default_powers(*n);
                let mut coeffs = Vec::new();
                for j in 0..*n {
                    if j == 0 {
                        let c0 = base.add_constant_param(format!("la0_{t}"), 1.0).unwrap();
                        coeffs.push(ParamRef::Param(c0));
                    } else {
                        let ci = base.add_param(format!("la{j}_{t}"), 0.1, (0.0, 1e4)).unwrap();
                        coeffs.push(ParamRef::Param(ci));
                    }
                }
                out.push(DiscreteCandidate::new(
                    format!("laurent{n}_{k}"),
                    Pdf::Laurent(Laurent { obs_idx: 0, coeffs, powers }),
                ));
            }
            Cand::PowNuis { a0, a } => {
                let aref = match shape_idx {
                    Some(si) => ParamRef::from_expr_str(&format!("({a0}) + ({a}) * @0"), vec![si]).unwrap(),
                    None => ParamRef::Const(*a0),
                };
                out.push(DiscreteCandidate::new(
                    format!("pownuis{k}"),
                    Pdf::PowerLaw(PowerLaw { obs_idx: 0, alpha: aref }),
                ));
            }
            Cand::ExpNuis { l0, a } => {
                let lref = match shape_idx {
                    Some(si) => ParamRef::from_expr_str(&format!("({l0}) + ({a}) * @0"), vec![si]).unwrap(),
                    None => ParamRef::Const(*l0),
                };
                out.push(DiscreteCandidate::new(
                    format!("expnuis{k}"),
                    Pdf::Exponential(Exponential { obs_idx: 0, lambda: lref }),
                ));
            }
            Cand::GausBkg => {
                let m = base.add_param(format!("gb_m_{t}"), 132.0, (95.0, 170.0)).unwrap();
                let s = base.add_param(format!("gb_s_{t}"), 25.0, (2.0, 200.0)).unwrap();
                out.push(DiscreteCandidate::new(
                    format!("gausbkg_{k}"),
                    Pdf::Gaussian(Gaussian { obs_idx: 0, mean: ParamRef::Param(m), sigma: ParamRef::Param(s) }),
                ));
            }
        }
    }
    out
}

pub fn build(spec: &ModelSpec) -> Result<Built, String> {
    let mut rng = Rng::new(spec.seed);
    let mut base = ParametricModel::new();
    let r_idx = base.add_poi("r", spec.poi_init, spec.poi_bounds)?;
    let lumi_idx = match spec.lumi_sigma {
        Some(s) => {
            let i = base.add_param("lumi", 0.0, spec.nuis_bounds)?;
            if s.is_finite() {
                base.add_gaussian_constraint(i, spec.lumi_gobs, s)?;
            }
            Some(i)
        }
        None => None,
    };
    let jes_idx = match spec.jes_sigma {
        Some(s) => {
            let i = base.add_param("jes", 0.0, spec.nuis_bounds)?;
            if s.is_finite() {
                base.add_gaussian_constraint(i, spec.jes_gobs, s)?;
            }
            Some(i)
        }
        None => None,
    };
    let shape_idx = match spec.shape_sigma {
        Some(s) => {
            let i = base.add_param("shp", 0.0, spec.nuis_bounds)?;
            if s.is_finite() {
                base.add_gaussian_constraint(i, 0.0, s)?;
            }
            Some(i)
        }
        None => None,
    };

    let mut slots: Vec<DiscreteSlot> = Vec::new();
    let mut global_lam: Option<usize> = None;
    let mut nbkg_param_of_cat: Vec<Option<usize>> = Vec::new();
    let mut n_events = Vec::new();

    for (ci, cat) in spec.cats.iter().enumerate() {
        let tag = format!("c{ci}");
        // ---------------- data ----------------
        let n_extra = cat.extra.as_ref().map_or(0.0, |e| e.0 * cat.n_bkg);
        let (channel_data_unbinned, channel_counts, n_obs_total): (Option<Vec<f64>>, Option<(Vec<f64>, Vec<f64>)>, f64);
        if cat.n_bins == 0 {
            let mut ev = gen_events(&mut rng, &cat.truth, cat.n_bkg as usize);
            if let Some((_, t2, _)) = &cat.extra {
                ev.extend(gen_events(&mut rng, t2, n_extra as usize));
            }
            for b in &cat.bumps {
                ev.extend(gen_bump(&mut rng, b));
            }
            n_obs_total = ev.len() as f64;
            channel_data_unbinned = Some(ev);
            channel_counts = None;
        } else {
            let nb = cat.n_bins;
            let edges: Vec<f64> = (0..=nb).map(|i| X_LO + (X_HI - X_LO) * i as f64 / nb as f64).collect();
            let tot = cat.truth.integral(X_LO, X_HI);
            let tot2 = cat.extra.as_ref().map(|e| e.1.integral(X_LO, X_HI));
            let mut counts = Vec::with_capacity(nb);
            for b in 0..nb {
                let mut mu = cat.n_bkg * cat.truth.integral(edges[b], edges[b + 1]) / tot;
                if let (Some((_, t2, _)), Some(t2tot)) = (&cat.extra, tot2) {
                    mu += n_extra * t2.integral(edges[b], edges[b + 1]) / t2tot;
                }
                for bp in &cat.bumps {
                    let p = norm_cdf((edges[b + 1] - bp.mean) / bp.sigma) - norm_cdf((edges[b] - bp.mean) / bp.sigma);
                    mu += bp.n * p;
                }
                let mu = mu.max(0.0);
                let n = if cat.fluctuate { rng.poisson(mu) } else { mu };
                counts.push(n);
            }
            n_obs_total = counts.iter().sum();
            channel_data_unbinned = None;
            channel_counts = Some((edges, counts));
        }
        n_events.push(n_obs_total);

        // ---------------- signal component ----------------
        let mean_ref = match (jes_idx, cat.jes_shift != 0.0) {
            (Some(j), true) => ParamRef::from_expr_str(&format!("{} + ({}) * @0", cat.sig_mean, cat.jes_shift), vec![j])?,
            _ => ParamRef::Const(cat.sig_mean),
        };
        let sig_pdf = Pdf::Gaussian(Gaussian { obs_idx: 0, mean: mean_ref, sigma: ParamRef::Const(cat.sig_sigma) });
        let poi_part = match spec.sig_mode {
            SigMode::Linear => "@0".to_string(),
            SigMode::Quadratic => "@0 * @0".to_string(),
            SigMode::Interf => format!("(@0 * @0 + ({}) * @0)", cat.int_a),
        };
        let sig_yield = match (lumi_idx, cat.kappa_sig != 0.0) {
            (Some(l), true) => ParamRef::from_expr_str(
                &format!("{} * {} * exp(({}) * @1)", cat.sig_s, poi_part, cat.kappa_sig),
                vec![r_idx, l],
            )?,
            _ => ParamRef::from_expr_str(&format!("{} * {}", cat.sig_s, poi_part), vec![r_idx])?,
        };

        // ---------------- background normalisation ----------------
        let n_main = n_obs_total - n_extra;
        let bkg_yield = match &cat.bkg_norm {
            BkgNorm::Free { init_scale } => {
                let init = (init_scale * n_main).max(2.0);
                let i = base.add_param(format!("nbkg_{tag}"), init, (1e-3, (20.0 * n_main).max(50.0)))?;
                nbkg_param_of_cat.push(Some(i));
                ParamRef::Param(i)
            }
            BkgNorm::Lumi { b0, kappa } => {
                nbkg_param_of_cat.push(None);
                match lumi_idx {
                    Some(l) => ParamRef::from_expr_str(&format!("{b0} * exp(({kappa}) * @0)"), vec![l])?,
                    None => ParamRef::Const(*b0),
                }
            }
            BkgNorm::Tied { src_cat, tf0, tf_sigma } => {
                let src = nbkg_param_of_cat
                    .get(*src_cat)
                    .copied()
                    .flatten()
                    .ok_or_else(|| format!("Tied norm of cat {ci}: source cat {src_cat} has no free norm"))?;
                let tf = base.add_param(format!("tf_{tag}"), *tf0, (tf0 * 0.05, tf0 * 20.0))?;
                if tf_sigma.is_finite() {
                    base.add_gaussian_constraint(tf, *tf0, *tf_sigma)?;
                }
                nbkg_param_of_cat.push(None);
                ParamRef::from_expr_str("@0 * @1", vec![src, tf])?
            }
        };

        // ---------------- candidates ----------------
        let cands = make_cands(&mut base, &tag, &cat.cands, shape_idx, &mut global_lam);
        let mut components = vec![
            ParamComponent { name: "sig".into(), pdf: sig_pdf, yield_ref: sig_yield, is_signal: true },
            ParamComponent { name: "bkg".into(), pdf: cands[0].pdf.clone(), yield_ref: bkg_yield, is_signal: false },
        ];
        let mut extra_cands = None;
        if let Some((_, _, c2)) = &cat.extra {
            let cs = make_cands(&mut base, &format!("{tag}x"), c2, shape_idx, &mut global_lam);
            let i = base.add_param(format!("nbkg2_{tag}"), n_extra.max(2.0), (1e-3, (20.0 * n_obs_total).max(50.0)))?;
            components.push(ParamComponent {
                name: "bkg2".into(),
                pdf: cs[0].pdf.clone(),
                yield_ref: ParamRef::Param(i),
                is_signal: false,
            });
            extra_cands = Some(cs);
        }

        let ch_idx = if let Some(ev) = channel_data_unbinned {
            let ds = UnbinnedDataset::from_1d(format!("x_{tag}"), ev)?;
            base.add_channel(ParametricChannel::Unbinned {
                name: format!("cat{ci}"),
                observables: vec![format!("x_{tag}")],
                domain: vec![(X_LO, X_HI)],
                components,
                data: ds,
                masked: false,
                extended: true,
            })?
        } else {
            let (edges, counts) = channel_counts.unwrap();
            let data = BinnedParametricData::new(format!("x_{tag}"), edges.clone(), counts)?;
            base.add_channel(ParametricChannel::BinnedParametric {
                name: format!("cat{ci}"),
                observable: format!("x_{tag}"),
                bin_edges: edges,
                components,
                data,
                masked: false,
            })?
        };
        let mut slot = DiscreteSlot::new(format!("pdfindex_{tag}"), ch_idx, 1, cands);
        slot.correction = cat.correction;
        slots.push(slot);
        if let Some(cs) = extra_cands {
            let mut slot2 = DiscreteSlot::new(format!("pdfindex2_{tag}"), ch_idx, 2, cs);
            slot2.correction = cat.correction;
            slots.push(slot2);
        }
    }

    let model = DiscreteModel::new(base, slots)?;
    Ok(Built { model, n_events })
}

// ---------- small random helpers ----------
pub fn pick<T: Clone>(rng: &mut Rng, xs: &[T]) -> T {
    let i = ((rng.uniform() * xs.len() as f64) as usize).min(xs.len() - 1);
    xs[i].clone()
}
pub fn uni(rng: &mut Rng, lo: f64, hi: f64) -> f64 {
    lo + rng.uniform() * (hi - lo)
}
pub fn irange(rng: &mut Rng, lo: usize, hi: usize) -> usize {
    lo + ((rng.uniform() * (hi - lo + 1) as f64) as usize).min(hi - lo)
}
pub fn random_truth(rng: &mut Rng) -> Truth {
    match irange(rng, 0, 3) {
        0 => Truth::Exp(uni(rng, -0.06, -0.01)),
        1 => Truth::Pow(uni(rng, -7.0, -2.0)),
        2 => Truth::TwoExp { l1: uni(rng, -0.12, -0.05), l2: uni(rng, -0.02, 0.0), f1: uni(rng, 0.3, 0.7) },
        _ => Truth::Hump { a: uni(rng, 0.2, 1.0), b: uni(rng, 0.3, 1.5), c: uni(rng, 0.05, 0.5) },
    }
}
pub fn random_cands(rng: &mut Rng, n: usize, pool: &[Cand]) -> Vec<Cand> {
    // distinct picks from the pool (falls back to repeats if pool is too small)
    let mut out: Vec<Cand> = Vec::new();
    let mut guard = 0;
    while out.len() < n && guard < 1000 {
        guard += 1;
        let c = pick(rng, pool);
        if !out.contains(&c) || guard > 200 {
            out.push(c);
        }
    }
    out
}

#[derive(Default, Clone, Debug)]
pub struct Tally {
    pub n: usize,
    pub n_bnb_path: usize,
    pub n_fallback: usize,
    pub n_pruned_models: usize,
    pub sum_frac_pruned: f64,
    pub n_replica_mismatch: usize,
    pub n_disc_be: usize,
    pub n_disc_bt: usize,
    pub n_disc_et: usize,
    pub n_invalid_bound_models: usize,
    pub min_leaf_slack: f64,
    pub min_prune_slack: f64,
    pub min_prune_margin: f64,
    pub max_abs_dbe: f64,
    pub n_combo_diff: usize,
    pub total_combos: usize,
    pub total_bnb_evals: usize,
    pub classes: std::collections::BTreeMap<String, usize>,
    pub errors: usize,
}

impl Tally {
    pub fn new() -> Self {
        Self {
            min_leaf_slack: f64::INFINITY,
            min_prune_slack: f64::INFINITY,
            min_prune_margin: f64::INFINITY,
            ..Self::default()
        }
    }
    pub fn add(&mut self, r: &CaseReport) {
        self.n += 1;
        self.total_combos += r.total;
        self.total_bnb_evals += r.bnb_evaluated;
        if r.replica_fallback.is_some() {
            self.n_fallback += 1;
        } else {
            self.n_bnb_path += 1;
            if r.bnb_evaluated < r.total {
                self.n_pruned_models += 1;
            }
            self.sum_frac_pruned += 1.0 - r.bnb_evaluated as f64 / r.total as f64;
            if r.min_leaf_slack.is_finite() {
                self.min_leaf_slack = self.min_leaf_slack.min(r.min_leaf_slack);
            }
            if r.min_prune_slack.is_finite() {
                self.min_prune_slack = self.min_prune_slack.min(r.min_prune_slack);
            }
            if r.min_prune_margin.is_finite() {
                self.min_prune_margin = self.min_prune_margin.min(r.min_prune_margin);
            }
        }
        if !r.replica_ok {
            self.n_replica_mismatch += 1;
        }
        if r.d_bnb_exh.abs() > 1e-5 {
            self.n_disc_be += 1;
        }
        if r.d_bnb_truth > 1e-5 {
            self.n_disc_bt += 1;
        }
        if r.d_exh_truth > 1e-5 {
            self.n_disc_et += 1;
        }
        if r.n_invalid_bounds > 0 {
            self.n_invalid_bound_models += 1;
        }
        if r.d_bnb_exh.is_finite() {
            self.max_abs_dbe = self.max_abs_dbe.max(r.d_bnb_exh.abs());
        }
        if r.exh_combo != r.bnb_combo {
            self.n_combo_diff += 1;
        }
        *self.classes.entry(r.class.clone()).or_insert(0) += 1;
    }
    pub fn print(&self, name: &str) {
        println!(
            "SUMMARY {name}: models={} bnb_path={} fallback={} errors={} models_with_pruning={} mean_frac_pruned={:.3} total_combos={} total_bnb_evals={} replica_mismatch={} |d(bnb-exh)|>1e-5: {} d(bnb-truth)>1e-5: {} d(exh-truth)>1e-5: {} argmin_differs={} invalid_bound_models={} max|d(b-e)|={:.3e} min_leaf_slack={:+.4e} min_prune_slack={:+.4e} min_prune_margin={:+.4e}",
            self.n,
            self.n_bnb_path,
            self.n_fallback,
            self.errors,
            self.n_pruned_models,
            if self.n_bnb_path > 0 { self.sum_frac_pruned / self.n_bnb_path as f64 } else { f64::NAN },
            self.total_combos,
            self.total_bnb_evals,
            self.n_replica_mismatch,
            self.n_disc_be,
            self.n_disc_bt,
            self.n_disc_et,
            self.n_combo_diff,
            self.n_invalid_bound_models,
            self.max_abs_dbe,
            self.min_leaf_slack,
            self.min_prune_slack,
            self.min_prune_margin
        );
        println!("CLASSES {name}: {:?}", self.classes);
    }
}
