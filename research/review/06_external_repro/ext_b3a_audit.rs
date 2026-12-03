//! External review experiment (reviewer key b3a): instrumented audit of the lower bound used by
//! `EnvelopeStrategy::BranchAndBound` (src/discrete.rs:1473-1721).
//!
//! The private helpers `merge_fixed` (discrete.rs:993-1004), `evaluate_combo` (1016-1045),
//! `build_single_channel_relaxation` (1336-1388), `channel_used_params` (1391-1416),
//! `compute_constraint_shares` (1419-1469) and the bound / DFS part of `solve_branch_and_bound`
//! (1484-1720) are COPIED VERBATIM below (only change: the private method
//! `DiscreteCandidate::referenced_params` is replaced by an identical free function, and the bound
//! computation records extra diagnostics instead of returning early). The copy is validated at run
//! time: the replayed DFS must evaluate exactly the same combinations, with the same penalized NLL,
//! as the real `fit_discrete_with(.., BranchAndBound, ..)`.
//!
//! Usage: ext_b3a_audit <scenario> [args]
//!   base3            the crate's own 3-category x 3-pdf test model (tests/wave3_discrete.rs:438-581)
//!   base3fix R       same with r fixed to R

use std::collections::{BTreeSet, HashMap};

use combine_fit::discrete::{
    fit_discrete_with, DiscreteCandidate, DiscreteModel, DiscreteSlot, EnvelopeStrategy,
};
use combine_fit::fit::{FitResult, Rng};
use combine_fit::parametric::{
    fit_parametric_with, BinnedParametricData, ParamComponent, ParametricChannel,
    ParametricFitOptions, ParametricModel, UnbinnedDataset,
};
use combine_fit::pdfs::{Bernstein, Exponential, Gaussian, ParamRef, Pdf, PowerLaw};

const BNB_PRUNE_SAFETY: f64 = 1e-4; // discrete.rs:48

// ---------------------------------------------------------------------------------------------
// Verbatim copies of private crate code
// ---------------------------------------------------------------------------------------------

/// Copy of the private `DiscreteCandidate::referenced_params` (discrete.rs:122-130).
fn cand_referenced_params(c: &DiscreteCandidate) -> Vec<usize> {
    let mut refs = c.pdf.active_params();
    if let Some(yr) = &c.yield_ref {
        yr.collect_params(&mut refs);
    }
    refs.sort_unstable();
    refs.dedup();
    refs
}

/// Verbatim copy of discrete.rs:993-1004.
fn merge_fixed(user_fixed: &[(String, f64)], inactive_fixed: &[(String, f64)]) -> Vec<(String, f64)> {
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

struct ComboEval {
    combo: Vec<usize>,
    fit: FitResult,
    penalized_nll: f64,
}

/// Verbatim copy of discrete.rs:1016-1045.
fn evaluate_combo(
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
        penalized_nll,
    })
}

/// Verbatim copy of discrete.rs:1336-1388.
fn build_single_channel_relaxation(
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

/// Verbatim copy of discrete.rs:1391-1416.
fn channel_used_params(model: &ParametricModel, ch_idx: usize) -> BTreeSet<usize> {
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

/// Verbatim copy of discrete.rs:1419-1469.
fn compute_constraint_shares(model: &DiscreteModel) -> (Vec<usize>, Vec<usize>) {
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
                        for p in cand_referenced_params(cand) {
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

/// One option of a channel group: local candidate choice, the lower bound the crate would use,
/// the raw sub-fit NLL, penalty, convergence flag and sub-fit point.
#[derive(Clone)]
struct OptionRec {
    local: Vec<usize>,
    lb: f64,
    raw: f64,
    pen: f64,
    converged: bool,
    point: Vec<f64>,
    relaxed: Option<(ParametricModel, Vec<(String, f64)>)>,
}

struct GroupBounds {
    ch_idx: usize,
    slot_indices: Vec<usize>,
    options: Vec<OptionRec>,
    min_lb: f64,
    spread: f64,
}

struct Bounds {
    fixed_channels_lb: f64,
    fixed_detail: Vec<(usize, f64, bool)>,
    groups: Vec<GroupBounds>,
    would_fallback_exhaustive: bool,
    constraint_shares: Vec<usize>,
    formula_shares: Vec<usize>,
}

/// Copy of the bound computation of `solve_branch_and_bound` (discrete.rs:1484-1640).
fn compute_bounds(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    start_hint: Option<&[f64]>,
    fit_opts: &ParametricFitOptions,
) -> Result<Bounds, String> {
    let (constraint_shares, formula_shares) = compute_constraint_shares(model);
    let mut would_fallback_exhaustive = false;

    let mut channel_slots: HashMap<usize, Vec<usize>> = HashMap::new();
    for (s_idx, slot) in model.slots.iter().enumerate() {
        channel_slots.entry(slot.channel_idx).or_default().push(s_idx);
    }

    // 1. Lower bound for every unmasked non-discrete channel (discrete.rs:1496-1520).
    let mut fixed_channels_lb = 0.0_f64;
    let mut fixed_detail = Vec::new();
    for (ch_idx, ch) in model.base.channels.iter().enumerate() {
        if ch.is_masked() || channel_slots.contains_key(&ch_idx) {
            continue;
        }
        let (relaxed, unused_fixed) =
            build_single_channel_relaxation(&model.base, ch_idx, &constraint_shares, &formula_shares);
        let merged = merge_fixed(fixed, &unused_fixed);
        let mut res = fit_parametric_with(&relaxed, &merged, start_hint, fit_opts, &combine_fit::quiet)?;
        if start_hint.is_some() && (!res.converged || !res.nll.is_finite()) {
            let retry = fit_parametric_with(&relaxed, &merged, None, fit_opts, &combine_fit::quiet)?;
            if retry.nll.is_finite() && (!res.nll.is_finite() || retry.nll < res.nll) {
                res = retry;
            }
        }
        if !res.converged || !res.nll.is_finite() {
            would_fallback_exhaustive = true;
        }
        fixed_detail.push((ch_idx, res.nll, res.converged));
        fixed_channels_lb += res.nll;
    }

    // 2. Per-channel uncoupled lower bounds for every discrete channel group (discrete.rs:1531-1637).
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
            would_fallback_exhaustive = true;
        }

        let mut options: Vec<OptionRec> = Vec::with_capacity(local_combos.len());
        for local in local_combos {
            let mut pen = 0.0_f64;
            for (&s_idx, &c_idx) in slot_indices.iter().zip(&local) {
                pen += model.slots[s_idx].penalty_for(c_idx, &mask);
            }
            if is_masked {
                options.push(OptionRec {
                    local,
                    lb: pen,
                    raw: 0.0,
                    pen,
                    converged: true,
                    point: Vec::new(),
                    relaxed: None,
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
            let (relaxed, unused_fixed) =
                build_single_channel_relaxation(&swapped, ch_idx, &constraint_shares, &formula_shares);
            let merged = merge_fixed(fixed, &unused_fixed);

            let mut res = fit_parametric_with(&relaxed, &merged, None, fit_opts, &combine_fit::quiet)?;
            if let Some(hint) = start_hint {
                let alt = fit_parametric_with(&relaxed, &merged, Some(hint), fit_opts, &combine_fit::quiet)?;
                if alt.nll.is_finite() && (!res.nll.is_finite() || alt.nll < res.nll) {
                    res = alt;
                }
            }
            let lb = if res.converged && res.nll.is_finite() {
                res.nll + pen
            } else {
                f64::NEG_INFINITY
            };
            options.push(OptionRec {
                local,
                lb,
                raw: res.nll,
                pen,
                converged: res.converged,
                point: res.point.clone(),
                relaxed: Some((relaxed.clone(), merged.clone())),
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
        groups.push(GroupBounds {
            ch_idx,
            slot_indices: slot_indices.clone(),
            options,
            min_lb,
            spread,
        });
    }

    groups.sort_by(|a, b| b.spread.total_cmp(&a.spread));
    Ok(Bounds {
        fixed_channels_lb,
        fixed_detail,
        groups,
        would_fallback_exhaustive,
        constraint_shares,
        formula_shares,
    })
}

struct ReplayEvent {
    combo: Vec<usize>,
    lower_bound: f64,
    pruned: bool,
    best_pen_at_decision: f64,
    penalized_nll: f64,
}

/// Copy of the DFS of `solve_branch_and_bound` (discrete.rs:1642-1720), recording every decision.
/// Subtree prunes are recorded with `combo` holding the assigned prefix (unassigned slots = usize::MAX).
fn replay_dfs(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    start_hint: Option<&[f64]>,
    fit_opts: &ParametricFitOptions,
    b: &Bounds,
) -> Result<(Vec<ReplayEvent>, Vec<ComboEval>), String> {
    let n_groups = b.groups.len();
    let mut suffix_min = vec![0.0_f64; n_groups + 1];
    for d in (0..n_groups).rev() {
        suffix_min[d] = suffix_min[d + 1] + b.groups[d].min_lb;
    }

    struct St<'a> {
        model: &'a DiscreteModel,
        fixed: &'a [(String, f64)],
        start_hint: Option<&'a [f64]>,
        fit_opts: &'a ParametricFitOptions,
        b: &'a Bounds,
        suffix_min: Vec<f64>,
        best_pen: f64,
        best_point: Option<Vec<f64>>,
        evals: Vec<ComboEval>,
        events: Vec<ReplayEvent>,
    }

    fn dfs(st: &mut St<'_>, depth: usize, accum_lb: f64, combo: &mut [usize], assigned: &mut Vec<bool>) -> Result<(), String> {
        let lower_bound = st.b.fixed_channels_lb + accum_lb + st.suffix_min[depth];
        if st.best_pen.is_finite() && lower_bound.is_finite() && lower_bound - BNB_PRUNE_SAFETY > st.best_pen {
            st.events.push(ReplayEvent {
                combo: mark(combo, assigned),
                lower_bound,
                pruned: true,
                best_pen_at_decision: st.best_pen,
                penalized_nll: f64::NAN,
            });
            return Ok(());
        }
        if depth == st.b.groups.len() {
            let hint = st.best_point.as_deref().or(st.start_hint);
            let ev = evaluate_combo(st.model, combo, st.fixed, hint, st.fit_opts)?;
            st.events.push(ReplayEvent {
                combo: combo.to_vec(),
                lower_bound,
                pruned: false,
                best_pen_at_decision: st.best_pen,
                penalized_nll: ev.penalized_nll,
            });
            if ev.penalized_nll.is_finite() && ev.penalized_nll < st.best_pen {
                st.best_pen = ev.penalized_nll;
                st.best_point = Some(ev.fit.point.clone());
            }
            st.evals.push(ev);
            return Ok(());
        }
        let grp = &st.b.groups[depth];
        let n_opt = grp.options.len();
        for oi in 0..n_opt {
            let (local, lb) = (st.b.groups[depth].options[oi].local.clone(), st.b.groups[depth].options[oi].lb);
            let next_lb = st.b.fixed_channels_lb + accum_lb + lb + st.suffix_min[depth + 1];
            if st.best_pen.is_finite() && next_lb.is_finite() && next_lb - BNB_PRUNE_SAFETY > st.best_pen {
                // record this option and every remaining sibling as pruned (the crate `break`s here)
                for oj in oi..n_opt {
                    let o = &st.b.groups[depth].options[oj];
                    for (&s_idx, &c_idx) in st.b.groups[depth].slot_indices.iter().zip(&o.local) {
                        combo[s_idx] = c_idx;
                        assigned[s_idx] = true;
                    }
                    let lbj = st.b.fixed_channels_lb + accum_lb + o.lb + st.suffix_min[depth + 1];
                    st.events.push(ReplayEvent {
                        combo: mark(combo, assigned),
                        lower_bound: lbj,
                        pruned: true,
                        best_pen_at_decision: st.best_pen,
                        penalized_nll: f64::NAN,
                    });
                }
                for &s_idx in &st.b.groups[depth].slot_indices {
                    assigned[s_idx] = false;
                }
                break;
            }
            for (&s_idx, &c_idx) in grp.slot_indices.iter().zip(&local) {
                combo[s_idx] = c_idx;
                assigned[s_idx] = true;
            }
            dfs(st, depth + 1, accum_lb + lb, combo, assigned)?;
            for &s_idx in &st.b.groups[depth].slot_indices {
                assigned[s_idx] = false;
            }
        }
        Ok(())
    }

    fn mark(combo: &[usize], assigned: &[bool]) -> Vec<usize> {
        combo
            .iter()
            .zip(assigned)
            .map(|(&c, &a)| if a { c } else { usize::MAX })
            .collect()
    }

    let mut st = St {
        model,
        fixed,
        start_hint,
        fit_opts,
        b,
        suffix_min,
        best_pen: f64::INFINITY,
        best_point: None,
        evals: Vec::new(),
        events: Vec::new(),
    };
    let mut combo = model.default_combo();
    let mut assigned = vec![false; combo.len()];
    dfs(&mut st, 0, 0.0, &mut combo, &mut assigned)?;
    Ok((st.events, st.evals))
}

fn fmt_combo(c: &[usize]) -> String {
    let parts: Vec<String> = c
        .iter()
        .map(|&v| if v == usize::MAX { "*".to_string() } else { v.to_string() })
        .collect();
    format!("[{}]", parts.join(","))
}

/// Full audit: bounds, exhaustive truth, multi-start reference, replayed DFS, real B&B.
fn audit(label: &str, model: &DiscreteModel, fixed: &[(String, f64)], start_hint: Option<&[f64]>) -> Result<(), String> {
    audit_ext(label, model, fixed, start_hint, &[], &[])
}

/// `watch`: parameter names whose fitted values are printed; `extra_starts`: additional start vectors
/// used ONLY for the reviewer's multi-start reference minima (never fed to the crate's solvers).
fn audit_ext(
    label: &str,
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    start_hint: Option<&[f64]>,
    watch: &[&str],
    extra_starts: &[Vec<f64>],
) -> Result<(), String> {
    println!("==================== audit: {label} ====================");
    let watch_idx: Vec<(String, usize)> = watch
        .iter()
        .filter_map(|n| model.base.index(n).map(|i| (n.to_string(), i)))
        .collect();
    let fmt_watch = |pt: &[f64]| -> String {
        watch_idx
            .iter()
            .map(|(n, i)| format!("{n}={:.4}", pt.get(*i).copied().unwrap_or(f64::NAN)))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let fit_opts = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };
    let total = model.total_combinations();
    println!("slots = {}, total combinations = {}", model.slots.len(), total);

    let b = compute_bounds(model, fixed, start_hint, &fit_opts)?;
    println!("constraint shares k_j = {:?}; formula shares = {:?}", b.constraint_shares, b.formula_shares);
    println!("fixed_channels_lb = {:.6}  (per non-discrete channel: {:?})", b.fixed_channels_lb, b.fixed_detail);
    println!("would fall back to Exhaustive (non-converged fixed-channel bound / >64 local combos): {}", b.would_fallback_exhaustive);
    for g in &b.groups {
        println!("group channel {} slots {:?} spread {:.6}", g.ch_idx, g.slot_indices, g.spread);
        for o in &g.options {
            // Reviewer's multi-start reference for the SAME relaxed sub-problem (global-minimum check).
            let mut ms_best = o.raw;
            let mut ms_pt = o.point.clone();
            if let Some((relaxed, merged)) = &o.relaxed {
                for st in extra_starts {
                    if let Ok(r) = fit_parametric_with(relaxed, merged, Some(st), &fit_opts, &combine_fit::quiet) {
                        if r.nll.is_finite() && r.nll < ms_best {
                            ms_best = r.nll;
                            ms_pt = r.point.clone();
                        }
                    }
                }
            }
            println!(
                "    local {:?}: lb = {:>14.6} (raw {:.6} + pen {:.2}) converged={} {} | multi-start sub-problem min raw = {:.6} (sub-fit too high by {:.3e}) {}",
                o.local, o.lb, o.raw, o.pen, o.converged, fmt_watch(&o.point), ms_best, o.raw - ms_best, fmt_watch(&ms_pt)
            );
        }
    }

    // Exhaustive reference (the crate's own solver).
    let exh = fit_discrete_with(model, fixed, start_hint, &fit_opts, EnvelopeStrategy::Exhaustive, &combine_fit::quiet)?;
    let bnb = fit_discrete_with(model, fixed, start_hint, &fit_opts, EnvelopeStrategy::BranchAndBound, &combine_fit::quiet)?;

    // Bound per full combination vs the exhaustive penalized NLL, plus a multi-start reference:
    // joint fit restarted from (a) the exhaustive point, (b) the stitched sub-fit optima.
    let mut lb_of: HashMap<Vec<usize>, f64> = HashMap::new();
    let combos = model.enumerate_combinations();
    let mut n_viol = 0usize;
    let mut worst = f64::NEG_INFINITY;
    println!("{:<14} {:>14} {:>14} {:>14} {:>12}  note", "combo", "L(k) bound", "F_exh(k)", "F_ref(k)", "L - F_ref");
    for combo in &combos {
        let mut l = b.fixed_channels_lb;
        let mut stitched = model.base.initial.clone();
        for g in &b.groups {
            let local: Vec<usize> = g.slot_indices.iter().map(|&s| combo[s]).collect();
            let o = g.options.iter().find(|o| o.local == local).unwrap();
            l += o.lb;
            if !o.point.is_empty() {
                let used = {
                    let mut swapped = model.base.clone();
                    if let Some(
                        ParametricChannel::Unbinned { components, .. }
                        | ParametricChannel::BinnedParametric { components, .. },
                    ) = swapped.channels.get_mut(g.ch_idx)
                    {
                        for (&s_idx, &c_idx) in g.slot_indices.iter().zip(&local) {
                            let slot = &model.slots[s_idx];
                            components[slot.component_idx].pdf = slot.candidates[c_idx].pdf.clone();
                            if let Some(yr) = &slot.candidates[c_idx].yield_ref {
                                components[slot.component_idx].yield_ref = yr.clone();
                            }
                        }
                    }
                    channel_used_params(&swapped, g.ch_idx)
                };
                for p in used {
                    stitched[p] = o.point[p];
                }
            }
        }
        lb_of.insert(combo.clone(), l);
        let f_exh = exh
            .per_combo_nll
            .iter()
            .find(|(c, _, _, _)| c == combo)
            .map(|(_, pen, _, _)| *pen)
            .unwrap_or(f64::NAN);
        // multi-start reference
        let mut f_ref = f_exh;
        let mut starts: Vec<Option<&[f64]>> = vec![Some(stitched.as_slice()), start_hint, Some(exh.best_fit.point.as_slice()), Some(bnb.best_fit.point.as_slice())];
        for st in extra_starts {
            starts.push(Some(st.as_slice()));
        }
        for start in starts {
            if let Ok(ev) = evaluate_combo(model, combo, fixed, start, &fit_opts) {
                if ev.penalized_nll.is_finite() && (!f_ref.is_finite() || ev.penalized_nll < f_ref) {
                    f_ref = ev.penalized_nll;
                }
            }
        }
        let d = l - f_ref;
        let note = if l.is_finite() && d > BNB_PRUNE_SAFETY {
            n_viol += 1;
            "<-- BOUND EXCEEDS ACHIEVED OBJECTIVE (invalid)"
        } else if !l.is_finite() {
            "(bound -inf: cannot prune)"
        } else {
            ""
        };
        if l.is_finite() {
            worst = worst.max(d);
        }
        if combos.len() <= 32 || *combo == exh.best_combo || *combo == bnb.best_combo {
            println!("{:<14} {:>14.6} {:>14.6} {:>14.6} {:>12.3e}  {}", fmt_combo(combo), l, f_exh, f_ref, d, note);
        }
    }
    println!("bound violations (L(k) - F_ref(k) > {BNB_PRUNE_SAFETY:e}): {n_viol} of {} ; max (L - F_ref) = {:.6e}", combos.len(), worst);

    // Replay the DFS with the copied code and compare with the real BranchAndBound.
    let (events, evals) = replay_dfs(model, fixed, start_hint, &fit_opts, &b)?;
    println!("replayed DFS decisions (in order; first 40 shown): {} evaluations, {} prune decisions",
        events.iter().filter(|e| !e.pruned).count(), events.iter().filter(|e| e.pruned).count());
    for e in events.iter().take(40) {
        if e.pruned {
            println!(
                "    PRUNE {:<14} lower_bound {:.6} - 1e-4 > best_pen {:.6}",
                fmt_combo(&e.combo), e.lower_bound, e.best_pen_at_decision
            );
        } else {
            println!(
                "    EVAL  {:<14} lower_bound {:.6}  -> penalized NLL {:.6}",
                fmt_combo(&e.combo), e.lower_bound, e.penalized_nll
            );
        }
    }
    let mut replay_set: Vec<(Vec<usize>, f64)> = evals.iter().map(|e| (e.combo.clone(), e.penalized_nll)).collect();
    replay_set.sort_by(|a, b| a.0.cmp(&b.0));
    let real_set: Vec<(Vec<usize>, f64)> = bnb.per_combo_nll.iter().map(|(c, p, _, _)| (c.clone(), *p)).collect();
    let same = replay_set.len() == real_set.len()
        && replay_set
            .iter()
            .zip(&real_set)
            .all(|(a, b)| a.0 == b.0 && ((a.1 - b.1).abs() <= 1e-9 || (!a.1.is_finite() && !b.1.is_finite())));
    println!("copied bound + DFS reproduces the crate's BranchAndBound evaluation set exactly: {same}");

    println!(
        "Exhaustive      : winner {} [{}] pen_nll = {:.6}  evaluated {}/{}",
        fmt_combo(&exh.best_combo), exh.best_labels.join(" / "), exh.penalized_nll, exh.candidates_evaluated, total
    );
    println!(
        "BranchAndBound  : winner {} [{}] pen_nll = {:.6}  evaluated {}/{}",
        fmt_combo(&bnb.best_combo), bnb.best_labels.join(" / "), bnb.penalized_nll, bnb.candidates_evaluated, total
    );
    let auto = fit_discrete_with(model, fixed, start_hint, &fit_opts, EnvelopeStrategy::Auto, &combine_fit::quiet)?;
    println!(
        "Auto (-> {:?}) : winner {} [{}] pen_nll = {:.6}  evaluated {}/{}",
        EnvelopeStrategy::Auto.resolve(total), fmt_combo(&auto.best_combo), auto.best_labels.join(" / "), auto.penalized_nll, auto.candidates_evaluated, total
    );
    println!("    Exhaustive winner point: {}", fmt_watch(&exh.best_fit.point));
    println!("    BranchAndBound winner point: {}", fmt_watch(&bnb.best_fit.point));
    let diff = bnb.penalized_nll - exh.penalized_nll;
    println!(
        "B&B - Exhaustive penalized NLL = {:+.6e}  ({})",
        diff,
        if bnb.best_combo != exh.best_combo { "DIFFERENT WINNER" } else { "same winner" }
    );
    // BMA diagnostics
    let w_exh = exh.bma_weights.iter().find(|(c, _)| *c == exh.best_combo).map(|(_, w)| *w).unwrap_or(f64::NAN);
    let w_bnb = bnb.bma_weights.iter().find(|(c, _)| *c == exh.best_combo).map(|(_, w)| *w).unwrap_or(f64::NAN);
    println!(
        "BMA weight of the exhaustive winner: Exhaustive {:.6}, BranchAndBound {:.6};  BMA free energy: Exhaustive {:.6}, BranchAndBound {:.6}",
        w_exh, w_bnb, exh.bma_free_energy(), bnb.bma_free_energy()
    );
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Scenario: the crate's own 3x3 test model (copy of tests/wave3_discrete.rs:438-581)
// ---------------------------------------------------------------------------------------------
fn build_3cat_3pdf_model() -> DiscreteModel {
    let mut rng = Rng::new(20260707);
    let (lo, hi) = (105.0_f64, 160.0_f64);

    let mut base = ParametricModel::new();
    let r_idx = base.add_poi("r", 1.0, (-3.0, 8.0)).unwrap();
    let lumi_idx = base.add_param("lumi", 0.0, (-5.0, 5.0)).unwrap();
    base.add_gaussian_constraint(lumi_idx, 0.0, 1.0).unwrap();

    let mut slots = Vec::new();
    for cat in 0..3 {
        let mut ev = Vec::with_capacity(260);
        for _ in 0..25 {
            loop {
                let v = rng.normal(125.0, 1.8);
                if (lo..=hi).contains(&v) {
                    ev.push(v);
                    break;
                }
            }
        }
        match cat {
            0 => {
                let lam = -0.032_f64;
                let (ea, eb) = ((lam * lo).exp(), (lam * hi).exp());
                for _ in 0..235 {
                    let u = rng.uniform();
                    ev.push((ea + u * (eb - ea)).ln() / lam);
                }
            }
            1 => {
                let mut cnt = 0usize;
                while cnt < 235 {
                    let x = lo + rng.uniform() * (hi - lo);
                    let t = (x - lo) / (hi - lo);
                    let g = 0.2 * (1.0 - t).powi(2) + 2.0 * 2.0 * t * (1.0 - t) + 0.1 * t * t;
                    if rng.uniform() * 1.3 <= g {
                        ev.push(x);
                        cnt += 1;
                    }
                }
            }
            _ => {
                let a = -5.5_f64;
                let (pa, pb) = (lo.powf(a + 1.0), hi.powf(a + 1.0));
                for _ in 0..235 {
                    let u = rng.uniform();
                    ev.push((pa + u * (pb - pa)).powf(1.0 / (a + 1.0)));
                }
            }
        }

        let nbkg_idx = base.add_param(format!("nbkg_c{cat}"), 235.0, (1.0, 2000.0)).unwrap();
        let lam_idx = base.add_param(format!("lam_c{cat}"), -0.03, (-0.5, 0.2)).unwrap();
        let c0_idx = base.add_constant_param(format!("c0_c{cat}"), 1.0).unwrap();
        let c1_idx = base.add_param(format!("c1_c{cat}"), 0.8, (0.001, 20.0)).unwrap();
        let c2_idx = base.add_param(format!("c2_c{cat}"), 0.3, (0.001, 20.0)).unwrap();
        let alpha_idx = base.add_param(format!("alpha_c{cat}"), -4.0, (-15.0, 5.0)).unwrap();

        let sig_pdf = Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(125.0),
            sigma: ParamRef::Const(1.8),
        });
        let bkg_exp = Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Param(lam_idx),
        });
        let bkg_bern2 = Pdf::Bernstein(Bernstein {
            obs_idx: 0,
            x_min: lo,
            x_max: hi,
            coeffs: vec![ParamRef::Param(c0_idx), ParamRef::Param(c1_idx), ParamRef::Param(c2_idx)],
            squared_coeffs: false,
        });
        let bkg_pow = Pdf::PowerLaw(PowerLaw {
            obs_idx: 0,
            alpha: ParamRef::Param(alpha_idx),
        });

        let sig_yield =
            ParamRef::from_expr_str("22.0 * @0 * exp(0.025 * @1)", vec![r_idx, lumi_idx]).unwrap();
        let ds = UnbinnedDataset::from_1d(format!("mgg_c{cat}"), ev).unwrap();

        base.add_channel(ParametricChannel::Unbinned {
            name: format!("cat{cat}"),
            observables: vec![format!("mgg_c{cat}")],
            domain: vec![(lo, hi)],
            components: vec![
                ParamComponent {
                    name: "sig".into(),
                    pdf: sig_pdf,
                    yield_ref: sig_yield,
                    is_signal: true,
                },
                ParamComponent {
                    name: "bkg".into(),
                    pdf: bkg_exp.clone(),
                    yield_ref: ParamRef::Param(nbkg_idx),
                    is_signal: false,
                },
            ],
            data: ds,
            masked: false,
            extended: true,
        })
        .unwrap();

        slots.push(DiscreteSlot::new(
            format!("pdfindex_c{cat}"),
            cat,
            1,
            vec![
                DiscreteCandidate::new("exp", bkg_exp),
                DiscreteCandidate::new("bern2", bkg_bern2),
                DiscreteCandidate::new("pow", bkg_pow),
            ],
        ));
    }

    DiscreteModel::new(base, slots).unwrap()
}


// ---------------------------------------------------------------------------------------------
// Scenario family: two binned parametric categories sharing r (and optionally a floating MH),
// deterministic Asimov-style (non-integer) data, optional embedded counting channel.
// ---------------------------------------------------------------------------------------------
#[derive(Clone, Debug)]
struct TwoCh {
    lo: f64,
    hi: f64,
    nbins: usize,
    mh_float: bool,
    mh_init: f64,
    mh_lo: f64,
    mh_hi: f64,
    r_init: f64,
    r_lo: f64,
    r_hi: f64,
    lam0: f64,
    alp0: f64,
    // category A: background truth = fa * exp + (1 - fa) * powerlaw, total na events
    na: f64,
    fa: f64,
    sa: f64,
    siga: f64,
    a_bumps: Vec<(f64, f64)>,
    // category B
    nb: f64,
    fb: f64,
    sb: f64,
    sigb: f64,
    b_bumps: Vec<(f64, f64)>,
    b_cands: usize,
    /// "none", "lnn", or "gmnN" (e.g. gmn0, gmn1, gmn2, gmn10): embedded counting channel
    count: String,
    /// number of independent gmN/lnN nuisances in the counting channel
    n_nuis: usize,
    /// number of A-type categories (A0, A1, ...), category i uses mixture fraction fa + i * dfa
    n_a: usize,
    dfa: f64,
    /// mask the embedded counting channel in the base model
    mask_cnt: bool,
}

impl Default for TwoCh {
    fn default() -> Self {
        Self {
            lo: 100.0,
            hi: 180.0,
            nbins: 80,
            mh_float: false,
            mh_init: 125.0,
            mh_lo: 110.0,
            mh_hi: 150.0,
            r_init: 1.0,
            r_lo: -50.0,
            r_hi: 50.0,
            lam0: -0.03,
            alp0: -4.083,
            na: 20000.0,
            fa: 0.5,
            sa: 50.0,
            siga: 2.0,
            a_bumps: Vec::new(),
            nb: 20000.0,
            fb: 1.0,
            sb: 200.0,
            sigb: 2.0,
            b_bumps: Vec::new(),
            b_cands: 2,
            count: "none".into(),
            n_nuis: 1,
            n_a: 1,
            dfa: 0.0,
            mask_cnt: false,
        }
    }
}

fn parse_bumps(v: &str) -> Vec<(f64, f64)> {
    // "m1:y1,m2:y2"
    v.split(',')
        .filter(|t| !t.is_empty())
        .map(|t| {
            let mut it = t.split(':');
            let m: f64 = it.next().unwrap().parse().unwrap();
            let y: f64 = it.next().unwrap().parse().unwrap();
            (m, y)
        })
        .collect()
}

impl TwoCh {
    fn apply(&mut self, kv: &str) {
        let Some((k, v)) = kv.split_once('=') else {
            panic!("expected key=value, got '{kv}'");
        };
        let f = || v.parse::<f64>().unwrap_or_else(|_| panic!("bad number for {k}: {v}"));
        match k {
            "lo" => self.lo = f(),
            "hi" => self.hi = f(),
            "nbins" => self.nbins = v.parse().unwrap(),
            "mh_float" => self.mh_float = v == "1" || v == "true",
            "mh_init" => self.mh_init = f(),
            "mh_lo" => self.mh_lo = f(),
            "mh_hi" => self.mh_hi = f(),
            "r_init" => self.r_init = f(),
            "r_lo" => self.r_lo = f(),
            "r_hi" => self.r_hi = f(),
            "lam0" => self.lam0 = f(),
            "alp0" => self.alp0 = f(),
            "na" => self.na = f(),
            "fa" => self.fa = f(),
            "sa" => self.sa = f(),
            "siga" => self.siga = f(),
            "a_bumps" => self.a_bumps = parse_bumps(v),
            "nb" => self.nb = f(),
            "fb" => self.fb = f(),
            "sb" => self.sb = f(),
            "sigb" => self.sigb = f(),
            "b_bumps" => self.b_bumps = parse_bumps(v),
            "b_cands" => self.b_cands = v.parse().unwrap(),
            "count" => self.count = v.to_string(),
            "n_nuis" => self.n_nuis = v.parse().unwrap(),
            "n_a" => self.n_a = v.parse().unwrap(),
            "dfa" => self.dfa = f(),
            "mask_cnt" => self.mask_cnt = v == "1" || v == "true",
            other => panic!("unknown key '{other}'"),
        }
    }

    fn edges(&self) -> Vec<f64> {
        (0..=self.nbins)
            .map(|i| self.lo + (self.hi - self.lo) * (i as f64) / (self.nbins as f64))
            .collect()
    }

    /// Asimov-style expected counts: n_bkg * [f * exp + (1 - f) * pow] + sum of Gaussian bumps.
    fn counts(&self, n_bkg: f64, f_exp: f64, sigma: f64, bumps: &[(f64, f64)]) -> Vec<f64> {
        let edges = self.edges();
        let e = Pdf::Exponential(Exponential { obs_idx: 0, lambda: ParamRef::Const(self.lam0) });
        let p = Pdf::PowerLaw(PowerLaw { obs_idx: 0, alpha: ParamRef::Const(self.alp0) });
        let (pe, _) = e.bin_integrals_and_grad(&edges, &[]).unwrap();
        let (pp, _) = p.bin_integrals_and_grad(&edges, &[]).unwrap();
        let mut c: Vec<f64> = (0..self.nbins)
            .map(|b| n_bkg * (f_exp * pe[b] + (1.0 - f_exp) * pp[b]))
            .collect();
        for &(m, y) in bumps {
            let g = Pdf::Gaussian(Gaussian { obs_idx: 0, mean: ParamRef::Const(m), sigma: ParamRef::Const(sigma) });
            let (pg, _) = g.bin_integrals_and_grad(&edges, &[]).unwrap();
            for b in 0..self.nbins {
                c[b] += y * pg[b];
            }
        }
        c
    }

    fn build(&self) -> DiscreteModel {
        let edges = self.edges();
        let mut base = ParametricModel::new();
        let r_idx = base.add_poi("r", self.r_init, (self.r_lo, self.r_hi)).unwrap();
        let mean_ref = if self.mh_float {
            let mh = base.add_param("MH", self.mh_init, (self.mh_lo, self.mh_hi)).unwrap();
            ParamRef::Param(mh)
        } else {
            ParamRef::Const(self.mh_init)
        };
        let mut slots = Vec::new();
        let mut cats: Vec<(String, f64, f64, f64, f64, &Vec<(f64, f64)>, usize)> = Vec::new();
        for i in 0..self.n_a.max(1) {
            let tag = if self.n_a <= 1 { "A".to_string() } else { format!("A{i}") };
            cats.push((tag, self.na, self.fa + (i as f64) * self.dfa, self.sa, self.siga, &self.a_bumps, 2usize));
        }
        cats.push(("B".to_string(), self.nb, self.fb, self.sb, self.sigb, &self.b_bumps, self.b_cands));
        for (ci, (tag, n, f_exp, s, sigma, bumps, n_cands)) in cats.into_iter().enumerate() {
            let counts = self.counts(n, f_exp, sigma, bumps);
            let nb_idx = base.add_param(format!("nbkg_{tag}"), n, (1.0, 20.0 * n)).unwrap();
            let lam_idx = base.add_param(format!("lam_{tag}"), self.lam0, (-0.5, -1e-4)).unwrap();
            let alp_idx = base.add_param(format!("alp_{tag}"), self.alp0, (-30.0, -0.05)).unwrap();
            let sig_pdf = Pdf::Gaussian(Gaussian { obs_idx: 0, mean: mean_ref.clone(), sigma: ParamRef::Const(sigma) });
            let exp_pdf = Pdf::Exponential(Exponential { obs_idx: 0, lambda: ParamRef::Param(lam_idx) });
            let pow_pdf = Pdf::PowerLaw(PowerLaw { obs_idx: 0, alpha: ParamRef::Param(alp_idx) });
            let sig_yield = ParamRef::from_expr_str(&format!("{s} * @0"), vec![r_idx]).unwrap();
            let data = BinnedParametricData::new(format!("m_{tag}"), edges.clone(), counts).unwrap();
            base.add_channel(ParametricChannel::BinnedParametric {
                name: format!("cat{tag}"),
                observable: format!("m_{tag}"),
                bin_edges: edges.clone(),
                components: vec![
                    ParamComponent { name: "sig".into(), pdf: sig_pdf, yield_ref: sig_yield, is_signal: true },
                    ParamComponent { name: "bkg".into(), pdf: exp_pdf.clone(), yield_ref: ParamRef::Param(nb_idx), is_signal: false },
                ],
                data,
                masked: false,
            })
            .unwrap();
            let mut cands = vec![DiscreteCandidate::new("exp", exp_pdf)];
            if n_cands >= 2 {
                cands.push(DiscreteCandidate::new("pow", pow_pdf));
            }
            slots.push(DiscreteSlot::new(format!("pdfindex_{tag}"), ci, 1, cands));
        }

        if self.count != "none" {
            // Counting channel embedded exactly as workspace/compile.rs:4380-4390 does for hybrid
            // datacards: datacard::parse -> Model::new -> ParametricModel::add_binned_template.
            let n = self.n_nuis.max(1);
            let mut bins = String::new();
            let mut procs = String::new();
            let mut pids = String::new();
            let mut rates = String::new();
            let mut nuis = String::new();
            let gm: Option<u32> = self.count.strip_prefix("gmn").map(|t| t.parse().unwrap());
            let alpha = 0.6_f64;
            for j in 0..n {
                bins += " cnt";
                procs += &format!(" fake{j}");
                pids += &format!(" {}", j + 2);
                let rate = match gm {
                    Some(k) => alpha * k as f64,
                    None => alpha,
                };
                rates += &format!(" {rate}");
            }
            for j in 0..n {
                let mut cols = String::from(" - -");
                for i in 0..n {
                    if i == j {
                        cols += &match gm {
                            Some(_) => format!(" {alpha}"),
                            None => " 1.5".to_string(),
                        };
                    } else {
                        cols += " -";
                    }
                }
                nuis += &match gm {
                    Some(k) => format!("fake_stat{j} gmN {k}{cols}\n"),
                    None => format!("fake_stat{j} lnN{cols}\n"),
                };
            }
            let card_text = format!(
                "imax 1\njmax {}\nkmax {}\nbin cnt\nobservation 4\nbin cnt cnt{bins}\nprocess sig zz{procs}\nprocess 0 1{pids}\nrate 0.5 3.0{rates}\n{nuis}",
                n + 1,
                n
            );
            let card = combine_fit::datacard::parse("ext_b3a_cnt.txt", &card_text).unwrap();
            let cnt_model = combine_fit::model::Model::new(&card, None).unwrap();
            base.add_binned_template("cnt", cnt_model).unwrap();
            if self.mask_cnt {
                assert!(base.set_channel_masked("cnt", true));
            }
        }
        DiscreteModel::new(base, slots).unwrap()
    }
}

/// Multi-start seeds for the reviewer's reference minima: MH on a grid (when floating), r in {-2..3}.
fn reference_starts(cfg: &TwoCh, model: &DiscreteModel) -> Vec<Vec<f64>> {
    let mut out = Vec::new();
    let r_idx = model.base.index("r").unwrap();
    let mh_idx = model.base.index("MH");
    let mh_grid: Vec<f64> = if cfg.mh_float {
        (0..=16).map(|i| cfg.mh_lo + (cfg.mh_hi - cfg.mh_lo) * (i as f64) / 16.0).collect()
    } else {
        vec![cfg.mh_init]
    };
    for &mh in &mh_grid {
        for r in [-2.0, 0.0, 1.0, 3.0] {
            let mut p = model.base.initial.clone();
            p[r_idx] = r;
            if let Some(i) = mh_idx {
                p[i] = mh;
            }
            out.push(p);
        }
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let scenario = args.get(1).map(String::as_str).unwrap_or("base3");
    let res = match scenario {
        "base3" => {
            let m = build_3cat_3pdf_model();
            audit("crate test model 3 cat x 3 pdf, all free", &m, &[], None)
        }
        "base3fix" => {
            let r: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1.0);
            let m = build_3cat_3pdf_model();
            audit(&format!("crate test model 3 cat x 3 pdf, r fixed to {r}"), &m, &[("r".to_string(), r)], None)
        }
        "two" => {
            // ext_b3a_audit two key=value ...
            let mut cfg = TwoCh::default();
            for kv in &args[2..] {
                cfg.apply(kv);
            }
            println!("config: {cfg:?}");
            let m = cfg.build();
            let starts = reference_starts(&cfg, &m);
            audit_ext("two binned categories", &m, &[], None, &["r", "MH", "fake_stat0"], &starts)
        }
        other => Err(format!("unknown scenario '{other}'")),
    };
    if let Err(e) = res {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}
